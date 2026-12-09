"""Ch5 few-shot personalization efficiency for the montage-agnostic encoder.

Same LOSO protocol as Ch3, but the question is now which PERSONALISATION STRATEGY is
most label-efficient. Per held-out subject we base-train once on the other subjects, then
from that single base we apply five strategies at each calibration budget k:

  zero    no adaptation (encoder + head as trained cross-user)
  proto   prototypical: class-mean embeddings from k reps, nearest-prototype (no gradient)
  head    linear probe: freeze encoder, fit the head on k reps
  encft   full fine-tune with the encoder LR scaled down (preserve the cross-user prior)
  full    full fine-tune (the Ch3 calibration baseline)

Reports macro-F1 vs k for every strategy, scored on the held-out subject's TEST reps with
majority vote per (gesture, rep) trial. Writes experiments/<exp>/results.json + per-fold rows.
"""
from __future__ import annotations
import argparse, glob, json, os, time, sys, copy
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tool"))
from model import GestureClassifier

ROOT = os.environ.get("SEMG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
REPS = {"DB1": dict(cal=[1, 3, 4, 6, 8, 9, 10], test=[2, 5, 7]),
        "DB2": dict(cal=[1, 3, 4, 6], test=[2, 5]),
        "DB5": dict(cal=[1, 3, 4, 6], test=[2, 5])}
METHODS = ["zero", "proto", "head", "encft", "full"]


def subject_files(db):
    return sorted(glob.glob(f"{ROOT}/data/ninapro/{db}/h5/s*.h5"),
                  key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p)))))


def load_subset(f, k, rng):
    with h5py.File(f, "r") as h:
        n = len(h["label"]); idx = np.sort(rng.choice(n, min(k, n), replace=False))
        return h["data"][idx].astype(np.float32), h["label"][idx].astype(np.int64)


def load_full(f):
    with h5py.File(f, "r") as h:
        return (h["data"][:].astype(np.float32), h["label"][:].astype(np.int64),
                h["rep"][:].astype(np.int64))


def coords_of(db):
    with h5py.File(subject_files(db)[0], "r") as h:
        return torch.tensor(h["coords"][:], dtype=torch.float32)


def n_classes_of(db):
    with h5py.File(subject_files(db)[0], "r") as h:
        return int(h.attrs["n_classes"]) + 1


def _opt(params_groups, weight_decay=0.01):
    return torch.optim.AdamW(params_groups, weight_decay=weight_decay, betas=(0.9, 0.98))


def train_model(model, X, Y, coords, epochs, lr, batch, acm, dev, enc_lr_scale=1.0, head_only=False):
    steps = max(1, epochs * (len(X) // batch + 1))
    co = coords.to(dev)
    if head_only:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        head = [p for p in model.parameters() if p.requires_grad]
        opt = _opt([{"params": head, "lr": lr}]); max_lrs = lr
    elif enc_lr_scale != 1.0:
        enc = list(model.encoder.parameters()); eids = {id(p) for p in enc}
        head = [p for p in model.parameters() if id(p) not in eids]
        opt = _opt([{"params": enc, "lr": lr * enc_lr_scale}, {"params": head, "lr": lr}])
        max_lrs = [lr * enc_lr_scale, lr]
    else:
        opt = _opt([{"params": model.parameters(), "lr": lr}]); max_lrs = lr
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lrs, total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    dl = DataLoader(TensorDataset(X, Y), batch_size=batch, shuffle=True, drop_last=len(X) > batch)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(model(xb, co.unsqueeze(0).expand(len(xb), -1, -1), acm_p=acm), yb)
            loss.backward(); opt.step(); sched.step()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def embed(model, X, coords, dev, bs=512):
    model.eval(); co = coords.to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs]).to(dev)
            pooled, _, _ = model.encoder(xb, co.unsqueeze(0).expand(len(xb), -1, -1))
            out.append(pooled.cpu().numpy())
    return np.concatenate(out)


def preds_model(model, X, coords, dev, bs=512):
    model.eval(); co = coords.to(dev); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs]).to(dev)
            out.append(model(xb, co.unsqueeze(0).expand(len(xb), -1, -1)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def vote(preds, yte, rte, test_reps):
    m = np.isin(rte, test_reps)
    preds, yv, rv = preds[m], yte[m], rte[m]
    tt, tp = [], []
    for key in set(zip(yv.tolist(), rv.tolist())):
        mm = (yv == key[0]) & (rv == key[1])
        if mm.sum() == 0:
            continue
        v, c = np.unique(preds[mm], return_counts=True)
        tt.append(key[0]); tp.append(int(v[c.argmax()]))
    return dict(macro_f1=round(float(f1_score(tt, tp, average="macro", zero_division=0)), 4),
                bal_acc=round(float(balanced_accuracy_score(tt, tp)), 4),
                window_acc=round(float((preds == yv).mean()), 4), n_trials=len(tt))


def proto_predict(base, Xc, Yc, xte, coords, dev, n_cls):
    """Nearest class-prototype in the encoder embedding space (cosine), gradient-free."""
    ec = embed(base, Xc, coords, dev)
    et = embed(base, xte, coords, dev)
    ec = ec / (np.linalg.norm(ec, axis=1, keepdims=True) + 1e-8)
    et = et / (np.linalg.norm(et, axis=1, keepdims=True) + 1e-8)
    protos = np.zeros((n_cls, ec.shape[1]), np.float32)
    have = np.zeros(n_cls, bool)
    for c in np.unique(Yc):
        protos[c] = ec[Yc == c].mean(0); have[c] = True
    protos[have] = protos[have] / (np.linalg.norm(protos[have], axis=1, keepdims=True) + 1e-8)
    sims = et @ protos.T
    sims[:, ~have] = -1e9
    return sims.argmax(1)


def run_fold(db, files, k, coords, n_cls, a, rng, first=None):
    tr_files = [f for i, f in enumerate(files) if i != k]
    per = max(a.max_train // len(tr_files), 200)
    Xtr, Ytr = [], []
    for f in tr_files:
        x, y = load_subset(f, per, rng); Xtr.append(x); Ytr.append(y)
    Xtr = torch.tensor(np.concatenate(Xtr)); Ytr = torch.tensor(np.concatenate(Ytr))
    xte, yte, rte = load_full(files[k])
    test_reps, cal_reps = REPS[db]["test"], REPS[db]["cal"]

    base = GestureClassifier(n_cls, d_model=a.d_model, n_layers=a.layers).to(DEV)
    train_model(base, Xtr, Ytr, coords, a.epochs, a.lr, a.batch, a.acm, DEV)
    out = {"fold": k, "subject": k + 1}

    # zero-shot is method-independent
    p0 = preds_model(base, xte, coords, DEV)
    out["zero"] = {"0": vote(p0, yte, rte, test_reps)}

    for ks in a.kshots:
        cal_m = np.isin(rte, cal_reps[:ks])
        Xc, Yc = xte[cal_m], yte[cal_m]
        if cal_m.sum() < 2:
            continue
        Xct, Yct = torch.tensor(Xc), torch.tensor(Yc)
        bs = min(a.batch, max(8, len(Xc)))
        # proto (gradient-free)
        pp = proto_predict(base, Xc, Yc, xte, coords, DEV, n_cls)
        out.setdefault("proto", {})[str(ks)] = vote(pp, yte, rte, test_reps)
        # head-only linear probe
        mh = copy.deepcopy(base)
        train_model(mh, Xct, Yct, coords, a.cal_epochs, a.cal_lr, bs, a.acm, DEV, head_only=True)
        out.setdefault("head", {})[str(ks)] = vote(preds_model(mh, xte, coords, DEV), yte, rte, test_reps)
        # encoder-lr-scaled fine-tune
        me = copy.deepcopy(base)
        train_model(me, Xct, Yct, coords, a.cal_epochs, a.cal_lr, bs, a.acm, DEV, enc_lr_scale=a.enc_lr_scale)
        out.setdefault("encft", {})[str(ks)] = vote(preds_model(me, xte, coords, DEV), yte, rte, test_reps)
        # full fine-tune
        mf = copy.deepcopy(base)
        train_model(mf, Xct, Yct, coords, a.cal_epochs, a.cal_lr, bs, a.acm, DEV)
        out.setdefault("full", {})[str(ks)] = vote(preds_model(mf, xte, coords, DEV), yte, rte, test_reps)
        out.setdefault("n_cal_windows", {})[str(ks)] = int(cal_m.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="DB1")
    ap.add_argument("--exp", default="exp_ch5")
    ap.add_argument("--folds", default="all")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--cal-epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--cal-lr", type=float, default=1e-4)
    ap.add_argument("--acm", type=float, default=0.25)
    ap.add_argument("--kshots", default="1,2,3,5")
    ap.add_argument("--max-train", type=int, default=60000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--enc-lr-scale", type=float, default=0.1)
    ap.add_argument("--single-fold", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="recompute folds even if checkpointed")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.kshots = [int(x) for x in str(a.kshots).split(",") if x]
    # a budget larger than the calibration pool silently repeats it (list[:k] saturates)
    assert max(a.kshots) <= len(REPS[a.db]["cal"]), (
        f"budget {max(a.kshots)} exceeds {a.db} calibration reps ({len(REPS[a.db]['cal'])})")
    torch.manual_seed(a.seed)
    files = subject_files(a.db); coords = coords_of(a.db); n_cls = n_classes_of(a.db)
    folds = list(range(len(files))) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
    rng = np.random.default_rng(a.seed)
    outdir = f"{ROOT}/experiments/{a.exp}"; os.makedirs(outdir, exist_ok=True)

    if a.single_fold is not None:
        r = run_fold(a.db, files, a.single_fold, coords, n_cls, a, rng, a.single_fold)
        json.dump(r, open(f"{outdir}/fold_{a.single_fold}.json", "w"), indent=2)
        print(f"{a.db} s{a.single_fold+1}: " +
              " ".join(f"{m}@{a.kshots[-1]}={r.get(m,{}).get(str(a.kshots[-1]),{}).get('macro_f1','-')}"
                       for m in METHODS), flush=True)
        return

    results, t0 = [], time.time()
    for k in folds:
        # per-fold checkpoint: a completed fold is never recomputed after an interruption
        fp = f"{outdir}/fold_{k}.json"
        if os.path.exists(fp) and not a.force:
            r = json.load(open(fp))
            print(f"{a.db} s{k+1}: cached", flush=True)
            results.append(r)
            continue
        r = run_fold(a.db, files, k, coords, n_cls, a, rng, folds[0]); results.append(r)
        json.dump(r, open(fp, "w"), indent=2)
        z = r["zero"]["0"]["macro_f1"]
        line = f"{a.db} s{k+1}: zero={z}"
        for m in ["proto", "head", "encft", "full"]:
            line += f" {m}@{a.kshots[-1]}={r.get(m,{}).get(str(a.kshots[-1]),{}).get('macro_f1','-')}"
        print(line, flush=True)

    def agg(method, ks):
        v = [r[method][str(ks)]["macro_f1"] for r in results
             if method in r and str(ks) in r[method]]
        return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4)) if v else (None, None)

    summary = dict(exp=a.exp, db=a.db, protocol="LOSO", n_classes=n_cls, folds=folds,
                   kshots=a.kshots, methods=METHODS, per_fold=results,
                   zero=dict(zip(["mean", "std"], agg("zero", 0))),
                   config={k: v for k, v in vars(a).items()},
                   minutes=round((time.time() - t0) / 60, 1))
    for m in ["proto", "head", "encft", "full"]:
        summary[m] = {str(ks): dict(zip(["mean", "std"], agg(m, ks))) for ks in a.kshots}
    json.dump(summary, open(f"{outdir}/results.json", "w"), indent=2)
    print(f"== {a.db} LOSO few-shot personalisation ({summary['minutes']} min) ==")
    print(f"  zero-shot: {summary['zero']['mean']}")
    for m in ["proto", "head", "encft", "full"]:
        print(f"  {m}: " + " ".join(f"{ks}-shot={summary[m][str(ks)]['mean']}" for ks in a.kshots))


if __name__ == "__main__":
    main()
