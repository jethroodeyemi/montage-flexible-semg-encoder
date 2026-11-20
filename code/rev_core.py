from __future__ import annotations
import copy, glob, math, os, sys, time, warnings
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, balanced_accuracy_score

ROOT = os.environ.get("SEMG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GestureClassifier

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

WIN_STRIDE_MS, WIN_MS = 150, 300

SPLITS = {
    "DB1": {"std": ([1, 3, 4, 6, 8, 9, 10], [2, 5, 7]),
            "alt1": ([2, 3, 5, 6, 7, 9, 10], [1, 4, 8]),
            "alt2": ([1, 2, 4, 5, 7, 8, 10], [3, 6, 9]),
            "chrono": ([1, 2, 3, 4, 5, 6, 7], [8, 9, 10])},
    "DB2": {"std": ([1, 3, 4, 6], [2, 5]),
            "alt1": ([2, 3, 5, 6], [1, 4]),
            "alt2": ([1, 2, 4, 5], [3, 6]),
            "chrono": ([1, 2, 3, 4], [5, 6])},
}
SPLITS["DB5"] = SPLITS["DB2"]
STD_KSHOTS = {"DB1": [1, 2, 3, 5, 7], "DB2": [1, 2, 3, 4], "DB5": [1, 2, 3, 4]}
ALT_KSHOTS = [1, 3]
RINGS = {"DB1": [list(range(8))], "DB2": [list(range(8))],
         "DB5": [list(range(8)), list(range(8, 16))]}


def base_db(db: str) -> str:
    return db.split("_")[0]


def subject_files(db):
    return sorted(glob.glob(f"{ROOT}/data/ninapro/{db}/h5/s*.h5"),
                  key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p)[:-3]))))


def db_meta(db):
    with h5py.File(subject_files(db)[0], "r") as h:
        return dict(coords=torch.tensor(h["coords"][:], dtype=torch.float32),
                    n_out=int(h.attrs["n_classes"]) + 1, rate=int(h.attrs["rate"]),
                    win=int(h["data"].shape[-1]), n_ch=int(h["data"].shape[1]))


def load_subset(f, k, rng):
    with h5py.File(f, "r") as h:
        n = len(h["label"]); idx = np.sort(rng.choice(n, min(k, n), replace=False))
        return h["data"][idx].astype(np.float32), h["label"][idx].astype(np.int64)


def load_full(f):
    with h5py.File(f, "r") as h:
        return (h["data"][:].astype(np.float32), h["label"][:].astype(np.int64),
                h["rep"][:].astype(np.int64))


def load_train_pool(files, max_train, rng, subj_offset=0):
    per = max(max_train // len(files), 200)
    chunks = []
    total = 0
    for f in files:
        x, y = load_subset(f, per, rng)
        chunks.append((x, y)); total += len(y)
    C, T = chunks[0][0].shape[1:]
    X = np.empty((total, C, T), np.float32)
    Y = np.empty(total, np.int64)
    S = np.empty(total, np.int64)
    o = 0
    for i, (x, y) in enumerate(chunks):
        n = len(y)
        X[o:o + n] = x; Y[o:o + n] = y; S[o:o + n] = subj_offset + i
        chunks[i] = None
        o += n
    return X, Y, S


def ce_loss(model, xb, yb, cob, acm, aux=None, progress=0.0):
    return F.cross_entropy(model(xb, cob, acm_p=acm), yb, label_smoothing=0.1)


def fit(model, X, Y, coords, epochs, lr, batch, acm, seed, aux=None, loss_fn=ce_loss,
        enc_lr_scale=1.0, param_groups=None, clip=None, weight_decay=0.01):
    dev = next(model.parameters()).device
    X = X if torch.is_tensor(X) else torch.from_numpy(X)
    Y = Y if torch.is_tensor(Y) else torch.from_numpy(Y)
    store_half = dev != "cpu" and 1e-2 < float(X.float().abs().mean()) < 1e3
    X = X.to(dev, dtype=torch.float16 if store_half else torch.float32)
    Y = Y.to(dev)
    aux = None if aux is None else (aux if torch.is_tensor(aux) else torch.from_numpy(aux)).to(dev)
    N = len(X)
    per_epoch = N // batch if N > batch else 1
    total = max(epochs * (N // batch + 1), 20)
    if param_groups is None:
        if enc_lr_scale != 1.0 and hasattr(model, "encoder"):
            eids = {id(p) for p in model.encoder.parameters()}
            param_groups = [{"params": list(model.encoder.parameters()), "lr": lr * enc_lr_scale},
                            {"params": [p for p in model.parameters() if id(p) not in eids], "lr": lr}]
        else:
            param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    max_lrs = [g["lr"] for g in param_groups]
    opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lrs, total_steps=total, pct_start=0.1)
    gen = torch.Generator(device=dev); gen.manual_seed(int(seed))
    cob_full = coords.to(dev).unsqueeze(0)
    model.train(); step = 0
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev, generator=gen)
        for i in range(per_epoch):
            idx = perm[i * batch:(i + 1) * batch] if N > batch else perm
            xb, yb = X[idx].float(), Y[idx]
            ab = None if aux is None else aux[idx]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, xb, yb, cob_full.expand(len(xb), -1, -1), acm, ab, step / total)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step(); step += 1
    return model


def fit_pools(model, pools, epochs, lr, batch, acm, seed, loss_fn=ce_loss):
    dev = next(model.parameters()).device
    pools = [(torch.as_tensor(X).to(dev), torch.as_tensor(Y).to(dev), c.to(dev)) for X, Y, c in pools]
    sizes = np.array([len(p[0]) for p in pools], float)
    total = epochs * (int(sizes.sum()) // batch + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total, pct_start=0.1)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev); gen.manual_seed(int(seed))
    perms = [torch.randperm(len(p[0]), device=dev, generator=gen) for p in pools]
    cursor = [0] * len(pools)
    model.train()
    for step in range(total - epochs):
        di = rng.choice(len(pools), p=sizes / sizes.sum())
        X, Y, co = pools[di]
        if cursor[di] + batch > len(X):
            perms[di] = torch.randperm(len(X), device=dev, generator=gen); cursor[di] = 0
        idx = perms[di][cursor[di]:cursor[di] + batch]; cursor[di] += batch
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, X[idx], Y[idx], co.unsqueeze(0).expand(len(idx), -1, -1), acm, None, step / total)
        loss.backward(); opt.step(); sched.step()
    return model


def forward_logits(model, x, co, drop_mask=None):
    if drop_mask is not None:
        if isinstance(model, GestureClassifier):
            pooled, _, _ = model.encoder(x, co, drop_mask=drop_mask)
            return model.head(pooled)
        if hasattr(model, "forward_masked"):
            return model.forward_masked(x, co, drop_mask)
    return model(x, co)


@torch.no_grad()
def predict(model, X, coords, drop_mask=None, allowed=None, bs=1024):
    dev = next(model.parameters()).device
    model.eval()
    co = coords.to(dev)
    out = []
    for i in range(0, len(X), bs):
        xb = torch.as_tensor(X[i:i + bs]).to(dev)
        cob = co.unsqueeze(0).expand(len(xb), -1, -1) if co.dim() == 2 else co[i:i + bs]
        dm = None if drop_mask is None else drop_mask.to(dev).unsqueeze(0).expand(len(xb), -1).clone()
        lg = forward_logits(model, xb, cob, dm).float()
        if allowed is not None:
            mask = torch.full((lg.shape[1],), float("-inf"), device=dev); mask[allowed] = 0
            lg = lg + mask
        out.append(lg.argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def trial_index(y, rep, reps):
    m = np.isin(rep, reps) & (y > 0)
    idx = np.flatnonzero(m)
    trials = {}
    for i in idx:
        trials.setdefault((int(y[i]), int(rep[i])), []).append(i)
    return {k: np.asarray(v) for k, v in sorted(trials.items())}


def majority(p):
    v, c = np.unique(p, return_counts=True)
    return int(v[c.argmax()])


def score(pred_all, y, rep, reps, stream=False):
    trials = trial_index(y, rep, reps)
    tt = [k[0] for k in trials]; tp = [majority(pred_all[v]) for v in trials.values()]
    labels = sorted(set(tt))
    wi = np.concatenate(list(trials.values())) if trials else np.zeros(0, int)
    out = dict(macro_f1=round(float(f1_score(tt, tp, labels=labels, average="macro", zero_division=0)), 4),
               bal_acc=round(float(balanced_accuracy_score(tt, tp)), 4),
               acc=round(float(np.mean(np.asarray(tt) == np.asarray(tp))), 4),
               win_macro_f1=round(float(f1_score(y[wi], pred_all[wi], labels=labels, average="macro",
                                                 zero_division=0)), 4),
               win_acc=round(float(np.mean(y[wi] == pred_all[wi])), 4),
               n_trials=len(tt), n_windows=int(len(wi)))
    if stream:
        out["stream"] = stream_metrics(pred_all, y, trials)
    return out


def _causal_mode(seq, M):
    out = np.empty_like(seq)
    for i in range(len(seq)):
        w = seq[max(0, i - M + 1):i + 1]
        v, c = np.unique(w, return_counts=True)
        best = v[c == c.max()]
        if len(best) == 1:
            out[i] = best[0]
        else:
            for j in range(len(w) - 1, -1, -1):
                if w[j] in best:
                    out[i] = w[j]; break
    return out


def stream_metrics(pred_all, y, trials, Ms=(1, 3, 5)):
    res = {}
    for M in Ms:
        accs, delays, never, switches, secs = [], [], 0, 0, 0.0
        for (lab, _), v in trials.items():
            s = _causal_mode(pred_all[v], M)
            accs.append(np.mean(s == lab))
            hit = np.flatnonzero(s == lab)
            if len(hit):
                delays.append(WIN_MS + WIN_STRIDE_MS * hit[0])
            else:
                never += 1
            switches += int(np.sum(s[1:] != s[:-1]))
            secs += (WIN_MS + WIN_STRIDE_MS * (len(v) - 1)) / 1000.0
        res[f"M{M}"] = dict(win_acc=round(float(np.mean(accs)), 4),
                            delay_ms_median=float(np.median(delays)) if delays else None,
                            delay_ms_mean=round(float(np.mean(delays)), 1) if delays else None,
                            never_correct=round(never / max(1, len(trials)), 4),
                            switches_per_s=round(switches / max(secs, 1e-9), 4))
    return res


def cal_windows(y, rep, cal_reps, k):
    reps = cal_reps[:k]
    m = np.isin(rep, reps) & (y > 0)
    trials = trial_index(y, rep, reps)
    active_s = sum((WIN_MS + WIN_STRIDE_MS * (len(v) - 1)) / 1000.0 for v in trials.values())
    return m, dict(n_cal_windows=int(m.sum()), n_cal_trials=len(trials), cal_active_s=round(active_s, 1))


def calibrate(base, X, Y, coords, cal_epochs, cal_lr, batch, acm, seed, loss_fn=ce_loss,
              param_filter=None):
    model = copy.deepcopy(base)
    t0 = time.time()
    if len(X) >= batch // 2:
        if param_filter is not None:
            for n_, p in model.named_parameters():
                p.requires_grad_(param_filter(n_))
        groups = model.param_groups(cal_lr) if hasattr(model, "param_groups") else None
        fit(model, X, Y, coords, cal_epochs, cal_lr, min(batch, len(X)), acm, seed,
            loss_fn=loss_fn, param_groups=groups)
    if DEV == "cuda":
        torch.cuda.synchronize()
    return model, round(time.time() - t0, 2)


def ring_shift(X, db, s=1):
    Xs = X.copy()
    for ring in RINGS[base_db(db)]:
        ring = np.asarray(ring)
        Xs[:, ring] = X[:, np.roll(ring, -s)]
    return Xs


def dead_channels(X, chans):
    Xd = X.copy(); Xd[:, chans] = 0.0
    return Xd


def rotate_coords(coords, deg):
    th = math.radians(deg)
    R = torch.tensor([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0],
                      [0.0, 0.0, 1.0]], dtype=torch.float32)
    return coords @ R.T


def robustness(model, X, y, rep, reps, coords, db, seed=0, n_draw=10, is_encoder=True):
    rng = np.random.default_rng(10_000 + seed)
    C = X.shape[1]
    m = np.isin(rep, reps) & (y > 0)
    Xt, yt, rt = X[m], y[m], rep[m]

    def f1(pred):
        return score(pred, yt, rt, reps)["macro_f1"]
    out = {"clean": f1(predict(model, Xt, coords))}
    for k in (1, 2, 3, 4):
        if k > C - 3:
            continue
        dd, mm = [], []
        for _ in range(n_draw):
            ch = rng.choice(C, k, replace=False)
            dd.append(f1(predict(model, dead_channels(Xt, ch), coords)))
            if is_encoder:
                dm = torch.zeros(C, dtype=torch.bool); dm[ch] = True
                mm.append(f1(predict(model, Xt, coords, drop_mask=dm)))
        out[f"dead_{k}"] = round(float(np.mean(dd)), 4)
        if mm:
            out[f"masked_{k}"] = round(float(np.mean(mm)), 4)
    for s in (1, -1):
        out[f"shift_{s:+d}"] = f1(predict(model, ring_shift(Xt, db, s), coords))
    if is_encoder:
        for sd in (0.05, 0.1, 0.2, 0.4):
            vals = []
            for _ in range(5):
                noise = torch.tensor(rng.normal(0, sd, coords.shape), dtype=torch.float32)
                vals.append(f1(predict(model, Xt, coords + noise)))
            out[f"coordnoise_{sd}"] = round(float(np.mean(vals)), 4)
        for d in (22.5, 45.0, 90.0):
            out[f"rot_{d:g}"] = f1(predict(model, Xt, rotate_coords(coords, d)))
    return out


def claim(out_path, stale_hours=1.0):
    if os.path.exists(out_path) and not os.environ.get("REV_FORCE"):
        print(f"exists, skipping: {out_path}")
        return False
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lock = out_path + ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'local')} {time.time()}".encode()); os.close(fd)
        return True
    except FileExistsError:
        stale = time.time() - os.path.getmtime(lock) > stale_hours * 3600
        if not stale:
            try:
                owner = open(lock).read().split()[0]
                if owner not in ("local", "") and owner != os.environ.get("SLURM_JOB_ID", ""):
                    import subprocess
                    q = subprocess.run(["squeue", "-h", "-j", owner, "-o", "%A"],
                                       capture_output=True, text=True, timeout=30)
                    stale = owner not in q.stdout.split()
            except Exception:
                pass
        if stale:
            os.remove(lock)
            return claim(out_path, stale_hours)
        print(f"locked by another job, skipping: {lock}")
        return False


def release(out_path):
    try:
        os.remove(out_path + ".lock")
    except FileNotFoundError:
        pass


def jdump(obj, path):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)
