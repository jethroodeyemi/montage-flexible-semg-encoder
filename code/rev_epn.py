from __future__ import annotations
import argparse, glob, os, time
import numpy as np
import torch

import rev_core as rc
import rev_models as rm
import rev_lda as rl

DB = "EPN"
CAL, TEST = [1, 2, 3], list(range(4, 26))
KS = [1, 2, 3]


def users(split):
    return sorted(glob.glob(f"{rc.ROOT}/data/ninapro/{DB}/h5/{split}_user*.h5"),
                  key=lambda p: int(p.split("user")[-1][:-3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="ours")
    ap.add_argument("--ablation", default="full")
    ap.add_argument("--norm", default="rtn", choices=["rtn", "gain_mean", "gain_rtn"])
    ap.add_argument("--input-scale", type=float, default=1.0)
    ap.add_argument("--ref-scale", type=float, default=1.0)
    ap.add_argument("--rtn-warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--cal-epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--cal-lr", type=float, default=3e-4)
    ap.add_argument("--acm", type=float, default=0.25)
    ap.add_argument("--max-train", type=int, default=200000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--lda-only", action="store_true")
    a = ap.parse_args()
    a.db = DB
    out = f"{rc.ROOT}/experiments/{a.exp}/shard_{a.shard}_s{a.seed}.json"
    if os.path.exists(out):
        print("exists", out); return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tr_files, te_files = users("train"), users("test")
    te_files = te_files[a.shard::a.n_shards]
    import h5py
    with h5py.File(tr_files[0], "r") as h:
        coords = torch.tensor(h["coords"][:], dtype=torch.float32)
        n_out, n_ch, win = int(h.attrs["n_classes"]) + 1, int(h["data"].shape[1]), int(h["data"].shape[-1])
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    t0 = time.time()
    Xtr, Ytr, _ = rc.load_train_pool(tr_files, a.max_train, rng)
    sigma = float(np.sqrt(np.mean(Xtr.astype(np.float64) ** 2))) if a.norm != "rtn" else 1.0
    scale = a.input_scale * (a.ref_scale / sigma if a.norm != "rtn" else 1.0)
    pooled = rl.fit_lda(rl.flat(rl.feats(Xtr)), Ytr)
    model = None
    if not a.lda_only:
        model, loss_fn, acm, info = rm.build(a.model, n_out, n_ch, win, a)
        model = model.to(rc.DEV)
        Xtr = Xtr * scale
        if hasattr(model, "set_input_stats"):
            model.set_input_stats(Xtr)
        groups = model.param_groups(a.lr) if hasattr(model, "param_groups") else None
        rc.fit(model, Xtr, Ytr, coords, a.epochs, a.lr, a.batch, acm, a.seed, loss_fn=loss_fn,
               param_groups=groups)
    del Xtr, Ytr
    base_min = round((time.time() - t0) / 60, 2)
    res = []
    for f in te_files:
        X, y, rep = rc.load_full(f)
        F = rl.feats(X)
        r = dict(user=os.path.basename(f)[:-3], lda={}, model={})
        r["lda"]["k0_pooled"] = rc.score(pooled.predict(rl.flat(F)), y, rep, TEST)
        for k in KS:
            cm, cinfo = rc.cal_windows(y, rep, CAL, k)
            if len(np.unique(y[cm])) >= 2:
                s = rc.score(rl.fit_lda(rl.flat(F[cm]), y[cm]).predict(rl.flat(F)), y, rep, TEST)
                s.update(cinfo); r["lda"][f"k{k}"] = s
        if model is not None:
            Xs = X * scale
            r["model"]["k0"] = rc.score(rc.predict(model, Xs, coords), y, rep, TEST, stream=True)
            for k in KS:
                cm, cinfo = rc.cal_windows(y, rep, CAL, k)
                mdl, csec = rc.calibrate(model, Xs[cm], y[cm], coords, a.cal_epochs, a.cal_lr, a.batch,
                                         acm, a.seed * 1000 + k)
                s = rc.score(rc.predict(mdl, Xs, coords), y, rep, TEST, stream=True)
                s.update(cinfo); s["cal_seconds"] = csec; r["model"][f"k{k}"] = s
                del mdl
        res.append(r)
    rc.jdump(dict(exp=a.exp, config=vars(a), n_train_users=len(tr_files), n_test_users=len(te_files),
                  base_minutes=base_min, total_minutes=round((time.time() - t0) / 60, 2), sigma=sigma,
                  results=res), out)
    if res:
        def mean(src, k):
            v = [r[src][k]["macro_f1"] for r in res if k in r[src]]
            return round(float(np.mean(v)), 4) if v else None
        print("LDA", {k: mean("lda", k) for k in ["k0_pooled"] + [f"k{k}" for k in KS]},
              "model", {k: mean("model", k) for k in ["k0"] + [f"k{k}" for k in KS]})


if __name__ == "__main__":
    main()
