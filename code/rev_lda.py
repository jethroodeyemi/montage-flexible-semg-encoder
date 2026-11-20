from __future__ import annotations
import argparse, os, time
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import rev_core as rc


def feats(x):
    ax = np.abs(x)
    mav = ax.mean(-1)
    rms = np.sqrt((x ** 2).mean(-1))
    d = np.diff(x, axis=-1)
    wl = np.abs(d).sum(-1)
    thr = 0.01 * x.std(-1, keepdims=True) + 1e-12
    zc = (((x[..., :-1] * x[..., 1:]) < 0) & (np.abs(d) > thr)).sum(-1)
    ssc = (np.diff(np.sign(d), axis=-1) != 0).sum(-1)
    return np.stack([mav, rms, wl, zc, ssc], -1).astype(np.float64)


def flat(F, keep=None):
    if keep is not None:
        F = F[:, keep]
    return F.reshape(len(F), -1)


def fit_lda(F, y):
    return LinearDiscriminantAnalysis().fit(F, y)


def run_subject(a, files, k, db0):
    rng = np.random.default_rng(a.seed)
    X, y, rep = rc.load_full(files[k])
    Fx = feats(X)
    C = X.shape[1]
    r = dict(subject=k + 1, fold=k, splits={})
    pooled = None
    if a.pooled:
        tr = [f for i, f in enumerate(files) if i != k]
        Xb, Yb, _ = rc.load_train_pool(tr, a.max_train, rng)
        Fb = flat(feats(Xb)); del Xb
        pooled = fit_lda(Fb, Yb)
    for sp in a.splits.split(","):
        cal_reps, test_reps = rc.SPLITS[db0][sp]
        ks = rc.STD_KSHOTS[db0] if sp == "std" else rc.ALT_KSHOTS
        stream = sp == "std"
        d = {}
        if pooled is not None:
            d["k0_pooled"] = rc.score(pooled.predict(flat(Fx)), y, rep, test_reps, stream=stream)
        for kk in ks:
            cm, cinfo = rc.cal_windows(y, rep, cal_reps, kk)
            t0 = time.time()
            clf = fit_lda(flat(Fx[cm]), y[cm])
            fit_s = round(time.time() - t0, 3)
            p = clf.predict(flat(Fx))
            s = rc.score(p, y, rep, test_reps, stream=stream); s.update(cinfo); s["fit_seconds"] = fit_s
            if sp == "std" and kk == 3 and a.robust:
                s["robust"] = robust(clf, Fx, X, y, rep, cm, test_reps, a.db, C, a.seed)
            d[f"k{kk}"] = s
            if pooled is not None and sp == "std" and kk in (1, 3):
                clf2 = fit_lda(np.concatenate([Fb, flat(Fx[cm])]), np.concatenate([Yb, y[cm]]))
                d[f"k{kk}_pooled_target"] = rc.score(clf2.predict(flat(Fx)), y, rep, test_reps)
        r["splits"][sp] = d
    return r


def robust(clf, Fx, X, y, rep, cm, test_reps, db, C, seed, n_draw=10):
    rng = np.random.default_rng(10_000 + seed)
    m = np.isin(rep, test_reps) & (y > 0)
    yt, rt, Xt, Ft = y[m], rep[m], X[m], Fx[m]

    def f1(pred):
        return rc.score(pred, yt, rt, test_reps)["macro_f1"]
    out = {"clean": f1(clf.predict(flat(Ft)))}
    for k in (1, 2, 3, 4):
        if k > C - 3:
            continue
        dd, rr = [], []
        for _ in range(n_draw):
            ch = rng.choice(C, k, replace=False)
            dd.append(f1(clf.predict(flat(feats(rc.dead_channels(Xt, ch))))))
            keep = np.setdiff1d(np.arange(C), ch)
            refit = fit_lda(flat(Fx[cm], keep), y[cm])
            rr.append(f1(refit.predict(flat(Ft, keep))))
        out[f"dead_{k}"] = round(float(np.mean(dd)), 4)
        out[f"removed_refit_{k}"] = round(float(np.mean(rr)), 4)
    for s in (1, -1):
        out[f"shift_{s:+d}"] = f1(clf.predict(flat(feats(rc.ring_shift(Xt, db, s)))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="DB1")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--folds", default="all")
    ap.add_argument("--splits", default="std,alt1,alt2,chrono")
    ap.add_argument("--max-train", type=int, default=60000)
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    db0 = rc.base_db(a.db)
    files = rc.subject_files(a.db)
    folds = range(len(files)) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
    outdir = f"{rc.ROOT}/experiments/{a.exp}"
    os.makedirs(outdir, exist_ok=True)
    for k in folds:
        path = f"{outdir}/fold_{k}_lda.json"
        if os.path.exists(path):
            continue
        t0 = time.time()
        r = run_subject(a, files, k, db0)
        rc.jdump(dict(exp=a.exp, db=a.db, fold=k, config=vars(a), minutes=round((time.time() - t0) / 60, 2),
                      results=[r]), path)
        std = r["splits"]["std"]
        print(f"{a.db} s{k+1}: " + " ".join(f"{kk}={v['macro_f1']}" for kk, v in std.items()), flush=True)


if __name__ == "__main__":
    main()
