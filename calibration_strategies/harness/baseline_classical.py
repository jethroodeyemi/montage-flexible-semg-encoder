"""Classical sEMG baseline (Atzori-style features + LDA) under the SAME frozen Ch3
LOSO + k-shot protocol, so it is an honest bar rather than a paper number.

Features per channel per window: MAV, RMS, WL, ZC, SSC (the standard Hudgins-style set).
Classifier: LDA. Same test-rep-only eval + majority vote per (gesture, rep) trial.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np
import h5py
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score, balanced_accuracy_score

ROOT = os.environ.get("SEMG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPS = {"DB1": dict(cal=[1, 3, 4, 6, 8, 9, 10], test=[2, 5, 7]),
        "DB2": dict(cal=[1, 3, 4, 6], test=[2, 5]),
        "DB5": dict(cal=[1, 3, 4, 6], test=[2, 5])}


def feats(x):                      # x: (N, C, T) -> (N, C*5)
    ax = np.abs(x)
    mav = ax.mean(-1)
    rms = np.sqrt((x ** 2).mean(-1))
    d = np.diff(x, axis=-1)
    wl = np.abs(d).sum(-1)
    thr = 0.01 * x.std(-1, keepdims=True) + 1e-8
    zc = (((x[..., :-1] * x[..., 1:]) < 0) & (np.abs(d) > thr)).sum(-1)
    ds = np.diff(np.sign(d), axis=-1)
    ssc = (ds != 0).sum(-1)
    return np.concatenate([mav, rms, wl, zc, ssc], -1).astype(np.float32)


def subject_files(db):
    return sorted(glob.glob(f"{ROOT}/data/ninapro/{db}/h5/s*.h5"),
                  key=lambda p: int(''.join(filter(str.isdigit, os.path.basename(p)))))


def load_subset(f, k, rng):
    with h5py.File(f, "r") as h:
        n = len(h["label"]); idx = np.sort(rng.choice(n, min(k, n), replace=False))
        return feats(h["data"][idx].astype(np.float32)), h["label"][idx].astype(np.int64)


def load_full(f):
    with h5py.File(f, "r") as h:
        return (feats(h["data"][:].astype(np.float32)), h["label"][:].astype(np.int64),
                h["rep"][:].astype(np.int64))


def score(clf, Xte, yte, rte, test_reps):
    m = np.isin(rte, test_reps); Xte, yte, rte = Xte[m], yte[m], rte[m]
    pred = clf.predict(Xte)
    tt, tp = [], []
    for key in set(zip(yte.tolist(), rte.tolist())):
        mm = (yte == key[0]) & (rte == key[1])
        if mm.sum() == 0:
            continue
        v, c = np.unique(pred[mm], return_counts=True)
        tt.append(key[0]); tp.append(int(v[c.argmax()]))
    return dict(macro_f1=round(float(f1_score(tt, tp, average="macro", zero_division=0)), 4),
                bal_acc=round(float(balanced_accuracy_score(tt, tp)), 4),
                window_acc=round(float((pred == yte).mean()), 4), n_trials=len(tt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="DB1")
    ap.add_argument("--exp", default="exp_0000_classical")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--kshots", default="1,3")
    ap.add_argument("--max-train", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ks = [int(x) for x in str(a.kshots).split(",") if x]
    files = subject_files(a.db); rng = np.random.default_rng(a.seed)
    folds = list(range(len(files))) if a.folds == "all" else [int(x) for x in a.folds.split(",")]
    test_reps, cal_reps = REPS[a.db]["test"], REPS[a.db]["cal"]
    outdir = f"{ROOT}/experiments/{a.exp}"; os.makedirs(outdir, exist_ok=True)
    res, t0 = [], time.time()
    for k in folds:
        tr = [f for i, f in enumerate(files) if i != k]
        per = max(a.max_train // len(tr), 200)
        Xb, Yb = zip(*[load_subset(f, per, rng) for f in tr])
        Xb = np.concatenate(Xb); Yb = np.concatenate(Yb)
        Xt, Yt, Rt = load_full(files[k])
        r = {"fold": k, "subject": k + 1}
        clf = LinearDiscriminantAnalysis().fit(Xb, Yb)
        r["zero_shot"] = score(clf, Xt, Yt, Rt, test_reps)
        for kk in ks:
            cm = np.isin(Rt, cal_reps[:kk])
            clf2 = LinearDiscriminantAnalysis().fit(
                np.concatenate([Xb, Xt[cm]]), np.concatenate([Yb, Yt[cm]]))
            r[f"kshot_{kk}"] = score(clf2, Xt, Yt, Rt, test_reps)
            # FAIR classical baseline: per-user LDA trained ONLY on the target's own
            # calibration reps -- the standard myoelectric-control practice, and a far
            # stronger bar than diluting k reps into a large pooled set.
            if cm.sum() > 2 * len(np.unique(Yt[cm])):
                clf3 = LinearDiscriminantAnalysis().fit(Xt[cm], Yt[cm])
                r[f"kshot_{kk}_targetonly"] = score(clf3, Xt, Yt, Rt, test_reps)
        res.append(r)
        line = f"{a.db} s{k+1}: 0shot={r['zero_shot']['macro_f1']}"
        for kk in ks:
            line += f" {kk}shot={r[f'kshot_{kk}']['macro_f1']}"
        print(line, flush=True)
    summ = dict(exp=a.exp, db=a.db, model="classical MAV/RMS/WL/ZC/SSC + LDA",
                protocol="LOSO", folds=folds, per_fold=res,
                minutes=round((time.time() - t0) / 60, 1))
    keys = ["zero_shot"] + [f"kshot_{k}" for k in ks] + [f"kshot_{k}_targetonly" for k in ks]
    for key in keys:
        v = [r[key]["macro_f1"] for r in res if key in r]
        if not v:
            continue
        summ[key] = dict(mean=round(float(np.mean(v)), 4), std=round(float(np.std(v)), 4))
    json.dump(summ, open(f"{outdir}/results.json", "w"), indent=2)
    msg = f"== {a.db} CLASSICAL macro-F1  0-shot={summ['zero_shot']['mean']}"
    for kk in ks:
        msg += f"  {kk}-shot={summ[f'kshot_{kk}']['mean']}"
    print(msg + f"  ({summ['minutes']} min) ==")


if __name__ == "__main__":
    main()
