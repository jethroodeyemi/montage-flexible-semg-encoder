"""Subject-specific LDA classifier at every calibration budget, from the re-created features.

Same calibration and test repetitions, features (MAV, RMS, WL, ZC, SSC per channel), classifier
(scikit-learn LDA, default SVD solver) and trial vote as autoresearch/harness/baseline_classical.py.
Checks the reproduction against the saved runs at k = 1 and 3, then adds:
 - every budget (DB1: 1, 2, 3, 4, 5; DB2, DB5: 1, 2, 3, 4)
 - window accuracy and window macro-F1 (no vote)
 - DB1 feature check: share of windows with zero zero-crossings; LDA without ZC and SSC
 - per-window, per-channel standard deviation of the conditioned signal (all kept windows), and the
   share of window-channels below the rolling-normalization floor (standard deviation 0.01,
   variance 1e-4)
Usage: python lda_all.py [--data DIR] [--rest shared|fresh] [--tag T] DB1 [DB2 DB5]  -> results/lda_<db><T>.json
Rest windows: files with keep_shared/keep_fresh flags are filtered by the chosen flag (default shared, which reproduces the saved runs best;
fresh restarts the random selection for every subject); older files were saved with one selection applied.
"""
import glob, json, os, sys
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score, balanced_accuracy_score

R = os.environ.get("SEMG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPS = {"DB1": dict(cal=[1, 3, 4, 6, 8, 9, 10], test=[2, 5, 7]),
        "DB2": dict(cal=[1, 3, 4, 6], test=[2, 5]),
        "DB5": dict(cal=[1, 3, 4, 6], test=[2, 5])}
KS = {"DB1": [1, 2, 3, 4, 5], "DB2": [1, 2, 3, 4], "DB5": [1, 2, 3, 4]}
SAVED = {"DB1": "exp_0000_classical_db1_all", "DB2": "exp_0000_classical_db2_all", "DB5": "exp_0000_classical_db5_all"}
NF = 5   # features per channel, stored channel-major blocks: [mav(C), rms(C), wl(C), zc(C), ssc(C)]


def score(pred, y, r, test):
    m = np.isin(r, test); pred, y, r = pred[m], y[m], r[m]
    tt, tp = [], []
    for key in set(zip(y.tolist(), r.tolist())):
        mm = (y == key[0]) & (r == key[1])
        v, c = np.unique(pred[mm], return_counts=True)
        tt.append(key[0]); tp.append(int(v[c.argmax()]))
    return dict(macro_f1=round(float(f1_score(tt, tp, average="macro", zero_division=0)), 4),
                bal_acc=round(float(balanced_accuracy_score(tt, tp)), 4),
                window_acc=round(float((pred == y).mean()), 4),
                window_macro_f1=round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
                n_trials=len(tt), n_test_windows=int(m.sum()))


def run(db, data="data", rest="shared", tag=""):
    files = sorted(glob.glob(f"{R}/{data}/{db}/s*.npz"), key=lambda p: int(os.path.basename(p)[1:-4]))
    saved = json.load(open(f"{R}/experiments/{SAVED[db]}/results.json"))
    sv = {r["subject"]: r for r in saved["per_fold"]}
    cal, test = REPS[db]["cal"], REPS[db]["test"]
    out = dict(db=db, data=data, rest=rest, subjects=[], per_subject=[], check=[], sd=None)
    sds, rest_in_reps = [], 0
    for f in files:
        n = int(os.path.basename(f)[1:-4])
        d = np.load(f)
        X, y, r = d["feats"], d["label"], d["rep"]
        if f"keep_{rest}" in d.files:
            km = d[f"keep_{rest}"].astype(bool); X, y, r = X[km], y[km], r[km]
        C = X.shape[1] // NF
        sds.append(d["sd"].ravel())
        rest_in_reps += int((y == 0).sum())
        row = dict(subject=n, n_windows=int(len(y)), n_rest_in_reps=int((y == 0).sum()))
        for k in KS[db]:
            cm = np.isin(r, cal[:k])
            row[f"n_cal_{k}"] = int(cm.sum())
            if cm.sum() > 2 * len(np.unique(y[cm])):
                clf = LinearDiscriminantAnalysis().fit(X[cm], y[cm])
                row[str(k)] = score(clf.predict(X), y, r, test)
                if db == "DB1":        # amplitude features only (MAV, RMS, WL)
                    keep = np.arange(3 * C)
                    clf2 = LinearDiscriminantAnalysis().fit(X[cm][:, keep], y[cm])
                    row[f"{k}_no_zc_ssc"] = score(clf2.predict(X[:, keep]), y, r, test)
        if db == "DB1":
            zc = X[:, 3 * C:4 * C]
            row["zc_zero_share"] = float((zc == 0).mean())
            row["zc_mean"] = float(zc.mean())
        if n in sv:
            for k in (1, 3):
                a = sv[n].get(f"kshot_{k}_targetonly", {}).get("macro_f1")
                b = row.get(str(k), {}).get("macro_f1")
                out["check"].append(dict(subject=n, k=k, saved=a, now=b, same=(a == b)))
        out["per_subject"].append(row)
        out["subjects"].append(n)
    sd = np.concatenate(sds)
    out["sd"] = dict(median=float(np.median(sd)), p5=float(np.percentile(sd, 5)), p95=float(np.percentile(sd, 95)),
                     share_below_floor=float((sd < 0.01).mean()), n=int(sd.size))
    out["rest_windows_in_repetitions"] = rest_in_reps
    summ = {}
    for k in KS[db]:
        for key in ["macro_f1", "window_acc", "window_macro_f1", "bal_acc"]:
            v = [row[str(k)][key] for row in out["per_subject"] if str(k) in row]
            summ[f"{k}_{key}"] = dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v))
        if db == "DB1":
            v = [row[f"{k}_no_zc_ssc"]["macro_f1"] for row in out["per_subject"]]
            summ[f"{k}_no_zc_ssc_macro_f1"] = dict(mean=float(np.mean(v)), sd=float(np.std(v)))
    out["summary"] = summ
    out["n_check_same"] = sum(c["same"] for c in out["check"]); out["n_check"] = len(out["check"])
    json.dump(out, open(f"{R}/results/lda_{db}{tag}.json", "w"), indent=1)
    print(f"== {db}: {len(files)} subjects; reproduction {out['n_check_same']}/{out['n_check']} identical; "
          f"rest windows in repetitions {rest_in_reps}")
    for k in KS[db]:
        print(f"  k={k}: trial F1 {summ[f'{k}_macro_f1']['mean']:.3f} ± {summ[f'{k}_macro_f1']['sd']:.3f}  "
              f"window acc {summ[f'{k}_window_acc']['mean']:.3f}  window F1 {summ[f'{k}_window_macro_f1']['mean']:.3f}"
              + (f"  no ZC/SSC {summ[f'{k}_no_zc_ssc_macro_f1']['mean']:.3f}" if db == "DB1" else ""))
    print("  sd:", out["sd"])
    if db == "DB1":
        print("  ZC zero share", np.mean([r_["zc_zero_share"] for r_ in out["per_subject"]]),
              "ZC mean", np.mean([r_["zc_mean"] for r_ in out["per_subject"]]))
    bad = [c for c in out["check"] if not c["same"]]
    if bad:
        print("  MISMATCH", bad[:6])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("dbs", nargs="+")
    ap.add_argument("--data", default="data"); ap.add_argument("--rest", default="shared")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for db in a.dbs:
        run(db, a.data, a.rest, a.tag)
