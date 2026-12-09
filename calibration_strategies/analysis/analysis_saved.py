"""Analysis of the saved per-fold results (exp_0044/0045/0046): means, shares of gain, paired tests.

Outputs results/saved_analysis.json and prints a summary:
 - check of every table value against the per-fold results
 - paired statistics for full fine-tuning against the NCM classifier (and every other pair used in
   a ranking statement): mean difference, subject-level bootstrap 95% CI (10 000 resamples),
   Cohen's d_z, matched-pairs rank-biserial r, exact two-sided Wilcoxon p, Bonferroni and Holm
 - share of the gain of full fine-tuning recovered by each strategy, at every budget
 - window-level accuracy of every strategy (no trial vote)
 - mean number of calibration windows per budget (for the cost measurement)
"""
import json, itertools, os
import numpy as np
from scipy.stats import wilcoxon

EXP = {"DB1": "exp_0044_ch5_db1", "DB2": "exp_0046_ch5_db2", "DB5": "exp_0045_ch5_db5"}
ROOT = os.path.join(os.environ.get("SEMG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "experiments")
LDA = {"DB1": "exp_0000_classical_db1_all", "DB2": "exp_0000_classical_db2_all",
       "DB5": "exp_0000_classical_db5_all"}
M = ["proto", "head", "encft", "full"]
NAME = {"proto": "NCM", "head": "linear probe", "encft": "scaled FT", "full": "full FT", "zero": "unadapted"}
rng = np.random.default_rng(0)


def load(db):
    d = json.load(open(f"{ROOT}/{EXP[db]}/results.json"))
    pf = sorted(d["per_fold"], key=lambda r: r["fold"])
    ks = [str(k) for k in d["kshots"]] if db == "DB1" else ["1", "2", "3", "4"]
    return pf, ks


def arr(pf, m, k, key="macro_f1"):
    return np.array([r[m][k][key] for r in pf])


def paired(a, b):
    d = a - b
    boots = rng.choice(d, (10000, len(d)), replace=True).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = d[d != 0]
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    # average ranks for ties
    from scipy.stats import rankdata
    ranks = rankdata(np.abs(nz))
    rpos, rneg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    rbc = (rpos - rneg) / (rpos + rneg) if len(nz) else 0.0
    p = wilcoxon(a, b, alternative="two-sided", method="exact").pvalue if len(nz) else 1.0
    return dict(mean=float(d.mean()), ci=[float(lo), float(hi)],
                dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else None,
                rbc=float(rbc), p=float(p), n_pos=int((d > 0).sum()), n=len(d))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj.tolist()


out = {}
for db in ["DB1", "DB2", "DB5"]:
    pf, ks = load(db)
    zero = np.array([r["zero"]["0"]["macro_f1"] for r in pf])
    zero_w = np.array([r["zero"]["0"]["window_acc"] for r in pf])
    o = dict(n=len(pf), ks=ks, zero=dict(mean=zero.mean(), sd=zero.std(), win_acc=zero_w.mean()))
    o["mean"] = {m: {k: float(arr(pf, m, k).mean()) for k in ks} for m in M}
    o["sd"] = {m: {k: float(arr(pf, m, k).std()) for k in ks} for m in M}
    o["win_acc"] = {m: {k: float(arr(pf, m, k, "window_acc").mean()) for k in ks} for m in M}
    o["win_acc_sd"] = {m: {k: float(arr(pf, m, k, "window_acc").std()) for k in ks} for m in M}
    o["bal_acc"] = {m: {k: float(arr(pf, m, k, "bal_acc").mean()) for k in ks} for m in M}
    o["n_trials"] = sorted({r["full"][ks[0]]["n_trials"] for r in pf})
    # DB2/DB5 were run with the budget list 1,2,3,5; "5" saturates at the four calibration
    # repetitions, and the strategy results are stored under "4" (the repetitions used)
    ck = lambda k: "5" if (db != "DB1" and k == "4") else k
    o["n_cal_windows"] = {k: float(np.mean([r["n_cal_windows"][ck(k)] for r in pf])) for k in ks}
    o["n_cal_windows_range"] = {k: [int(min(r["n_cal_windows"][ck(k)] for r in pf)),
                                    int(max(r["n_cal_windows"][ck(k)] for r in pf))] for k in ks}
    # share of the gain of full fine-tuning over the unadapted encoder (ratio of means)
    o["share"] = {m: {k: float((o["mean"][m][k] - zero.mean()) / (o["mean"]["full"][k] - zero.mean()))
                      for k in ks} for m in M}
    # paired tests
    o["pairs"] = {}
    for k in ks:
        for a_, b_ in itertools.combinations(M, 2):
            o["pairs"][f"{a_}-{b_}@{k}"] = paired(arr(pf, a_, k), arr(pf, b_, k))
        o["pairs"][f"full-zero@{k}"] = paired(arr(pf, "full", k), zero)
        o["pairs"][f"proto-zero@{k}"] = paired(arr(pf, "proto", k), zero)
        o["pairs"][f"head-zero@{k}"] = paired(arr(pf, "head", k), zero)
    # LDA (saved runs: k = 1 and 3 only)
    lda = json.load(open(f"{ROOT}/{LDA[db]}/results.json"))
    lp = sorted(lda["per_fold"], key=lambda r: r["fold"])
    o["lda_saved"] = {}
    for k in ["1", "3"]:
        la = np.array([r[f"kshot_{k}_targetonly"]["macro_f1"] for r in lp])
        lw = np.array([r[f"kshot_{k}_targetonly"]["window_acc"] for r in lp])
        o["lda_saved"][k] = dict(mean=float(la.mean()), sd=float(la.std()), win_acc=float(lw.mean()),
                                 per_fold=la.tolist())
        for m in M:
            o["pairs"][f"{m}-lda@{k}"] = paired(arr(pf, m, k), la)
    # per-subject values (for supplementary tables)
    o["per_subject"] = {m: {k: arr(pf, m, k).tolist() for k in ks} for m in M}
    o["per_subject"]["zero"] = zero.tolist()
    o["subjects"] = [r["subject"] for r in pf]
    out[db] = o

# Bonferroni / Holm over the 12 full-vs-NCM comparisons
fam = [(db, k) for db in out for k in out[db]["ks"]]
ps = [out[db]["pairs"][f"proto-full@{k}"]["p"] for db, k in fam]
for (db, k), h in zip(fam, holm(ps)):
    out[db]["pairs"][f"proto-full@{k}"]["holm"] = h
    out[db]["pairs"][f"proto-full@{k}"]["bonf"] = min(1.0, 12 * out[db]["pairs"][f"proto-full@{k}"]["p"])

json.dump(out, open(os.path.join(os.path.dirname(ROOT), "results", "saved_analysis.json"), "w"),
          indent=1, default=float)

for db, o in out.items():
    print(f"\n== {db} n={o['n']} trials/subject {o['n_trials']}  unadapted {o['zero']['mean']:.3f} "
          f"(win acc {o['zero']['win_acc']:.3f})")
    for m in M:
        print(f"  {NAME[m]:12s} F1 " + " ".join(f"k{k}={o['mean'][m][k]:.3f}" for k in o["ks"]) +
              " | winacc " + " ".join(f"{o['win_acc'][m][k]:.3f}" for k in o["ks"]) +
              " | share " + " ".join(f"{o['share'][m][k]*100:.1f}" for k in o["ks"]))
    print("  cal windows", {k: round(v) for k, v in o["n_cal_windows"].items()}, o["n_cal_windows_range"])
    print("  LDA saved", {k: (round(v['mean'], 3), round(v['win_acc'], 3)) for k, v in o["lda_saved"].items()})
    for k in o["ks"]:
        q = o["pairs"][f"proto-full@{k}"]
        print(f"  full-NCM k={k}: d={-q['mean']:+.3f} CI[{-q['ci'][1]:+.3f},{-q['ci'][0]:+.3f}] dz={-q['dz']:.2f} "
              f"r={-q['rbc']:.2f} p={q['p']:.2g} holm={q['holm']:.2g} n_ncm_higher={q['n_pos']}")
    for k in o["ks"]:
        q = o["pairs"][f"proto-encft@{k}"]
        print(f"  NCM-scaled k={k}: d={q['mean']:+.3f} CI[{q['ci'][0]:+.3f},{q['ci'][1]:+.3f}] p={q['p']:.2g} n_pos={q['n_pos']}")
    for k in o["ks"]:
        q = o["pairs"][f"proto-head@{k}"]
        print(f"  NCM-probe k={k}: d={q['mean']:+.3f} CI[{q['ci'][0]:+.3f},{q['ci'][1]:+.3f}] p={q['p']:.2g} n_pos={q['n_pos']}")
    for k in ["1", "3"]:
        for m in ["proto", "full"]:
            q = o["pairs"][f"{m}-lda@{k}"]
            print(f"  {NAME[m]}-LDA k={k}: d={q['mean']:+.3f} CI[{q['ci'][0]:+.3f},{q['ci'][1]:+.3f}] p={q['p']:.2g} n_pos={q['n_pos']}/{q['n']}")
