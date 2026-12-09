"""Re-create the subject-specific LDA inputs from the public NinaPro zips.

For each subject (in order, one random generator per database as in prep_ninapro.main):
download the zip, condition every exercise exactly as autoresearch/harness/prep_ninapro.py
(band-pass, notch, resample to 1 kHz, 300-sample windows, 150-sample stride, rest kept at 15%),
then store, for the gesture windows, the five LDA features of autoresearch/harness/baseline_classical.py
plus labels and repetitions, and for every kept window its per-channel standard deviation.
The zip is deleted after use. Nothing is written to the autoresearch tree.
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time, zipfile, re
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness"))
import prep_ninapro as P            # noqa: E402  (condition, segments, resample_labels, DB_CFG ...)
from baseline_classical import feats  # noqa: E402

URL = {"DB1": "https://ninapro.hevs.ch/files/DB1/Preprocessed/s{n}.zip",
       "DB2": "https://ninapro.hevs.ch/files/DB2_Preproc/DB2_s{n}.zip",
       "DB5": "https://ninapro.hevs.ch/files/DB5_Preproc/s{n}.zip"}


def process(db, n, cfg, rng, zpath, rng2):
    win = int(P.WIN_MS * P.TARGET_RATE / 1000)
    stride = int(P.STRIDE_MS * P.TARGET_RATE / 1000)
    F, Y, REP, SD, SDY, SDR = [], [], [], [], [], []
    SKS, SKF, FKS, FKF = [], [], [], []
    with zipfile.ZipFile(zpath) as zf:
        mats = [m for m in zf.namelist() if m.endswith(".mat") and not m.startswith("__MACOSX/")
                and not os.path.basename(m).startswith("._")]
        for m in sorted(mats):
            d = P.load_mat_from_zip(zf, m)
            mt = re.search(r"_E(\d)", os.path.basename(m))
            ex = int(mt.group(1)) if mt else int(np.asarray(d["exercise"]).ravel()[0])
            emg = np.asarray(d["emg"], np.float64)
            restim = np.asarray(d["restimulus"], np.int64).ravel()
            rerep = np.asarray(d["rerepetition"], np.int64).ravel()
            assert emg.shape[1] == cfg["n_ch"], (db, n, m, emg.shape)
            offset = 0 if cfg["global_labels"] else sum(c for e, c in cfg["ex_counts"].items() if e < ex)
            emg_c = P.condition(emg, cfg["rate"])
            del d, emg
            L = emg_c.shape[0]
            restim_r = P.resample_labels(restim, len(restim), L)
            rerep_r = P.resample_labels(rerep, len(rerep), L)
            glabel = np.where(restim_r > 0, restim_r + offset, 0)
            W, WY, WR, KS, KF = [], [], [], [], []
            for s, e, lab, rep in P.segments(glabel, rerep_r):
                for w0 in range(s, e - win + 1, stride):
                    ks = kf = True
                    if lab == 0:   # two selections of the rest windows: shared generator, per-subject generator
                        ks = rng.random() <= P.REST_KEEP
                        kf = rng2.random() <= P.REST_KEEP
                        if not (ks or kf):
                            continue
                    W.append(emg_c[w0:w0 + win].T); WY.append(lab); WR.append(rep); KS.append(ks); KF.append(kf)
            if not W:
                continue
            W = np.stack(W).astype(np.float32); WY = np.asarray(WY); WR = np.asarray(WR)
            KS = np.asarray(KS); KF = np.asarray(KF)
            SD.append(W.std(-1)); SDY.append(WY); SDR.append(WR); SKS.append(KS); SKF.append(KF)
            keep = WR > 0                       # windows that belong to a repetition (any label)
            if keep.any():
                Wk = W[keep]          # features in chunks: same values, lower peak memory on DB2
                F.append(np.concatenate([feats(Wk[i:i + 2000]) for i in range(0, len(Wk), 2000)]))
                Y.append(WY[keep]); REP.append(WR[keep])
                FKS.append(KS[keep]); FKF.append(KF[keep])
    cat = lambda L, dt: np.concatenate(L).astype(dt) if L else np.zeros(0, dt)
    return (cat(F, np.float32), cat(Y, np.int64), cat(REP, np.int64),
            cat(SD, np.float32), cat(SDY, np.int64), cat(SDR, np.int64),
            cat(SKS, bool), cat(SKF, bool), cat(FKS, bool), cat(FKF, bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", required=True)
    a = ap.parse_args()
    cfg = P.DB_CFG[a.db]; rng = np.random.default_rng(0)
    os.makedirs(f"{a.out}/{a.db}", exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
    for n in cfg["subjects"]:
        outp = f"{a.out}/{a.db}/s{n}.npz"
        z = f"{a.tmp}/{a.db}_s{n}.zip"
        t0 = time.time()
        for attempt in range(6):
            r = subprocess.run(["wget", "-c", "-q", "--tries=8", "--timeout=120", "-O", z,
                                URL[a.db].format(n=n)])
            if r.returncode == 0 and zipfile.is_zipfile(z):
                break
            time.sleep(30)
        else:
            print(f"FAIL download {a.db} s{n}", flush=True); sys.exit(1)
        t1 = time.time()
        Fe, Y, REP, SD, SDY, SDR, SKS, SKF, FKS, FKF = process(a.db, n, cfg, rng, z, np.random.default_rng(0))
        np.savez_compressed(outp, feats=Fe, label=Y, rep=REP, sd=SD, sd_label=SDY, sd_rep=SDR,
                            sd_keep_shared=SKS, sd_keep_fresh=SKF, keep_shared=FKS, keep_fresh=FKF)
        mb = os.path.getsize(z) / 1e6
        os.remove(z)
        print(f"{time.strftime('%H:%M:%S')} {a.db} s{n}: {mb:.0f} MB in {t1-t0:.0f} s, "
              f"prep {time.time()-t1:.0f} s, {len(Y)} windows in repetitions, {(Y == 0).sum()} of them rest, {len(SD)} windows", flush=True)
    print(f"DONE {a.db}", flush=True)


if __name__ == "__main__":
    main()
