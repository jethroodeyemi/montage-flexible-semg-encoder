from __future__ import annotations
import argparse, glob, io, os, re, zipfile
import numpy as np
import h5py
import scipy.io as sio
from scipy.signal import butter, filtfilt, iirnotch, resample_poly
from math import gcd

ROOT = os.path.join(os.environ.get("SEMG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))),
                    "data", "ninapro")

def ring(n, z=0.0, r=1.0, phase=0.0):
    ang = phase + 2*np.pi*np.arange(n)/n
    return np.stack([r*np.cos(ang), r*np.sin(ang), np.full(n, z)], 1)

def db1_coords():
    c = ring(8)
    tgt = np.array([[0.4, -0.9, 0.0], [-0.4, -0.9, 0.0]])
    return np.concatenate([c, tgt], 0)

def db2_coords():
    c = ring(8)
    tgt = np.array([[0.5,-0.9,0],[-0.5,-0.9,0],[0.9,0.4,0],[-0.9,0.4,0]])
    return np.concatenate([c, tgt], 0)

def db5_coords():
    return np.concatenate([ring(8, z=-1.0, phase=0.0), ring(8, z=1.0, phase=np.pi/8)], 0)

DB_CFG = {
    "DB1": dict(rate=100,  n_ch=10, ex_counts={1:12,2:17,3:23}, coords=db1_coords(),
                zip_glob="s{n}.zip",    subjects=range(1,28), global_labels=False),
    "DB2": dict(rate=2000, n_ch=12, ex_counts={1:17,2:23,3:9},  coords=db2_coords(),
                zip_glob="DB2_s{n}.zip", subjects=range(1,41), global_labels=True),
    "DB5": dict(rate=200,  n_ch=16, ex_counts={1:12,2:17,3:23}, coords=db5_coords(),
                zip_glob="s{n}.zip",     subjects=range(1,11), global_labels=False),
    "DB3": dict(rate=2000, n_ch=12, ex_counts={1:17,2:23,3:9},  coords=db2_coords(),
                zip_glob="DB3_s{n}.zip", subjects=range(1,12), global_labels=True, flex_ch=True),
}

TARGET_RATE = 1000
WIN_MS, STRIDE_MS = 300, 150
REST_KEEP = 0.15


def condition(emg, fs, target=TARGET_RATE):
    hi = min(450.0, 0.45 * fs)
    b, a = butter(4, [20.0, hi], btype="band", fs=fs)
    x = filtfilt(b, a, emg, axis=0)
    if fs > 120:
        bn, an = iirnotch(50.0, 30.0, fs)
        x = filtfilt(bn, an, x, axis=0)
    if fs != target:
        g = gcd(int(target), int(fs))
        x = resample_poly(x, int(target)//g, int(fs)//g, axis=0)
    return x.astype(np.float32)


def resample_labels(lab, old_len, new_len):
    idx = np.minimum((np.arange(new_len) * old_len / new_len).astype(int), old_len - 1)
    return lab[idx]


def segments(restim, rerep):
    key = restim.astype(np.int64) * 1000 + rerep.astype(np.int64)
    change = np.flatnonzero(np.diff(key)) + 1
    bounds = np.concatenate([[0], change, [len(key)]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        yield s, e, int(restim[s]), int(rerep[s])


def load_mat_from_zip(zf, name):
    with zf.open(name) as fh:
        return sio.loadmat(io.BytesIO(fh.read()))


def process_subject(db, n, cfg, rng):
    zpath = os.path.join(ROOT, db, cfg["zip_glob"].format(n=n))
    if not os.path.exists(zpath):
        return None
    win = int(WIN_MS * TARGET_RATE / 1000)
    stride = int(STRIDE_MS * TARGET_RATE / 1000)
    X, Y, REP = [], [], []
    n_ch_seen = None
    with zipfile.ZipFile(zpath) as zf:
        mats = [m for m in zf.namelist()
                if m.endswith(".mat")
                and not m.startswith("__MACOSX/")
                and not os.path.basename(m).startswith("._")]
        for m in sorted(mats):
            d = load_mat_from_zip(zf, m)
            mt = re.search(r"_E(\d)", os.path.basename(m))
            ex = int(mt.group(1)) if mt else int(np.asarray(d["exercise"]).ravel()[0])
            emg = np.asarray(d["emg"], np.float64)
            restim = np.asarray(d["restimulus"], np.int64).ravel()
            rerep = np.asarray(d["rerepetition"], np.int64).ravel()
            if emg.shape[1] != cfg["n_ch"]:
                if not cfg.get("flex_ch"):
                    raise AssertionError(f"{db} s{n} {m}: {emg.shape[1]}ch != {cfg['n_ch']}")
                if n_ch_seen is None:
                    print(f"  NOTE {db} s{n}: {emg.shape[1]} channels "
                          f"(expected {cfg['n_ch']}); montage-flexible encoder handles this")
            if n_ch_seen is None:
                n_ch_seen = emg.shape[1]
            elif emg.shape[1] != n_ch_seen:
                raise AssertionError(f"{db} s{n} {m}: channel count changes within subject "
                                     f"({emg.shape[1]} vs {n_ch_seen})")
            if cfg["global_labels"]:
                offset = 0
            else:
                offset = sum(c for e, c in cfg["ex_counts"].items() if e < ex)
                mx = restim.max()
                if mx > cfg["ex_counts"].get(ex, mx):
                    print(f"  WARN {db} s{n} {m}: restim max {mx} > expected {cfg['ex_counts'].get(ex)}")
            emg_c = condition(emg, cfg["rate"])
            L = emg_c.shape[0]
            restim_r = resample_labels(restim, len(restim), L)
            rerep_r = resample_labels(rerep, len(rerep), L)
            glabel = np.where(restim_r > 0, restim_r + offset, 0)
            for s, e, lab, rep in segments(glabel, rerep_r):
                for w0 in range(s, e - win + 1, stride):
                    if lab == 0 and rng.random() > REST_KEEP:
                        continue
                    X.append(emg_c[w0:w0 + win].T)
                    Y.append(lab); REP.append(rep)
    if not X:
        return None
    X = np.stack(X).astype(np.float32)
    Y = np.asarray(Y, np.int64); REP = np.asarray(REP, np.int64)
    outdir = os.path.join(ROOT, db, "h5"); os.makedirs(outdir, exist_ok=True)
    outp = os.path.join(outdir, f"s{n}.h5")
    with h5py.File(outp, "w") as h:
        h.create_dataset("data", data=X, compression="lzf")
        h.create_dataset("label", data=Y)
        h.create_dataset("rep", data=REP)
        nch = X.shape[1]
        h.create_dataset("coords", data=cfg["coords"][:nch].astype(np.float32))
        h.attrs.update(dataset=db, subject=n, rate=TARGET_RATE, win=win,
                       n_ch=nch, n_classes=sum(cfg["ex_counts"].values()))
    return outp, X.shape, len(np.unique(Y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, choices=list(DB_CFG))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = DB_CFG[a.db]; rng = np.random.default_rng(a.seed)
    tot = 0
    for n in cfg["subjects"]:
        r = process_subject(a.db, n, cfg, rng)
        if r:
            outp, shape, ncls = r
            tot += shape[0]
            print(f"{a.db} s{n}: {shape} windows, {ncls} classes -> {os.path.basename(outp)}")
    print(f"== {a.db} total windows: {tot} ==")


if __name__ == "__main__":
    main()
