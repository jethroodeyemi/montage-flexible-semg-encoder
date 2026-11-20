from __future__ import annotations
import argparse, io, json, os, re, zipfile
from multiprocessing import Pool
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

ROOT = os.environ.get("SEMG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
ZIP = f"{ROOT}/data/epn_raw/EMG-EPN612.zip"
OUT = f"{ROOT}/data/ninapro/EPN/h5"
FS, TARGET, WIN, STRIDE = 200, 1000, 300, 150
LAB = {"waveOut": 1, "pinch": 2, "fist": 3, "waveIn": 4, "open": 5, "noGesture": 6}


def myo_coords():
    ang = 2 * np.pi * np.arange(8) / 8
    return np.stack([np.cos(ang), np.sin(ang), np.zeros(8)], 1).astype(np.float32)


def condition(x):
    b, a = butter(4, [20.0, 90.0], btype="band", fs=FS)
    x = filtfilt(b, a, x, axis=-1)
    bn, an = iirnotch(50.0, 30.0, FS)
    x = filtfilt(bn, an, x, axis=-1)
    return resample_poly(x, TARGET // FS, 1, axis=-1).astype(np.float32)


def windows(sig, lo, hi):
    T = sig.shape[1]
    lo, hi = max(0, lo), min(T, hi)
    if hi - lo < WIN:
        c = (lo + hi) // 2
        s = int(np.clip(c - WIN // 2, 0, T - WIN))
        return [sig[:, s:s + WIN]]
    return [sig[:, s:s + WIN] for s in range(lo, hi - WIN + 1, STRIDE)]


def process(name):
    split = "train" if "trainingJSON" in name else "test"
    uid = re.search(r"(user\d+)\.json$", name).group(1)
    outp = f"{OUT}/{split}_{uid}.h5"
    if os.path.exists(outp):
        return outp, None
    with zipfile.ZipFile(ZIP) as z:
        d = json.loads(z.read(name))
    blocks = ["trainingSamples"] + (["testingSamples"] if split == "train" else [])
    X, Y, R = [], [], []
    count = {}
    for blk in blocks:
        samples = d.get(blk) or {}
        for key in sorted(samples, key=lambda s: int(s.split("_")[1])):
            s = samples[key]
            g = s.get("gestureName")
            if g not in LAB:
                continue
            emg = s.get("emg") or {}
            try:
                x = np.stack([np.asarray(emg[f"ch{i}"], np.float64) for i in range(1, 9)], 0)
            except KeyError:
                continue
            if x.shape[1] < 64:
                continue
            sig = condition(x)
            if g == "noGesture":
                c = sig.shape[1] // 2
                lo, hi = c - 750, c + 750
            else:
                gti = s.get("groundTruthIndex")
                if not gti or len(gti) != 2:
                    continue
                lo, hi = (int(gti[0]) - 1) * TARGET // FS, int(gti[1]) * TARGET // FS
            count[g] = count.get(g, 0) + 1
            for w in windows(sig, lo, hi):
                X.append(w); Y.append(LAB[g]); R.append(count[g])
    if not X:
        return outp, 0
    X = np.stack(X).astype(np.float32)
    with h5py.File(outp, "w") as h:
        h.create_dataset("data", data=X, compression="lzf")
        h.create_dataset("label", data=np.asarray(Y, np.int64))
        h.create_dataset("rep", data=np.asarray(R, np.int64))
        h.create_dataset("coords", data=myo_coords())
        h.attrs.update(dataset="EPN612", user=uid, split=split, rate=TARGET, win=WIN, n_ch=8,
                       n_classes=6, protocol="repetition-based, groundTruthIndex segmentation")
    return outp, len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if re.search(r"(training|testing)JSON/user\d+/user\d+\.json$", n))
    if a.limit:
        names = names[:a.limit]
    print(f"{len(names)} user files", flush=True)
    with Pool(a.procs) as p:
        for i, (outp, n) in enumerate(p.imap_unordered(process, names)):
            if i % 50 == 0:
                print(f"  {i}/{len(names)} {os.path.basename(outp)} windows={n}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
