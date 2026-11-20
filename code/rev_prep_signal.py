from __future__ import annotations
import argparse, glob, os
from multiprocessing import Pool
import numpy as np
import h5py
from scipy.signal import butter, filtfilt, iirnotch, resample_poly

ROOT = os.environ.get("SEMG_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
NATIVE = {"DB1": 100, "DB5": 200}


def runs(X):
    same = np.all(X[:-1, :, 150:] == X[1:, :, :150], axis=(1, 2))
    starts = np.concatenate([[0], np.flatnonzero(~same) + 1])
    ends = np.concatenate([starts[1:], [len(X)]])
    return list(zip(starts, ends))


def stitch(X, s, e):
    return np.concatenate([X[s]] + [X[i][:, 150:] for i in range(s + 1, e)], axis=1)


def condition(x, fs):
    hi = min(450.0, 0.45 * fs)
    b, a = butter(4, [20.0, hi], btype="band", fs=fs)
    x = filtfilt(b, a, x, axis=-1)
    if fs > 120:
        bn, an = iirnotch(50.0, 30.0, fs)
        x = filtfilt(bn, an, x, axis=-1)
    return x


def variant_run(sig, variant, db):
    if variant in ("bw200", "bw100"):
        fs = 200 if variant == "bw200" else 100
        d = 1000 // fs
        low = resample_poly(sig.astype(np.float64), 1, d, axis=-1)
        low = condition(low, fs)
        back = resample_poly(low, d, 1, axis=-1)
        L = sig.shape[1]
        if back.shape[1] < L:
            back = np.pad(back, ((0, 0), (0, L - back.shape[1])), mode="edge")
        return back[:, :L].astype(np.float32), 1000
    if variant == "nat":
        fs = NATIVE[db]
        return resample_poly(sig.astype(np.float64), 1, 1000 // fs, axis=-1).astype(np.float32), fs
    raise ValueError(variant)


def process(args):
    f, variant, db, out_dir = args
    with h5py.File(f, "r") as h:
        X = h["data"][:]; y = h["label"][:]; rep = h["rep"][:]; coords = h["coords"][:]
        attrs = dict(h.attrs)
    win_in = X.shape[-1]
    assert win_in == 300
    out = None
    for s, e in runs(X):
        sig = stitch(X, s, e)
        vs, fs = variant_run(sig, variant, db)
        w = int(round(0.3 * fs)); st = int(round(0.15 * fs))
        if out is None:
            out = np.zeros((len(X), X.shape[1], w), np.float32)
        for j, i in enumerate(range(s, e)):
            seg = vs[:, j * st:j * st + w]
            if seg.shape[1] < w:
                seg = np.pad(seg, ((0, 0), (0, w - seg.shape[1])), mode="edge")
            out[i] = seg
    name = os.path.basename(f)
    with h5py.File(os.path.join(out_dir, name), "w") as h:
        h.create_dataset("data", data=out, compression="lzf")
        h.create_dataset("label", data=y); h.create_dataset("rep", data=rep)
        h.create_dataset("coords", data=coords)
        attrs.update(rate=fs, win=out.shape[-1], variant=variant, source=f"{db} 1 kHz conditioned h5")
        h.attrs.update(attrs)
    return name, out.shape, len(runs(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--variant", required=True, choices=["bw200", "bw100", "nat"])
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{ROOT}/data/ninapro/{a.db}/h5/s*.h5"))
    out_dir = f"{ROOT}/data/ninapro/{a.db}_{a.variant}/h5"
    os.makedirs(out_dir, exist_ok=True)
    with Pool(a.procs) as p:
        for name, shape, nr in p.imap_unordered(process, [(f, a.variant, a.db, out_dir) for f in files]):
            print(f"{a.db}_{a.variant} {name}: {shape} from {nr} runs", flush=True)


if __name__ == "__main__":
    main()
