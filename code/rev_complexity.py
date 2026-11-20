from __future__ import annotations
import argparse, json, os, time
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

import rev_core as rc
import rev_models as rm

MONTAGE = {"DB1": 10, "DB2": 12, "DB5": 16}
NCLS = {"DB1": 53, "DB2": 50, "DB5": 53}


def args_for(db):
    return SimpleNamespace(ablation="full", d_model=256, layers=4, rtn_warmup=100, norm="rtn", acm=0.25, db=db)


def lat(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="ours,cnn,temgnet,saft,splashnet,tinymyo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = a.device
    rows = []
    for db, C in MONTAGE.items():
        coords = torch.randn(1, C, 3)
        x1 = torch.randn(1, C, 300)
        for name in a.models.split(","):
            try:
                m, _, _, _ = rm.build(name, NCLS[db], C, 300, args_for(db))
            except Exception as e:
                rows.append(dict(model=name, db=db, error=str(e))); continue
            m.eval()
            if hasattr(m, "set_input_stats"):
                m.set_input_stats(np.random.randn(64, C, 300).astype(np.float32))
            n_par = sum(p.numel() for p in m.parameters())
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                m(x1, coords)
            r = dict(model=name, db=db, C=C, params=n_par, size_mb_fp32=round(n_par * 4 / 2**20, 2),
                     gflops=round(fc.get_total_flops() / 1e9, 4))
            if dev == "cpu":
                for th in (1, 4):
                    torch.set_num_threads(th)
                    with torch.no_grad():
                        r[f"cpu_ms_{th}thr"] = round(lat(lambda: m(x1, coords)), 3)
            else:
                m = m.to(dev); xg = x1.to(dev); cg = coords.to(dev)
                xb = torch.randn(256, C, 300, device=dev); cb = cg.expand(256, -1, -1)
                with torch.no_grad():
                    def f1():
                        m(xg, cg); torch.cuda.synchronize()
                    r["gpu_ms_b1"] = round(lat(f1), 3)
                    torch.cuda.reset_peak_memory_stats()

                    def fb():
                        m(xb, cb); torch.cuda.synchronize()
                    t = lat(fb, n=50)
                    r["gpu_windows_per_s_b256"] = round(256 / (t / 1000))
                    r["gpu_peak_mb_b256"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            rows.append(r); print(r, flush=True)
        import rev_lda as rl
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        Xf = np.random.randn(2000, C, 300).astype(np.float32)
        yf = np.random.randint(1, NCLS[db], 2000)
        clf = LinearDiscriminantAnalysis().fit(rl.flat(rl.feats(Xf)), yf)
        xs = Xf[:1]
        r = dict(model="lda", db=db, C=C, params=int(clf.coef_.size + clf.intercept_.size),
                 size_mb_fp32=round((clf.coef_.size + clf.intercept_.size) * 4 / 2**20, 3))
        if dev == "cpu":
            r["cpu_ms_1thr"] = round(lat(lambda: clf.predict(rl.flat(rl.feats(xs)))), 3)
        rows.append(r); print(r, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
