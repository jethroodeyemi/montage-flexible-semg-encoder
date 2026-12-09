"""Adaptation cost of each calibration strategy, measured on this computer's CPU.

The cost of an adaptation step does not depend on the values of the weights or of the signals, only
on the architecture and on the number and shape of the calibration windows. Each measurement uses
the encoder of the study (autoresearch/tool/model.py, d = 256, 4 layers) with the electrode count,
class count and mean number of calibration windows of each database and budget (saved runs), and
the calibration settings of the study (30 epochs, batch 256, AdamW, one-cycle, channel masking 0.25).

One measurement per process (peak resident memory is per process):
  python cost.py one <db> <k> <strategy> [--full] -> JSON line on stdout
Strategies: ncm, probe (as run: forward through the frozen encoder at every step),
probe_cached (one forward pass, then 30 epochs on the stored embeddings), ft (full or scaled
fine-tuning; the scaled learning rate does not change the arithmetic), lda (features + fit).
Fine-tuning and the probe are timed over 12 steps after 3 warm-up steps; the total is that time
per step times the number of steps of the study. --full runs every step instead (check).
"""
from __future__ import annotations
import json, os, resource, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tool"))
sys.path.insert(0, os.path.join(HERE, "harness"))
from model import GestureClassifier  # noqa: E402

torch.set_num_threads(8)
CFG = {"DB1": dict(C=10, ncls=53), "DB2": dict(C=12, ncls=50), "DB5": dict(C=16, ncls=53)}
NCAL = json.load(open(os.path.join(os.path.dirname(__file__), "..", "results", "saved_analysis.json")))
EPOCHS, BATCH, LR, ACM, T = 30, 256, 3e-4, 0.25, 300


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def flops(fn):
    if "--noflops" in sys.argv:
        return None
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def one(db, k, strat, full=False):
    torch.manual_seed(0)
    C, ncls = CFG[db]["C"], CFG[db]["ncls"]
    n = int(round(NCAL[db]["n_cal_windows"][str(k)]))
    X = torch.randn(n, C, T); Y = torch.randint(1, ncls, (n,))
    co = torch.randn(C, 3)
    rss0 = rss_mb()
    out = dict(db=db, k=k, strategy=strat, n_windows=n, threads=torch.get_num_threads())
    if strat == "lda":
        from baseline_classical import feats
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        Xn = X.numpy()
        t0 = time.perf_counter(); F = feats(Xn); t1 = time.perf_counter()
        LinearDiscriminantAnalysis().fit(F, Y.numpy()); t2 = time.perf_counter()
        out.update(seconds=t2 - t0, feature_seconds=t1 - t0, fit_seconds=t2 - t1, steps=0, flops=None,
                   stored_values=int(ncls * F.shape[1] + ncls))
        out.update(peak_rss_mb=rss_mb(), base_rss_mb=rss0)
        return out
    m = GestureClassifier(ncls, d_model=256, n_layers=4)
    nparam = sum(p.numel() for p in m.parameters())
    if strat in ("ncm", "probe_cached"):
        m.eval()
        def emb():
            with torch.no_grad():
                return torch.cat([m.encoder(X[i:i + 512], co.expand(len(X[i:i + 512]), -1, -1))[0]
                                  for i in range(0, n, 512)])
        f_fwd = flops(lambda: emb())
        t0 = time.perf_counter(); E = emb()
        E = E / E.norm(dim=1, keepdim=True)
        protos = torch.stack([E[Y == c].mean(0) for c in Y.unique()])
        t1 = time.perf_counter()
        if strat == "ncm":
            out.update(seconds=t1 - t0, steps=0, flops=f_fwd, stored_values=int(protos.numel()))
        else:
            head = nn.Linear(256, ncls); opt = torch.optim.AdamW(head.parameters(), LR, weight_decay=0.01)
            steps = EPOCHS * (n // BATCH + 1); lf = nn.CrossEntropyLoss(label_smoothing=0.1)
            t2 = time.perf_counter()
            for _ in range(EPOCHS):
                perm = torch.randperm(n)
                for i in range(0, n - BATCH + 1 if n > BATCH else 1, BATCH):
                    b = perm[i:i + BATCH]; opt.zero_grad(); lf(head(E[b]), Y[b]).backward(); opt.step()
            t3 = time.perf_counter()
            out.update(seconds=(t1 - t0) + (t3 - t2), embed_seconds=t1 - t0, head_seconds=t3 - t2,
                       steps=steps, flops=f_fwd, stored_values=int(256 * ncls + ncls))
        out.update(peak_rss_mb=rss_mb(), base_rss_mb=rss0, params=nparam)
        return out
    # probe (as run) or fine-tuning
    head_only = strat == "probe"
    if head_only:
        for p in m.encoder.parameters():
            p.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, LR, weight_decay=0.01, betas=(0.9, 0.98))
    steps = max(1, EPOCHS * (n // BATCH + 1))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps + 20, pct_start=0.1)
    lf = nn.CrossEntropyLoss(label_smoothing=0.1)
    m.train()
    xb, yb = X[:BATCH], Y[:BATCH]; cb = co.expand(len(xb), -1, -1)

    def step():
        opt.zero_grad(); loss = lf(m(xb, cb, acm_p=ACM), yb); loss.backward(); opt.step(); sched.step()
    f_step = flops(step)
    if f_step is None:
        step()          # the counting pass also serves as one warm-up step
    for _ in range(3):
        step()
    if full:
        dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, Y), batch_size=BATCH,
                                         shuffle=True, drop_last=n > BATCH)
        t0 = time.perf_counter(); done = 0
        for _ in range(EPOCHS):
            for x_, y_ in dl:
                opt.zero_grad(); lf(m(x_, co.expand(len(x_), -1, -1), acm_p=ACM), y_).backward()
                opt.step(); done += 1
        sec = time.perf_counter() - t0
        out.update(seconds=sec, seconds_per_step=sec / done, steps=done, measured="all steps")
    else:
        t0 = time.perf_counter()
        for _ in range(12):
            step()
        sps = (time.perf_counter() - t0) / 12
        out.update(seconds=sps * steps, seconds_per_step=sps, steps=steps, measured="12 steps")
    stored = nparam if not head_only else sum(p.numel() for p in m.head.parameters())
    out.update(flops=None if f_step is None else f_step * steps, flops_per_step=f_step, stored_values=int(stored),
               peak_rss_mb=rss_mb(), base_rss_mb=rss0, params=nparam)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "one":
        db, k, strat = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        print(json.dumps(one(db, k, strat, full="--full" in sys.argv)), flush=True)
