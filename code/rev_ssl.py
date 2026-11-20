from __future__ import annotations
import argparse, glob, math, os, sys, time
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F

import rev_core as rc
from rev_models import CausalMeanRemoval
from model import FusedEMGEncoder, MaskedReconstructor

THIRDS = {0: range(1, 10), 1: range(10, 19), 2: range(19, 28)}


def subj_num(p):
    return int(os.path.basename(p)[1:-3])


def load_pool(db, per_subject, exclude, rng):
    files = [f for f in rc.subject_files(db) if subj_num(f) not in exclude]
    X = []
    for f in files:
        with h5py.File(f, "r") as h:
            n = len(h["label"]); idx = np.sort(rng.choice(n, min(per_subject, n), replace=False))
            X.append(h["data"][idx].astype(np.float32))
            co = torch.tensor(h["coords"][:], dtype=torch.float32)
    return np.concatenate(X), co, [subj_num(f) for f in files]


def augment(x, drop_frac=0.25):
    B, C, T = x.shape
    g = torch.exp(torch.empty(B, C, 1, device=x.device).uniform_(math.log(0.8), math.log(1.25)))
    x = x * g
    rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    x = x + 0.05 * rms * torch.randn_like(x)
    sh = int(torch.randint(-50, 51, (1,)))
    x = torch.roll(x, sh, dims=-1)
    n_mask = min(int(round(drop_frac * C)), max(0, C - 3))
    dm = None
    if n_mask > 0:
        noise = torch.rand(B, C, device=x.device)
        thr = noise.kthvalue(n_mask, dim=1, keepdim=True).values
        dm = noise <= thr
    return x, dm


class ContrastiveSSL(nn.Module):
    def __init__(self, objective, d=256, **enc_kw):
        super().__init__()
        self.encoder = FusedEMGEncoder(d_model=d, **enc_kw)
        self.objective = objective
        if objective == "simclr":
            self.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 128))
        else:
            self.proj = nn.Sequential(nn.Linear(d, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
                                      nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
                                      nn.Linear(1024, 1024))

    def embed(self, x, co):
        xa, dm = augment(x)
        z, _, _ = self.encoder(xa, co, drop_mask=dm)
        return self.proj(z)

    def forward(self, x, co):
        z1, z2 = self.embed(x, co), self.embed(x, co)
        if self.objective == "simclr":
            z = F.normalize(torch.cat([z1, z2]), dim=1)
            sim = z @ z.T / 0.1
            n = len(z1)
            sim.fill_diagonal_(float("-inf"))
            tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(x.device)
            return F.cross_entropy(sim, tgt)
        c1 = (z1 - z1.mean(0)) / z1.std(0).clamp_min(1e-6)
        c2 = (z2 - z2.mean(0)) / z2.std(0).clamp_min(1e-6)
        c = c1.T @ c2 / len(z1)
        on = (torch.diagonal(c) - 1).pow(2).sum()
        off = c.pow(2).sum() - torch.diagonal(c).pow(2).sum()
        return on + 5e-3 * off


def mae_floor_and_loss(mae, X, co, batches, rng, bs=128):
    mae.eval()
    pairs = []
    with torch.no_grad():
        Tall = None
        for _ in range(batches):
            b = torch.from_numpy(rng.choice(len(X), bs, replace=False))
            xb = torch.as_tensor(X[b]).to(rc.DEV); cb = co.to(rc.DEV).unsqueeze(0).expand(bs, -1, -1)
            torch.manual_seed(int(rng.integers(1 << 30)))
            drop = torch.rand(bs, xb.shape[1], device=rc.DEV) < mae.mask_ratio
            drop[drop.all(1), 0] = False
            _, h, _ = mae.encoder(xb, cb, drop_mask=drop.clone())
            rec = mae.dec(torch.cat([h, cb], -1))
            xn = mae.encoder.rtn(xb)
            tgt = xn.unfold(-1, mae.env_win, mae.env_win).pow(2).mean(-1).sqrt() if mae.pretext == "envelope" else xn
            if Tall is None:
                bb = torch.as_tensor(X[rng.choice(len(X), min(4096, len(X)), replace=False)]).to(rc.DEV)
                xnn = mae.encoder.rtn(bb)
                tt = xnn.unfold(-1, mae.env_win, mae.env_win).pow(2).mean(-1).sqrt() if mae.pretext == "envelope" else xnn
                Tall = tt.mean(dim=(0, 2), keepdim=True)
            loss = float(F.smooth_l1_loss(rec[drop], tgt[drop]))
            floor = float(F.smooth_l1_loss(Tall.expand_as(tgt)[drop], tgt[drop]))
            pairs.append((loss, floor))
    mae.train()
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", required=True, choices=["mae_env", "mae_raw", "simclr", "barlow"])
    ap.add_argument("--third", type=int, required=True)
    ap.add_argument("--dbs", default="DB1,DB2,DB5")
    ap.add_argument("--per-subject", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--norm", default="rtn", choices=["rtn", "gain_mean"])
    ap.add_argument("--ref-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("exists", a.out); return
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    excl = set(THIRDS[a.third])
    pools, held, pooled = [], [], {}
    for db in a.dbs.split(","):
        X, co, subs = load_pool(db, a.per_subject, excl if db == "DB1" else set(), rng)
        if a.norm != "rtn":
            X *= a.ref_scale / float(np.sqrt(np.mean(X.astype(np.float64) ** 2)))
        perm = rng.permutation(len(X)); nh = max(256, len(X) // 20)
        held.append((db, X[perm[:nh]], co)); pools.append((db, torch.from_numpy(X[perm[nh:]]), co))
        pooled[db] = subs
        print(f"{db}: {len(perm) - nh} train / {nh} held-out windows from {len(subs)} subjects", flush=True)
    assert not (excl & set(pooled.get("DB1", []))), "LEAKAGE"
    enc_kw = dict(n_layers=4)
    if a.objective.startswith("mae"):
        net = MaskedReconstructor(win=pools[0][1].shape[-1], mask_ratio=0.5,
                                  pretext="envelope" if a.objective == "mae_env" else "raw", d_model=256, **enc_kw)
    else:
        net = ContrastiveSSL(a.objective, d=256, **enc_kw)
    if a.norm == "gain_mean":
        net.encoder.rtn = CausalMeanRemoval(100)
    net = net.to(rc.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    sizes = np.array([len(p[1]) for p in pools], float); probs = sizes / sizes.sum()
    curve, run = [], []
    t0 = time.time(); net.train()
    for step in range(1, a.steps + 1):
        di = rng.choice(len(pools), p=probs)
        _, X, co = pools[di]
        b = torch.from_numpy(rng.choice(len(X), a.batch, replace=False))
        xb = X[b].to(rc.DEV); cb = co.to(rc.DEV).unsqueeze(0).expand(a.batch, -1, -1)
        opt.zero_grad(set_to_none=True)
        loss = net(xb, cb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step(); sched.step(); run.append(float(loss))
        if step % 250 == 0:
            curve.append((step, float(np.mean(run[-250:]))))
            if step % 1000 == 0:
                print(f"step {step} loss {curve[-1][1]:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    stats = dict(curve=curve, train_loss_final=float(np.mean(run[-500:])))
    if a.objective.startswith("mae"):
        erng = np.random.default_rng(123)
        per_db = {}
        for db, Xh, co in held:
            pairs = mae_floor_and_loss(net, Xh, co, 50, erng)
            L = np.array(pairs)
            ratio = L[:, 0].mean() / L[:, 1].mean()
            boot = [L[i, 0].mean() / L[i, 1].mean() for i in
                    (erng.integers(0, len(L), len(L)) for _ in range(2000))]
            per_db[db] = dict(heldout_loss=float(L[:, 0].mean()), floor=float(L[:, 1].mean()),
                              ratio=float(ratio), ratio_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
        stats["heldout"] = per_db
        print("held-out", per_db, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({"encoder": net.encoder.state_dict(), "config": vars(a), "pooled": pooled, "stats": stats}, a.out)
    rc.jdump(dict(config=vars(a), pooled=pooled, stats=stats, minutes=round((time.time() - t0) / 60, 2)),
             a.out.replace(".pt", ".json"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
