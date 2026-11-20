from __future__ import annotations
import argparse, os, time
import numpy as np
import torch

import rev_core as rc
import rev_models as rm

DBS = ["DB1", "DB2", "DB5"]
N_OUT = 62


def unify(db, y):
    return np.where(y > 0, y + 12, 0) if db == "DB2" else y


def allowed(db):
    return torch.tensor([0] + (list(range(13, 62)) if db == "DB2" else list(range(1, 53))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["joint", "dbonly", "lomo"])
    ap.add_argument("--group", type=int, default=0)
    ap.add_argument("--db", default="DB1", help="dbonly: the database; lomo: the held-out database")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--cal-epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--cal-lr", type=float, default=3e-4)
    ap.add_argument("--acm", type=float, default=0.25)
    ap.add_argument("--max-train", type=int, default=200000, help="windows per database")
    ap.add_argument("--norm", default="rtn", choices=["rtn", "gain_mean", "gain_rtn"])
    ap.add_argument("--ref-scale", type=float, default=1.0)
    ap.add_argument("--input-scale", type=float, default=1.0)
    ap.add_argument("--ablation", default="full")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--rtn-warmup", type=int, default=100)
    a = ap.parse_args()
    tag = {"joint": f"g{a.group}", "dbonly": f"{a.db}_g{a.group}", "lomo": f"{a.db}"}[a.mode]
    out = f"{rc.ROOT}/experiments/{a.exp}/{a.mode}_{tag}_s{a.seed}.json"
    if os.path.exists(out):
        print("exists", out); return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    train_dbs = {"joint": DBS, "dbonly": [a.db], "lomo": [d for d in DBS if d != a.db]}[a.mode]
    eval_dbs = {"joint": DBS, "dbonly": [a.db], "lomo": [a.db]}[a.mode]
    files = {db: rc.subject_files(db) for db in DBS}
    coords = {db: rc.db_meta(db)["coords"] for db in DBS}

    def heldout(db):
        n = len(files[db])
        return list(range(n)) if a.mode == "lomo" else [i for i in range(n) if i % 5 == a.group]

    pools, scale = [], {}
    for db in train_dbs:
        tr = [files[db][i] for i in range(len(files[db])) if i not in (heldout(db) if a.mode != "lomo" else [])]
        X, Y, _ = rc.load_train_pool(tr, a.max_train, rng)
        s = a.input_scale * (a.ref_scale / float(np.sqrt(np.mean(X.astype(np.float64) ** 2))) if a.norm != "rtn" else 1.0)
        scale[db] = s
        pools.append((X * s, unify(db, Y), coords[db]))
        print(f"train {db}: {len(X)} windows from {len(tr)} subjects", flush=True)
    for db in eval_dbs:
        scale.setdefault(db, float(np.mean(list(scale.values()))) if a.norm != "rtn" else a.input_scale)
    model, _, acm, _ = rm.build("ours", N_OUT, None, None, a)
    model = model.to(rc.DEV)
    t0 = time.time()
    rc.fit_pools(model, pools, a.epochs, a.lr, a.batch, acm, a.seed)
    base_min = round((time.time() - t0) / 60, 2)
    del pools
    res = []
    for db in eval_dbs:
        cal_reps, test_reps = rc.SPLITS[db]["std"]
        al = allowed(db)
        for i in heldout(db):
            X, y, rep = rc.load_full(files[db][i]); X = X * scale[db]; yu = unify(db, y)
            r = dict(db=db, subject=i + 1)
            p0 = rc.predict(model, X, coords[db], allowed=al)
            r["k0"] = rc.score(p0, yu, rep, test_reps)
            if db == "DB2":
                bc = (yu == 0) | (yu <= 52)
                r["k0_BC"] = rc.score(np.where(bc, p0, -1), np.where(bc, yu, 0), rep, test_reps)
            for k in (1, 3):
                cm, cinfo = rc.cal_windows(yu, rep, cal_reps, k)
                mdl, csec = rc.calibrate(model, X[cm], yu[cm], coords[db], a.cal_epochs, a.cal_lr, a.batch,
                                         acm, a.seed * 1000 + k)
                s = rc.score(rc.predict(mdl, X, coords[db], allowed=al), yu, rep, test_reps)
                s.update(cinfo); r[f"k{k}"] = s
                del mdl
            res.append(r)
            print(f"{a.mode} {db} s{i+1}: " + " ".join(f"{k}={r[k]['macro_f1']}" for k in ("k0", "k1", "k3")), flush=True)
    rc.jdump(dict(exp=a.exp, mode=a.mode, group=a.group, db=a.db, seed=a.seed, config=vars(a),
                  train_dbs=train_dbs, scale=scale, base_minutes=base_min, results=res), out)


if __name__ == "__main__":
    main()
