from __future__ import annotations
import argparse, os, time
import numpy as np
import torch

import rev_core as rc
import rev_models as rm


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="DB1")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="ours")
    ap.add_argument("--ablation", default="full")
    ap.add_argument("--norm", default="rtn", choices=["rtn", "gain_mean", "gain_rtn"])
    ap.add_argument("--input-scale", type=float, default=1.0)
    ap.add_argument("--ref-scale", type=float, default=1.0,
                    help="gain modes: RMS the training pool is scaled to")
    ap.add_argument("--rtn-warmup", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--cal-epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--cal-lr", type=float, default=3e-4)
    ap.add_argument("--acm", type=float, default=0.25)
    ap.add_argument("--max-train", type=int, default=200000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--init", default="")
    ap.add_argument("--enc-lr-scale", type=float, default=1.0)
    ap.add_argument("--base-subjects", type=int, default=0)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--inner-val", type=int, default=0)
    ap.add_argument("--splits", default="std,alt1,alt2,chrono")
    ap.add_argument("--kshots", default="", help="override std-split k list, e.g. 1,3")
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--scratch-epochs", type=int, default=150)
    ap.add_argument("--cal-extra", default="", help="extra calibration settings lr:epochs,...")
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def main():
    a = parse()
    t_start = time.time()
    tag = "_inner" if a.inner_val else ""
    out_path = f"{rc.ROOT}/experiments/{a.exp}/fold_{a.fold}_s{a.seed}{tag}.json"
    if not rc.claim(out_path):
        return
    try:
        run(a, out_path, t_start)
    finally:
        rc.release(out_path)


def run(a, out_path, t_start):
    db0 = rc.base_db(a.db)
    files = rc.subject_files(a.db)
    meta = rc.db_meta(a.db)
    coords, n_out, n_ch, win = meta["coords"], meta["n_out"], meta["n_ch"], meta["win"]
    k = a.fold
    train_idx = [i for i in range(len(files)) if i != k]
    if a.base_subjects:
        sub = np.random.default_rng([a.subset_seed, k]).permutation(train_idx)[:a.base_subjects]
        train_idx = sorted(int(i) for i in sub)
    if a.inner_val:
        val_idx = sorted(int(i) for i in np.random.default_rng([1000, k]).choice(train_idx, a.inner_val, replace=False))
        train_idx = [i for i in train_idx if i not in val_idx]
        eval_idx = val_idx
    else:
        eval_idx = [k]
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    model, loss_fn, acm, info = rm.build(a.model, n_out, n_ch, win, a)
    model = model.to(rc.DEV)
    if a.init:
        ck = torch.load(a.init, map_location=rc.DEV)
        pooled = ck.get("pooled", {}).get(db0, [])
        leak = sorted(set(pooled) & {i + 1 for i in eval_idx})
        assert not leak, f"LEAKAGE: evaluation subject(s) {leak} were in the pretraining pool"
        miss = model.encoder.load_state_dict(ck["encoder"], strict=False)
        print(f"init {os.path.basename(a.init)} missing={len(miss.missing_keys)} "
              f"unexpected={len(miss.unexpected_keys)}", flush=True)

    Xtr = Ytr = Str = None
    sigma = 1.0
    if a.model != "scratch":
        Xtr, Ytr, Str = rc.load_train_pool([files[i] for i in train_idx], a.max_train, rng)
    if a.norm != "rtn":
        ref = Xtr if Xtr is not None else rc.load_train_pool([files[i] for i in train_idx], 60000, rng)[0]
        sigma = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
    scale = a.input_scale * (a.ref_scale / sigma if a.norm != "rtn" else 1.0)

    t0 = time.time()
    if a.model != "scratch":
        Xtr *= scale
        if hasattr(model, "set_input_stats"):
            model.set_input_stats(Xtr)
        if info.get("needs_target"):
            tgt = []
            for e in eval_idx:
                Xe, _, re_ = rc.load_full(files[e])
                tgt.append(Xe[np.isin(re_, rc.SPLITS[db0]["std"][0][:3])] * scale)
            model.set_target(np.concatenate(tgt))
        groups = model.param_groups(a.lr) if hasattr(model, "param_groups") else None
        rc.fit(model, Xtr, Ytr, coords, a.epochs, a.lr, a.batch, acm, a.seed,
               aux=Str if info.get("needs_aux") else None, loss_fn=loss_fn,
               enc_lr_scale=a.enc_lr_scale, param_groups=groups)
        n_train_windows = int(len(Xtr)); del Xtr, Ytr, Str
    else:
        n_train_windows = 0
    if rc.DEV == "cuda":
        torch.cuda.synchronize()
    base_min = round((time.time() - t0) / 60, 2)

    splits = ["std"] if a.inner_val else [s for s in a.splits.split(",") if s]
    std_k = [int(x) for x in a.kshots.split(",") if x] if a.kshots else rc.STD_KSHOTS[db0]
    if a.inner_val:
        std_k = [1, 3]
    cal_extra = [(float(s.split(":")[0]), int(s.split(":")[1])) for s in a.cal_extra.split(",") if s]

    results = []
    for e in eval_idx:
        X, y, rep = rc.load_full(files[e]); X *= scale
        r = dict(subject=e + 1, fold=e, splits={})
        preds = {}
        for sp in splits:
            cal_reps, test_reps = rc.SPLITS[db0][sp]
            ks = std_k if sp == "std" else rc.ALT_KSHOTS
            stream = (sp == "std") and not a.inner_val
            d = {}
            if a.model != "scratch":
                p0 = rc.predict(model, X, coords)
                d["k0"] = rc.score(p0, y, rep, test_reps, stream=stream)
                if sp == "std" and info.get("adabn"):
                    import rev_baselines as rb
                    mad = rb.adabn(model, X[np.isin(rep, cal_reps[:3])])
                    d["k0_adabn"] = rc.score(rc.predict(mad, X, coords), y, rep, test_reps)
                    del mad
                if sp == "std":
                    preds["k0"] = p0
                    if a.robust:
                        d["k0"]["robust"] = rc.robustness(model, X, y, rep, test_reps, coords, a.db,
                                                          a.seed, is_encoder=info["is_encoder"])
            for kk in ks:
                cm, cinfo = rc.cal_windows(y, rep, cal_reps, kk)
                settings = [(a.cal_lr, a.cal_epochs)] + (cal_extra if sp == "std" else [])
                for si, (clr, cep) in enumerate(settings):
                    if a.model == "scratch":
                        torch.manual_seed(a.seed * 1000 + kk)
                        fresh, _, sacm, _ = rm.build("ours", n_out, n_ch, win, a)
                        fresh = fresh.to(rc.DEV)
                        mdl, csec = rc.calibrate(fresh, X[cm], y[cm], coords, a.scratch_epochs, a.lr,
                                                 a.batch, sacm, a.seed * 1000 + kk)
                    else:
                        mdl, csec = rc.calibrate(model, X[cm], y[cm], coords, cep, clr, a.batch, acm,
                                                 a.seed * 1000 + kk, loss_fn=rc.ce_loss)
                    p = rc.predict(mdl, X, coords)
                    s = rc.score(p, y, rep, test_reps, stream=stream and si == 0)
                    s.update(cinfo); s["cal_seconds"] = csec
                    key = f"k{kk}" if si == 0 else f"k{kk}_cal{clr:g}x{cep}"
                    if si == 0 and sp == "std" and a.robust and kk == 3:
                        s["robust"] = rc.robustness(mdl, X, y, rep, test_reps, coords, a.db, a.seed,
                                                    is_encoder=info["is_encoder"])
                    if si == 0 and sp == "std":
                        preds[f"k{kk}"] = p
                    d[key] = s
                    del mdl
            r["splits"][sp] = d
        if a.save_preds and not a.inner_val:
            m = np.isin(rep, rc.SPLITS[db0]["std"][1]) & (y > 0)
            np.savez_compressed(f"{rc.ROOT}/experiments/{a.exp}/preds_fold{k}_s{a.seed}.npz",
                                y=y[m].astype(np.int16), rep=rep[m].astype(np.int16),
                                **{kk: v[m].astype(np.int16) for kk, v in preds.items()})
        results.append(r)
        line = f"{a.db} {'inner' if a.inner_val else 'fold'} s{e+1}: " + " ".join(
            f"{kk}={v['macro_f1']}" for kk, v in r["splits"]["std"].items() if not "_cal" in kk)
        print(line, flush=True)

    out = dict(exp=a.exp, db=a.db, fold=k, seed=a.seed, mode="inner" if a.inner_val else "final",
               config=vars(a), train_subjects=[i + 1 for i in train_idx],
               eval_subjects=[i + 1 for i in eval_idx], n_train_windows=n_train_windows,
               sigma=sigma, input_scale_total=scale, n_params=rm.n_params(model),
               base_minutes=base_min, total_minutes=round((time.time() - t_start) / 60, 2),
               gpu=torch.cuda.get_device_name(0) if rc.DEV == "cuda" else "cpu",
               results=results)
    rc.jdump(out, out_path)


if __name__ == "__main__":
    main()
