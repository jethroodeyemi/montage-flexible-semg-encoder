from __future__ import annotations
import torch
import torch.nn as nn

from rev_core import GestureClassifier, ce_loss


class CausalMeanRemoval(nn.Module):
    def __init__(self, warmup: int = 100):
        super().__init__()
        self.warmup = warmup

    def forward(self, x):
        t = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
        mean = x.cumsum(-1) / t
        w = min(self.warmup, x.shape[-1]) - 1
        if w > 0:
            mean = torch.cat([mean[..., w:w + 1].expand(*mean.shape[:-1], w + 1), mean[..., w + 1:]], -1)
        return x - mean


ABLATIONS = ("no_rtn", "no_pos", "no_xchan", "no_acm")


def parse_ablation(s: str):
    parts = set() if s in ("", "full") else set(s.split("+"))
    bad = parts - set(ABLATIONS)
    assert not bad, f"unknown ablation(s) {bad}"
    return dict(use_rtn="no_rtn" not in parts, use_pos="no_pos" not in parts,
                use_xchan="no_xchan" not in parts), ("no_acm" in parts)


def build_ours(n_out, a):
    flags, no_acm = parse_ablation(a.ablation)
    m = GestureClassifier(n_out, d_model=a.d_model, n_layers=a.layers, warmup=a.rtn_warmup, **flags)
    if a.norm == "gain_mean" and flags["use_rtn"]:
        m.encoder.rtn = CausalMeanRemoval(a.rtn_warmup)
    return m, (0.0 if no_acm else a.acm)


def build(name, n_out, n_ch, win, a):
    if name in ("ours", "scratch"):
        m, acm = build_ours(n_out, a)
        return m, ce_loss, acm, dict(is_encoder=True, needs_aux=False)
    import rev_baselines as rb
    return rb.build(name, n_out, n_ch, win, a)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
