from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class RollingTimeNorm(nn.Module):
    def __init__(self, warmup: int = 100, eps: float = 1e-4):
        super().__init__()
        self.warmup, self.eps = warmup, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
        csum = x.cumsum(-1)
        csum2 = (x * x).cumsum(-1)
        mean = csum / t
        var = (csum2 / t) - mean * mean
        std = torch.sqrt(var.clamp_min(self.eps))
        w = min(self.warmup, x.shape[-1]) - 1
        mean = torch.cat([mean[..., :w + 1].index_select(-1, torch.tensor([w], device=x.device))
                          .expand(-1, -1, w + 1), mean[..., w + 1:]], dim=-1) if w > 0 else mean
        std = torch.cat([std[..., :w + 1].index_select(-1, torch.tensor([w], device=x.device))
                         .expand(-1, -1, w + 1), std[..., w + 1:]], dim=-1) if w > 0 else std
        return (x - mean) / std


class ChannelCNNTokenizer(nn.Module):
    def __init__(self, d_model: int = 256, chans=(32, 64, 128), norm: str = "group"):
        super().__init__()
        layers, cin = [], 1
        for cout in chans:
            nl = nn.BatchNorm1d(cout) if norm == "batch" else nn.GroupNorm(8, cout)
            layers += [nn.Conv1d(cin, cout, 7, stride=2, padding=3), nl, nn.GELU()]
            cin = cout
        self.cnn = nn.Sequential(*layers)
        self.proj = nn.Linear(chans[-1], d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        h = self.cnn(x.reshape(B * C, 1, T))
        h = h.mean(-1)
        return self.proj(h).view(B, C, -1)


class CoordPositionEncoding(nn.Module):
    def __init__(self, d_model: int = 256, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, d_model))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.mlp(coords)


class AttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d_model) * 0.02)
        self.scale = d_model ** -0.5

    def forward(self, tokens, key_padding_mask=None):
        attn = (tokens @ self.q) * self.scale
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask, float("-inf"))
        w = attn.softmax(-1).unsqueeze(-1)
        return (w * tokens).sum(1)


class FusedEMGEncoder(nn.Module):
    def __init__(self, d_model=256, n_layers=4, n_heads=4, cnn_chans=(32, 64, 128),
                 warmup=100, dropout=0.1, use_rtn=True, use_pos=True, use_xchan=True, use_bn=False):
        super().__init__()
        self.use_rtn, self.use_pos, self.use_xchan = use_rtn, use_pos, use_xchan
        self.rtn = RollingTimeNorm(warmup)
        self.tok = ChannelCNNTokenizer(d_model, cnn_chans, norm="batch" if use_bn else "group")
        self.pos = CoordPositionEncoding(d_model)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentionPool(d_model)
        self.d_model = d_model

    def forward(self, x, coords, acm_p: float = 0.0, drop_mask=None):
        B, C, _ = x.shape
        xn = self.rtn(x) if self.use_rtn else (
            (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-4))
        tokens = self.tok(xn)
        if self.use_pos:
            tokens = tokens + self.pos(coords)
        if drop_mask is None and self.training and acm_p > 0:
            n_mask = min(int(round(acm_p * C)), max(0, C - 3))
            if n_mask > 0:
                noise = torch.rand(B, C, device=x.device)
                thr = noise.kthvalue(n_mask, dim=1, keepdim=True).values
                drop_mask = noise <= thr
        if drop_mask is not None:
            drop_mask[drop_mask.all(1), 0] = False
            tokens = torch.where(drop_mask.unsqueeze(-1), self.mask_token, tokens)
        kpm = drop_mask if drop_mask is not None else None
        h = self.transformer(tokens, src_key_padding_mask=kpm) if self.use_xchan else tokens
        h = self.norm(h)
        pooled = self.pool(h, key_padding_mask=kpm)
        return pooled, h, kpm


class GestureClassifier(nn.Module):
    def __init__(self, n_classes, **enc_kw):
        super().__init__()
        self.encoder = FusedEMGEncoder(**enc_kw)
        self.head = nn.Linear(self.encoder.d_model, n_classes)

    def forward(self, x, coords, acm_p=0.0):
        pooled, _, _ = self.encoder(x, coords, acm_p=acm_p)
        return self.head(pooled)


class MaskedReconstructor(nn.Module):
    def __init__(self, win, mask_ratio=0.5, env_win=20, pretext="envelope", **enc_kw):
        super().__init__()
        assert pretext in ("envelope", "raw")
        self.encoder = FusedEMGEncoder(**enc_kw)
        self.mask_ratio = mask_ratio
        self.env_win = env_win
        self.pretext = pretext
        self.n_env = win // env_win
        d = self.encoder.d_model
        n_out = self.n_env if pretext == "envelope" else win
        self.dec = nn.Sequential(nn.Linear(d + 3, d), nn.GELU(), nn.Linear(d, n_out))

    def forward(self, x, coords):
        B, C, T = x.shape
        drop = torch.rand(B, C, device=x.device) < self.mask_ratio
        drop[drop.all(1), 0] = False
        _, h, _ = self.encoder(x, coords, drop_mask=drop)
        rec = self.dec(torch.cat([h, coords], -1))
        xn = self.encoder.rtn(x)
        if self.pretext == "envelope":
            tgt = xn.unfold(-1, self.env_win, self.env_win).pow(2).mean(-1).sqrt()
        else:
            tgt = xn
        loss = F.smooth_l1_loss(rec[drop], tgt[drop])
        return loss


if __name__ == "__main__":
    B, C, T = 8, 10, 300
    x = torch.randn(B, C, T); coords = torch.randn(B, C, 3)
    clf = GestureClassifier(53, d_model=256)
    print("classifier out:", clf(x, coords, acm_p=0.5).shape,
          "| params(M):", round(sum(p.numel() for p in clf.parameters()) / 1e6, 2))
    mae = MaskedReconstructor(win=T, d_model=256)
    print("mae loss:", float(mae(x, coords)))
