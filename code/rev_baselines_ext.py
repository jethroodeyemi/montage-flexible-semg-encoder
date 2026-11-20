from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from rev_core import ce_loss, base_db
from rev_baselines import Baseline, ChannelStandardize


class CausalResConv(nn.Module):
    def __init__(self, cin, cout, k, dil, p=0.1):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(cin, cout, k, dilation=dil)
        self.ln = nn.LayerNorm(cout)
        self.drop = nn.Dropout(p)
        self.proj = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.conv(F.pad(x, (self.pad, 0))))
        h = self.ln(h.transpose(1, 2)).transpose(1, 2)
        return self.proj(x) + self.drop(h)


class SAFTS(nn.Module):
    def __init__(self, n_out, widths=(16, 16, 32, 32, 64, 64), dils=(1, 2, 4, 8, 8, 8), k=13, d=256,
                 layers=4, heads=4, ffn=1024, pe_hidden=1024, p=0.1, pos_sd=0.2):
        super().__init__()
        self.pos_sd = pos_sd
        self.cnn = nn.Sequential(*[CausalResConv(i, o, k, dl, p) for i, o, dl in
                                   zip((1,) + widths[:-1], widths, dils)])
        self.content = nn.Linear(widths[-1], d)
        self.pe = nn.Sequential(nn.Linear(3, pe_hidden), nn.GELU(), nn.Dropout(p), nn.Linear(pe_hidden, d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ffn, p, activation="gelu",
                                        batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, coords, acm_p=0.0, drop_mask=None):
        B, C, T = x.shape
        x = x / x.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        if self.training and self.pos_sd:
            coords = coords + self.pos_sd * torch.randn_like(coords)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            tok = self.content(self.cnn(x.reshape(B * C, 1, T))[:, :, -1]).view(B, C, -1) + self.pe(coords)
            z = torch.cat([self.cls.expand(B, -1, -1).to(tok.dtype), tok], 1)
            m = None
            if drop_mask is not None:
                m = torch.cat([drop_mask.new_zeros(B, 1), drop_mask], 1)
            out = self.head(self.norm(self.tf(z, src_key_padding_mask=m))[:, 0])
        return out.float()

    def forward_masked(self, x, coords, drop_mask):
        return self.forward(x, coords, drop_mask=drop_mask)


BANDS = {"DB2": [[1], [2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15, 16]],
         "DB5": [[1], [2, 3]],
         "DB1": [[1]]}
GROUPS = {"DB5": [list(range(8)), list(range(8, 16))], "DB2": [list(range(12))], "DB1": [list(range(10))]}


class TDSConv(nn.Module):
    def __init__(self, D, K, kw):
        super().__init__()
        self.K, self.W = K, D // K
        self.conv = nn.Conv2d(K, K, (1, kw))
        self.ln = nn.LayerNorm(D)

    def forward(self, x):
        T, N, D = x.shape
        h = x.movedim(0, -1).reshape(N, self.K, self.W, T)
        h = F.relu(self.conv(h))
        To = h.shape[-1]
        h = h.reshape(N, D, To).movedim(-1, 0)
        return self.ln(h + x[-To:])


class TDSFC(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))
        self.ln = nn.LayerNorm(D)

    def forward(self, x):
        return self.ln(x + self.fc(x))


class SplashNetW(Baseline):
    def __init__(self, n_out, C, T, db, D=384, K=24, kw=8, n_fft=32, hop=8):
        super().__init__()
        self.stdz = ChannelStandardize(C)
        self.db = base_db(db)
        self.bands = BANDS[self.db]
        self.groups = GROUPS[self.db]
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)
        B = len(self.bands)
        self.B = B
        self.register_buffer("f_mu", torch.zeros(C, B))
        self.register_buffer("f_sd", torch.ones(C, B))
        cg = len(self.groups[0])
        assert all(len(g) == cg for g in self.groups)
        self.ring = 8
        self.mlp = nn.Sequential(nn.Linear(cg * B, D), nn.ReLU())
        self.enc = nn.Sequential(*[m for _ in range(4) for m in (TDSConv(D, K, kw), TDSFC(D))])
        self.head = nn.Linear(D * len(self.groups), n_out)
        self.rot_aug = True

    def spec(self, x):
        Bn, C, T = x.shape
        fr = x.unfold(-1, self.n_fft, self.hop) * self.win
        P = torch.fft.rfft(fr, dim=-1).abs().pow(2) / self.win.pow(2).sum()
        L = torch.log10(P + 1e-6)
        return torch.stack([L[..., b].sum(-1) for b in self.bands], -1)

    @torch.no_grad()
    def set_input_stats(self, X):
        self.stdz.set_stats(X)
        dev = self.f_mu.device
        feats = []
        for i in range(0, len(X), 2048):
            xb = torch.as_tensor(X[i:i + 2048]).to(dev)
            feats.append(self.spec(self.stdz(xb)).double())
        Fm = torch.cat(feats)
        self.f_mu.copy_(Fm.mean(dim=(0, 2)).float())
        self.f_sd.copy_(Fm.std(dim=(0, 2)).clamp_min(1e-6).float())

    def _acm(self, S):
        Bn, C, Fr, Bd = S.shape
        keep = torch.ones(Bn, C, Bd, device=S.device)
        for _ in range(2):
            active = (torch.randint(0, 3, (Bn, 1, 1), device=S.device) > _).float()
            w = torch.floor(torch.rand(Bn, C, 1, device=S.device) * 2 * Bd).clamp(max=Bd)
            st = torch.floor(torch.rand(Bn, C, 1, device=S.device) * (Bd - w + 1))
            idx = torch.arange(Bd, device=S.device).view(1, 1, -1)
            m = ((idx >= st) & (idx < st + w)).float() * active
            keep = keep * (1 - m)
        dead = keep.sum(-1) == 0
        alld = dead.all(1)
        if alld.any():
            j = torch.randint(0, C, (int(alld.sum()),), device=S.device)
            keep[alld.nonzero().squeeze(1), j] = 1.0
        return S * keep.unsqueeze(2)

    def _roll(self, S, o):
        if o == 0:
            return S
        S = S.clone()
        for g in self.groups:
            ring = torch.tensor(g[:self.ring], device=S.device)
            S[:, ring] = S[:, ring.roll(o)]
        return S

    def features(self, x):
        S = (self.spec(x) - self.f_mu[None, :, None]) / self.f_sd[None, :, None]
        if self.training:
            S = self._acm(S)
            if self.rot_aug:
                S = self._roll(S, int(torch.randint(-1, 2, (1,))))
        outs = []
        for g in self.groups:
            Sg = S[:, g]
            acc = 0
            for o in (-1, 0, 1):
                Sr = Sg.clone()
                Sr[:, :self.ring] = Sg[:, :self.ring].roll(o, dims=1)
                acc = acc + self.mlp(Sr.permute(2, 0, 1, 3).flatten(2))
            h = self.enc(acc / 3.0)
            outs.append(h.mean(0))
        return torch.cat(outs, -1)


def build(name, n_out, n_ch, win, a):
    if name == "saft":
        return SAFTS(n_out), ce_loss, 0.0, dict(is_encoder=True, needs_aux=False)
    if name == "splashnet":
        return SplashNetW(n_out, n_ch, win, a.db), ce_loss, 0.0, dict(is_encoder=False, needs_aux=False)
    raise ValueError(name)
