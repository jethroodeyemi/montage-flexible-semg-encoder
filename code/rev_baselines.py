from __future__ import annotations
import math, os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from rev_core import ROOT, ce_loss


class ChannelStandardize(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.register_buffer("mu", torch.zeros(C))
        self.register_buffer("sd", torch.ones(C))

    @torch.no_grad()
    def set_stats(self, X):
        X = torch.as_tensor(X, dtype=torch.float64)
        self.mu.copy_(X.mean(dim=(0, 2)).float())
        self.sd.copy_(X.std(dim=(0, 2)).clamp_min(1e-12).float())

    def forward(self, x):
        return (x - self.mu[None, :, None]) / self.sd[None, :, None]


class Baseline(nn.Module):
    def set_input_stats(self, X):
        self.stdz.set_stats(X)

    def forward(self, x, coords=None, acm_p=0.0):
        return self.head(self.features(self.stdz(x)))


class CoteAllardCNN(Baseline):
    def __init__(self, n_out, C, T):
        super().__init__()
        self.stdz = ChannelStandardize(C)
        self.decim = max(1, T // 60)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, (3, 5)), nn.MaxPool2d((1, 3)), nn.BatchNorm2d(32), nn.PReLU(32), nn.Dropout2d(0.5),
            nn.Conv2d(32, 64, (3, 5)), nn.MaxPool2d((1, 3)), nn.BatchNorm2d(64), nn.PReLU(64), nn.Dropout2d(0.5))
        with torch.no_grad():
            nflat = self.conv(torch.zeros(1, 1, C, T // self.decim)).numel()
        self.fc = nn.Sequential(nn.Linear(nflat, 500), nn.BatchNorm1d(500), nn.PReLU(500), nn.Dropout(0.5))
        self.head = nn.Linear(500, n_out)
        self.feat_dim = 500
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight); nn.init.zeros_(m.bias)

    def features(self, x):
        if self.decim > 1:
            x = F.avg_pool1d(x, self.decim)
        return self.fc(self.conv(x.unsqueeze(1)).flatten(1))


class TEMGNet(Baseline):
    def __init__(self, n_out, C, T, patch=12, d=64, mlp=256, heads=8, layers=1, dropout=0.1):
        super().__init__()
        assert T % patch == 0
        self.stdz = ChannelStandardize(C)
        self.patch, self.N = patch, T // patch
        self.embed = nn.Linear(C * patch, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, self.N + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, mlp, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)
        self.feat_dim = d

    def features(self, x):
        B, C, T = x.shape
        p = x.reshape(B, C, self.N, self.patch).permute(0, 2, 1, 3).reshape(B, self.N, C * self.patch)
        z = torch.cat([self.cls.expand(B, -1, -1), self.embed(p)], 1) + self.pos
        return self.ln(self.enc(z)[:, 0])


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = lamb
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lamb * g, None


class DANNCNN(CoteAllardCNN):
    def __init__(self, n_out, C, T, lambda_d=0.1):
        super().__init__(n_out, C, T)
        self.dom = nn.Sequential(nn.Linear(500, 100), nn.ReLU(), nn.Linear(100, 2))
        self.lambda_d = lambda_d
        self.register_buffer("target_X", torch.zeros(0))

    def set_target(self, X):
        self.target_X = torch.as_tensor(X).to(self.head.weight.device)


def dann_loss(model, xb, yb, cob, acm, aux=None, progress=0.0):
    fs = model.features(model.stdz(xb))
    loss = F.cross_entropy(model.head(fs), yb, label_smoothing=0.1)
    if model.target_X.numel() == 0 or not model.dom[0].weight.requires_grad:
        return loss
    tX = model.target_X
    idx = torch.randint(0, len(tX), (len(xb),), device=tX.device)
    ft = model.features(model.stdz(tX[idx]))
    lam = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
    feats = _GradReverse.apply(torch.cat([fs, ft], 0), lam)
    dom_y = torch.cat([torch.zeros(len(fs)), torch.ones(len(ft))]).long().to(xb.device)
    return loss + model.lambda_d * F.cross_entropy(model.dom(feats), dom_y)


@torch.no_grad()
def adabn(model, X, bs=512):
    import copy
    m = copy.deepcopy(model)
    bns = [mod for mod in m.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None
    m.eval()
    for b in bns:
        b.train()
    dev = next(m.parameters()).device
    starts = list(range(0, len(X), bs))
    if len(starts) > 1 and len(X) - starts[-1] == 1:
        starts.pop()
    for j, i in enumerate(starts):
        end = starts[j + 1] if j + 1 < len(starts) else len(X)
        m.features(m.stdz(torch.as_tensor(X[i:end]).to(dev)))
    m.eval()
    return m


class TinyMyoWrapper(Baseline):
    def __init__(self, n_out, C, T, weights=None, up=2):
        super().__init__()
        sys.path.insert(0, os.path.join(ROOT, "third_party", "BioFoundation"))
        from models.TinyMyo import TinyMyo
        self.stdz = ChannelStandardize(C)
        self.up = up
        self.net = TinyMyo(img_size=T * up, patch_size=20, in_chans=C, embed_dim=192, n_layer=8, n_head=3,
                           mlp_ratio=4, qkv_bias=True, attn_drop=0.1, proj_drop=0.1, drop_path=0.1,
                           task="classification", num_classes=n_out)
        weights = weights or os.path.join(ROOT, "third_party", "tinymyo", "TinyMyo.safetensors")
        from safetensors.torch import load_file
        sd = {k[len("model."):]: v for k, v in load_file(weights).items()
              if k.startswith("model.") and not k.startswith("model.model_head.")}
        miss, unexp = self.net.load_state_dict(sd, strict=False)
        self.load_report = dict(missing=list(miss), unexpected=list(unexp))
        assert not unexp, unexp
        assert all(k.startswith("model_head.") for k in miss), miss
        if hasattr(self.net, "mask_token"):
            self.net.mask_token.requires_grad_(False)
        self.head = nn.Identity()

    def features(self, x):
        if self.up > 1:
            x = F.interpolate(x, scale_factor=self.up, mode="linear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = self.net(x)
        return (out[0] if isinstance(out, (tuple, list)) else out).float()

    def param_groups(self, lr, decay=0.9):
        L = len(self.net.blocks)
        groups, seen = [], set()
        for i, blk in enumerate(self.net.blocks):
            ps = [p for p in blk.parameters() if p.requires_grad]
            seen |= {id(p) for p in blk.parameters()}
            groups.append({"params": ps, "lr": lr * decay ** (L - i)})
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in seen]
        groups.append({"params": rest, "lr": lr})
        return groups


def build(name, n_out, n_ch, win, a):
    info = dict(is_encoder=False, needs_aux=False)
    if name == "cnn":
        return CoteAllardCNN(n_out, n_ch, win), ce_loss, 0.0, dict(info, adabn=True)
    if name == "temgnet":
        return TEMGNet(n_out, n_ch, win), ce_loss, 0.0, info
    if name == "dann":
        return DANNCNN(n_out, n_ch, win), dann_loss, 0.0, dict(info, needs_target=True)
    if name == "tinymyo":
        return TinyMyoWrapper(n_out, n_ch, win), ce_loss, 0.0, info
    if name in ("saft", "splashnet"):
        import rev_baselines_ext as ext
        return ext.build(name, n_out, n_ch, win, a)
    raise ValueError(name)
