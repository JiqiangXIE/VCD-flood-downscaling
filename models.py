"""Recurrent surrogates. Input B,T,C,H,W. Output B,T,H,W plus recurrent state."""

import math

import torch
import torch.nn.functional as F
from torch import nn

NORM = "affine"


def blend_pad(x, ph, pw):
    if ph:
        top, bot = (x[:, :, :1], x[:, :, -1:])
        i = torch.arange(1, ph + 1, device=x.device, dtype=x.dtype).view(1, 1, -1, 1)
        w = 0.5 * (1 - torch.cos(math.pi * i / (ph + 1)))
        x = torch.cat([x, (1 - w) * bot + w * top], 2)
    if pw:
        lf, rt = (x[:, :, :, :1], x[:, :, :, -1:])
        j = torch.arange(1, pw + 1, device=x.device, dtype=x.dtype).view(1, 1, 1, -1)
        w = 0.5 * (1 - torch.cos(math.pi * j / (pw + 1)))
        x = torch.cat([x, (1 - w) * rt + w * lf], 3)
    return x


def next_fft_friendly(n):
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, mh, mw):
        super().__init__()
        self.cin, self.cout, self.mh, self.mw = (cin, cout, mh, mw)
        s = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(s * torch.rand(cin, cout, mh, mw, 2))
        self.w2 = nn.Parameter(s * torch.rand(cin, cout, mh, mw, 2))

    @staticmethod
    def _mul(a, b):
        return torch.einsum("bixy,ioxy->boxy", a, torch.view_as_complex(b))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x, norm="ortho")
        mh = min(self.mh, H // 2)
        mw = min(self.mw, W // 2 + 1)
        out = torch.zeros(
            B, self.cout, H, W // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        out[:, :, :mh, :mw] = self._mul(xf[:, :, :mh, :mw], self.w1[:, :, :mh, :mw])
        out[:, :, -mh:, :mw] = self._mul(xf[:, :, -mh:, :mw], self.w2[:, :, :mh, :mw])
        return torch.fft.irfft2(out, s=(H, W), norm="ortho")


class ChannelAffine(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, c, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        return x * self.g + self.b


def make_norm(c, kind=None):
    kind = kind or NORM
    if kind == "affine":
        return ChannelAffine(c)
    if kind == "none":
        return nn.Identity()
    if kind == "instance":
        return nn.InstanceNorm2d(c, affine=True)
    raise ValueError(kind)


class FNOBlock(nn.Module):
    def __init__(self, c, mh, mw):
        super().__init__()
        self.spec = SpectralConv2d(c, c, mh, mw)
        self.point = nn.Conv2d(c, c, 1)
        self.norm = make_norm(c)

    def forward(self, x):
        return F.gelu(self.norm(self.spec(x) + self.point(x)))


class FNOLSTMCell(nn.Module):
    def __init__(self, cin, ch, mh, mw):
        super().__init__()
        self.ch = ch
        self.conv = SpectralConv2d(cin + ch, 4 * ch, mh, mw)
        self.point = nn.Conv2d(cin + ch, 4 * ch, 1)

    def forward(self, x, hc):
        h, c = hc
        z = self.conv(torch.cat([x, h], 1)) + self.point(torch.cat([x, h], 1))
        i, f, o, g = torch.split(z, self.ch, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return (torch.sigmoid(o) * torch.tanh(c), c)


class FNO_LSTM(nn.Module):
    def __init__(self, cin=3, hidden=20, layers=4, lstm_hidden=32, mh=25, mw=40):
        super().__init__()
        self.lift = nn.Conv2d(cin, hidden, 1)
        ne = max(1, layers // 2)
        self.enc = nn.ModuleList([FNOBlock(hidden, mh, mw) for _ in range(ne)])
        self.cell = FNOLSTMCell(hidden, lstm_hidden, mh, mw)
        self.dec = nn.ModuleList(
            [FNOBlock(lstm_hidden, mh, mw) for _ in range(layers - ne)]
        )
        self.proj = nn.Sequential(
            nn.Conv2d(lstm_hidden, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1)
        )
        self.lstm_hidden = lstm_hidden

    def init_state(self, B, H, W, device):
        z = torch.zeros(B, self.lstm_hidden, H, W, device=device)
        return (z, z.clone())

    def forward(self, x, state=None):
        B, T, C, H, W = x.shape
        ph, pw = (next_fft_friendly(H) - H, next_fft_friendly(W) - W)
        if state is None:
            state = self.init_state(B, H + ph, W + pw, x.device)
        outs = []
        for t in range(T):
            v = x[:, t]
            if ph or pw:
                v = blend_pad(v, ph, pw)
            v = self.lift(v)
            for b in self.enc:
                v = b(v)
            h, c = self.cell(v, state)
            state = (h, c)
            for b in self.dec:
                h = b(h)
            o = self.proj(h)[:, 0]
            outs.append(o[:, :H, :W])
        return (torch.stack(outs, 1), state)


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, ks):
        super().__init__()
        self.ch = ch
        self.conv = nn.Conv2d(cin + ch, 4 * ch, ks, padding=ks // 2)

    def forward(self, x, hc):
        h, c = hc
        i, f, o, g = torch.split(self.conv(torch.cat([x, h], 1)), self.ch, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return (torch.sigmoid(o) * torch.tanh(c), c)


def cbr(i, o, k):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=k // 2),
        make_norm(o),
        nn.GELU(),
        nn.Conv2d(o, o, k, padding=k // 2),
        make_norm(o),
        nn.GELU(),
    )


class UNet_LSTM(nn.Module):
    def __init__(self, cin=3, base=16, depth=3, ks=5, lstm_hidden=32):
        super().__init__()
        self.depth = depth
        chs = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList(
            [cbr(cin if i == 0 else chs[i - 1], chs[i], ks) for i in range(depth)]
        )
        self.bott = cbr(chs[depth - 1], chs[depth], ks)
        self.cell = ConvLSTMCell(chs[depth], lstm_hidden, ks)
        self.up = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    lstm_hidden if i == depth - 1 else chs[i + 1], chs[i], 2, 2
                )
                for i in range(depth - 1, -1, -1)
            ]
        )
        self.upc = nn.ModuleList(
            [cbr(chs[i] * 2, chs[i], ks) for i in range(depth - 1, -1, -1)]
        )
        self.proj = nn.Conv2d(chs[0], 1, 1)
        self.lstm_hidden, self.chs = (lstm_hidden, chs)

    def init_state(self, B, H, W, device):
        h = H // 2**self.depth
        w = W // 2**self.depth
        z = torch.zeros(B, self.lstm_hidden, h, w, device=device)
        return (z, z.clone())

    def forward(self, x, state=None):
        B, T, C, H, W = x.shape
        m = 2**self.depth
        ph, pw = (-H % m, -W % m)
        Hp, Wp = (H + ph, W + pw)
        if state is None:
            state = self.init_state(B, Hp, Wp, x.device)
        outs = []
        for t in range(T):
            v = x[:, t]
            if ph or pw:
                v = blend_pad(v, ph, pw)
            skips = []
            for d in self.down:
                v = d(v)
                skips.append(v)
                v = F.max_pool2d(v, 2)
            v = self.bott(v)
            h, c = self.cell(v, state)
            state = (h, c)
            v = h
            for i, (u, uc) in enumerate(zip(self.up, self.upc)):
                v = u(v)
                s = skips[self.depth - 1 - i]
                if v.shape[-2:] != s.shape[-2:]:
                    v = F.interpolate(v, size=s.shape[-2:], mode="nearest")
                v = uc(torch.cat([v, s], 1))
            outs.append(self.proj(v)[:, 0, :H, :W])
        return (torch.stack(outs, 1), state)


class LandMasked(nn.Module):
    """Set predictions to zero in fully built-up Shenzhen cells."""

    def __init__(self, core):
        super().__init__()
        self.core_model = core

    def forward(self, x, state=None):
        y, state = self.core_model(x, state)
        return y * (x[:, :, 1] < 1.0 - 1e-6).to(y.dtype), state


def build(cfg):
    hp = cfg["hp"]
    if cfg["norm"] != "affine":
        raise ValueError("Expected affine normalization")
    if cfg["arch"] == "fno":
        model = FNO_LSTM(
            cfg["cin"],
            hp["hidden"],
            hp["layers"],
            hp["lstm_hidden"],
            hp["modes_h"],
            hp["modes_w"],
        )
    elif cfg["arch"] == "unet":
        model = UNet_LSTM(
            cfg["cin"],
            hp["unet_base"],
            hp["unet_depth"],
            hp["unet_ks"],
            hp["lstm_hidden"],
        )
    else:
        raise ValueError(cfg["arch"])
    if cfg["site"] == "shenzhen":
        model = LandMasked(model)
    count = sum(p.numel() for p in model.parameters())
    if "n_param" in cfg and cfg["n_param"] != count:
        raise ValueError(f"Expected {cfg['n_param']} parameters, got {count}")
    return model
