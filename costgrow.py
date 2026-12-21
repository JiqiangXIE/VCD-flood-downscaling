"""Study implementation of the CostGrow baseline following Bryant et al. (2024).
Interpolate stages, allocate by octile distance, filter by terrain and retain
the largest four-connected wet region. See README for attribution.
"""

import numpy as np
from scipy import ndimage as ndi

THR = 0.15
SQ2 = float(np.sqrt(2.0))
CROSS = ndi.generate_binary_structure(2, 1)


class Geom:
    def __init__(self, zf, valid, ii, jj, placement=None):
        self.zf = np.asarray(zf, np.float64)
        self.valid = np.asarray(valid, bool)
        self.ii = np.asarray(ii, np.int64)
        self.jj = np.asarray(jj, np.int64)
        self.H, self.W = self.zf.shape
        self.hc, self.wc = (int(self.ii.max()) + 1, int(self.jj.max()) + 1)
        self.k = self.ii[:, None] * self.wc + self.jj[None, :]
        kv = self.k[self.valid]
        nb = self.hc * self.wc
        self.n = np.bincount(kv, minlength=nb).astype(np.float64)
        s = np.bincount(kv, weights=self.zf[self.valid], minlength=nb)
        self.zc = np.divide(s, self.n, where=self.n > 0, out=np.zeros(nb)).reshape(
            self.hc, self.wc
        )
        r, c = (np.arange(self.H), np.arange(self.W))
        cy = np.bincount(self.ii, minlength=self.hc)
        cx = np.bincount(self.jj, minlength=self.wc)
        if (cy == 0).any() or (cx == 0).any():
            raise ValueError("Empty coarse row or column")
        self.yc = np.bincount(self.ii, weights=r, minlength=self.hc) / cy
        self.xc = np.bincount(self.jj, weights=c, minlength=self.wc) / cx
        if placement is not None:
            # Avoid counting the invalid margin as part of the first block.
            (i, j), factor = placement
            self.yc = i + (np.arange(self.hc) + 0.5) * factor - 0.5
            self.xc = j + (np.arange(self.wc) + 0.5) * factor - 0.5
        self.yy = np.interp(r, self.yc, np.arange(self.hc))
        self.xx = np.interp(c, self.xc, np.arange(self.wc))
        self.iy0, self.iy1, self.wy0, self.wy1 = _lin1d(self.yy, self.hc)
        self.ix0, self.ix1, self.wx0, self.wx1 = _lin1d(self.xx, self.wc)

    @property
    def Y(self):
        return np.broadcast_to(self.yy[:, None], (self.H, self.W))

    @property
    def X(self):
        return np.broadcast_to(self.xx[None, :], (self.H, self.W))

    def up_blk(self, a):
        return np.asarray(a, np.float64).reshape(self.hc, self.wc)[
            self.ii[:, None], self.jj[None, :]
        ]

    def up_mask(self, m):
        return np.asarray(m, bool).reshape(self.hc, self.wc)[
            self.ii[:, None], self.jj[None, :]
        ]


def _lin1d(u, n):
    if n == 1:
        z = np.zeros(u.size, np.int64)
        return (z, z, np.ones(u.size), np.zeros(u.size))
    i0 = np.clip(np.floor(u).astype(np.int64), 0, n - 2)
    f = u - i0
    return (i0, i0 + 1, 1.0 - f, f)


def bilinear_gdal(a_c, g):
    a_c = np.asarray(a_c, np.float64).reshape(g.hc, g.wc)
    fin = np.isfinite(a_c)
    v = np.where(fin, a_c, 0.0)
    m = fin.astype(np.float64)
    Vx = v[:, g.ix0] * g.wx0 + v[:, g.ix1] * g.wx1
    Mx = m[:, g.ix0] * g.wx0 + m[:, g.ix1] * g.wx1
    okx = Mx > 0
    Rx = np.where(okx, Vx / np.where(okx, Mx, 1.0), 0.0)
    Ox = okx.astype(np.float64)
    V = Rx[g.iy0] * g.wy0[:, None] + Rx[g.iy1] * g.wy1[:, None]
    M = Ox[g.iy0] * g.wy0[:, None] + Ox[g.iy1] * g.wy1[:, None]
    ok = M > 0
    return np.where(ok, V / np.where(ok, M, 1.0), np.nan)


def _relax(d, labels, cd, cl):
    u = cd < d
    np.copyto(d, cd, where=u)
    np.copyto(labels, cl, where=u)


def _sweep(d, labels, col, idx):
    v = d - col
    m = np.minimum.accumulate(v)
    pos = np.maximum.accumulate(np.where(v <= m, idx, -1))
    d[:] = m + col
    labels[:] = labels[pos]


def octile_alloc(src):
    src = np.asarray(src, bool)
    H, W = src.shape
    D = np.where(src, 0.0, np.inf)
    L = np.where(src, np.arange(H * W, dtype=np.int64).reshape(H, W), -1)
    col = np.arange(W, dtype=np.float64)
    idx = np.arange(W)
    for r in range(H):
        d, labels = (D[r], L[r])
        if r:
            ud, ul = (D[r - 1], L[r - 1])
            _relax(d, labels, ud + 1.0, ul)
            _relax(d[1:], labels[1:], ud[:-1] + SQ2, ul[:-1])
            _relax(d[:-1], labels[:-1], ud[1:] + SQ2, ul[1:])
        _sweep(d, labels, col, idx)
    for r in range(H - 1, -1, -1):
        d, labels = (D[r], L[r])
        if r < H - 1:
            bd, bl = (D[r + 1], L[r + 1])
            _relax(d, labels, bd + 1.0, bl)
            _relax(d[:-1], labels[:-1], bd[1:] + SQ2, bl[1:])
            _relax(d[1:], labels[1:], bd[:-1] + SQ2, bl[:-1])
        _sweep(d[::-1], labels[::-1], col, idx)
    return (D, L)


def decode(g, hc, thr=THR, phases=(1, 2, 3, 4), info=None):
    hc = np.asarray(hc, np.float64).reshape(g.hc, g.wc)
    phases = tuple(phases)
    wet_c = (hc > thr) & (g.n.reshape(g.hc, g.wc) > 0)
    eta_c = np.where(wet_c, g.zc + hc, np.nan)
    eta = bilinear_gdal(eta_c, g)
    fp = g.up_mask(wet_c) & g.valid
    if 3 not in phases:
        return np.where(fp, np.maximum(eta - g.up_blk(g.zc), 0.0), 0.0)
    src = fp & (eta > g.zf)
    if 2 in phases and src.any():
        _, L = octile_alloc(src)
        eta = eta.ravel()[L]
    else:
        eta = np.where(src, eta, np.nan)
    wet = g.valid & (eta > g.zf)
    h = np.where(wet, eta - g.zf, 0.0)
    if 4 in phases and wet.any():
        lab, nl = ndi.label(wet, structure=CROSS)
        if nl > 1:
            sz = np.bincount(lab.ravel())
            sz[0] = 0
            big = int(sz.argmax())
            if info is not None:
                info.append((nl, float(sz[big]) / float(sz.sum())))
            h = np.where(lab == big, h, 0.0)
        elif info is not None:
            info.append((nl, 1.0))
    return h
