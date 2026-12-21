"""Volume-conserving reconstruction on a fine grid of equal-area cells."""

import numpy as np


class Grid:
    """Cache the terrain ordering and storage curve of each coarse cell.

    The offset specifies the first included fine row and column. Only valid
    fine cells contribute to the area used to convert mean depth to volume.
    """

    def __init__(self, z, factor, land=None, offset=None, window=None):
        self.z = np.array(z, dtype=np.float64, copy=True)
        h, w = self.z.shape
        if not isinstance(factor, (int, np.integer)) or not 1 <= factor <= min(h, w):
            raise ValueError("Invalid integer grid ratio")
        if offset is None:
            offset = (h % factor // 2, w % factor // 2)
        self.offset = offset

        def index(n, start):
            if not 0 <= start <= n % factor:
                raise ValueError("Offset exceeds remaining margin")
            i = (np.arange(n) - start) // factor
            ok = (i >= 0) & (i < n // factor)
            return np.where(ok, i, 0), ok

        self.ii, rows = index(h, offset[0])
        self.jj, cols = index(w, offset[1])
        self.shape = (h // factor, w // factor)
        self.valid = rows[:, None] & cols[None, :]
        if land is not None:
            if np.shape(land) != (h, w):
                raise ValueError("Mask shape mismatch")
            self.valid &= np.asarray(land, bool)
        if window is not None:
            region = np.zeros_like(self.valid)
            region[window] = True
            self.valid &= region
        elevations = self.z[self.valid]
        if not np.isfinite(elevations).all():
            raise ValueError("Non-finite elevation")
        self.keys = (self.ii[:, None] * self.shape[1] + self.jj[None, :])[self.valid]
        self.count = np.bincount(self.keys, minlength=np.prod(self.shape))
        self.used = np.flatnonzero(self.count)
        self.start = np.cumsum(self.count) - self.count
        if not self.used.size:
            return
        # Capacity at each successive elevation breakpoint, in depth-sum units.
        zs = elevations[np.lexsort((elevations, self.keys))]
        cs = np.cumsum(zs)
        self.prefix = cs - np.repeat(np.r_[0.0, cs][self.start], self.count)
        ranks = np.arange(1, len(zs) + 1) - np.repeat(self.start, self.count)
        self.capacity = ranks * zs - self.prefix

    def _depth(self, depth):
        depth = np.asarray(depth, np.float64)
        if depth.shape != self.shape or not np.isfinite(depth).all():
            raise ValueError(f"Expected finite coarse depths with shape {self.shape}")
        return np.maximum(depth.ravel(), 0.0)

    def nearest(self, depth):
        out = np.zeros_like(self.z)
        out[self.valid] = self._depth(depth)[self.keys]
        return out

    def vcd(self, depth):
        """Solve sum(max(level - z, 0)) = N * mean_depth per valid block."""
        volume = self._depth(depth) * self.count
        out = np.zeros_like(self.z)
        if not self.used.size:
            return out
        below = self.capacity < np.repeat(volume, self.count)
        n = np.add.reduceat(below.astype(np.int64), self.start[self.used])
        n = np.clip(n, 1, self.count[self.used])
        last = self.start[self.used] + n - 1
        levels = np.full(self.count.size, -np.inf)
        levels[self.used] = (volume[self.used] + self.prefix[last]) / n
        levels[volume == 0] = -np.inf
        out[self.valid] = np.maximum(levels[self.keys] - self.z[self.valid], 0.0)
        return out
