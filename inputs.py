"""Prepared event files and the two sites' normalization conventions."""

import json
from pathlib import Path

import h5py
import numpy as np

CONFIGS = Path(__file__).resolve().parent / "configs"


def config(run):
    return json.loads((CONFIGS / (run + ".json")).read_text())


def stats(site):
    return json.loads((CONFIGS / (site + "_stats.json")).read_text())


def path(root, cfg, event, r):
    root = Path(root)
    portable = root / cfg["site"] / f"{r}m" / (event + ".h5")
    if portable.exists():
        return portable
    if cfg["site"] == "shenzhen":
        return root / f"data/uf24_l2/{r}m/{r}m_{event}.h5"
    split = "train" if event in cfg["train"] else "test"
    folder = "data/carlisle_v2" if r == 5 else f"ladder/data/{r}m"
    return root / f"{folder}/{r}m/{split}/{r}m_{event}.h5"


def event_file(root, cfg, event, r):
    return h5py.File(path(root, cfg, event, r), "r")


def normalize(a, s):
    return (a - s["min"]) / max(s["range"], 1e-12)


class Event:
    """Stream the dynamic fields of an open HDF5 event in temporal chunks."""

    def __init__(self, f, cfg):
        self.f = f
        self.site = cfg["site"]
        self.stats = stats(self.site)
        self.shape = f["y"].shape
        if self.site == "carlisle":
            self.static = f["static"][:1].astype("f4")
            self.q = f["qvals"][:].astype("f4")
            if "qcov" in f:
                self.coverage = f["qcov"][:].astype("f4")
            else:
                self.index = f["qpath"][:].astype(int)
        else:
            self.static = f["static"][:].astype("f4")
            self.feat = f["feat"][:].astype("f4")
            for i, name in enumerate(("elev", "bld", "imp", "mh_smo")):
                self.static[i] = normalize(self.static[i], self.stats[name])
            for i, name in enumerate(("r_t", "r_5", "r_15", "r_30", "rcum")):
                self.feat[:, i] = normalize(self.feat[:, i], self.stats[name])

    def x(self, a, b):
        _, h, w = self.shape
        base = np.broadcast_to(self.static, (b - a, *self.static.shape))
        if self.site == "shenzhen":
            forcing = np.broadcast_to(self.feat[a:b, :, None, None], (b - a, 5, h, w))
        elif hasattr(self, "coverage"):
            forcing = np.einsum("hwk,tk->thw", self.coverage, self.q[a:b])[:, None]
        else:
            forcing = self.q[a:b, self.index][:, None]
        return np.concatenate([base, forcing], axis=1)

    def y(self, a, b):
        y = self.f["y"][a:b].astype("f4")
        return y if self.site == "carlisle" else normalize(y, self.stats["depth"])
