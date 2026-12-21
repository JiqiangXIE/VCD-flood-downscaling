"""Export one normalized coarse prediction series as fine water depths in metres."""

import argparse
from pathlib import Path

import numpy as np

from downscaling import Grid
from inputs import config, event_file, stats


def terrain(f, site):
    z = f["static"][0]
    if site == "carlisle":
        s = stats(site)["elev"]
        return (z.astype("f8") * s["range"] + s["min"]).astype("f4"), None
    return z, f["land"][:].astype(bool)


def reconstruct(cfg, root, predictions, event, dest):
    with event_file(root, cfg, event, cfg["fine_m"]) as f:
        z, land = terrain(f, cfg["site"])
    grid = Grid(z, cfg["factor"], land)
    pc = np.load(
        Path(predictions) / f"pred_{cfg['coarse_m']}m" / (event + ".npy"), mmap_mode="r"
    )
    if pc.ndim != 3 or pc.shape[1:] != grid.shape:
        raise ValueError("Prediction grid mismatch")
    if dest.exists():
        raise FileExistsError(dest)
    tmp = dest.with_suffix(".npy.partial")
    out = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="f4", shape=(len(pc), *z.shape)
    )
    for t, frame in enumerate(pc):
        fine = grid.vcd(frame.astype("f8") * cfg["depth_scale_m"])
        fine[~grid.valid] = np.nan
        out[t] = fine
    out.flush()
    del out
    tmp.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("root", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("event")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cfg = config(a.run)
    if a.event not in cfg["test"]:
        p.error("Unknown test event")
    reconstruct(cfg, a.root, a.predictions, a.event, a.output)
