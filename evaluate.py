"""Event-wise fine-grid evaluation from normalized model predictions."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from downscaling import Grid
from inputs import config, event_file
from reconstruct import terrain

THRESHOLD = 0.15
METHODS = ["CG-VCD", "CG-Nearest", "CG-CostGrow", "ZS-SR"]


class Score:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.total = self.squares = self.error = 0.0

    def add(self, pred, true, valid):
        p, t = pred[valid], true[valid]
        if not (np.isfinite(p).all() and np.isfinite(t).all()):
            raise ValueError("Non-finite water depth")
        wet = t >= THRESHOLD
        flooded = p >= THRESHOLD
        self.tp += np.count_nonzero(flooded & wet)
        self.fp += np.count_nonzero(flooded & ~wet)
        self.fn += np.count_nonzero(~flooded & wet)
        y = t[wet].astype("f8")
        self.total += y.sum()
        self.squares += (y * y).sum()
        self.error += ((p[wet] - y) ** 2).sum()

    def result(self):
        n = self.tp + self.fn
        union = n + self.fp
        sst = self.squares - self.total**2 / n if n > 1 else 0.0
        return dict(
            csi=self.tp / union if union else np.nan,
            r2_wet=1 - self.error / sst if sst > 0 else np.nan,
            rmse_wet=np.sqrt(self.error / n) if n > 1 else np.nan,
            n_wet=n,
        )


def evaluate(cfg, root, predictions, event, methods, alignment="centered"):
    def load(r):
        return np.load(
            Path(predictions) / f"pred_{r}m" / (event + ".npy"), mmap_mode="r"
        )

    scale = cfg["depth_scale_m"]
    pc = load(cfg["coarse_m"])
    pf = load(cfg["fine_m"]) if "ZS-SR" in methods else None
    carlisle = cfg["site"] == "carlisle"
    with event_file(root, cfg, event, cfg["fine_m"]) as f:
        elev, land = terrain(f, cfg["site"])
        window = np.s_[8:588, 8:928] if carlisle else None
        offset = (0, 0) if alignment == "original" else None
        # The historical workflow applied the evaluation window before reconstruction.
        original = alignment == "original"
        grid = Grid(elev, cfg["factor"], land, offset, window if original else None)
        valid = grid.valid.copy()
        if window is not None:
            valid[:] = False
            valid[window] = grid.valid[window]
        if not valid.any():
            raise ValueError("Empty evaluation domain")
        if "CG-CostGrow" in methods:
            import costgrow

            geom = costgrow.Geom(
                grid.z,
                grid.valid,
                grid.ii,
                grid.jj,
                None if original else (grid.offset, cfg["factor"]),
            )
        truth = f["y"]
        if pc.shape != (len(truth), *grid.shape) or (
            pf is not None and pf.shape != truth.shape
        ):
            raise ValueError("Time or grid shape mismatch")
        scores = {m: Score() for m in methods}
        for a in range(0, len(truth), 16):
            frames = truth[a : a + 16]
            if carlisle:
                frames = frames.astype("f4") * scale
            for t, true in enumerate(frames, a):
                depth = np.maximum(pc[t].astype("f8") * scale, 0.0)
                for m, score in scores.items():
                    if m == "CG-VCD":
                        pred = grid.vcd(depth)
                    elif m == "CG-Nearest":
                        pred = grid.nearest(depth)
                    elif m == "CG-CostGrow":
                        pred = costgrow.decode(geom, depth, THRESHOLD)
                    elif m == "ZS-SR":
                        pred = np.maximum(pf[t].astype("f8") * scale, 0.0)
                    else:
                        raise ValueError(m)
                    score.add(pred, true, valid)
        for m, score in scores.items():
            yield dict(
                run=cfg["run"],
                event=event,
                method=m,
                alignment=alignment,
                **score.result(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("root", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--event")
    p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS[:2])
    p.add_argument("--alignment", choices=["original", "centered"], default="centered")
    args = p.parse_args()
    cfg = config(args.run)
    if args.event and args.event not in cfg["test"]:
        p.error("Unknown test event")
    writer = None
    for ev in [args.event] if args.event else cfg["test"]:
        for row in evaluate(
            cfg, args.root, args.predictions, ev, args.methods, args.alignment
        ):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
