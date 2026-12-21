"""Run the same weights at the training resolution or directly on the fine grid."""

import argparse
from pathlib import Path

import numpy as np
import torch

from inputs import Event, config, event_file
from models import build


@torch.inference_mode()
def predict(cfg, root, checkpoint, out, device, fine=False, chunk=4, event=None):
    if chunk < 1:
        raise ValueError("chunk must be positive")
    model = build(cfg)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    r = cfg["fine_m" if fine else "coarse_m"]
    directory = Path(out) / f"pred_{r}m"
    directory.mkdir(parents=True, exist_ok=True)
    for ev in [event] if event else cfg["test"]:
        dest = directory / (ev + ".npy")
        if dest.exists():
            raise FileExistsError(dest)
        tmp = dest.with_suffix(".partial")
        with event_file(root, cfg, ev, r) as f:
            data = Event(f, cfg)
            state = None
            saved = np.lib.format.open_memmap(
                tmp, mode="w+", dtype="f2", shape=data.shape
            )
            for a in range(0, data.shape[0], chunk):
                b = min(a + chunk, data.shape[0])
                pred, state = model(
                    torch.from_numpy(data.x(a, b))[None].to(device), state
                )
                saved[a:b] = pred[0].cpu().half().numpy()
                if not np.isfinite(saved[a:b]).all():
                    raise FloatingPointError(f"{ev=} {a=}")
            saved.flush()
            del saved
        tmp.rename(dest)
        print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("root", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fine", action="store_true", help="ZS-SR inference")
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--event")
    args = p.parse_args()
    cfg = config(args.run)
    if args.event and args.event not in cfg["test"]:
        p.error("Unknown test event")
    predict(
        cfg,
        args.root,
        args.checkpoint,
        args.output,
        args.device,
        args.fine,
        args.chunk,
        args.event,
    )
