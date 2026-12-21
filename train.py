"""Train a recurrent flood surrogate using one archived run configuration."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from inputs import Event, config, event_file
from models import build


def train(cfg, root, out, device):
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    model = build(cfg).to(device)
    decay, plain = [], []
    for name, p in model.named_parameters():
        (plain if p.ndim <= 1 or "norm" in name else decay).append(p)
    opt = torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg["wd"]),
            dict(params=plain, weight_decay=0.0),
        ],
        lr=cfg["lr"],
    )
    steps = 0
    r, chunk = cfg["coarse_m"], cfg["chunk"]
    for event in cfg["train"]:
        with event_file(root, cfg, event, r) as f:
            steps += math.ceil(len(f["y"]) / chunk)
    warm = cfg["warmup"] * steps
    total = cfg["epochs"] * steps

    def lr(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    with (out / "train_log.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "mse", "lr"])
        for ep in range(1, cfg["epochs"] + 1):
            order = cfg["train"].copy()
            rng.shuffle(order)
            loss_sum = 0.0
            for event in order:
                state = None
                with event_file(root, cfg, event, r) as f:
                    data = Event(f, cfg)
                    for a in range(0, data.shape[0], chunk):
                        b = min(a + chunk, data.shape[0])
                        x = torch.from_numpy(data.x(a, b))[None].to(device)
                        y = torch.from_numpy(data.y(a, b))[None].to(device)
                        opt.zero_grad(set_to_none=True)
                        pred, state = model(x, state)
                        loss = torch.nn.functional.mse_loss(pred, y)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"{ep=} {event=} {a=}")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                        opt.step()
                        scheduler.step()
                        # Truncate gradients, retaining temporal context within each event.
                        state = tuple(v.detach() for v in state)
                        loss_sum += loss.item()
            writer.writerow([ep, loss_sum / steps, opt.param_groups[0]["lr"]])
            log.flush()
            print(
                f"Epoch {ep} of {cfg['epochs']}  MSE {loss_sum / steps:.7g}", flush=True
            )
    torch.save(model.state_dict(), out / "model_last.pth")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    train(config(args.run), args.root, args.output, args.device)
