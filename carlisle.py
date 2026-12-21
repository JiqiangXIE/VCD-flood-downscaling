"""Check a Zenodo NetCDF-4 event, or prepare it with user-provided model inputs."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from inputs import normalize, stats


def block_mean(a, f, off):
    h, w = a.shape[-2:]
    i, j = off
    cut = a[..., i : i + h // f * f, j : j + w // f * f]
    return cut.reshape(*a.shape[:-2], h // f, f, w // f, f).mean(
        axis=(-1, -3), dtype="f8"
    )


def process(nc, res, inputs=None, root=None):
    if res < 5 or res % 5:
        raise ValueError("Resolution must be a multiple of 5 m")
    f = res // 5
    with h5py.File(nc, "r") as src:
        fine = src["depth_5m"]
        target = src[f"depth_{res}m"]
        off = tuple(
            int(np.asarray(target.attrs["crop_" + k + "_offset"]).item())
            for k in ("row", "col")
        )
        if off != tuple(n % f // 2 for n in fine.shape[1:]):
            raise ValueError("Unexpected crop")
        if inputs is None:
            for t in sorted({0, len(fine) // 2, len(fine) - 1}):
                np.testing.assert_allclose(
                    block_mean(fine[t], f, off), target[t], atol=3e-6, rtol=1e-6
                )
            print(
                f"{nc.name}  {res} m  shape={target.shape}  offset={off}  sample check passed"
            )
            return
        with np.load(inputs, allow_pickle=False) as data:
            z, qpath, qvals = data["elev"], data["qpath"], data["qvals"]
        if (
            z.shape != fine.shape[1:]
            or qpath.shape != z.shape
            or qvals.ndim != 2
            or len(qvals) != len(fine)
        ):
            raise ValueError("Forcing, terrain or index grid shape mismatch")
        if (
            not np.issubdtype(qpath.dtype, np.integer)
            or qpath.min() < 0
            or qpath.max() >= qvals.shape[1]
        ):
            raise ValueError("Invalid flow index")
        if not np.isfinite(z).all() or not np.isfinite(qvals).all():
            raise ValueError("Missing model inputs")
        s = stats("carlisle")
        ev = nc.stem.removeprefix("Carlisle_")
        dest = root / "carlisle" / f"{res}m" / (ev + ".h5")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(dest, "x") as out:
            out.create_dataset(
                "static",
                data=normalize(block_mean(z, f, off), s["elev"])[None],
                dtype="f4",
            )
            out.create_dataset("qvals", data=normalize(qvals, s["qt"]), dtype="f4")
            if f == 1:
                out["qpath"] = qpath
            else:
                cov = np.stack(
                    [block_mean(qpath == i, f, off) for i in range(qvals.shape[1])],
                    axis=-1,
                )
                out.create_dataset("qcov", data=cov, dtype="f4")
            y = out.create_dataset(
                "y", shape=target.shape, dtype="f4", compression="lzf"
            )
            for i in range(0, len(target), 16):
                y[i : i + 16] = normalize(target[i : i + 16], s["depth"])
        print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nc", type=Path)
    p.add_argument("resolution", type=int)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--root", type=Path, default=Path("data"))
    a = p.parse_args()
    process(a.nc, a.resolution, a.inputs, a.root)
