"""CPU integration tests with generated events, no downloaded data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from evaluate import METHODS, evaluate
from inputs import CONFIGS, Event, config
from models import build
from predict import predict
from reconstruct import reconstruct
from train import train


class WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_archived_configs(self):
        files = list(CONFIGS.glob("*_s42.json"))
        self.assertEqual(len(files), 21)
        for p in files:
            c = config(p.stem)
            self.assertFalse(set(c["train"]) & set(c["test"]))
            self.assertEqual(c["coarse_m"], c["fine_m"] * c["factor"])
            build(c)

    def test_inflows(self):
        cfg = config("L100_fno_base_s42")
        q = np.array([[0.0, 0.5], [0.5, 1.0]])
        index = np.array([[0, 1], [1, 0]])
        for mapping in [dict(qpath=index), dict(qcov=np.eye(2)[index])]:
            data = Event(
                dict(
                    y=np.zeros((2, 2, 2)),
                    static=np.zeros((1, 2, 2)),
                    qvals=q,
                    **mapping,
                ),
                cfg,
            )
            np.testing.assert_equal(data.x(0, 2)[:, 1], q[:, index])

    def test_training_and_prediction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(10)
            for res, n in [(4, 10), (2, 20)]:
                folder = root / "shenzhen" / f"{res}m"
                folder.mkdir(parents=True)
                for event in ["train", "test"]:
                    with h5py.File(folder / (event + ".h5"), "w") as h:
                        static = np.zeros((4, n, n), dtype="f4")
                        static[0] = rng.uniform(4, 5, (n, n))
                        static[1, 0, 0] = 1.0
                        h["static"] = static
                        h["land"] = static[1] < 1
                        h["feat"] = np.zeros((3, 5), dtype="f4")
                        h["y"] = rng.uniform(0, 0.4, (3, n, n)).astype("f4")
            for arch in ["fno", "unet"]:
                cfg = config("U004_fno_base_s42")
                cfg.update(
                    epochs=1,
                    train=["train"],
                    test=["test"],
                    chunk=2,
                    arch=arch,
                    warmup=0,
                )
                cfg.pop("n_param")
                cfg["hp"].update(
                    hidden=4,
                    layers=2,
                    lstm_hidden=4,
                    unet_base=4,
                    unet_depth=2,
                    unet_ks=3,
                    modes_h=3,
                    modes_w=3,
                )
                out = root / arch
                train(cfg, root, out, "cpu")
                for fine in [False, True]:
                    predict(
                        cfg,
                        root,
                        out / "model_last.pth",
                        out,
                        "cpu",
                        fine=fine,
                        chunk=2,
                    )
                self.assertTrue((np.load(out / "pred_4m/test.npy")[:, 0, 0] == 0).all())
                dest = out / "map.npy"
                reconstruct(cfg, root, out, "test", dest)
                maps = np.load(dest)
                self.assertTrue(np.isnan(maps[:, 0, 0]).all())
                self.assertTrue(np.isfinite(maps[:, 1:, 1:]).all())
                rows = list(evaluate(cfg, root, out, "test", METHODS))
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(np.isfinite(x["rmse_wet"]) for x in rows))
