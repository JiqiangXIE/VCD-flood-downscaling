"""Numerical tests independent of study inputs and PyTorch."""

import unittest

import numpy as np

import costgrow
from carlisle import block_mean
from downscaling import Grid
from evaluate import Score


class GridTest(unittest.TestCase):
    def test_mask_and_volume(self):
        rng = np.random.default_rng(42)
        for r in (2, 4, 10, 20, 40, 50):
            z = rng.uniform(2.0, 35.0, (3 * r + 1, 4 * r + 1))
            land = rng.random(z.shape) > 0.3
            land[:r, :r] = False
            grid = Grid(z, r, land)
            x = rng.uniform(-0.2, 1.5, grid.shape)
            y = grid.vcd(x)
            self.assertTrue((y >= 0.0).all())
            self.assertFalse(y[~land].any())
            sums = np.bincount(grid.keys, weights=y[grid.valid], minlength=x.size)
            np.testing.assert_allclose(
                sums, np.maximum(x.ravel(), 0) * grid.count, atol=1e-8
            )
            self.assertFalse(Grid(z, r, land & False).vcd(x).any())

    def test_crop_placement(self):
        z = np.zeros((597, 937))
        grid = Grid(z, 20)
        self.assertEqual(grid.offset, (8, 8))
        x = np.zeros(grid.shape)
        x[0, 0] = 1
        y = grid.vcd(x)
        self.assertTrue((y[8:28, 8:28] == 1).all())
        self.assertEqual(y.sum(), 400)
        np.testing.assert_allclose(block_mean(y, 20, grid.offset), x)
        original = Grid(z, 20, offset=(0, 0))
        self.assertEqual(original.nearest(x)[0, 0], 1.0)
        with self.assertRaises(ValueError):
            grid.vcd(x.T)

    def test_storage_curve(self):
        grid = Grid([[0, 1], [2, 3]], 2)
        np.testing.assert_allclose(grid.vcd([[0.25]]), [[1, 0], [0, 0]])
        np.testing.assert_allclose(grid.vcd([[1.5]]), [[3, 2], [1, 0]])
        np.testing.assert_allclose(grid.vcd([[-1]]), 0)

    def test_costgrow(self):
        grid = Grid(np.zeros((6, 8)), 2)
        geom = costgrow.Geom(grid.z, grid.valid, grid.ii, grid.jj)
        np.testing.assert_allclose(
            costgrow.decode(geom, np.full(grid.shape, 0.15)), 0.0
        )
        np.testing.assert_allclose(costgrow.decode(geom, np.full(grid.shape, 0.3)), 0.3)

    def test_score(self):
        score = Score()
        score.add(
            np.array([0.15, 0.3, 0.0, 0.7]),
            np.array([0.15, 0.0, 0.35, 0.8]),
            np.array([1, 1, 1, 0], bool),
        )
        self.assertEqual(score.result()["csi"], 1 / 3)
        self.assertAlmostEqual(score.result()["rmse_wet"], 0.35 / np.sqrt(2))
        self.assertTrue(np.isnan(Score().result()["csi"]))
