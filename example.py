"""Two-by-two coarse grid with topographic variation. Requires only NumPy."""

import numpy as np

from downscaling import Grid

if __name__ == "__main__":
    terrain = np.array(
        [
            [1.0, 2.0, 1.0, 1.0],
            [2.0, 3.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [2.0, 3.0, 2.0, 3.0],
        ]
    )
    depth = np.array([[0.25, 0.1], [0.0, 1.0]])
    grid = Grid(terrain, 2)
    fine = grid.vcd(depth)
    recovered = fine.reshape(2, 2, 2, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(recovered, depth, atol=1e-12)
    print("Fine water depths (m)")
    print(fine)
    print("Recovered block means (m)")
    print(recovered)
