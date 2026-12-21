# Volume-conserving downscaling for urban flood prediction

Companion code for *Coupling coarse-grid deep learning with volume-conserving downscaling for fine-grid urban flood prediction*, by Jiqiang Xie, Heng Lyu, Quan J. Wang, Yuhang Zhang and Chi Zhang.

CG–VCD predicts a mean water depth on each coarse cell. It then uses fine-grid terrain elevations to distribute that water over the valid area of the cell. Both training and inference of the neural network take place on the coarse grid.

## Try VCD first

Python 3.10+ and NumPy are sufficient for the standalone example. Run commands from the repository root.

```sh
python -m pip install numpy
python example.py
```

For a coarse mean depth of 0.25 m over four equal-area cells, one metre of depth in the lowest cell and zero in the other three gives the required mean. The example verifies the mean of every block.

```python
import numpy as np
from downscaling import Grid

grid = Grid(np.array([[0., 1.], [2., 3.]]), factor=2)
fine = grid.vcd(np.array([[0.25]]))
np.testing.assert_allclose(fine, [[1., 0.], [0., 0.]])
```

For each block with N valid pixels and nonnegative coarse depth d, the algorithm finds a water level L satisfying `sum(max(L - z_i, 0)) = N * d`. Multiplying both sides by the fine pixel area gives the volume. The sorted elevations and storage breakpoints are cached, so one Grid can serve an entire event. A dry block stays dry. A fully masked block has no valid area. Use `grid.valid` to distinguish excluded pixels from dry ones.

## Set up the model workflow

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

The test suite builds each archived model, checks parameter counts and exercises training, inference, reconstruction and evaluation with tiny synthetic events on CPU. Full training is considerably more demanding. The command-line tools use CUDA when available and otherwise use CPU. Use `--device cpu` to change this on a CUDA host.

## Data

The [Carlisle Zenodo archive](https://doi.org/10.5281/zenodo.22932503) contains simulated depths for nine events on the 5 m grid and derived coarse grids. The following command checks crop offsets and block means for three sampled frames of one downloaded file. It only requires NumPy and h5py.

```sh
python carlisle.py Carlisle_2005.nc 100
```

Training also requires terrain, inflow inputs and a map of inflow channel indices. The Shenzhen case requires the original rainfall, terrain, urban attributes and MIKE+ simulations from the data providers. The repository contains no site rasters, forcing series, event depth arrays or trained weights. See [Data preparation](DATA.md) for input formats, normalization and an example converter.

## Run an experiment

The 21 JSON run files in [configs](configs) preserve the event splits, architecture settings, depth scales and optimizer settings from the experiments. Use the filename without `.json` as the run ID. Each site also has a file of normalization statistics.

| Site | Fine grid | FNO-LSTM training grids (m) | U-Net-LSTM training grids (m) | Train / test events |
| --- | --- | --- | --- | --- |
| Carlisle (L) | 5 m | 10, 20, 30, 40, 50, 100, 150, 200 | 20, 100, 200 | 5 / 4 |
| Shenzhen (U) | 2 m | 4, 8, 10, 20, 40, 50, 100 | 8, 40, 100 | 40 / 16 |

The Carlisle 30 m configuration is an additional run for Figure 7. The main comparison uses 40 m in its place. The following example assumes the prepared event files are under `data/` and the run output directory does not already exist.

```sh
run=L100_fno_base_s42
out="runs/$run"
python train.py "$run" data "$out"
python predict.py "$run" data "$out/model_last.pth" "$out"
python reconstruct.py "$run" data "$out" 2005 "$out/2005_vcd.npy"
python evaluate.py "$run" data "$out" > "$out/scores.csv"
```

Training shuffles events each epoch and processes each event chronologically. Hidden states carry across 50-frame chunks with detached gradients. They reset at event boundaries. The optimizer is AdamW with linear warm-up, cosine decay and gradient clipping. The loss is mean squared error on normalized depths. The final checkpoint contains the model state dictionary. Predictions are normalized float16 arrays with shape (time, row, column). Reconstruction exports float32 depths in metres with NaN outside the valid footprint.

### Comparison methods

Use the same checkpoint directly on the fine grid for zero-shot super-resolution. Use smaller prediction chunks if memory is limited. To score all four methods, run the following after coarse prediction.

```sh
python predict.py "$run" data "$out/model_last.pth" "$out" --fine --chunk 1
python evaluate.py "$run" data "$out" --methods CG-VCD CG-Nearest CG-CostGrow ZS-SR > "$out/all_methods.csv"
```

CG-Nearest replicates the coarse mean. CG-CostGrow uses the study implementation of the method described by [Bryant et al. (2024)](https://doi.org/10.5194/hess-28-575-2024) and their [FloodDownscaler release](https://doi.org/10.5281/zenodo.10607407). It uses coarse stages where depth exceeds 0.15 m, bilinear interpolation, octile distance allocation, terrain filtering and the largest four-connected component.

### Evaluation and alignment

**Carlisle grid placement affects the scores.** The default `--alignment centered` follows the Zenodo crop offsets. The earlier evaluation used zero offsets and applied its evaluation window before reconstruction. Use `--alignment original` only to audit those historical results. At 100 m the correct origin is fine row 8, column 8 (zero-based). Shenzhen has no remainder. Avoid mixing scores across alignments.

The Carlisle evaluation window is `[8:588, 8:928]` in Python indexing, intersected with the available coarse footprint. Shenzhen uses the fine land mask. The centered workflow computes depths over complete valid blocks before applying the scoring window. The historical workflow can truncate edge blocks. Check the common spatial support before comparing resolutions.

CSI counts hits, misses and false alarms over all eligible cell–time pairs per event at depth ≥ 0.15 m. R² and RMSE use only reference depths ≥ 0.15 m. The Carlisle 0.10 m threshold in the archived training metadata was used for monitoring. Compare events by their unweighted mean and sample standard deviation. Undefined scores are NaN. Event scores differ from peak-extent metrics.

## License

The code is distributed under the [MIT license](LICENSE). Consult each external source for its data access and reuse conditions.
