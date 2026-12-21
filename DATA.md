# Event files

Use one HDF5 file for each site, grid spacing and event. Use the exact train and test IDs in the chosen configuration. Within an event the coarse and fine time axes must agree. All grids are row-major. Depth is positive downwards from the water surface to the terrain.

```text
data/
  carlisle/
    5m/2005.h5
    100m/2005.h5
    100m/Run2.h5
  shenzhen/
    2m/G1135_intensity_155.h5
    100m/G1135_intensity_155.h5
```

These paths illustrate the naming convention. Training requires all listed training events at the chosen coarse resolution. Prediction uses the chosen input resolution. Evaluation reads fine reference depths and the saved predictions. H, W, T and K below denote rows, columns, time steps and inflow channels.

## Carlisle

The [depth archive](https://doi.org/10.5281/zenodo.22932503) provides NetCDF-4 files with one depth field per spacing. The fine shape is 597 × 937, at 15-minute intervals. To convert an event, supply an additional NumPy archive with the following arrays from the same simulation.

| Key | Shape | Contents |
| --- | --- | --- |
| elev | 597 × 937 | Fine terrain elevation in metres |
| qpath | 597 × 937 | Integer flow channel index at each fine pixel, starting at zero |
| qvals | T × K | Discharges in m³/s aligned to the event, including the zero-flow channel where applicable |

For the 2005 test event, create the 5 m and 100 m files as follows. Use the same procedure for the other events. The converter reads the crop offsets from the depth attributes and refuses to overwrite files.

```sh
python carlisle.py Carlisle_2005.nc 5 --inputs forcing_2005.npz --root data
python carlisle.py Carlisle_2005.nc 100 --inputs forcing_2005.npz --root data
```

The prepared HDF5 arrays are normalized with the fixed statistics from `configs/carlisle_stats.json`. Each field uses (value − minimum) / range. The model uses two inputs, elevation and spatially distributed discharge.

| Key | Shape | Contents |
| --- | --- | --- |
| static | 1 × H × W | Normalized mean elevation |
| qvals | T × K | Normalized discharge using the qt statistics |
| qpath | H × W | Fine grid only, integer channel indices |
| qcov | H × W × K | Coarse grid only, fraction of the block assigned to each channel |
| y | T × H × W | Normalized water depth |

The coarse inflow field is the channel sum of coverage times normalized discharge. The fine field uses direct lookup. For each coarse spacing, discard the remainder at both boundaries with the smaller margin first. For example, a factor of 20 leaves 17 fine pixels per axis, with 8 before and 9 after the retained footprint.

## Shenzhen

The Shenzhen rain series and MIKE+ reference simulations are described by Cao et al. (2025) in the study references. Obtain the required inputs from the data providers. The loader expects prepared HDF5 fields at each resolution, with a 500 × 500 fine grid and one-minute time steps. Provide these values in physical units. The loader applies `configs/shenzhen_stats.json` at runtime.

| Key | Shape | Channel order and units |
| --- | --- | --- |
| static | 4 × H × W | Elevation (m), building fraction, impervious fraction, smoothed manhole area per unit area |
| feat | T × 5 | Current rainfall intensity, 5-, 15- and 30-minute rainfall intensities (mm/h), cumulative rainfall (mm) |
| land | H × W | Boolean mask of pixels with non-building area |
| y | T × H × W | Mean water depth over non-building area (m), zero in fully built-up cells |

Rainfall features are spatially uniform. The model masks fully built-up cells using the building fraction. Use the same channel order and aggregation throughout. The repository starts from prepared Shenzhen fields and does not recreate the underlying hydraulic simulations.
