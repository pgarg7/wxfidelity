# hmas — Holistic Model Assessment of AI weather forecasts

`hmas` is the analysis code of

> Garg, P., Gergel, D. R., Shao, A. E. and Yacalis, G. J. *The training recipe matters more than the architecture in AI
> weather prediction.* Communications Earth & Environment (in revision).

It computes, for any set of forecasts on the 0.25° grid verified against ERA5:

* spectral **activity and information** on the sphere (R, FI, ρ, β per spherical-harmonic degree; SFI, SII, effective
  and informative resolution; the activity position Q);
* grid-point skill (RMSE, ACC, the Bonavita & Geer decomposition), **physical balance**, kinetic-energy drift;
* **extremes** and tail calibration (temperature, wind, rain), **ensembles** (fair CRPS, spread–error, member agreement),
  **shared error** across forecasts, **tropical-cyclone** tracking and genesis;
* the seven-component **Holistic Model Assessment Score (HMAS)** with weight sensitivity and Kendall's W, the Spectral
  Feasibility Score and Pareto front, and the objective-versus-architecture attribution;
* every figure of the paper.

Version 1.0.0 implements the definitions of the revised paper and reproduces its results: rebuilt from the stored
per-forecast diagnostics, every table is byte-identical to the paper's, and every figure is pixel-identical.
Version 0.2.3 (released with the original submission) remains available at tag `v0.2.3`; see [CHANGELOG.md](CHANGELOG.md).

## Install

Python ≥ 3.11. The core (tables, HMAS, statistics) needs only NumPy; the rest is in extras:

| Extra | For | Installs |
|---|---|---|
| `stages` | per-forecast stages (spectra, balance, extremes, ensembles, cyclones; CPU or CUDA GPU) | torch, torch-harmonics, netCDF4 |
| `figures` | the paper's figures | matplotlib, pillow |
| `prepare` | data preparation from public sources and the date screening | requests, numcodecs, zarr, scipy, netCDF4 |
| `remote` | forecasts or a mirror on remote storage (s3://, gs://, https://) | fsspec, s3fs |
| `all` | everything, plus pytest | |

```bash
git clone https://github.com/pgarg7/HMAS && cd HMAS
conda env create -f environment.yml      # the versions of the paper (PyTorch 2.9.0, torch-harmonics 0.8.0, NumPy 2.4.6, Matplotlib 3.11.2)
conda activate hmas
# or: pip install -e ".[all]"
pytest -q                                 # about a minute on a CPU
```

## Quick start

```bash
hmas config init                 # writes hmas.toml; edit the folders
hmas config check                # which inputs and outputs exist
```

`hmas.toml` only needs what differs from the defaults ([hmas/data/defaults.toml](src/hmas/data/defaults.toml)):

```toml
[paths]
results = "/data/hmas/results"
reference = "/data/hmas/ref"        # climatology, land-sea mask, T2M reference, IBTrACS, CMORPH
era5 = "/data/hmas/era5"
fonts = "/data/hmas/fonts"
natural_earth = "/data/hmas/natural_earth"

[forecasts]
url = "/data/hmas/forecasts"         # or s3://<bucket>/<prefix>
template = "{model}/{model}_{init}_{member}.nc"
```

The input formats are in [docs/DATA.md](docs/DATA.md); the forecasts, start dates and cases of the paper are in the
registry [hmas/data/paper.toml](src/hmas/data/paper.toml) (replace it with `[registry] file = ...` to assess your own
cohort).

### Reproducing the paper

```bash
# 1. inputs built from public data
hmas prepare reference moments && hmas prepare reference reference   # trend-aware T2M reference (ARCO-ERA5)
hmas prepare cmorph
hmas prepare fonts && hmas prepare natural-earth

# 2. per-forecast stages (GPU recommended; all 30 start dates by default)
hmas stream && hmas events && hmas beta && hmas ensemble && hmas consensus && hmas maps
hmas genesis detect

# 3. tables and figures (CPU, numpy only)
hmas tables                      # aggregate, HMAS, Q, attribution, SFS, genesis scores
hmas figures                     # all figures into <results>/figures_e
```

Steps 1–2 need the forecasts (about 3 TB for the paper). With the paper's deposited reduced diagnostics (the per-file
records of step 2), step 3 alone rebuilds every table and figure; `hmas parity --stored DIR` checks the result against
stored tables. The date screening that chose the 30 start dates is `hmas prepare screen-temperature`,
`screen-hazards` and `select-dates` ([docs/SCREENING_PROTOCOL.md](docs/SCREENING_PROTOCOL.md)).

### From Python

```python
import numpy as np
import hmas
from hmas.scores import info_scores, activity_position
from hmas.composite import W7, hmas_score

cfg = hmas.load_config()                      # defaults + ./hmas.toml
print(hmas.PAPER.forecasts)                   # the 14 forecasts of the paper

l = np.arange(360.0); Ea = (l + 1) ** -1.5; P = np.exp(-(l / 80) ** 2)
s = info_scores(Ef=P * Ea, Ea=Ea, C=P * Ea)   # a conditional-mean forecast: R = FI = P, beta = 1
print(float(s["SFI"]), float(s["SII"]), float(s["l_eff"]))

from hmas.composite import hmas_tables        # HMAS tables from the aggregated JSON tables in cfg.paths.results
```

## The Holistic Model Assessment Score

| Component | Weight | Definition (U500 anomalies, spherical-harmonic degrees 1–200 unless stated) |
|---|---|---|
| SFI | 0.15 | spectral fidelity: max(0, 1 − ½⟨\|log₁₀ R\|⟩) |
| SII | 0.15 | spectral information: max(0, 1 − \|1 − FI_band\|), FI_band = ΣC / ΣE_a |
| ℓ_eff | 0.10 | last degree before R first falls below 0.5, / 300 |
| τ_d | 0.10 | error-doubling time of global Z500 RMSE (24–120 h fit) / 48 h |
| EES | 0.15 | extreme-event skill: tail information 1 − α of 2 m temperature at day 5 (warm and cold) |
| PCS | 0.15 | physical consistency: divergence, geostrophic and thermal-wind residuals relative to ERA5 (ERA5 = 0.5) |
| ASI | 0.20 | autoregressive stability: drift of 500 hPa kinetic energy over 6–360 h |

Full definitions, the companion PCS, the five weighting schemes and every other diagnostic: [docs/METRICS.md](docs/METRICS.md).

## Command line

| Command | Does |
|---|---|
| `hmas config show\|check\|init` | settings |
| `hmas prepare reference\|cmorph\|screen-temperature\|screen-hazards\|select-dates\|fonts\|natural-earth` | inputs from public data |
| `hmas stream\|events\|beta\|ensemble\|consensus [--inits ...] [--models ...] [--device cuda:0]` | per-forecast stages |
| `hmas maps`, `hmas genesis detect` | event-map crops; cyclone detection and tracking |
| `hmas aggregate [STEP ...]`, `hmas composite`, `hmas attribution`, `hmas sfs` | the tables |
| `hmas genesis score\|summary\|sensitivity [--run]` | cyclone-genesis scores |
| `hmas tables` | every table, in dependency order |
| `hmas figures [NAME ...] [--list]` | the figures |
| `hmas parity --stored DIR` | compare with stored results |

Stages skip outputs that already exist (`--overwrite` to redo), write atomically and log failures to
`<results>/logs/`. Outputs: [docs/OUTPUTS.md](docs/OUTPUTS.md).

## Numerics

The defaults reproduce the paper: spherical-harmonic transforms in float32 (torch-harmonics 0.8.0, equiangular, lmax
360), and the thermal-wind residual from the layer-mean temperature T. `[numerics] sht_dtype = "float64"` and
`thermal_wind_temperature = "Tv"` (virtual temperature) are available; results made with other settings are flagged and
should go to a separate results folder. Seeds of every resampling are fixed (bootstrap 20261023, attribution 20261028).

## Citation

If you use `hmas`, please cite the paper (see [CITATION.cff](CITATION.cff)):

```bibtex
@article{garg_training_recipe,
  title   = {The training recipe matters more than the architecture in AI weather prediction},
  author  = {Garg, Piyush and Gergel, Diana R. and Shao, Andrew E. and Yacalis, Galen J.},
  journal = {Communications Earth \& Environment},
  note    = {in revision},
}
```

## License

MIT; see [LICENSE](LICENSE).
