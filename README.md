# wxfidelity — fidelity diagnostics for AI weather forecasts, beyond RMSE

`wxfidelity` is the analysis code of

> Garg, P., Gergel, D. R., Shao, A. E. and Yacalis, G. J. *The training recipe matters more than the architecture in AI
> weather prediction.* Communications Earth & Environment (in revision).

It computes, for any set of forecasts on the 0.25° grid verified against ERA5:

* spectral **activity and information** on the sphere (R, FI, ρ, β per spherical-harmonic degree; SFI, SII, effective
  and informative resolution; the activity position Q);
* grid-point skill (RMSE, ACC, the Bonavita & Geer decomposition), **physical balance**, kinetic-energy drift;
* **extremes** and tail calibration (temperature, wind, rain), **ensembles** (fair CRPS, spread–error, member agreement),
  **shared error** across forecasts (as a correlation and as energy, with each forecast's error budget),
  **tropical-cyclone** tracking and genesis;
* the seven-component **Holistic Model Assessment Score (HMAS)** with weight sensitivity and Kendall's W, its reference
  values for an ideal sampler, the conditional mean and ERA5 itself, the Spectral Feasibility Score and Pareto front,
  and the objective-versus-architecture attribution with exact and conditional tests;
* **tests of the theory without a fitted parameter** (the kinetic energy of a conditional mean, exchangeability of
  ensemble members, the gain from averaging members);
* every figure of the paper.

Version 1.0.0 implements the definitions of the revised paper and reproduces its results. Versions up to 0.2.3 were
called `hmas`; HMAS is now the name of the composite score only.

## Install

Python ≥ 3.11. The core (tables, HMAS, statistics) needs only NumPy; the rest is in extras:

| Extra | For | Installs |
|---|---|---|
| `stages` | per-forecast stages (spectra, balance, extremes, ensembles, cyclones; CPU or CUDA GPU) | torch, torch-harmonics, netCDF4 |
| `figures` | the paper's figures | matplotlib, pillow |
| `prepare` | data preparation from public sources and the date screening | requests, numcodecs, scipy, netCDF4 |
| `convert` | `wxfidelity convert`: model output in xarray / zarr (format 2 or 3) / netCDF / GRIB | xarray, zarr, cfgrib, eccodes |
| `remote` | forecasts or a mirror on remote storage (s3://, gs://, https://) | fsspec, s3fs |
| `all` | everything, plus pytest | |

```bash
git clone https://github.com/pgarg7/wxfidelity && cd wxfidelity
conda env create -f environment.yml      # the versions of the paper (PyTorch 2.9.0, torch-harmonics 0.8.0, NumPy 2.4.6, Matplotlib 3.11.2)
conda activate wxfidelity
# or: pip install -e ".[all]"
pytest -q                                 # about a minute on a CPU
```

## Using wxfidelity with a coding agent

Point any coding agent (Claude Code, Codex, Cursor, Copilot, Gemini CLI, ...) at this repository and ask, for example,
*"evaluate my model's forecasts in /data/mymodel.zarr with wxfidelity and give me its report card"*. The agent
instructions are in [AGENTS.md](AGENTS.md) (Claude Code reads them through CLAUDE.md). The commands are built for that
use:

| Command | Does |
|---|---|
| `wxfidelity init --model NAME ...` | writes `wxfidelity.toml` from options, with the model added to the cohort |
| `wxfidelity convert SOURCE --model NAME` | Earth2Studio / WeatherBench 2 / xarray / zarr / netCDF / GFS and IFS GRIB output → wxfidelity forecast files |
| `wxfidelity validate NAME` | checks the files against the format, with the fix for every problem |
| `wxfidelity doctor` | what is installed, what exists, what is missing, and the next commands with their download sizes |
| `wxfidelity evaluate NAME --dry-run` | what would run, what is still missing, how long it takes |

Each has `--json` output and the exit codes 0 (success), 1 (problems found) and 2 (usage or settings error).

## Quick start

```bash
wxfidelity config init           # writes wxfidelity.toml; edit the folders
wxfidelity config check          # which inputs and outputs exist
```

`wxfidelity.toml` only needs what differs from the defaults
([wxfidelity/data/defaults.toml](src/wxfidelity/data/defaults.toml)):

```toml
[paths]
results = "/data/wxfidelity/results"
reference = "/data/wxfidelity/ref"  # climatology, land-sea mask, T2M reference, IBTrACS, CMORPH
era5 = "/data/wxfidelity/era5"
fonts = "/data/wxfidelity/fonts"
natural_earth = "/data/wxfidelity/natural_earth"

[forecasts]
url = "/data/wxfidelity/forecasts"   # or s3://<bucket>/<prefix>
template = "{model}/{model}_{init}_{member}.nc"
```

The input formats are in [docs/DATA.md](docs/DATA.md); the forecasts, start dates and cases of the paper are in the
registry [wxfidelity/data/paper.toml](src/wxfidelity/data/paper.toml) (replace it with `[registry] file = ...` to assess
your own cohort).

### Worked examples

Six tutorials, each with a script in [examples/](examples/) that runs on the built-in demo data (a synthetic cohort
with known answers, `wxfidelity demo make DIR`; about 2 GB and 10 minutes with a GPU):

| Tutorial | Script | Shows |
|---|---|---|
| [1. The demo cohort, end to end](docs/tutorials/01_demo.md) | `01_demo_end_to_end.py` | every stage and table; Theorem 1 on data (same information, different activity); the tests of the theory on known answers |
| [2. Evaluate a new model](docs/tutorials/02_evaluate_a_new_model.md) | `02_evaluate_new_model.py` | `[[registry.add]]` and `wxfidelity evaluate MODEL`: a new forecast ranked against a cohort (the demo's or the paper's 14) |
| [3. A one-model report card](docs/tutorials/03_report_card.md) | `03_report_card.py` | `wxfidelity report MODEL`: every score of one forecast against the cohort, with figures |
| [4. SFS from your own ensemble](docs/tutorials/04_sfs_your_ensemble.md) | `04_sfs_your_ensemble.py` | `wxfidelity sfs --ensemble MODEL`: feasibility ceilings from one ensemble's member agreement |
| [5. Forecasts shorter than 15 days](docs/tutorials/05_shorter_forecasts.md) | `05_shorter_forecasts.py` | a 10-day model scored against 15-day ones: scores at the days it reaches, ASI over the common window |
| [6. Average the members; look beyond the record](docs/tutorials/06_average_the_members.md) | `06_average_the_members.py` | `wxfidelity ensemble-mean`: the mean of an ensemble's members scored as a forecast (the objective changed, the network fixed); `wxfidelity record`: is a forecast worse beyond the record than at equally anomalous points within it? |

```bash
python examples/01_demo_end_to_end.py ./wxfidelity_demo && python examples/02_evaluate_new_model.py ./wxfidelity_demo
python examples/03_report_card.py ./wxfidelity_demo && python examples/04_sfs_your_ensemble.py ./wxfidelity_demo
python examples/05_shorter_forecasts.py ./wxfidelity_demo && python examples/06_average_the_members.py ./wxfidelity_demo
```

### Reproducing the paper

```bash
# 1. inputs built from public data
wxfidelity prepare era5 && wxfidelity prepare static                             # ERA5 per start date, land-sea mask
wxfidelity prepare climatology                                                   # WB2 climatology
wxfidelity prepare ibtracs                                                       # IBTrACS best tracks
wxfidelity prepare reference moments && wxfidelity prepare reference reference   # trend-aware T2M reference (ARCO-ERA5)
wxfidelity prepare cmorph
wxfidelity prepare fonts && wxfidelity prepare natural-earth

# 2. per-forecast stages (GPU recommended; all 30 start dates by default)
wxfidelity stream && wxfidelity events && wxfidelity beta
wxfidelity ensemble && wxfidelity consensus && wxfidelity maps
wxfidelity genesis detect

# 3. tables and figures (CPU, numpy only)
wxfidelity tables                # aggregate, HMAS, Q, attribution, SFS, genesis scores
wxfidelity figures               # all figures into <results>/figures_e
```

Steps 1–2 need the forecasts (about 3 TB for the paper). With the paper's deposited reduced diagnostics (the per-file
records of step 2), step 3 alone rebuilds every table and figure; `wxfidelity parity --stored DIR` checks the result
against stored tables. The date screening that chose the 30 start dates is `wxfidelity prepare screen-temperature`,
`screen-hazards` and `select-dates` ([docs/SCREENING_PROTOCOL.md](docs/SCREENING_PROTOCOL.md)).

The numbers drawn in every figure of the paper are deposited on Zenodo, one table per figure:
[10.5281/zenodo.24800127](https://doi.org/10.5281/zenodo.24800127). They have the rows and values of the tables that
`wxfidelity figures` writes beside each figure, and [docs/DATA.md](docs/DATA.md#source-data-of-the-papers-figures) says
which table belongs to which figure.

### From Python

```python
import numpy as np
import wxfidelity
from wxfidelity.scores import info_scores, activity_position
from wxfidelity.composite import W7, hmas_score

cfg = wxfidelity.load_config()                # defaults + ./wxfidelity.toml
print(wxfidelity.PAPER.forecasts)             # the 14 forecasts of the paper

l = np.arange(360.0); Ea = (l + 1) ** -1.5; P = np.exp(-(l / 80) ** 2)
s = info_scores(Ef=P * Ea, Ea=Ea, C=P * Ea)   # a conditional-mean forecast: R = FI = P, beta = 1
print(float(s["SFI"]), float(s["SII"]), float(s["l_eff"]))

from wxfidelity.composite import hmas_tables  # HMAS tables from the aggregated JSON tables in cfg.paths.results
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
| `wxfidelity init [--model NAME ...]`, `wxfidelity config show\|check\|init` | settings |
| `wxfidelity doctor [--json]` | status of inputs and outputs, and the next commands |
| `wxfidelity convert SOURCE... --model NAME [--dry-run]`, `wxfidelity validate NAME` | forecast files from xarray / zarr / netCDF / GRIB, and their check |
| `wxfidelity prepare era5\|static\|climatology\|reference\|cmorph\|screen-temperature\|screen-hazards\|select-dates\|fonts\|natural-earth` | inputs from public data |
| `wxfidelity stream\|events\|beta\|ensemble\|consensus [--inits ...] [--models ...] [--device cuda:0]` | per-forecast stages |
| `wxfidelity ensemble-mean [--workers N]` | the mean of M members of a stochastic model scored as a forecast of its own (registry names `<model>mean<M>`) |
| `wxfidelity record` | out-of-record 2 m temperatures, matched with equally anomalous points within the record |
| `wxfidelity maps`, `wxfidelity genesis detect` | event-map crops; cyclone detection and tracking |
| `wxfidelity aggregate [STEP ...]`, `wxfidelity composite`, `wxfidelity attribution`, `wxfidelity sfs`, `wxfidelity theory` | the tables |
| `wxfidelity genesis score\|summary\|sensitivity [--run]` | cyclone-genesis scores |
| `wxfidelity tables` | every table, in dependency order |
| `wxfidelity run [--models ...]` | every per-forecast stage, then every table |
| `wxfidelity evaluate MODEL [--no-stages]` | one added forecast: its stages, every table with it included, its report card |
| `wxfidelity report MODEL [--day D]` | one forecast's report card (report.md, report.json, figures) |
| `wxfidelity sfs --ensemble MODEL` | SFS ceilings from one ensemble's own predictable fraction |
| `wxfidelity demo make DIR` | the synthetic demo cohort with known answers |
| `wxfidelity figures [NAME ...] [--list]` | the figures |
| `wxfidelity parity --stored DIR` | compare with stored results |

Stages skip outputs that already exist (`--overwrite` to redo), write atomically and log failures to
`<results>/logs/`. Outputs: [docs/OUTPUTS.md](docs/OUTPUTS.md).

## Numerics

The defaults reproduce the paper: spherical-harmonic transforms in float32 (torch-harmonics 0.8.0, equiangular, lmax
360), and the thermal-wind residual from the layer-mean temperature T. `[numerics] sht_dtype = "float64"` and
`thermal_wind_temperature = "Tv"` (virtual temperature) are available; results made with other settings are flagged and
should go to a separate results folder. Intervals over start dates are block-jackknife intervals and need no random
numbers; the seed of the attribution permutations is fixed (20261028).

## Citation

If you use `wxfidelity`, please cite the paper (see [CITATION.cff](CITATION.cff)):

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
