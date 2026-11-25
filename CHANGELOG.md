# Changelog

## 1.0.0 — unreleased

The analysis of the revised paper. Definitions change, so scores are not comparable with 0.2.3.

### Changed
- Spectra are spherical-harmonic (torch-harmonics, equiangular, lmax 360) on climatological anomalies, averaged over
  start dates before ratios are formed, instead of a planar 2-D FFT of each field.
- HMAS has seven components (SII added) with the weights SFI 0.15, SII 0.15, ℓ_eff 0.10, τ_d 0.10, EES 0.15,
  PCS 0.15, ASI 0.20; the six-component score of the submission is kept as HMAS-6 (`W6`).
- ℓ_eff is the first downward crossing of R = 0.5 (not the highest in-band wavenumber); τ_d uses a fixed 24–120 h window;
  EES is the tail information 1 − α of 2 m temperature (warm and cold, 21 land regions, trend-aware reference) instead of
  a conditional-RMSE ratio; PCS uses balance residuals relative to ERA5 (geostrophy, divergence, thermal wind) instead of
  correlations; ASI excludes lead 0. A missing component makes HMAS undefined (no renormalisation).
- Area weights are exact cell areas; uncertainty uses a moving-block bootstrap and a block jackknife over start dates.
- The Error Consensus Ratio is computed from error Gram matrices with the ICC and pair-class error correlations, also per
  degree.

### Added
- Per-forecast stages with a CLI (`hmas stream|events|beta|ensemble|consensus|maps`, `hmas genesis detect`), forecasts
  from a local folder or remote storage, ERA5 and reference paths in one settings file (`hmas.toml`).
- Extremes and forecast-selected tail calibration, wind and rain (CMORPH) extremes, ensembles (fair CRPS, spread–error,
  P̂), cyclone tracking and genesis with the sensitivity settings of the protocol.
- Weight sensitivity (five schemes) and Kendall's W, the activity position Q, the RMSE-rank vs HMAS-rank correlation, the
  Spectral Feasibility Score and Pareto front, the objective-vs-architecture attribution, per-date values.
- Every figure of the revised paper (`hmas figures`).
- Data preparation from public sources (`hmas prepare`): the trend-aware T2M reference from ARCO-ERA5, CMORPH, the
  date screening and selection, fonts and Natural Earth layers.
- Parity checks against stored results (`hmas parity`), a registry of the paper's cohort, CITATION.cff.
- Evaluating a new model: `[[registry.add]]` in hmas.toml appends forecasts to the registry; `hmas evaluate MODEL` runs
  its stages, every table with it included and its report card; `hmas run` runs every stage and table.
- `hmas report MODEL`: a one-forecast report card (report.md, report.json, five figures) placing every score against
  the cohort.
- `hmas sfs --ensemble MODEL` and `hmas.sfs.predictable_fraction` / `feasibility`: SFS ceilings from one ensemble's
  own member agreement.
- `hmas demo make DIR`: a synthetic demo cohort with known answers (Theorem 1 on data); four worked examples
  (`examples/01`–`04`) and tutorials (`docs/tutorials/`), run by the tests.
- `hmas prepare era5|static|climatology`: the per-start-date ERA5 files, the land-sea mask and the WB2 climatology
  subset from public sources (the code that wrote the paper's files was not kept; the rebuilt balance file of
  2024-01-10 and the static file are identical to the paper's).
- Agent-friendly setup: AGENTS.md (CLAUDE.md imports it). New commands:
  - `hmas init` writes `hmas.toml` from options;
  - `hmas convert` turns xarray / zarr / netCDF / GRIB output into HMAS forecast files, recognising the Earth2Studio,
    WeatherBench 2, GFS and IFS layouts;
  - `hmas validate` checks forecast files, with a fix for every problem;
  - `hmas doctor` reports status and the next commands, with download sizes;
  - `hmas prepare ibtracs` downloads the IBTrACS best tracks;
  - `--dry-run` on evaluate, run, convert and prepare; `--json` on doctor, validate, convert, evaluate, report and
    parity;
  - documented exit codes (0 / 1 / 2); the `[convert]` extra.
- Shorter medium-range forecasts (e.g. 7 or 10 days) run through every stage and table:
  - scores at days they do not reach are "not available";
  - ASI uses the window every forecast in the cohort reaches;
  - rankings, Pareto front, attribution, rank correlations and shared error use the forecasts that have the quantity.
  With 15-day forecasts nothing changes (docs/METRICS.md, "Shorter forecasts"). Worked example:
  `examples/05_shorter_forecasts.py` and tutorial 5 (`hmas demo export --max-lead` makes the 10-day demo model).
- The data preparation no longer needs zarr: the climatology is read block by block with numcodecs.
- Robustness for other cohorts: the resampling block is shortened for cohorts of fewer than 9 start dates (the
  paper's 30 keep blocks of 3); genesis scoring uses only the registry's forecasts; model names are checked (letters and digits); the error-doubling window uses the
  available leads in 24–120 h; tables skip forecasts without records; genesis summaries of empty groups are NaN.

### Removed
- `HMASEvaluator`, `HMASResult`, `MetricsComputer`, `NetCDFForecastStore`, `ERA5VerificationSource`,
  `ChaosBenchClimatology`, `VariableRoles`, the planar-FFT spectral functions and the submission's figures (all at tag
  `v0.2.3`). `ForecastStore` and `ArrayForecastStore` remain, with a per-file interface (`hmas.io.storage`).

## 0.2.3

Released with the original submission (tag `v0.2.3`).
