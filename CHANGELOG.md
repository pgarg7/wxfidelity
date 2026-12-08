# Changelog

## 1.0.0 — 2026-12-08

The analysis of the revised paper. Definitions change, so scores are not comparable with 0.2.3.

### Changed
- The package is named `wxfidelity` (it was `hmas` up to 0.2.3): the import name, the command, the settings file
  (`wxfidelity.toml`) and the environment variables (`WXFIDELITY_CONFIG`). HMAS remains the name of the composite
  score, and of its tables and keys (`hmas_tables.json`, `hmas_days`, `HMAS7`).
- Spectra are spherical-harmonic (torch-harmonics, equiangular, lmax 360) on climatological anomalies, averaged over
  start dates before ratios are formed, instead of a planar 2-D FFT of each field.
- HMAS has seven components (SII added) with the weights SFI 0.15, SII 0.15, ℓ_eff 0.10, τ_d 0.10, EES 0.15,
  PCS 0.15, ASI 0.20; the six-component score of the submission is kept as HMAS-6 (`W6`).
- ℓ_eff is the first downward crossing of R = 0.5 (not the highest in-band wavenumber); τ_d uses a fixed 24–120 h window;
  EES is the tail information 1 − α of 2 m temperature (warm and cold, 21 land regions, trend-aware reference) instead of
  a conditional-RMSE ratio; PCS uses balance residuals relative to ERA5 (geostrophy, divergence, thermal wind) instead of
  correlations; ASI excludes lead 0. A missing component makes HMAS undefined (no renormalisation).
- Area weights are exact cell areas. Every 90 % interval over start dates is a delete-one-block jackknife with the
  Student-t quantile for (blocks − 1) degrees of freedom (1.833 for ten blocks), for means as for ratio statistics
  (`wxfidelity.stats.mean_ci90`, `jackknife_ci90`). The percentile moving-block bootstrap used before for plain means
  (RMSE, ACC, ASI, tail information) covers about 80–85 % for a nominal 90 % with ten blocks, and the normal quantile
  1.645 made jackknife intervals 11 % too narrow; point values are unchanged.
- The Error Consensus Ratio is computed from error Gram matrices with the ICC and pair-class error correlations, also per
  degree.
- The thermal-wind term of PCS uses the snapshot of the HMAS day (72, 120 or 360 h) instead of the 120 h snapshot at
  every day, so the day-3 and day-15 PCS and HMAS change (day 5 does not). `composite.thermal_wind_at_hmas_day = false`
  restores the earlier behaviour.

### Added
- Shared error as energy (`wxfidelity aggregate shared-error`, `aggregate_b/shared_error.json`): the error two forecasts
  share as a covariance by pair class, which sampling noise does not dilute as it does a correlation; each forecast's
  error budget (shared with the other AI models, the model's own systematic error, member noise); an upper bound on
  the unpredictable error from the best combination of the forecasts. Main-text Fig. 6 shows it.
- Tests of the theory without a fitted parameter (`wxfidelity theory`, `aggregate_b/theory_tests.json`): the kinetic
  energy of a conditional mean at every lead, exchangeability of ensemble members with the truth, the gain from
  averaging members, the calibration of the member-agreement estimate of the predictable fraction, and the conventions
  of the SFS information term; drawn as Supplementary Fig. S9 (`supp_s20_theory_tests`; figure file names keep their
  earlier numbers). With a shorter forecast in the cohort, the reference ASI values use the cohort's common window. The
  demo's two optima reproduce the predictions (`examples/01_demo_end_to_end.py`, Tutorial 1).
- What HMAS rewards (`wxfidelity theory`, `aggregate_b/hmas_reference.json`, `figures_a/table_hmas_reference_day*.csv`):
  the score of an ideal sampler, of the conditional mean and of ERA5 itself, the ranking under alternative definitions
  of τ_d, PCS and the energy term, and robustness of two quoted correlations.
- Ensemble means as forecasts (`wxfidelity ensemble-mean`, `wxfidelity.stages.ensmean`): a registry forecast named
  `<model>mean<M>` is the mean of M members of a stochastic model, scored by the streaming, extremes and
  tail-calibration analyses as a forecast of its own; `aggregate_b/ensemble_mean_tables.json` compares it with its
  member and with the predicted activity and energy. Averaging changes what is estimated while the network stays
  fixed. Drawn as `supp_s21_ensemble_means` (Supplementary Fig. S14, Table S2).
- Out-of-record temperatures, matched (`wxfidelity record`, `wxfidelity.stages.record` → `events_c/`,
  `aggregate_b/record_tables.json`): the error where ERA5 is beyond the local record against the error at equally
  anomalous points within it, and how often each forecast itself is beyond the record. Drawn as
  `supp_s22_record_matched` (Supplementary Fig. S17, Table S10).
- Records of each model's training period (`training_period` in the registry, `wxfidelity prepare reference records`,
  `[record] contrasts`): `wxfidelity record` also tests each model beyond the local record of the years it was trained
  on, with a physics-based forecast at the same records as the control, and compares models that have and have not seen
  the records set in a given span of years. The comparison points can also be matched within start dates, and cells that
  lie in two regions are counted once. Class means are given per lead, as the mean over the leads, and in kelvin.
- The bound on the unpredictable error from the best combination of the forecasts has a 90 % interval, and a tighter
  bound uses the ensemble means of the stochastic models, which carry no member noise (`combo_bound` in
  `aggregate_b/shared_error.json`; `theory_tests.json`).
- Figures: `supp_s22_record_matched` shows the training-period records and the records set after training ended;
  `supp_rain_wind` shows both rainfall thresholds; `supp_tc` uses member m000 for storm depth and marks ERA5 through
  the same detector; correlations between HMAS components carry Fisher intervals; `main_fig7_tails`, `supp_rain_wind` and
  `supp_s22_record_matched` also draw a forecast verified against its own analysis when that table is present. Two optional tables, written by
  the paper's scripts and not by this package, add to them when present in `aggregate_b/`: `gfs_verification.json`
  (a forecast verified against its own analysis) and `rain_tables.json` (rainfall with the amount bias removed and a
  baseline).
- Example 6 and Tutorial 6 run both on the demo, whose 2 m temperature records now vary in space (2 to 3.5σ) so that
  it has points beyond the record; every other demo file is unchanged.
- Attribution: the chance level of η² and the adjusted share, the exact p-value of the objective, each grouping
  tested with the other held fixed, and Holm-adjusted p-values (`aggregate_b/attribution.json`).
- `checks/theory_checks_3.py` and the matching tests.
- Per-forecast stages with a CLI (`wxfidelity stream|events|beta|ensemble|consensus|maps`, `wxfidelity genesis detect`),
  forecasts from a local folder or remote storage, ERA5 and reference paths in one settings file (`wxfidelity.toml`).
- Extremes and forecast-selected tail calibration, wind and rain (CMORPH) extremes, ensembles (fair CRPS, spread–error,
  P̂), cyclone tracking and genesis with the sensitivity settings of the protocol.
- Weight sensitivity (five schemes) and Kendall's W, the activity position Q, the RMSE-rank vs HMAS-rank correlation, the
  Spectral Feasibility Score and Pareto front, the objective-vs-architecture attribution, per-date values.
- Every figure of the revised paper (`wxfidelity figures`).
- Data preparation from public sources (`wxfidelity prepare`): the trend-aware T2M reference from ARCO-ERA5, CMORPH, the
  date screening and selection, fonts and Natural Earth layers.
- Parity checks against stored results (`wxfidelity parity`), a registry of the paper's cohort, CITATION.cff.
- Evaluating a new model: `[[registry.add]]` in wxfidelity.toml appends forecasts to the registry; `wxfidelity evaluate
  MODEL` runs its stages, every table with it included and its report card; `wxfidelity run` runs every stage and table.
- `wxfidelity report MODEL`: a one-forecast report card (report.md, report.json, five figures) placing every score
  against the cohort.
- `wxfidelity sfs --ensemble MODEL` and `wxfidelity.sfs.predictable_fraction` / `feasibility`: SFS ceilings from one
  ensemble's own member agreement.
- `wxfidelity demo make DIR`: a synthetic demo cohort with known answers (Theorem 1 on data); four worked examples
  (`examples/01`–`04`) and tutorials (`docs/tutorials/`), run by the tests.
- `wxfidelity prepare era5|static|climatology`: the per-start-date ERA5 files, the land-sea mask and the WB2 climatology
  subset from public sources (the code that wrote the paper's files was not kept; the rebuilt balance file of
  2024-01-10 and the static file are identical to the paper's).
- Agent-friendly setup: AGENTS.md (CLAUDE.md imports it). New commands:
  - `wxfidelity init` writes `wxfidelity.toml` from options;
  - `wxfidelity convert` turns xarray / zarr / netCDF / GRIB output into wxfidelity forecast files, recognising the
    Earth2Studio, WeatherBench 2, GFS and IFS layouts;
  - `wxfidelity validate` checks forecast files, with a fix for every problem;
  - `wxfidelity doctor` reports status and the next commands, with download sizes;
  - `wxfidelity prepare ibtracs` downloads the IBTrACS best tracks;
  - `--dry-run` on evaluate, run, convert and prepare; `--json` on doctor, validate, convert, evaluate, report and
    parity;
  - documented exit codes (0 / 1 / 2); the `[convert]` extra.
- Shorter medium-range forecasts (e.g. 7 or 10 days) run through every stage and table:
  - scores at days they do not reach are "not available";
  - ASI uses the window every forecast in the cohort reaches;
  - rankings, Pareto front, attribution, rank correlations and shared error use the forecasts that have the quantity.
  With 15-day forecasts nothing changes (docs/METRICS.md, "Shorter forecasts"). Worked example:
  `examples/05_shorter_forecasts.py` and tutorial 5 (`wxfidelity demo export --max-lead` makes the 10-day demo model).
- The data preparation no longer needs zarr: the climatology is read block by block with numcodecs.
- Robustness for other cohorts: the resampling block is shortened for cohorts of fewer than 9 start dates (the
  paper's 30 keep blocks of 3); genesis scoring uses only the registry's forecasts; model names are checked (letters and digits); the error-doubling window uses the
  available leads in 24–120 h; tables skip forecasts without records; genesis summaries of empty groups are NaN.
- The source data of the paper's figures are deposited on Zenodo (https://doi.org/10.5281/zenodo.24800127); the README
  points to them and `docs/DATA.md` lists which deposited table belongs to which figure of `wxfidelity figures`.
- Individual values behind the means of two figures (the journal's rule for graphs of a mean with an interval).
  `fig6_consensus` draws one panel per pair class, with every start date as a thin line behind the pooled curve and its
  interval; `aggregate_b/shared_error.json` gains `inits` and, for the global region, `per_date_rel_within` (the shared
  error of each pair class relative to two members of one model, from one start date), and no other number of the
  table changes. `supp_s22_record_matched` draws a dot for every forecast behind each class mean. A shared-error table
  written before this change has to be built again (`wxfidelity aggregate shared-error`) before Fig. 6 is drawn.

### Removed
- `HMASEvaluator`, `HMASResult`, `MetricsComputer`, `NetCDFForecastStore`, `ERA5VerificationSource`,
  `ChaosBenchClimatology`, `VariableRoles`, the planar-FFT spectral functions and the submission's figures (all at tag
  `v0.2.3`). `ForecastStore` and `ArrayForecastStore` remain, with a per-file interface (`wxfidelity.io.storage`).

## 0.2.3

Released with the original submission (tag `v0.2.3`).
