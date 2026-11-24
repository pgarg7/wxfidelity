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

### Removed
- `HMASEvaluator`, `HMASResult`, `MetricsComputer`, `NetCDFForecastStore`, `ERA5VerificationSource`,
  `ChaosBenchClimatology`, `VariableRoles`, the planar-FFT spectral functions and the submission's figures (all at tag
  `v0.2.3`). `ForecastStore` and `ArrayForecastStore` remain, with a per-file interface (`hmas.io.storage`).

## 0.2.3

Released with the original submission (tag `v0.2.3`).
