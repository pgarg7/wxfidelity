# Metric definitions

The definitions of the revised manuscript (Methods and Supplementary Notes), with the module that computes each. All
area means use exact cell areas, w ∝ sin(φ + Δφ/2) − sin(φ − Δφ/2), on the 0.25° equiangular grid (721 × 1440, 90° N →
90° S). Anomalies are taken against the WeatherBench 2 1990–2019 climatology at the valid time.

## Spectral activity and information (per spherical-harmonic degree ℓ)

Spectra come from torch-harmonics on the 721 × 1440 grid, truncated at degree 360 (`hmas.sphere.sht.Spectral`), and are
**averaged over start dates before ratios are formed**:

| Quantity | Definition |
|---|---|
| Energies | E_a(ℓ) = Σ_m E\|a_ℓm\|², E_f(ℓ) = Σ_m E\|f_ℓm\|², C(ℓ) = Σ_m E Re(f_ℓm a*_ℓm) (m > 0 counted twice, / 4π) |
| Activity | R(ℓ) = E_f / E_a |
| Forecast information | FI(ℓ) = C / E_a |
| Per-degree correlation | ρ(ℓ) = C / √(E_f E_a); FI = ρ√R |
| Regression slope of truth on forecast | β(ℓ) = C / E_f; β = ρ/√R |
| Error split | IE² = (1 − FI)² E_a, NE² = E_f − C²/E_a, IE² + NE² = E\|f − a\|² |
| Activity position | Q = (R − FI)/(1 − FI): 0 for the conditional mean, 1 for an ideal sampler |
| Predictable fraction from member agreement | P̂(ℓ) = ⟨cov(f_i, f_j)⟩ / ⟨E_a⟩ (median over the five ensembles, clipped to [0, 0.999]) |

Module: `hmas.scores.spectral` (`info_scores`, `activity_position`, `fit_position_sigma`).

## The Holistic Model Assessment Score (HMAS)

HMAS is the weighted sum of seven components in [0, 1] (`hmas.composite.hmas`). Spectral components use U500 anomalies
on degrees 1–200.

| Component | Weight | Definition |
|---|---|---|
| SFI, spectral fidelity | 0.15 | max(0, 1 − ½ ⟨\|log₁₀ R(ℓ)\|⟩ over ℓ = 1–200) |
| SII, spectral information | 0.15 | max(0, 1 − \|1 − FI_band\|), FI_band = Σ C / Σ E_a over ℓ = 1–200 (the debiased forecast information 1 − IE/SDAV) |
| ℓ_eff, effective resolution | 0.10 | last degree before R first falls below 0.5, / 300, capped at 1 (the first crossing, so spectral excess at high degree cannot inflate it); the informative resolution is the same from FI |
| τ_d, error-doubling time | 0.10 | ln 2 / slope of a log-linear fit of global Z500 RMSE over 24–120 h (lead 0 excluded), / 48 h, capped at 1 |
| EES, extreme-event skill | 0.15 | tail information FI_tail = 1 − α of 2 m temperature at day 5, warm and cold tails averaged (the day-5 value at every HMAS day) |
| PCS, physical consistency | 0.15 | mean over the divergence ratio, the geostrophic residual (at the HMAS day) and the thermal-wind residual (120 h snapshot) of 1 − min(1, R_i / 2R_i,ERA5): ERA5 scores 0.5, more balanced forecasts score higher |
| ASI, autoregressive stability | 0.20 | max(0, 1 − \|γ\| T / ln 2), γ the slope of log KE(500 hPa) against lead over 6–360 h (lead 0 excluded), T the window length; with a shorter forecast in the cohort, every forecast's ASI uses the window they all reach (recorded as `asi_window_h` in `model_tables.json`) |

* **Companion PCS** (closeness to ERA5): 1 − min(1, \|ln(R_i / R_i,ERA5)\|); HMAS with it is reported as HMAS_c.
* **HMAS-6** keeps the original submission's six components and weights (SFI 0.20, ℓ_eff 0.15, τ_d 0.15, EES 0.15,
  PCS 0.15, ASI 0.20) with the corrected definitions, for continuity.
* **Weight sensitivity**: five schemes (`SCHEMES7`): default; equal (1/7 each); accuracy (SII 0.25, τ_d 0.25, ASI 0.15,
  SFI/EES/PCS 0.10, ℓ_eff 0.05); extremes (EES 0.35, SII 0.15, ASI 0.15, SFI/τ_d/PCS 0.10, ℓ_eff 0.05); stability
  (ASI 0.35, PCS 0.20, SFI/SII/τ_d/EES 0.10, ℓ_eff 0.05). Concordance of the rankings: Kendall's W.
* No component is renormalised: a missing component makes HMAS undefined.

## Balance (`hmas.scores.balance`)

At 500 hPa between 30° and 60° latitude (both hemispheres), centred differences, each residual relative to ERA5 at the
same valid time:

* geostrophic residual R_geo = ⟨\|f k × v − ∇Φ\|²⟩ / (⟨\|f v\|²⟩ + ⟨\|∇Φ\|²⟩) (with the sign convention under which an
  exactly geostrophic wind gives 0)
* divergence ratio ⟨δ²⟩ / ⟨ζ²⟩
* thermal-wind residual: the 500–850 hPa shear against the gradient of the layer-mean temperature, from snapshots at 72,
  120 and 360 h. The paper's numbers use the layer-mean **temperature T** (the default,
  `numerics.thermal_wind_temperature = "T"`); `"Tv"` uses the layer-mean virtual temperature instead.
* hydrostatic residual (reported, not used in PCS: below 10⁻⁶ for every field on these levels)

## Grid-point skill (`hmas.scores.gridpoint`)

RMSE, bias and uncentred ACC (against the climatology) in four latitude bands (global, 20–90° N, 20° S–20° N, 90–20° S);
the Bonavita & Geer (2026) decomposition (FI, IE, NE, SDAF, SDAV, ACC, STDE); the lead at which NH-extratropical ACC
falls to 0.6.

## Extremes and tail calibration (`hmas.stages.events`, `hmas.stages.beta`)

Standardised anomalies z = ±(T − μ)/σ against the trend-aware 1990–2023 reference (`hmas prepare reference`); land
points (≥ 50 % land) of 21 fixed regions (`hmas/data/regions.json`):

* FI_tail = ⟨z_f z_a⟩ / ⟨z_a²⟩ on the observed tail z_a ≥ 2; α = 1 − FI_tail (the through-origin slope of the error on
  the observed exceedance); the binned α from 0.5σ bins of z_a between 0.75 and 3.75σ
* β_tail = ⟨z_f z_a⟩ / ⟨z_f²⟩ on the **forecast-selected** tail z_f ≥ 2: 1 = reliable, 1 for a conditional mean, P for
  an ideal sampler
* 10 m wind: the same on the regional ERA5 99th-percentile set; rain: daily totals against CMORPH (60° S–60° N), fractions
  skill score at 1, 5, 11 and 21 cells and frequency bias at 50 and 100 mm; out-of-record exceedances of the local
  1990–2023 record

## Shared error (`hmas.stages.consensus`, `hmas.aggregate.consensus`)

From Gram matrices G_ij = ⟨e_i e_j⟩ of the daily errors (summed over dates):
ECR = ⟨\|ē\|²⟩ / (⟨\|ē\|²⟩ + M⁻¹ Σ_m ⟨\|e_m − ē\|²⟩), ICC = (M·ECR − 1)/(M − 1), and the mean pairwise uncentred error
correlation r_ij = G_ij / √(G_ii G_jj) by pair class (point–point, point–distributional, distributional–distributional,
AI–GFS, AI–AI and the within-model reference m000–m001); the same per degree from error cross-spectra.

## Ensembles (`hmas.stages.ensemble`, `hmas.aggregate.ensemble`)

Ensemble-mean RMSE for 2, 5 and 10 members, fair CRPS (Ferro 2013), spread/error ratio with the (M + 1)/M correction,
rank-histogram flatness, and per degree the member information, member and ensemble-mean activity and P̂.

## Tropical cyclones (`hmas.stages.events`, `hmas.cyclones`)

Depth retention (1010 − p_min,f)/(1010 − p_min,ERA5) of IBTrACS storms present at the start (first-pass tracker); genesis
detection, stitching and matching as in [GENESIS_PROTOCOL.md](GENESIS_PROTOCOL.md), with five sensitivity settings.

## Feasibility and attribution

* Spectral Feasibility Score (`hmas.sfs`): SFS = ⅓ [SFI(R_L) + SII(P̂) + I(τ)/I(1 day)], I(τ) = −½ Σ_{ℓ=1}^{200}
  ln(1 − P̂(ℓ, τ)), with R_L = P̂ for a point-estimate objective and 1 for a distributional one; the Pareto front over the
  seven HMAS components and the probability of being non-dominated under perturbation.
* Attribution (`hmas.attribution`): η² = SS_between / SS_total for the training objective (2 groups) and the architecture
  family (4 groups) across the 13 AI models, with 20 000-permutation p-values.

## Uncertainty (`hmas.stats`)

Moving-block bootstrap over start dates in time order (blocks of 3, 2000 resamples, seed 20261023) for means, and a
delete-one-block jackknife for ratio statistics; all intervals are 90 %.

## Shorter forecasts

Forecasts shorter than 15 days (holding the first leads of the ERA5 files) are scored at the leads they reach. Every
score at a day beyond the last lead is "not available" (NaN in the tables; "–" in report cards), and such forecasts
have no rank at that day.

| Score | Rule |
|---|---|
| ASI | computed for the whole cohort over the window every forecast reaches, so a ranking stays fair; it then differs from the paper's 6–360 h ASI |
| τ_d | needs the complete 24–120 h window |
| EES | needs day 5 |
| PCS | needs the 120 h thermal-wind snapshot |
| HMAS | needs at least 120 h; it is then defined at the HMAS days the forecast reaches |
| Genesis scores | count storms that form up to 216 h, or up to 24 h before a shorter forecast ends |
| Shared error | at each day, uses the forecasts that reach it |
| Pareto front, attribution, rank correlations | use the forecasts that have the quantity |

With only 15-day forecasts all of this reduces to the paper's definitions, and the paper's tables are reproduced
exactly.

