# Metric definitions

The definitions of the revised manuscript (Methods and Supplementary Notes), with the module that computes each. All
area means use exact cell areas, w ∝ sin(φ + Δφ/2) − sin(φ − Δφ/2), on the 0.25° equiangular grid (721 × 1440, 90° N →
90° S). Anomalies are taken against the WeatherBench 2 1990–2019 climatology at the valid time.

## Spectral activity and information (per spherical-harmonic degree ℓ)

Spectra come from torch-harmonics on the 721 × 1440 grid, truncated at degree 360 (`wxfidelity.sphere.sht.Spectral`),
and are **averaged over start dates before ratios are formed**:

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

Module: `wxfidelity.scores.spectral` (`info_scores`, `activity_position`, `fit_position_sigma`).

## The Holistic Model Assessment Score (HMAS)

HMAS is the weighted sum of seven components in [0, 1] (`wxfidelity.composite.hmas`). Spectral components use U500
anomalies on degrees 1–200.

| Component | Weight | Definition |
|---|---|---|
| SFI, spectral fidelity | 0.15 | max(0, 1 − ½ ⟨\|log₁₀ R(ℓ)\|⟩ over ℓ = 1–200) |
| SII, spectral information | 0.15 | max(0, 1 − \|1 − FI_band\|), FI_band = Σ C / Σ E_a over ℓ = 1–200 (the debiased forecast information 1 − IE/SDAV) |
| ℓ_eff, effective resolution | 0.10 | last degree before R first falls below 0.5, / 300, capped at 1 (the first crossing, so spectral excess at high degree cannot inflate it); the informative resolution is the same from FI |
| τ_d, error-doubling time | 0.10 | ln 2 / slope of a log-linear fit of global Z500 RMSE over 24–120 h (lead 0 excluded), / 48 h, capped at 1 |
| EES, extreme-event skill | 0.15 | tail information FI_tail = 1 − α of 2 m temperature at day 5, warm and cold tails averaged (the day-5 value at every HMAS day) |
| PCS, physical consistency | 0.15 | mean over the divergence ratio, the geostrophic residual (at the HMAS day) and the thermal-wind residual (the snapshot at the HMAS day: 72, 120 or 360 h) of 1 − min(1, R_i / 2R_i,ERA5): ERA5 scores 0.5, more balanced forecasts score higher |
| ASI, autoregressive stability | 0.20 | max(0, 1 − \|γ\| T / ln 2), γ the slope of log KE(500 hPa) against lead over 6–360 h (lead 0 excluded), T the window length; with a shorter forecast in the cohort, every forecast's ASI uses the window they all reach (recorded as `asi_window_h` in `model_tables.json`) |

* **Companion PCS** (closeness to ERA5): 1 − min(1, \|ln(R_i / R_i,ERA5)\|); HMAS with it is reported as HMAS_c.
* **HMAS-6** keeps the original submission's six components and weights (SFI 0.20, ℓ_eff 0.15, τ_d 0.15, EES 0.15,
  PCS 0.15, ASI 0.20) with the corrected definitions, for continuity.
* **Weight sensitivity**: five schemes (`SCHEMES7`): default; equal (1/7 each); accuracy (SII 0.25, τ_d 0.25, ASI 0.15,
  SFI/EES/PCS 0.10, ℓ_eff 0.05); extremes (EES 0.35, SII 0.15, ASI 0.15, SFI/τ_d/PCS 0.10, ℓ_eff 0.05); stability
  (ASI 0.35, PCS 0.20, SFI/SII/τ_d/EES 0.10, ℓ_eff 0.05). Concordance of the rankings: Kendall's W.
* No component is renormalised: a missing component makes HMAS undefined.
* The thermal-wind term uses the snapshot of the HMAS day (`composite.thermal_wind_at_hmas_day = true`, the paper's
  setting); `thermal_wind_snapshot_h` (120) is used where a day has no snapshot, or at every day when the setting is
  false.

### What HMAS rewards (`wxfidelity.composite.reference`)

Every component compares a forecast, as a single realisation, with ERA5, so HMAS measures realism, not forecast value.
`wxfidelity theory` writes three reference forecasts to `aggregate_b/hmas_reference.json` and
`figures_a/table_hmas_reference_day{d}.csv`:

| Reference | Components fixed by the theory | HMAS at day 5 in the paper |
|---|---|---|
| Ideal sampler (one calibrated draw) | SFI = 1, ℓ_eff = 1, SII = SII(P̂), PCS = 0.5, ASI = ERA5's own | 0.81 (0.79–0.83) |
| Conditional mean (the best point estimate at every lead) | SFI = SFI(P̂), SII = SII(P̂), ℓ_eff from P̂ < ½, ASI of the predicted energy curve | 0.47 (0.39–0.52) |
| ERA5 scored as a forecast | SFI = SII = ℓ_eff = EES = 1, PCS = 0.5, ASI = its own (0.89) | 0.80–0.90 (τ_d undefined) |

Components the theory does not fix (τ_d, EES, and PCS of the conditional mean) are set to the cohort median; the
range is for the cohort's minimum and maximum. With a shorter forecast in the cohort, the two reference ASI values use
the cohort's common window (`asi_window_h`). SFI(P̂) takes the logarithm of P̂ (clipped to [10⁻⁶, 0.999]), so the
conditional-mean row needs a P̂ that is well estimated where it is small: with few members or start dates P̂ scatters
around zero at unpredictable degrees and SFI(P̂) is biased low (Tutorial 1 shows this on the demo at day 15; the
paper's values at days 5 and 10 do not depend on the clip). The same file gives the ranking under alternative
definitions:

* `no_tau_d`: τ_d dropped and the other weights renormalised (τ_d measures error growth relative to the day-1 error,
  so it rises with that error: r = +0.86 with the day-1 Z500 RMSE in the paper);
* `pcs_close`: the companion PCS;
* `energy_envelope`: ASI replaced by a score that is 1 while the kinetic energy stays between the curve predicted
  for a conditional mean and ERA5's, and falls by the largest log-departure outside it over ln 2;
* `all`: the three together.

It also gives the Fisher-z and leave-one-out versions of the SFI–PCS correlation, and the RMSE-rank / HMAS-rank
correlation without the forecasts whose energy falls towards the regression floor (ASI below 0.5).

## Balance (`wxfidelity.scores.balance`)

At 500 hPa between 30° and 60° latitude (both hemispheres), centred differences, each residual relative to ERA5 at the
same valid time:

* geostrophic residual R_geo = ⟨\|f k × v − ∇Φ\|²⟩ / (⟨\|f v\|²⟩ + ⟨\|∇Φ\|²⟩) (with the sign convention under which an
  exactly geostrophic wind gives 0)
* divergence ratio ⟨δ²⟩ / ⟨ζ²⟩
* thermal-wind residual: the 500–850 hPa shear against the gradient of the layer-mean temperature, from snapshots at 72,
  120 and 360 h. The paper's numbers use the layer-mean **temperature T** (the default,
  `numerics.thermal_wind_temperature = "T"`); `"Tv"` uses the layer-mean virtual temperature instead.
* hydrostatic residual (reported, not used in PCS: below 10⁻⁶ for every field on these levels)

## Grid-point skill (`wxfidelity.scores.gridpoint`)

RMSE, bias and uncentred ACC (against the climatology) in four latitude bands (global, 20–90° N, 20° S–20° N, 90–20° S);
the Bonavita & Geer (2026) decomposition (FI, IE, NE, SDAF, SDAV, ACC, STDE); the lead at which NH-extratropical ACC
falls to 0.6.

## Extremes and tail calibration (`wxfidelity.stages.events`, `wxfidelity.stages.beta`)

Standardised anomalies z = ±(T − μ)/σ against the trend-aware 1990–2023 reference (`wxfidelity prepare reference`); land
points (≥ 50 % land) of 21 fixed regions (`wxfidelity/data/regions.json`):

* FI_tail = ⟨z_f z_a⟩ / ⟨z_a²⟩ on the observed tail z_a ≥ 2; α = 1 − FI_tail (the through-origin slope of the error on
  the observed exceedance); the binned α from 0.5σ bins of z_a between 0.75 and 3.75σ
* β_tail = ⟨z_f z_a⟩ / ⟨z_f²⟩ on the **forecast-selected** tail z_f ≥ 2: 1 = reliable, 1 for a conditional mean, P for
  an ideal sampler
* 10 m wind: the same ratios on the regional ERA5 99th-percentile set, formed from the wind speed itself (not a
  standardised anomaly), so α is the relative shortfall of forecast speed and β_tail the ratio of observed to forecast
  speed; rain: daily totals against CMORPH (60° S–60° N), fractions
  skill score at 1, 5, 11 and 21 cells and frequency bias at 50 and 100 mm; out-of-record exceedances of the local
  1990–2023 record

**Out-of-record temperatures, matched** (`wxfidelity.stages.record` → `events_c/`, `wxfidelity.aggregate.record` →
`aggregate_b/record_tables.json`). Where ERA5 is beyond the local record every imperfect forecast falls short,
because those points are selected on the observed outcome. That alone says nothing about extrapolation. The test is
a matched comparison: the error z_f − z_a at the points beyond the record against the error at points that are
equally anomalous (the same z_a in bins of 0.25σ, the same region and lead) but within the record.

| Quantity | Meaning |
|---|---|
| `error_record`, `error_matched` | mean z_f − z_a beyond the record, and within it with the record points' distribution of z_a |
| `penalty` | their difference: 0 for a forecast that regresses to the mean and nothing more; negative for an additional shortfall beyond the record |
| `forecast_record_ratio`, `hit_rate` | how often the forecast itself is beyond the record relative to ERA5, and the share of the ERA5 record area it reaches |
| `classes`, `ai_minus_nwp` | the mean penalty of the point-estimate, distributional and all AI forecasts and of the physics-based forecast, and their difference |

The comparison points can be matched within each land region (`region`, the headline), within each region and start
date (`region_date`) or over all land (`land`); a cell that lies in two regions is counted once. Finer matching gives
smaller penalties, and no matching removes a difference in local predictability between the two sets of points.

**Which record.** By default the record is the reference's (1990–2023). A model has seen only the years it was
trained on, so give each model its training years in the registry (`training_period = [first, last]`) and build the
local records of those periods with `wxfidelity prepare reference records --periods 1979-2015,1979-2023,...` (it reads
ERA5 2 m temperature for the years of the periods, on the days the start dates need). `wxfidelity record` then also
writes the statistics for every period, and the table gains:

| Key | Meaning |
|---|---|
| `training` | each model beyond the record of its own training period (`tables`), a physics-based forecast at the same records (`control`), the class means and the paired difference AI − NWP |
| `recent` | per contrast (early, late) of the registry's `[record] contrasts`: the points beyond the record of `early` but within that of `late`, so the record was set in the years between. Models trained only to the end of `early` have not seen such values there (`unseen`), models trained to the end of `late` have (`seen`). `beyond_both` repeats it for points neither class has seen, which measures the difference between the classes themselves; `across_models` is an exact permutation test with the models as units |

Class means and differences give the penalty for the matching within regions and within regions and dates, in
kelvin, and as the mean over the daily leads (`*_lead_mean`: value, lower and upper end).

A physics-based forecast has no training range, so a penalty that AI forecasts share with it is not a failure to
extrapolate. It is a fair control only if it is verified like the AI forecasts: a forecast that starts from another
analysis carries that analysis's difference from ERA5 into every tail statistic. 90 % intervals are from the block
jackknife over the start dates. `wxfidelity record` reads the 2 m temperature of member m000 of every forecast (it needs
the forecast files, not only the cohort's diagnostics).

## Shared error (`wxfidelity.stages.consensus`, `wxfidelity.aggregate.consensus`)

From Gram matrices G_ij = ⟨e_i e_j⟩ of the daily errors (summed over dates):
ECR = ⟨\|ē\|²⟩ / (⟨\|ē\|²⟩ + M⁻¹ Σ_m ⟨\|e_m − ē\|²⟩), ICC = (M·ECR − 1)/(M − 1), and the mean pairwise uncentred error
correlation r_ij = G_ij / √(G_ii G_jj) by pair class (point–point, point–distributional, distributional–distributional,
AI–GFS, AI–AI and the within-model reference m000–m001); the same per degree from error cross-spectra.

**Shared error as energy** (`wxfidelity.aggregate.shared_error` → `aggregate_b/shared_error.json`). A correlation
divides the error two forecasts share by their total error, so a member's sampling noise lowers it: two perfect
conditional means have error correlation 1, a conditional mean and a member 1/√2, two members ½, although all three
pairs share exactly the unpredictable error U. With e_i = (h_i − μ) + ξ_i − ε:

| Quantity | Value | Estimated by |
|---|---|---|
| error energy of a forecast | U + \|h_i − μ\|² + \|ξ_i\|² | G_ii |
| error shared by two models | U + ⟨h_i − μ, h_j − μ⟩ | G_ij |
| error shared by two members of one model | U + \|h_i − μ\|² | G_ii′ |

so classes are compared on covariances (`cov_<class>`, with jackknife intervals for their ratios), and each
forecast's error energy is split (`per_forecast`) into the part shared with the other AI models (its mean G_ij with
them), the model's own systematic error (for a stochastic model G_ii′ minus the shared part; otherwise the rest of
G_ii) and, for members, the noise G_ii − G_ii′. `combo_bound` is the error energy of the best fixed-weight combination
of the AI forecasts (in sample and cross-validated over date blocks), an upper bound on U.

## Ensembles (`wxfidelity.stages.ensemble`, `wxfidelity.aggregate.ensemble`)

Ensemble-mean RMSE for 2, 5 and 10 members, fair CRPS (Ferro 2013), spread/error ratio with the (M + 1)/M correction,
rank-histogram flatness, and per degree the member information, member and ensemble-mean activity and P̂.

**Ensemble means as forecasts** (`wxfidelity.stages.ensmean`, `wxfidelity.aggregate.ensmean` →
`aggregate_b/ensemble_mean_tables.json`). A registry forecast named `<model>mean<M>` (for example `fcn3mean10`, added
with `[[registry.add]]`, `objective = "point"`) is the mean of the members m000 … m(M−1) of the distributional model
`<model>`. `wxfidelity ensemble-mean` reads the members once per start date and writes the records of an ordinary
forecast for the mean, so every table, HMAS and the report card include it. The mean of M members of a sampler estimates
the conditional mean, the optimum of a point-estimate objective, so this changes what is estimated while the network and
its weights stay fixed:

| Quantity of the mean of M members | Prediction |
|---|---|
| activity R_M(ℓ) | P̂(ℓ) + (R₁(ℓ) − P̂(ℓ)) / M: the members' common signal plus 1/M of their noise (R₁: the member's own ratio) |
| information FI, SII | unchanged (the cross-spectrum with ERA5 is linear in the forecast) |
| kinetic energy KE_M / KE_a | KE₁/KE_a − (1 − 1/M) N/KE_a with N the kinetic energy of the member noise; for a calibrated sampler 1 − (1 − 1/M)(1 − P̄) KE′/KE_a |
| balance, HMAS | towards the point-estimate values: a smaller divergence ratio, a lower HMAS |

The table puts member m000, each mean and the predictions side by side on the same start dates. Start dates on which
the model has fewer than M members get no mean of that size; because several table steps need every forecast on every
start date, give such a model a results folder with only its dates. In the cohort-level tables (class means,
attribution) a mean counts as a point-estimate forecast, so keep the experiment in a results folder of its own.

## Tropical cyclones (`wxfidelity.stages.events`, `wxfidelity.cyclones`)

Depth retention (1010 − p_min,f)/(1010 − p_min,ERA5) of IBTrACS storms present at the start (first-pass tracker); genesis
detection, stitching and matching as in [GENESIS_PROTOCOL.md](GENESIS_PROTOCOL.md), with five sensitivity settings.

## Feasibility and attribution

* Spectral Feasibility Score (`wxfidelity.sfs`): SFS = ⅓ [SFI(R_L) + SII(P̂) + I(τ)/I(1 day)], I(τ) = −½ Σ_{ℓ=1}^{200}
  ln(1 − P̂(ℓ, τ)), with R_L = P̂ for a point-estimate objective and 1 for a distributional one; the Pareto front over the
  seven HMAS components and the probability of being non-dominated under perturbation.
* Attribution (`wxfidelity.attribution`): η² = SS_between / SS_total for the training objective (2 groups) and the architecture
  family (4 groups) across the 13 AI models, with 20 000-permutation p-values. Also, for every diagnostic:
  * the chance level of η², (k − 1)/(n − 1) for k groups among n models (0.08 and 0.25 in the paper), and the adjusted
    share ε² = 1 − (1 − η²)(n − 1)/(n − k), which is zero on average when a grouping carries no information;
  * the exact p-value of the objective from every way of choosing the distributional models (1287 in the paper);
  * each grouping tested with the other held fixed: the additional share it explains in an additive model, with exact
    p-values from permuting its labels within the groups of the other (36 and 10 080 arrangements in the paper);
  * Holm-adjusted p-values over the fourteen diagnostics of the paper's attribution table.

## Tests of the theory without a fitted parameter (`wxfidelity.theory_tests`)

`wxfidelity theory` writes `aggregate_b/theory_tests.json` (it needs at least one ensemble in the cohort):

| Block | Prediction | Compared with |
|---|---|---|
| `energy` | a conditional mean keeps KE_f/KE_a = 1 − (1 − P̄) KE′/KE_a (P̄ from member agreement, KE′ the anomaly energy) | each forecast's kinetic-energy ratio to ERA5; also the ASI of the predicted curve and of ERA5 itself |
| `members` | a member of an ideal sampler has R = 1, FI = P̂, ρ² = P̂²; a conditional mean has ρ² = P̂ | energy-weighted band values of every forecast |
| `averaging` | the mean of M calibrated members has √((1 + 1/M)/2) of a member's RMSE; MSE_M = A + S/M with A = S | fitted A/S and the measured ratios |
| `p_hat` | for a calibrated ensemble member skill equals member agreement; FI²/P̂ ≤ P | skill/agreement per band, and for Z500 the unpredictable energy against two upper bounds with their 90 % intervals: the best combination of the forecasts, and the average of the ensemble means (no member noise). Both checks bound P from below; nothing bounds it from above |
| `information` | the SFS information term counting each degree once (the paper) or each of its 2ℓ + 1 orders | both, for three values of the clip |

## Uncertainty (`wxfidelity.stats`)

Every interval over start dates is a delete-one-block jackknife over the dates in time order (blocks of 3), θ̂ ± t·SE_jack
with t the 0.95 quantile of Student's t on (blocks − 1) degrees of freedom (`wxfidelity.stats.t95`; 1.833 for the
paper's ten blocks, stored as `jackknife_quantile` in `model_tables.json`), for means (`wxfidelity.stats.mean_ci90`) and
for ratio statistics (`wxfidelity.stats.jackknife_ci90`) alike; all intervals are 90 %. With ten blocks a percentile
moving-block bootstrap covers about 80–85 % for a nominal 90 %, so it is not used for intervals.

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

