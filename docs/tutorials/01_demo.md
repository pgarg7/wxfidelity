# Tutorial 1 — the demo cohort, end to end

The demo is a small synthetic cohort with **known answers**: three start dates of forecasts and ERA5 on the real 0.25°
grid, with every input the stages read (forecast files, the three ERA5 file types, climatology, the T2M reference, a
land-sea mask and a best-track file). It runs every stage and table in about ten minutes on a GPU (longer on a CPU)
and needs about 2 GB of disk. Script: [examples/01_demo_end_to_end.py](../../examples/01_demo_end_to_end.py).

```bash
pip install -e ".[stages,figures]"
wxfidelity demo make ./wxfidelity_demo                     # ~3 minutes; writes forecasts, ERA5, ref and the settings
wxfidelity --config ./wxfidelity_demo/wxfidelity.toml run  # every per-forecast stage, then every table
```

## How the demo is built

Each anomaly field is truth = climatology + μ + ε, drawn by spherical-harmonic synthesis. μ is the predictable part,
with spectrum P(ℓ, τ)·S(ℓ); ε is the rest, (1 − P)·S(ℓ). The predictable fraction P(ℓ, τ) = exp(−(ℓ/L(τ))²), with
L = 200·e^(−τ/4 d) + 12, narrows with lead. The forecasts are:

| Forecast | Objective | Field | Theory (Theorem 1, Corollary 1) |
|---|---|---|---|
| `condmean` | point | μ | R = FI = P: too smooth, fully informative |
| `sampler` | distributional, 2 members | μ + a fresh draw of ε | R = 1, FI = P, P̂ = P |
| `gfs` | NWP | μ + 0.8 × a fresh draw of ε | R = P + 0.64 (1 − P) |
| `mymodel` | point (added in Tutorial 2) | μ + 0.5 × a fresh draw of ε | R = P + 0.25 (1 − P), Q = 0.25 |

Winds are geostrophic from geopotential plus a drawn ageostrophic part, so the balance diagnostics are meaningful.
Seven tropical cyclones on one calendar appear in sea-level pressure, with matching best-track rows. Not in the demo:
rain (it needs 6-hourly precipitation) and the event maps (they need 6-hourly peak-day leads).

## What to look at

`<results>/aggregate_a/model_tables.json` has every per-forecast score; `activity_rank.json` has Q;
`ensemble_tables.json` has the ensemble scores and P̂; `hmas_tables.json` has the HMAS. The example prints:

```
Day 5, U500 anomalies, degrees 1-200
forecast      SFI    SII      Q
condmean    0.645  0.712   0.01
sampler     0.986  0.714   1.04
gfs         0.937  0.714   0.67
day  5: P_hat vs P, mean absolute difference over degrees 1-200: 0.063

HMAS at day 5: sampler 0.832 (rank 1), gfs 0.787 (rank 2), condmean 0.540 (rank 3)
```

These rows show the paper's main point in miniature:

- **Information is the same.** The conditional mean and the sampler carry the same information (equal SII). The
  conditional mean is not *worse* at predicting; it is too smooth.
- **Smoothness shows up as low activity.** That smoothness is the low SFI and Q ≈ 0.
- **The ensemble recovers P.** The sampler's member agreement P̂ matches the P that built the demo, within the noise of
  three dates and two members.

Every HMAS component then follows. For example, the conditional mean loses kinetic energy with lead, so its
autoregressive stability (ASI) is low, and it is over-balanced.

## The theory, tested on known answers

`wxfidelity run` also writes the tests of the theory that use no fitted parameter (`aggregate_b/theory_tests.json`,
`shared_error.json` and `hmas_reference.json`; definitions in [docs/METRICS.md](../METRICS.md)). On real forecasts
they compare a model with what an optimum of its objective would do. On the demo the forecasts *are* the optima, so
the predictions should hold, and the example asserts that they do:

```
Kinetic energy / ERA5 at days 1, 3, 5, 7, 10, 15
  predicted for a conditional mean: 0.851 0.798 0.715 0.655 0.566 0.476
  condmean, measured:               0.854 0.800 0.714 0.668 0.591 0.470
Squared correlation, day 5, degrees 21-60: condmean 0.785 (theory: P_hat = 0.776), sampler 0.633 (theory: P_hat^2 = 0.623)
Z500 error energy, day 5: condmean 20.0 = shared 19.9 + own 0.0; sampler 38.6 = shared 19.9 + own systematic -0.2 + member noise 18.9
HMAS components fixed by the theory, conditional mean (theory / condmean): SFI 0.64 / 0.65, SII 0.71 / 0.71, l_eff 0.20 / 0.21, ASI 0.06 / 0.10
HMAS components fixed by the theory, ideal sampler (theory / sampler): SFI 1.00 / 0.99, SII 0.71 / 0.71, l_eff 1.00 / 1.00, PCS 0.50 / 0.50, ASI 0.86 / 0.86
```

- **Energy.** The conditional mean loses exactly the unpredictable part of the anomaly kinetic energy, at every lead.
  Falling energy is what a point-estimate objective trained to the lead asks for, not an instability.
- **Correlation.** The conditional mean's squared correlation with the truth is P̂; a member of the sampler has P̂²,
  because it adds its own draw of the unpredictable part.
- **Shared error.** Both forecasts share the same error with every other forecast: the unpredictable part of the
  truth. The sampler's member has twice the error energy, the second half being its own noise. Its error
  *correlations* are therefore lower although it shares exactly as much, which is why `shared_error.json` reports
  covariances.
- **What HMAS rewards.** The components that the theory fixes for an ideal sampler and for the conditional mean are
  the ones the demo's `sampler` and `condmean` score, so HMAS places a perfect sampler first and the best possible
  point estimate last: it measures realism, not forecast value.

The components are compared at day 5. At day 15 only a few per cent of the energy at most degrees is predictable,
which two members on three start dates cannot estimate: P̂ scatters around zero there, and because SFI takes the
logarithm of P̂, the conditional mean's reference SFI falls to 0 while `condmean` scores 0.32. A reference value needs
a P̂ that is well estimated where it is small; the paper's comes from five ensembles on 30 start dates, and its values
at days 5 and 10 do not change when the lower clip of P̂ is varied between 10⁻⁶ and 10⁻³.

## With real data

Replace the demo's settings with your own `wxfidelity.toml`
([examples/wxfidelity.example.toml](../../examples/wxfidelity.example.toml)):

- **Forecasts:** put them in the format of [docs/DATA.md](../DATA.md).
- **ERA5 inputs:** build the files for your start dates from public data:

  ```bash
  wxfidelity prepare era5 --inits 2024-01-10 2024-02-13          # verification, cyclone-surface and balance files
  wxfidelity prepare static                                      # land-sea mask
  wxfidelity prepare climatology --inits 2024-01-10 2024-02-13   # WeatherBench 2 climatology, only the days needed
  wxfidelity prepare reference moments && wxfidelity prepare reference reference   # the trend-aware T2M reference
  ```

`wxfidelity run` then does the rest. The registry ([wxfidelity/data/paper.toml](../../src/wxfidelity/data/paper.toml),
or your own with `[registry] file = ...`) lists the forecasts and start dates.
