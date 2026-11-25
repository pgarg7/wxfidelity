# Tutorial 1 — the demo cohort, end to end

The demo is a small synthetic cohort with **known answers**: three start dates of forecasts and ERA5 on the real 0.25°
grid, with every input the stages read (forecast files, the three ERA5 file types, climatology, the T2M reference, a
land-sea mask and a best-track file). It runs every stage and table in about ten minutes on a GPU (longer on a CPU)
and needs about 2 GB of disk. Script: [examples/01_demo_end_to_end.py](../../examples/01_demo_end_to_end.py).

```bash
pip install -e ".[stages,figures]"
hmas demo make ./hmas_demo                     # ~3 minutes; writes ./hmas_demo/{forecasts,era5,ref,hmas.toml,...}
hmas --config ./hmas_demo/hmas.toml run        # every per-forecast stage, then every table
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

## With real data

Replace the demo's settings with your own `hmas.toml` ([examples/hmas.example.toml](../../examples/hmas.example.toml)):

- **Forecasts:** put them in the format of [docs/DATA.md](../DATA.md).
- **ERA5 inputs:** build the files for your start dates from public data:

  ```bash
  hmas prepare era5 --inits 2024-01-10 2024-02-13      # verification, cyclone-surface and balance files (ARCO-ERA5)
  hmas prepare static                                  # land-sea mask
  hmas prepare climatology --inits 2024-01-10 2024-02-13   # WeatherBench 2 climatology, only the days needed
  hmas prepare reference moments && hmas prepare reference reference   # the trend-aware T2M reference
  ```

`hmas run` then does the rest. The registry ([hmas/data/paper.toml](../../src/hmas/data/paper.toml), or your own with
`[registry] file = ...`) lists the forecasts and start dates.
