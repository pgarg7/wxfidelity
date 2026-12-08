> In this package: `wxfidelity prepare screen-temperature`, `wxfidelity prepare screen-hazards` and `wxfidelity prepare select-dates` (`wxfidelity.prepare`); the trend-aware reference is `wxfidelity prepare reference`. The resulting 30 start dates are the `[cohort] inits` of `wxfidelity/data/paper.toml`.

# Out-of-sample date selection protocol (v1)

Frozen on 2026-10-10, before any 2024–2026 forecast has been run or inspected.
The rules below decide the 30 new initialization dates. They use only
observations (ERA5, IBTrACS, CMORPH), never forecast output.

## Why these dates

Every model in the study finished training in 2023 or earlier. AIFS 1.1
trained to 2022 and used 2023 for validation; AIFS-ENS 1.0 and Aurora 1.5 trained
through 2023. Every other model stops at 2021 or earlier. A start date from
1 January 2024 onward is therefore outside every model's training and
validation data.

## Window

- First start: 2024-01-01 00 UTC.
- Last start: 2026-06-15 00 UTC. Final ERA5 ends 2026-06-30 18 UTC, and every
  forecast needs 360 h of verification.
- Rain events must verify by 2026-05-31, the end of the CMORPH record checked on
  2026-10-10.
- All starts are 00 UTC, as in the original study.

## Composition (30 dates)

| Stratum | Count | Source |
|---|---:|---|
| Tropical cyclones | 8 | IBTrACS v04r01 |
| Heat extremes | 3 | ERA5 2 m temperature |
| Cold extremes | 3 | ERA5 2 m temperature |
| Rain or wind extremes | about 4 | CMORPH ADJ 0.25° daily; ERA5 10 m wind |
| Routine | the remainder, to reach 30 | Calendar rule |

A date may serve more than one stratum (for example a cyclone that also gives
extreme rain). Freed slots go to routine dates. Seasons (DJF, MAM, JJA, SON) are
balanced at 8/7/8/7, as in the original.

## Rules

1. **Cyclones.** Use IBTrACS storms with a peak of at least 120 kt in the window.
   Choose 8 that cover at least four basins, with no more than three per
   basin. Prefer storms whose life extends at least five days before peak, so
   the start date already contains the storm. Start = 00 UTC on the day
   5 days before peak, rounded down. Record the
   storm's age at the start date (pre-genesis versus existing storm).

2. **Temperature extremes.** Use the trend-aware reference below. Score each
   candidate start date by the largest observed directional exceedance area
   within the 15-day verification window, inside fixed land regions (listed
   in `regions.json`). Rank heat and cold events separately. Take the top three
   of each, with at least 30 days between selected events and no more than two
   per region. Start = 3 days before the observed peak area, so days 1–10 of the
   forecast cover the event.

3. **Rain and wind extremes.** Use daily CMORPH totals of at least 100 mm over
   at least 10,000 km² of land, and ERA5 10 m wind of at least 25 m/s outside
   tropical cyclones. Rank by affected area. Prefer events not already covered
   by cyclone dates. Start = 3 days before the event day.

4. **Spacing.** At least 7 days between any two start dates, to limit
   overlapping verification windows.

5. **Routine dates.** Fill the remaining slots with the 15th of months chosen to
   balance seasons and years, skipping any month already used and keeping the
   7-day spacing.

## Reference climatology for temperature extremes (option 2: trend-aware)

- Data: ERA5 2 m temperature, ARCO public archive, 1990–2023, 00/06/12/18 UTC.
- For each grid point, calendar day and hour, fit a linear trend in year to the
  34 values. Pool them over a centred 15-day window. Sigma is the standard
  deviation of the residuals from that trend, with the fitted parameters'
  degrees of freedom subtracted.
- The expected mean for a given test date is the trend line extended to that
  date.
- The fixed 1990–2019 WeatherBench2 reference is kept as a sensitivity check.
- No sigma floor is applied. Points with sigma below 0.5 K are reported.
- Check before use: on routine dates in 2024–2025, the area beyond ±2σ should be
  close to 2.3% in each tail.

## Outputs

- `out/candidates_*.csv`: every candidate with its ranking score.
- `out/proposed_dates.json`: the 30 dates, the stratum or strata for each, and
  why it was chosen.
- The user approves the list before any inference starts.

## Amendment 1 (2026-10-10, before any 2024–2026 forecast was run)

Routine dates must not repeat a start date already used by the original 30-date
study or its extensions (cyclone, ensemble and GFS cohorts). This keeps the new
set fully separate from the original. It replaced 2024-03-15, which is an
original-study date. Event dates were unaffected. None of them coincide with an
original date.

## Run note (2026-10-10, inference stage)

The same-seed replay check is applied to the five stochastic checkpoints and
to Aurora 1.5 deterministic, as in the reviewer ensemble campaign. The first
AIFS pilot failed it because GPU floating-point arithmetic is not exactly
repeatable (largest difference 0.37 m in Z500 after 6 h). That is not sampling
noise. As in the earlier cyclone campaign, deterministic models are validated by
their full 360-hour pilot and S3 commit, not by seed replay.
