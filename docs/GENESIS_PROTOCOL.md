> In this package: detection and tracking are `wxfidelity genesis detect` (`wxfidelity.cyclones.detect`; the protocol's `genesis.py`), matching is `wxfidelity genesis score` (`wxfidelity.cyclones.match`; `genesis_score.py`), and the summaries and sensitivity table are `wxfidelity genesis summary` / `wxfidelity genesis sensitivity --run` (`wxfidelity.cyclones.summary`). The first-pass tracker (`events.py`) is `wxfidelity events` (`wxfidelity.stages.events`).

# Tropical-cyclone detection and genesis protocol (v1)

Frozen 2026-10-22, before any genesis score was computed for any model. Applies identically to every AI model, every ensemble member, GFS and ERA5. Thresholds are taken from published TempestExtremes settings, so they are not tuned on our results.

## Why a second tracker

The first-pass tracker (`events.py`) follows only storms that exist in IBTrACS at forecast start, starting from the observed position. Across the 30 starts, 99 IBTrACS storms form within 10 days of a start (48 reach ≥ 64 kt), including the target storms of three cyclone dates (Djoungou, Kristy, Ragasa). Forecasting whether a storm forms at all, without being told where, needs a detector that uses only the forecast's own fields.

## Inputs

Every 6 h, from lead 0 to 240 h:
- MSLP and 10 m u/v on the 721 × 1440 grid, north to south;
- the land–sea mask from `era5_static.nc`.

GraphCast's south-to-north files are flipped by `core.to_721`. Aurora's missing south-pole row is outside the search band.

## Step 1 — candidate nodes (each 6-hourly field)

Adapted from TempestExtremes DetectNodes (Ullrich et al. 2021, GMD 14, 5023; ERA5 example):
1. **Pressure minimum.** A local MSLP minimum, the lowest point within 6.0° great-circle distance (GCD) (`--mergedist 6.0`).
2. **Closed contour.** MSLP rises by at least 200 Pa everywhere on the 5.5° GCD circle around the centre (`MSL,200.0,5.5,0`). Implemented as: the minimum MSLP on the ring 5.0–5.5° GCD minus the centre value is ≥ 200 Pa.
3. **Latitude band.** Candidate latitude within 50°S–50°N.
4. **Recorded at each node:** centre MSLP, maximum 10 m wind speed within 2° GCD, and land fraction within 1° GCD.

**Departure from the published method:** TempestExtremes also requires an upper-level warm core (Z300 − Z500 thickness). Our archives store neither 300 hPa geopotential nor any field above 500 hPa, so that criterion cannot be applied. Expect more cold-core and subtropical lows to pass Step 1; Step 2's persistence, wind and latitude thresholds remove most of them. The Methods must state this, and false-alarm rates must be read with it in mind. ERA5 run through the same detector is the reference that calibrates this effect.

## Step 2 — tracks (TempestExtremes StitchNodes settings)

- **Linking.** Link nodes in consecutive 6 h fields: nearest neighbour, at most 8.0° GCD per 6 h (`--range 8.0`), with gaps up to 24 h allowed (`--maxgap 24h`).
- **Keep a track only if** (`--threshold`, `--mintime 54h`):
  - it lasts ≥ 54 h;
  - its 10 m wind maximum is ≥ 10 m/s for ≥ 10 nodes;
  - its latitude stays within ±50° for ≥ 10 nodes;
  - it lies over ocean (land fraction < 0.5) for ≥ 10 nodes. The published setting uses surface height ≤ 150 m; we use the land mask because surface geopotential is not archived with every model.
- Tracks shorter than 54 h because the 240 h horizon cuts them off are kept if they meet the counts available. They are flagged `truncated`.

## Step 3 — matching to IBTrACS

- **Observations.** IBTrACS v04r01 (snapshot 2026-10-02), 00/06/12/18 UTC positions. Each storm's genesis is its first record. All track types are used, including PROVISIONAL and US-PROVISIONAL (flagged); the 25 `_spur` rows are excluded. Storms whose first record is more than 6 h before the forecast start are "existing" storms, handled by the first-pass tracker.
- **Genesis events.** IBTrACS storms first recorded between 6 h and 216 h after the start. 216 h leaves ≥ 24 h for a forecast storm to appear by the 240 h horizon.
- **Hit.** A forecast track's first node lies within 500 km of the storm's IBTrACS genesis position and within ±72 h of its genesis time. If several forecast tracks qualify, the closest in space-time is the match, with distance scaled as km + 10 × |Δhours|. Each forecast track matches at most one storm.
- **Miss.** No forecast track matches.
- **False alarm.** A forecast track that does not start within 300 km of a lead-0 node of an existing IBTrACS storm, and matches no genesis event.
- **Per hit, report:** genesis timing error (forecast minus observed, h), genesis position error (km), and the forecast track's minimum MSLP and maximum 10 m wind against IBTrACS lifetime extremes, within the 240 h window.
- **Existing storms.** Also detected and matched by the same rules, starting within 300 km of the lead-0 IBTrACS position. This gives a cross-check against the first-pass tracker.

## Scores

Per model or member, with sample counts:
- hit rate = hits / genesis events;
- false-alarm rate per forecast;
- false-alarm ratio = false alarms / all forecast genesis tracks;
- mean and median timing and position errors for hits.

These are also stratified by observed storm peak intensity (< 64 kt, ≥ 64 kt) and basin. Uncertainty uses a bootstrap over start dates. For ensembles, the genesis probability is the fraction of members with a hit; the Brier score uses the 10-member models only.

ERA5 through the detector, with tracks starting at lead 0 and the analysis valid at each time, is the "perfect-forecast" reference. Its hit rate is the detector's ceiling. Its false alarms are lows that exist in the analysis but not in IBTrACS.

## Sensitivity (reported, not used to choose)

The headline uses the settings above. A sensitivity table reruns the scoring with:
- matching distance 300 km and 800 km;
- time window ±48 h and ±96 h;
- wind threshold 8 m/s and 12 m/s.

Conclusions are stated only if they hold across this table.

## Amendment 1 (2026-10-22, from the ERA5-only test, before any model was scored)

The ERA5 test on the three target dates detected 11 of 13 genesis events (Djoungou, Kristy and 9 others). It missed Ragasa.

**Why Ragasa was missed.** ERA5's track for Ragasa first passes the closed-contour test 30 h after IBTrACS genesis, at 16.2N 133.5E. That is 565 km downstream along the storm's own path, beyond the 500 km matching radius. After that point it lies within 8 km of the best track. The miss arises because IBTrACS records an early disturbance before the 0.25° fields close a 200 Pa contour, not because the storm is absent from ERA5.

**Rule added: track-overlap matching.**
- A forecast track also hits a genesis event if, within the event's first 72 h after its IBTrACS genesis time, at least 3 of its nodes lie within 300 km of the contemporaneous best-track position.
- The position and timing errors of such a hit are measured at the first coincident node, against the best-track position at that time.
- Hits are labelled `match = "genesis"` (original rule) or `match = "overlap"` (new rule), so both can be reported.
- The headline uses either rule. The original-rule-only result is reported as a sensitivity.

This rule follows the forecast's own nodes and uses observed positions only to score them, never to steer detection, so the detector remains observation-blind.
