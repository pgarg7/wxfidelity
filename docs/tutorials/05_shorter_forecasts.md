# Tutorial 5 — forecasts shorter than 15 days

Many AI weather models run 7 or 10 days. wxfidelity scores such a forecast at every day it reaches and compares it
fairly with 15-day forecasts. Script: [examples/05_shorter_forecasts.py](../../examples/05_shorter_forecasts.py) (after
Tutorials 1 and 2, on the same demo folder; about 5 minutes with a GPU).

## What changes for a shorter forecast

| Quantity | Rule |
|---|---|
| Scores at days it reaches (skill, spectra, balance, extremes, ensemble, shared error) | computed as usual |
| Scores at later days | "not available" (NaN in the tables, "–" in the report card), with no rank |
| HMAS | needs at least 120 h, because of the 24–120 h error-doubling fit, the day-5 extremes and the 120 h thermal-wind balance; then defined at the HMAS days the forecast reaches |
| Stability, ASI | computed for **every** forecast of the cohort over the window they all reach, so a 10-day forecast is not flattered by its shorter window; the report card says so, because ASI then differs from the paper's 6–360 h ASI |
| Genesis | storms that form up to 24 h before the forecast ends |

The forecast must start at 0 h and use the same steps as the ERA5 files without gaps: 0, 6, 12, ... h, or daily on
the demo. With only 15-day forecasts all of this reduces to the paper's definitions (docs/METRICS.md, "Shorter
forecasts").

## The example

`shortmodel` is the demo's `mymodel` cut at 240 h, so its answers are known in advance. The command-line steps are:

```bash
wxfidelity demo export wxfidelity_demo --model mymodel --out wxfidelity_demo/shorter/shortmodel.zarr --max-lead 240
wxfidelity --config wxfidelity_demo/shorter/wxfidelity.toml convert wxfidelity_demo/shorter/shortmodel.zarr \
           --model shortmodel
wxfidelity --config wxfidelity_demo/shorter/wxfidelity.toml validate shortmodel
wxfidelity --config wxfidelity_demo/shorter/wxfidelity.toml evaluate shortmodel
```

The example writes `wxfidelity_demo/shorter/wxfidelity.toml` itself:

- **Cohort:** the demo cohort plus `mymodel` (15 days) and `shortmodel`.
- **Forecast location:** `shortmodel`'s files go to their own folder (a per-model forecast location,
  `[forecasts] overrides`).
- **Results folder of its own:** the common ASI window changes the whole cohort's ASI, so these results must not
  overwrite the demo's.

The cohort's per-forecast records are copied from the demo's results, the way you would copy downloaded diagnostics.

`convert` and `validate` both say what the shorter forecast cannot have:

```
the forecasts end at 240 h, not 360 h: no scores at day 15; the stability score (ASI) of the whole cohort is computed
over its leads up to 240 h, the window every forecast reaches
```

The result:

```
ASI over 24-240 h for every forecast (the window they all reach)
 day      mymodel (15 days)   shortmodel (10 days)
   3    0.712 (rank 3 of 5)    0.712 (rank 3 of 5)
   5    0.680 (rank 3 of 5)    0.680 (rank 3 of 5)
  15    0.599 (rank 3 of 4)        – (not reached)
```

The two forecasts are the same up to day 10, so they get the same HMAS and share a rank at days 3 and 5. At day 15
only the full-length forecasts are ranked.

Their HMAS here (0.712 at day 3) is higher than `mymodel`'s in Tutorial 2 (0.665 at day 3 there, in a cohort of four),
for two reasons:

- the cohort's ASI now covers 24–240 h instead of 24–360 h;
- the cohort itself is different.

That is why the report card of every forecast in such a cohort names the ASI window:

```
ASI is computed over 24-240 h for every forecast, the window they all reach (a shorter forecast is in the cohort),
so it differs from a 6-360 h ASI.
```

## With your own model

- **Convert:** convert the model's output as in Tutorial 2. A 7- or 10-day run is accepted; `wxfidelity convert` and
  `wxfidelity validate` warn about what it cannot have.
- **Against the paper's 30 start dates:** the ERA5 files from `wxfidelity prepare era5` are 6-hourly to 360 h, so the
  model must write 0, 6, 12, ... h up to its last lead.
- **Comparing with the paper:** a shorter forecast changes the cohort's ASI (and so every HMAS) from the paper's
  published values. Report it as "HMAS with ASI over 6–N h".
