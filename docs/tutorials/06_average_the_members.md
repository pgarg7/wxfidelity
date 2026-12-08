# Tutorial 6 — average the members; look beyond the record

Two tests that read the forecast fields themselves, so they need the forecast files and not only a cohort's
diagnostics. Script: [examples/06_average_the_members.py](../../examples/06_average_the_members.py) (run Tutorial 1
first; about 3 minutes with a GPU).

## 1. The mean of an ensemble's members, scored as a forecast

The paper's claim is that the training objective, not the architecture, sets a forecast's activity, balance and
energy. Comparing different models can only suggest this. An ensemble allows a direct test: the mean of M members of
a sampler estimates the conditional mean, which is what a point-estimate objective asks for. Averaging therefore
changes the objective while the network and its weights stay the same.

Name the mean in the registry and run the stage:

```toml
[[registry.add]]
name = "samplermean2"          # <distributional model>mean<M>: the mean of members m000 .. m(M-1)
label = "Sampler, mean of 2"
objective = "point"
```

```bash
wxfidelity --config DIR/means/wxfidelity.toml ensemble-mean  # reads the members once per start date, averages, analyses
wxfidelity --config DIR/means/wxfidelity.toml tables         # every table with the mean included
```

`wxfidelity ensemble-mean` writes the records of an ordinary forecast (`run_a`, `events_a`, `events_b`) for the mean; no
forecast file is written. `aggregate_b/ensemble_mean_tables.json` then holds the member, the mean and the predicted
values side by side. On the demo the sampler has two members, and the answers are known:

```
Day 5, U500 anomalies: the sampler's member, the mean of its two members, and the conditional mean
                               member  mean of 2  predicted  condmean
activity position Q              1.04       0.54       0.50      0.00
SFI                             0.986      0.908      0.908     0.645
SII (information)               0.714      0.714      0.714     0.712
kinetic energy / ERA5           1.009      0.866      0.867     0.714
HMAS                            0.832      0.696
```

- **Activity** falls as predicted: the mean keeps the members' common signal and half of their noise,
  R_M = P̂ + (R₁ − P̂)/M, so it sits halfway between the sampler (Q = 1) and the conditional mean (Q = 0).
- **Information** does not change. Averaging removes noise; it adds nothing about the atmosphere.
- **Energy** falls by half of what the conditional mean loses, and **HMAS** falls with activity, energy and balance.

With ten members (the paper's ensembles) the mean is close to the conditional mean: a network that draws realistic
members gives, once averaged, the smooth, over-balanced, energy-poor forecast of a point-estimate model.

Notes:

- A start date on which the model has fewer than M members gets no mean of that size.
- In the cohort-level tables a mean counts as a point-estimate forecast, so the example uses a results folder of its
  own (`DIR/means`), as Tutorial 5 does.
- `--workers N` sets the processes that read the members (remote stores: `[forecasts] url = "s3://..."`).

## 2. Beyond the record

Where ERA5 exceeds the local record of 2 m temperature, forecasts fall short. This is often read as a failure to
extrapolate beyond the training data. It need not be: those points are selected on what happened, so any imperfect
forecast is too mild there, as it is at every large observed anomaly (the tail attenuation α).

`wxfidelity record` makes the comparison that separates the two. For member m000 of each forecast it takes the error at
the points beyond the record and the error at points that are equally anomalous (the same standardised anomaly of ERA5,
in bins of 0.25σ, at the same lead and in the same region or over all land) but within the record:

```bash
wxfidelity --config DIR/means/wxfidelity.toml record
wxfidelity --config DIR/means/wxfidelity.toml aggregate record   # aggregate_b/record_tables.json (also part of tables)
```

```
Warm records, days 3-10: error where ERA5 is beyond the record and at equally anomalous points within it (sigma)
  condmean  beyond -0.23, within -0.25, difference +0.03; at day 10 the forecast is beyond the record 0.63 times as often as ERA5
  sampler   beyond -0.24, within -0.25, difference +0.01; at day 10 the forecast is beyond the record 0.99 times as often as ERA5
  gfs       beyond -0.23, within -0.26, difference +0.03; at day 10 the forecast is beyond the record 0.74 times as often as ERA5
```

- **Every forecast is too mild beyond the record**, the perfect sampler included.
- **None is worse there than within the record** (the difference is zero within the noise of three start dates): the
  demo's forecasts regress to the mean and nothing more. A forecast that could not leave its training range would
  show a negative difference.
- **How often the forecast itself is beyond the record** follows its activity: the sampler as often as ERA5, the
  conditional mean less often.

On real forecasts, compare the difference of an AI model with that of a physics-based forecast, which has no training
range (`classes` and `ai_minus_nwp` in the table). The demo's records lie 2 to 3.5σ from the mean in 15° blocks, so
that some places are beyond the record and others, equally anomalous, are not.
