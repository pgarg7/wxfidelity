# Tutorial 2 — evaluate a new model against a cohort

`hmas evaluate MODEL` adds one forecast to an existing cohort and reruns everything that depends on it. On the demo,
the new model is `mymodel`; against the paper, the cohort is its 14 forecasts. Script:
[examples/02_evaluate_new_model.py](../../examples/02_evaluate_new_model.py) (after Tutorial 1).

## 1. Write the forecasts

One netCDF file per start date and member, `{model}_{init}_{member}.nc`. The layout is in
[docs/DATA.md](../DATA.md):

- **Grid:** 0.25° (721 × 1440, north to south).
- **Leads:** 0–360 h, 6-hourly (daily leads also work).
- **Variables:** z500, t850, u500, v500, q700, t2m, msl, u10m, v10m, plus tp6 for rain if you have it.
- **Balance snapshots:** the layer fields of the balance diagnostics, at 72, 120 and 360 h.

Model names use letters and digits only.

## 2. Add the model to the registry

In `hmas.toml` (the demo's `hmas_mymodel.toml` does exactly this):

```toml
[[registry.add]]
name = "mymodel"
label = "My model"
objective = "point"          # point | distributional | nwp
architecture = "transformer" # for the attribution families: graph | transformer | spherical | latent
color = "#7b3fbf"
marker = "D"
```

The entry is appended to the registry you use: the paper's by default, or `[registry] file = ...`. The model then
appears in every table and figure in registry order.

## 3. Run

```bash
hmas --config hmas_demo/hmas_mymodel.toml evaluate mymodel
```

This runs four steps:

1. **The model's own diagnostics.** These are the per-forecast stages for this model only: spectra and skill,
   extremes, tail calibration, the ensemble scores (if it is a distributional model with ≥ 2 members) and cyclone
   detection.
2. **Shared error.** The error correlations need every forecast's raw fields at once, so this step runs only if all
   of them are in the forecast store (true for the demo). Otherwise the cohort's stored shared-error tables are kept,
   and the report card says so.
3. **Every table, with the model included.** This covers HMAS and ranks, Q, the SFS ceilings and Pareto front, and
   the genesis scores. The objective-versus-architecture attribution is *not* recomputed, so the cohort's stays as
   published.
4. **The report card.** This is Tutorial 3.

`--no-stages` skips step 1 when the model's diagnostics already exist.

On the demo, `mymodel` lands where the theory puts it: between the conditional mean and the sampler.

```
forecast      SFI    SII      Q   (day 5)
condmean    0.645  0.712   0.01
mymodel     0.830  0.712   0.27
gfs         0.937  0.714   0.67
sampler     0.986  0.714   1.04
HMAS day  5: 1. sampler 0.832, 2. gfs 0.787, 3. mymodel 0.633, 4. condmean 0.540
```

The report card (`<results>/reports/mymodel/report.md`) shows the trade-off behind that rank. Keeping half of the
unpredictable part gives `mymodel` more realistic activity than the conditional mean (SFI 0.830, Q 0.27) at the same
information (SII 0.712). Its weakest component is the effective resolution, because R falls below 0.5 at degree 78.

## Against the paper's 14 forecasts

1. **Download the deposited diagnostics.** These are the paper's reduced diagnostics (the per-file records of step 1
   for the 14 forecasts; see the paper's data availability statement). Point `[paths] results` at them; `hmas tables`
   then rebuilds every table of the paper.
2. **Build the ERA5 inputs of the paper's 30 start dates.** The start dates are in the packaged registry. Download
   size: about 7 GB of public ERA5 per start date for the verification and cyclone files.

   ```bash
   hmas prepare era5                       # all 30 start dates
   hmas prepare static
   hmas prepare climatology
   ```

3. **Add your model and run `hmas evaluate`.** Do this as above, with your forecasts for the 30 start dates. Shared
   error is then not recomputed (the paper's raw forecasts are about 3 TB), and the report card shows the cohort's
   stored values.
