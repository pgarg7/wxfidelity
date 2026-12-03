# Instructions for coding agents

`wxfidelity` scores global AI weather forecasts (0.25°, 15 days) against ERA5. It covers:

- spectral activity and information;
- skill, physical balance and energy drift;
- extremes, ensembles and tropical cyclones;
- the Holistic Model Assessment Score (HMAS);
- the Spectral Feasibility Score (SFS).

A **model** is one forecast system. The **cohort** is the set of models and start dates compared; by default it is
the paper's 14 forecasts on 30 start dates. People usually want **Recipe A**: their own model, scored and ranked
against the cohort.

## Rules

1. **Ask before big downloads or long runs.** Show the user the size and time and wait for a yes before any
   download over 5 GB or any run over 2 hours. `wxfidelity doctor --json` and `--dry-run` give both, and mark such steps
   `"needs_confirmation": true`.
2. **Never download the paper's raw forecasts (about 3 TB).** The cohort is compared through its reduced
   diagnostics.
3. **Model names use letters and digits only.** No `_` or `/`, and not `era5` (files are `{model}_{init}_{member}.nc`).
4. **Add models without editing the package.** Use `wxfidelity init --model ...` or a `[[registry.add]]` entry in
   `wxfidelity.toml`; do not edit `src/wxfidelity/data/paper.toml` or the result files by hand.
5. **Read machine output, not text.** Use `--json` and the exit codes: 0 success, 1 problems found (validation errors,
   stage failures, parity differences), 2 usage or settings error. `wxfidelity validate` and `wxfidelity convert --json`
   put a `fix` next to every problem.
6. **When unsure what to do next, run `wxfidelity doctor`.** It lists the exact next commands in order.
7. **Use a separate results folder for non-paper numerics.** Results with `[numerics]` other than the paper's
   (`sht_dtype`, `thermal_wind_temperature`) must not be mixed with the paper's.

## Setup

```bash
conda env create -f environment.yml && conda activate wxfidelity  # the paper's versions; or: pip install -e ".[all]"
wxfidelity doctor                                                 # what is installed, what exists, what is missing
pytest -q                                                         # ~1 minute
```

- **Python:** 3.11 or newer.
- **GPU:** a CUDA GPU is strongly recommended (`--device cpu` works, about 10× slower).
- **Extras:** `stages` (the analysis), `prepare` (inputs from public data), `convert` (xarray/zarr/GRIB input),
  `figures`.

## Recipe A — evaluate the user's model

**Ask the user:**
- where the model output is (zarr store, netCDF or GRIB files);
- the model's name;
- point-estimate (one deterministic run per start date) or distributional (an ensemble);
- optionally, its architecture family: `graph`, `transformer`, `spherical` or `latent`.

**What the output must contain:**
- **Grid:** 0.25° global (721 × 1440 or 720 × 1440). There is no regridding here.
- **Leads:** 0–360 h every 6 h for every score. Shorter medium-range forecasts (e.g. 7 or 10 days) also work: they
  must start at 0 h without gaps (exactly: the first leads of the ERA5 files, which `wxfidelity prepare era5` writes
  every 6 h; the demo's are daily). Scores at days they do not reach are "not available". HMAS needs at least 120 h. ASI
  is then computed for the whole cohort over the window every forecast reaches, so tell the user it differs from the
  paper's 6–360 h ASI. Worked example: `examples/05_shorter_forecasts.py` (docs/tutorials/05_shorter_forecasts.md).
- **Start dates:** the cohort's (the paper's 30 are listed in `src/wxfidelity/data/paper.toml`; `wxfidelity doctor` says which have files).
- **Variables:** z500, t850, u500, v500, q700, t2m, msl, u10m, v10m.
- **For the balance score:** u, v, z at 850 hPa; t at 500/600/700 hPa; q at 500/600/850 hPa.
- **Optional:** 6-hourly precipitation.

### Steps

1. **Write the settings.**

   ```bash
   wxfidelity init --dir WORK --model NAME --objective point --architecture transformer \
             --forecasts WORK/forecasts --results WORK/results --data WORK/data
   ```

   Every later command takes `--config WORK/wxfidelity.toml`: give it explicitly, run from `WORK`, or
   `export WXFIDELITY_CONFIG=WORK/wxfidelity.toml`. The commands below leave it out for brevity; `wxfidelity doctor`
   prints its next steps with it.

   | Option | Meaning |
   |---|---|
   | `--data` | the folder holding `ref/` (climatology, land-sea mask, T2M reference, IBTrACS) and `era5/`; `wxfidelity prepare` writes there |
   | `--forecasts` | where `wxfidelity convert` writes the model's files; give it explicitly when `--data` is shared or read-only |
   | `--results` | where every stage, table and report is written |
   | `--registry FILE` | compare against your own cohort instead of the paper's (models and start dates in a registry TOML, like `src/wxfidelity/data/paper.toml` or the demo's `registry.toml`) |

2. **Get the cohort's diagnostics.** These are the cohort's per-forecast records; for the paper's cohort, its reduced
   diagnostics. The DOI of their Zenodo record is in README.md and CITATION.cff once published; if it is not there,
   ask the user. The record 10.5281/zenodo.24800127 that README.md names is a different deposit: it holds the numbers
   drawn in the paper's figures (`docs/DATA.md`, "Source data of the paper's figures"), not these per-forecast records.
   - **Copy them** into `[paths] results`, so that `run_a/`, `events_a/`, ... sit directly in it:
     `mkdir -p RESULTS && cp -r DOWNLOAD/. RESULTS/` (the `/.` copies the contents, also into an existing folder). Copy
     rather than point at the download, because the evaluation writes there.
   - **For your own cohort** (`--registry`), the diagnostics are the cohort's stage records: run `wxfidelity run` once
     on the cohort's forecasts (Recipe B shows it on the demo), then add your model with `wxfidelity evaluate`.
   - **Leftover records do no harm:** records of models that are not in the registry are ignored.
   - `wxfidelity doctor` reports what is still missing.

3. **Convert the model output.** Read the dry run's mapping, units and warnings first; the warnings say what will be
   missing.

   ```bash
   wxfidelity convert SOURCE --model NAME --dry-run
   wxfidelity convert SOURCE --model NAME
   ```

   If a field is not recognised, name it with `--map TARGET=NAME[@LEVEL]`, e.g. `--map z500=hgt@500`.

4. **Check the converted files.**

   ```bash
   wxfidelity validate NAME --json
   ```

   Fix every `"severity": "error"`; each has a `fix` field. Re-run until `"ok": true`.

5. **Build the inputs.** Run `wxfidelity doctor --json` and take its `next_steps`, which are `wxfidelity prepare era5 |
   static | climatology | reference | ibtracs`. For the paper's 30 start dates this is about 260 GB of public ERA5 data
   plus about 50 GB for the climatology and the temperature reference: ask first (rule 1).

6. **Preview.**

   ```bash
   wxfidelity evaluate NAME --dry-run --json
   ```

   It shows the stages to run, any missing inputs and the time. `"ready": true` means everything is in place.

7. **Run.**

   ```bash
   wxfidelity evaluate NAME --json
   ```

   This runs the stages for this model, rebuilds every table with it included, and writes its report card.

8. **Report back.** Read `<results>/reports/NAME/report.md` (also `report.json`; `--json` gives `hmas`, `components`,
   `strongest`, `weakest`, `Q`, `extremes` and `cyclones` directly) and give the user:
   - HMAS and rank at days 3, 5 and 15;
   - the strongest and weakest components at day 5 (the report's "Strongest relative to the cohort" line: farthest
     above and below the cohort median; `wxfidelity report NAME --day 3|15` for other days);
   - activity Q (0 = conditional mean, 1 = ideal sampler);
   - the extremes and cyclone lines.

   The figures are in the same folder. Sections that say "not available" (shared error without the cohort's raw
   forecasts, rain without precipitation) are expected, not errors.

## Recipe B — the demo (a smoke test, or to learn the tools)

```bash
wxfidelity demo make DEMO                             # ~3 min, 2 GB: synthetic cohort with known answers
wxfidelity --config DEMO/wxfidelity.toml run          # ~6 min on a GPU
wxfidelity --config DEMO/wxfidelity_mymodel.toml evaluate mymodel   # the "new model" workflow
python examples/01_demo_end_to_end.py DEMO            # asserts the known answers (also 02-06)
wxfidelity demo export DEMO --model mymodel --out mymodel.zarr --layout weatherbench2   # to practise convert on
```

**Known answers at day 5:**
- Q is about 0 for `condmean`, 0.25 for `mymodel` and 1 for `sampler`;
- SFI rises in that order;
- SII is about equal for all;
- the tests of the theory (`aggregate_b/theory_tests.json`, `shared_error.json`, `hmas_reference.json`) hold: `condmean`
  follows the kinetic-energy curve predicted for a conditional mean, `sampler` has twice its error energy (the second
  half is member noise), and the HMAS components the theory fixes for the two optima match their scores.

The demo's leads are daily; its ERA5 files match, so `convert` and `validate` accept daily leads there (and say so).
Small cohorts (like the demo's three start dates) are fine: the uncertainty intervals shorten their resampling blocks
automatically.

## Recipe C — reproduce the paper's tables and figures

1. Download the paper's reduced diagnostics (as in Recipe A, step 2).
2. Set `[paths] results` to them.
3. Rebuild everything:

   ```bash
   wxfidelity tables && wxfidelity figures
   ```

   `wxfidelity tables` takes about 10 minutes on a CPU.
4. Check the result:

   ```bash
   wxfidelity parity --stored DIR --json
   ```

   This compares the rebuilt tables with the stored ones; `"differ": []` means identical.
5. To check a rebuilt figure against the published one, compare the table written beside it in `figures_e/` with the
   paper's source data (https://doi.org/10.5281/zenodo.24800127). `docs/DATA.md`, "Source data of the paper's figures",
   lists which table belongs to which figure. That record holds the figures' numbers only and does not replace step 1.

## Recipe D — SFS from the user's ensemble

1. Evaluate the ensemble with `objective = "distributional"` and at least 2 members per start date (Recipe A).
2. Run `wxfidelity sfs --ensemble NAME`. This writes `aggregate_a/sfs_feasibility_NAME_u500.json` and a figure in
   `figures_e/`.
3. Without wxfidelity forecast files, from arrays: use `wxfidelity.sfs.predictable_fraction` and
   `wxfidelity.sfs.feasibility` (`docs/tutorials/04_sfs_your_ensemble.md`).

## Recipe E — tests that read the forecast fields

Both need the forecast files (not only a cohort's diagnostics). Worked example: `examples/06_average_the_members.py`
(docs/tutorials/06_average_the_members.md).

1. **The mean of an ensemble's members as a forecast.** Add `[[registry.add]] name = "<model>mean<M>"`,
   `objective = "point"` (the mean of members m000 … m(M−1) of the distributional model `<model>`), then run
   `wxfidelity ensemble-mean` and `wxfidelity tables`. `aggregate_b/ensemble_mean_tables.json` puts the member, the mean
   and the predicted values side by side. Use a results folder of its own: cohort-level tables count the mean as a
   point-estimate forecast.
2. **Beyond the record.** `wxfidelity record`, then `wxfidelity aggregate record`. `aggregate_b/record_tables.json`
   gives, per forecast, the error where ERA5 is beyond the local record, the error at equally anomalous points within
   it, and their difference (`penalty`; 0 means no additional shortfall beyond the record). To test each model beyond
   the record of the years it was trained on, give it `training_period = [first, last]` in the registry and run
   `wxfidelity prepare reference records --periods FIRST-LAST,...` before `wxfidelity record` (about 0.1 GB of public
   ERA5 data per calendar day read and 6 MB of disk per day of year and period; `--dry-run` gives both; ask first, rule
   1). The table then has `training` and `recent` as well (docs/METRICS.md).

## How to tell it worked

| Step | Success |
|---|---|
| `wxfidelity validate NAME --json` | `"ok": true`, exit 0 |
| `wxfidelity convert ... --json` | `"ok": true`; `written` lists the files; read `warnings` |
| `wxfidelity doctor --json` | `"ready": true` (exit 0): every input, file and setting exists, so the remaining `next_steps` are runs; `"complete": true`: nothing left to do; `"ready": false` (exit 1): make the listed inputs first |
| `wxfidelity evaluate NAME --json` | exit 0, `"failures": 0`, `report` is a path; `hmas` has HMAS and rank per day |
| stage failures | `<results>/logs/<stage>/errors.log`; finished outputs are skipped on a rerun (`--overwrite` redoes them) |

## Costs (per start date unless stated)

| Item | Download | Disk | Time |
|---|---|---|---|
| ERA5 inputs (`prepare era5`) | 8.7 GB | 1.5 GB | ~3 min at 50 MB/s |
| climatology (`prepare climatology`) | ~1.5 GB | ~0.5 GB | ~1 min |
| T2M reference (`prepare reference moments` + `reference`) | ~2 GB | ~0.7 GB | ~1 min |
| one converted forecast file | – | ~1.2 GB | ~10–30 s |
| stages, one forecast file | – | small | ~1–2 min GPU, ~10× that on a CPU (estimate) |
| tables (`wxfidelity tables`), whole cohort | – | small | ~10 min |

## Common problems

| Symptom | Fix |
|---|---|
| `validate`: z500 median ~ 55,000 | geopotential, not height: `convert` divides by 9.80665 (check its `units` note) |
| `validate`/`convert`: "the forecasts end at 240 h" (a warning) | fine: scored at the leads reached; HMAS at day 15 and the day-15 scores are "not available", and the cohort's ASI uses the common window |
| `convert`: grid not 0.25° | regrid to the ERA5 0.25° grid first (e.g. xesmf, CDO `remapbil`), then convert |
| `convert`: cannot find a variable | `--map TARGET=NAME[@LEVEL]`; `convert --dry-run` lists what the sources hold |
| no `physical_balance_snapshots` | add the pressure levels listed above; without them PCS, and so HMAS, are undefined |
| `doctor`: cohort forecasts have neither files nor diagnostics | the paper's reduced diagnostics are not in `[paths] results` (Recipe A, step 2) |
| zarr format 3 store will not open | needs `zarr>=3` (the `convert` extra installs it) |
| exit 2 | settings problem: the message names the key; `wxfidelity config show` prints the settings |

## Where things are

- **Commands:** `src/wxfidelity/cli.py` (`wxfidelity --help`, `wxfidelity COMMAND --help`).
- **Formats and outputs:** `docs/DATA.md` (input formats, conversion), `docs/OUTPUTS.md` (every output file),
  `docs/METRICS.md` (score definitions).
- **Worked examples:** `docs/tutorials/01-06` and `examples/01-06`; they run on the demo and assert the answers.
- **Settings:** defaults in `src/wxfidelity/data/defaults.toml`; the paper's cohort in `src/wxfidelity/data/paper.toml`.
- **Python API:** `wxfidelity.load_config`, `wxfidelity.evaluate.evaluate`, `wxfidelity.report.collect`,
  `wxfidelity.validate.validate`, `wxfidelity.doctor.doctor`, `wxfidelity.convert.convert`.
