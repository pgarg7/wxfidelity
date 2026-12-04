# Outputs

Everything is written under `paths.results`, in the layout of the paper's analysis, so a folder of stored results can be
used directly. Records are compressed npz files (array keys use `__` for `/`, plus a JSON `meta` entry); writes are
atomic and finished outputs are skipped (`--overwrite` to redo).

| Folder | Written by | Content |
|---|---|---|
| `run_a/per_file/{model}_{init}_{member}.npz` | `wxfidelity stream` | per lead: RMSE, bias, ACC, Bonavita & Geer; spectra `spec/{var}/{Ef,C,Ef_anom,C_anom,E_err}`; `ke500`; `balance/{geostrophy,divergence}`; `balance_snap/{72,120,360}` |
| `run_a/per_file/era5_{init}_m000.npz` | `wxfidelity stream` | ERA5 spectra `spec/{var}/{Ea,Ea_anom}`, KE, balance, `ke500_climmean` |
| `events_a/per_file/`, `events_a/tc/` | `wxfidelity events` | temperature, wind and rain extremes statistics; first-pass cyclone tracks (JSON) |
| `events_b/per_file/` | `wxfidelity beta` | forecast-selected tail statistics |
| `events_c/per_file/` | `wxfidelity record` | out-of-record 2 m temperatures: per z_a bin, the error within and beyond the local record; how often the forecast itself is beyond it; the same for the records of other periods of years when `<reference>/t2m_records/` exists |
| `run_a/`, `events_a/`, `events_b/` records named `{model}mean{M}_{init}_m000` | `wxfidelity ensemble-mean` | the mean of the first M members of a stochastic model, as the records of an ordinary forecast |
| `ensemble_a/per_group/{model}_{init}.npz` | `wxfidelity ensemble` | ensemble statistics |
| `consensus_a/per_init/consensus_{init}.npz` | `wxfidelity consensus` | error Gram matrices and cross-spectra |
| `genesis_a/tracks/` | `wxfidelity genesis detect` | detected tracks (JSON) |
| `genesis_a/scores_headline/`, `genesis_a/sens_*/`, `genesis_a/sensitivity_*` | `wxfidelity genesis sensitivity --run` | matching CSVs, per-model summary, sensitivity table and checks |
| `genesis_a/era5_reference/` | `wxfidelity genesis score --era5-only` | ERA5's own tracks scored against IBTrACS (the reference hit rate) |
| `maps_a/crops/` | `wxfidelity maps` | T2M crops of the six temperature cases |
| `aggregate_a/*.json` | `wxfidelity aggregate`, `wxfidelity composite`, `wxfidelity sfs` | `model_tables`, `era5_spectra`, `skill_curves_6h`, `event_tables`, `ensemble_tables`, `consensus_tables`, `skill_daily`, `case_tables`, `ke_spectra`, `per_date_tables`, `hmas_tables`, `activity_rank`, `sfs_pareto_day{3,5,10,15}_u500_{monotone,close}`; `sfs_feasibility_{model}_{var}` (`wxfidelity sfs --ensemble`) |
| `aggregate_b/*.json` | `wxfidelity aggregate beta`, `wxfidelity aggregate shared-error`, `wxfidelity aggregate record`, `wxfidelity attribution`, `wxfidelity theory` | `beta_tables`, `shared_error` (shared error as energy, each forecast's error budget, and the shared error of each pair class for every start date on its own), `record_tables` (the matched out-of-record comparison), `attribution`, `theory_tests`, `hmas_reference`, `ensemble_mean_tables` (each ensemble mean beside its member and the predicted values) |
| `figures_a/table_hmas_day{3,5,15}.csv` | `wxfidelity composite` | the HMAS tables of the supplement |
| `figures_a/table_hmas_reference_day{3,5,15}.csv` | `wxfidelity theory` | the reference forecasts and the ranking under alternative definitions |
| `figures_e/` | `wxfidelity figures` | every figure: PDF, 600-dpi PNG, TIFF and the source-data CSV; `sfs_feasibility_{model}_{var}.png` (`wxfidelity sfs --ensemble`) |
| `reports/{model}/` | `wxfidelity report`, `wxfidelity evaluate` | `report.md`, `report.json` and five figures (components, spectra, skill, energy_balance, tails) |
| `screening/` | `wxfidelity prepare screen-* / select-dates` | screening tables and `proposed_dates.json` |
| `logs/{stage}/errors.log` | every stage | failures (the run carries on and reports them) |

Order of the steps: the stages (any order) → `wxfidelity aggregate` → `wxfidelity composite` → `wxfidelity attribution`
and `wxfidelity sfs` → `wxfidelity theory` → `wxfidelity genesis sensitivity --run` → `wxfidelity figures`. `wxfidelity
tables` runs everything from `aggregate` to the genesis sensitivity in that order. `wxfidelity theory` needs an ensemble
in the cohort and writes nothing otherwise.

## Checking against stored results

`wxfidelity parity --stored DIR` compares every JSON and CSV table under `DIR` with the one in the results folder
(structure and every number; `--rtol` for a tolerance). Rebuilt from the paper's stored per-file records, every table is
byte-identical to the one written by the paper's own analysis scripts, and the values of Supplementary Tables S1–S4, S10
and S12–S14 are reproduced exactly.
