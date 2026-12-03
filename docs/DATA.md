# Input data

Everything the stages read, where the settings point to it, and the file layout expected. All fields are on the 0.25°
equiangular grid, 1440 longitudes from 0° E, latitudes 90° N → 90° S (721 rows); forecasts stored south to north or
with 720 rows (no south-pole row) are accepted and normalised. Leads are hours from the start, 0–360 h every 6 h, and
must be identical in a forecast and in its ERA5 files.

## Public sources

| Data | Source | Used for |
|---|---|---|
| ERA5 reanalysis | Copernicus Climate Data Store, or the public ARCO-ERA5 store (`gs://gcp-public-data-arco-era5`) | verification, references |
| WeatherBench 2 climatology, 1990–2019, 6-hourly | WeatherBench 2 (public) | anomalies (ACC, spectra), climatological-mean KE |
| IBTrACS v04r01 (`ibtracs.since1980.list.v04r01.csv`) | NOAA NCEI | cyclones |
| CMORPH v1.0 ADJ daily 0.25° | NOAA NCEI (`wxfidelity prepare cmorph`) | rainfall |
| ERA5 2 m temperature 1990–2023, hourly | ARCO-ERA5 (`wxfidelity prepare reference`) | trend-aware T2M reference |
| Natural Earth 5.1.2, Liberation Sans 2.1.5 | `wxfidelity prepare natural-earth`, `wxfidelity prepare fonts` | figures |
| GFS forecasts | NOAA Open Data Dissemination | NWP baseline |
| AI model checkpoints | public (see the paper's model table) | the forecasts |

## Forecasts (`[forecasts]`)

One netCDF file per forecast member, at `{url}/{template}` with `template = "{model}/{model}_{init}_{member}.nc"`
(`init` as `YYYYMMDDTHHMMSSZ`, `member` as `m000`, `m001`, ...; per-model locations with `forecasts.overrides`).
`url` may be a local folder or an fsspec URL such as `s3://<bucket>/<prefix>` (the `[remote]` extra).

| Name | Shape | Content |
|---|---|---|
| `lead_hours` | (lead,) | 0, 6, ..., 360 (a shorter forecast: 0, 6, ..., its last lead) |
| `latitude`, `longitude` | (721,), (1440,) | degrees |
| `z500` | (lead, lat, lon) | geopotential height at 500 hPa, m |
| `t2m`, `t850` | (lead, lat, lon) | K |
| `u500`, `v500`, `u10m`, `v10m` | (lead, lat, lon) | m s⁻¹ |
| `q700` | (lead, lat, lon) | specific humidity, kg kg⁻¹ |
| `msl` | (lead, lat, lon) | Pa |
| group `physical_balance_snapshots` | | `lead_hours` = 72, 120, 360 and `u850`, `v850`, `z850` (m), `t500`, `t600`, `t700`, `q500`, `q600`, `q850` at those leads |
| group `precipitation` (optional) | | `tp06` (m per 6 h, (lead, lat, lon)), `available` (lead,), `forecast_period_bounds` (lead, 2) |
| attributes (optional) | | `prediction_object`; `inference_provenance_json` (JSON with `seed`) |

The paper's forecasts were produced with Earth2Studio 0.12.1rc0; producing forecasts is outside this package.

### Converting your forecasts (`wxfidelity convert`, the `[convert]` extra)

`wxfidelity convert SOURCE... --model NAME` writes these files from anything xarray reads. Check the result with
`wxfidelity validate NAME`.

**Sources:** zarr stores (format 2 or 3, local or remote), netCDF files, and GRIB files read with cfgrib, such as
GFS or IFS with one file per lead.

**Recognised without options:**

| Layout | Names | Dimensions |
|---|---|---|
| Earth2Studio | channel variables `z500`, `t850`, `u10m`, `msl`, `tp06`, ... (or the values of a `variable` / `channel` dimension) | (ensemble,) time, lead_time, lat, lon |
| WeatherBench 2 / ECMWF | `geopotential`, `temperature`, `u_component_of_wind`, `v_component_of_wind`, `specific_humidity` on `level`; `2m_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `mean_sea_level_pressure`, `total_precipitation_6hr` | time, prediction_timedelta, level, latitude, longitude |
| GRIB (cfgrib) | `gh` or `z`, `t`, `u`, `v`, `q` on isobaricInhPa; `t2m`, `u10`, `v10`, `prmsl` (GFS) or `msl` (IFS); `tp` | time, step, isobaricInhPa, number |

**Anything else:** `--map TARGET=NAME[@LEVEL]`, e.g. `--map z500=hgt@500 t2m=tas`, or a TOML file with a `[map]`
table (`--map-file`). Levels are in hPa; levels stored in Pa are recognised.

**What it normalises** (recorded in the file's `conversion_json` attribute):

| Change | When |
|---|---|
| geopotential (m² s⁻²) → height (÷ 9.80665) | from the units, or from the magnitude when there are none |
| hPa → Pa, °C → K, g/kg → kg/kg, mm → m | from the units or the magnitude |
| latitudes south → north are flipped | always |
| longitudes −180…180 are rolled to 0…359.75 | always (IFS open data) |
| ensemble members become `m000`, `m001`, ... | `--members N` keeps the first N |
| balance snapshots taken from the pressure levels at 72/120/360 h | when every snapshot level is present |

**Precipitation:**

| Source name | Taken as |
|---|---|
| `tp06`, `total_precipitation_6hr` | 6-hour totals |
| `tp` | needs `--tp accumulated` (since the start, e.g. IFS) or `--tp interval` |

**Shorter forecasts** (e.g. 7 or 10 days) are converted with a note of what they cannot have. Their leads must be the
first leads of the ERA5 files without gaps (0, 6, 12, ... h).

**Refused, with the reason:**
- a grid other than 0.25° (regrid first, e.g. xesmf or CDO `remapbil`);
- leads with gaps or another step;
- a missing required variable.

`--allow-short` writes leads with gaps anyway, for checking a conversion only; the stages refuse them.

**Other options:** `--dry-run` shows the mapping, units, grid changes and the files without writing; `--json` prints
the same as one document.

**Checked with:** Earth2Studio- and WeatherBench-2-style zarr of the demo (identical after conversion), real GFS and
IFS open-data GRIB (every field identical to the GRIB values, including IFS's longitude roll and its accumulated
precipitation).

## ERA5 per start date (`[era5]`)

`wxfidelity prepare era5 --inits ...` builds the three per-start-date files from the public ARCO-ERA5 raw daily files
(the sources recorded in the paper's files; the rebuilt balance file of 2024-01-10 is identical to the paper's; the
verification and cyclone-surface files use the same reader), and `wxfidelity prepare climatology --inits ...` fills the
climatology files for those start dates' days of year from WeatherBench 2.

| Setting | File | Content |
|---|---|---|
| `verification` | `era5_verif_{init}.nc` | `lead_hours`, `latitude`, `longitude`, `z500`, `t2m`, `u500`, `v500`, `t850`, `q700` at the forecast's valid times (same units as the forecasts) |
| `tc_surface` | `era5_tc_{init}.nc` | `lead_hours`, `msl`, `u10m`, `v10m` |
| `balance` | `era5_balance_{init}.nc` | `lead_hours` (72, 120, 360), the nine balance snapshot variables (`u850`, `v850`, `z850`, `t500`, `t600`, `t700`, `q500`, `q600`, `q850`) and `sp` |
| `climatology` | `{var}.nc` for z500, t2m, u500, v500, t850, q700 | variable `{var}` of shape (hour = 0, 6, 12, 18; dayofyear = 1..366; 721; 1440), WeatherBench 2 convention (`dayofyear` is the ordinal day of the valid date) |

## Reference folder (`paths.reference`)

| File or folder | Made by | Used by |
|---|---|---|
| `era5_static.nc` (`lsm`, 721 × 1440, `latitude` from 90°) | `wxfidelity prepare static` (ERA5 land-sea mask) | extremes, maps, cyclone genesis, screening |
| `t2m_reference/d{doy:03d}_h{HH}.npz` (`a`, `b`, `centre_year`, `sigma`, `tmin`, `tmax`) | `wxfidelity prepare reference` | extremes, tail calibration, maps, screening |
| `t2m_moments/` | `wxfidelity prepare reference moments` | the reference step |
| `t2m_records/d{doy:03d}_h{HH}.npz` (`periods`, `tmin`, `tmax`) | `wxfidelity prepare reference records --periods ...` | optional: local records over other periods of years (e.g. the models' training periods) for `wxfidelity record` |
| `ibtracs.csv` | IBTrACS since-1980 CSV (two header rows) | cyclones, date selection |
| `cmorph/cmorph_YYYYMMDD.nc` | `wxfidelity prepare cmorph` | rainfall, screening |
| `regions.json` (optional) | the packaged `wxfidelity/data/regions.json` is used otherwise | extremes |

## Results from earlier runs

`wxfidelity tables` and `wxfidelity figures` need only the per-file records (and `wxfidelity figures` only the tables),
so anyone with the deposited reduced diagnostics of the paper can rebuild every table and figure without the forecasts:
point `paths.results` at a folder that contains `run_a/`, `events_a/`, `events_b/`, `ensemble_a/`, `consensus_a/`,
`genesis_a/tracks/` and `maps_a/` (see [OUTPUTS.md](OUTPUTS.md)).

## Source data of the paper's figures

The numbers drawn in every figure of the paper are deposited on Zenodo, https://doi.org/10.5281/zenodo.24800127, as one
comma-separated table per figure of the main text and of the Supplementary Information, with a read-me that lists the
columns of every table. Each table has the rows and values of the table that `wxfidelity figures` writes beside that
figure in `<results>/figures_e`. A figure can therefore be redrawn from its table, and a figure rebuilt with
`wxfidelity figures NAME` can be compared with the published one number by number.

The deposit names its tables after the figure numbers of the paper, and the package names them after the figure code:

| In the deposit, `Source_Data_....csv` | `wxfidelity figures` name | In `figures_e/` |
|---|---|---|
| `Figure_1` | `fig3_skill` | `main_fig3_skill.csv` |
| `Figure_2` | `fig1_activity_information` | `main_fig1_activity_information_day5.csv` |
| `Figure_3` | `fig2_ratio_information` | `main_fig2_ratio_information_u500_day5.csv` |
| `Figure_4` | `fig5_balance` | `main_fig5_balance_day5.csv` |
| `Figure_5` | `fig4_energy` | `main_fig4_energy.csv` |
| `Figure_6` | `fig6_consensus` | `main_fig6_consensus_z500.csv` |
| `Figure_7` | `fig7_tails` | `main_fig7_tails.csv` |
| `Figure_8` | `fig9_hmas` | `main_fig9_hmas_day5.csv` |
| `Figure_9` | `fig8_triptych` | `main_fig8_triptych.csv` |
| `Supplementary_Figure_S1` | `supp_s2_regional_z500` | `supp_s2_regional_rmse_z500.csv` |
| `Supplementary_Figure_S2` | `supp_s9_t2m` | `supp_s9_rmse_t2m_vs_gfs.csv` |
| `Supplementary_Figure_S3` | `supp_s10_t850` | `supp_s10_rmse_t850_vs_gfs.csv` |
| `Supplementary_Figure_S4` | `supp_s11_rmse_all` | `supp_s11_rmse_nine_variables.csv` |
| `Supplementary_Figure_S5` | `supp_s12_regional_t` | `supp_s12_regional_rmse_t2m_t850.csv` |
| `Supplementary_Figure_S6` | `supp_s17_ensembles` | `supp_s17_ensembles.csv` |
| `Supplementary_Figure_S7` | `supp_s1_ratio_information_z500` | `supp_s1_ratio_information_z500_day5.csv` |
| `Supplementary_Figure_S8` | `supp_ceiling` | `supp_ceiling.csv` |
| `Supplementary_Figure_S9` | `supp_s20_theory_tests` | `supp_s20_theory_tests.csv` |
| `Supplementary_Figure_S10` | `supp_tc` | `supp_tc.csv` |
| `Supplementary_Figure_S11` | `supp_s3_hmas_corr` | `supp_s3_hmas_correlation.csv` |
| `Supplementary_Figure_S12` | `supp_s4_balance_leads` | `supp_s4_balance_leads.csv` |
| `Supplementary_Figure_S13` | `supp_s18_ke_spectra` | `supp_s18_ke_spectra.csv` |
| `Supplementary_Figure_S14` | `supp_s21_ensemble_means` | `supp_s21_ensemble_means.csv` |
| `Supplementary_Figure_S15` | `supp_s5_consensus_t` | `supp_s5_consensus_t850_t2m.csv` |
| `Supplementary_Figure_S16` | `supp_s19_consensus_dates` | `supp_s19_consensus_dates.csv` |
| `Supplementary_Figure_S17` | `supp_s22_record_matched` | `supp_s22_record_matched.csv` |
| `Supplementary_Figure_S18` | `supp_rain_wind` | `supp_rain_wind.csv` |
| `Supplementary_Figure_S19` | `supp_s16_maps` | `supp_s16_extreme_maps.csv` |
| `Supplementary_Figure_S20a` | `supp_s6_events` | `supp_s6a_events_alpha.csv` |
| `Supplementary_Figure_S20b` | `supp_s6_events` | `supp_s6b_events_tail_fidelity.csv` |
| `Supplementary_Figure_S21` | `supp_s7_hmas_days` | `supp_s7_hmas_days3_15.csv` |
| `Supplementary_Figure_S22` | `supp_s8_weights` | `supp_s8_hmas_weights.csv` |

Main Figures 3 and 6 and Supplementary Figures S7, S8, S9, S13 and S14 have a second table in the deposit
(`Source_Data_...._curves.csv`) with every spherical-harmonic degree of their curves, of which the first table lists
selected degrees.

The deposit holds the numbers that are drawn. To rebuild the figures with `wxfidelity figures`, the results folder of
the previous section is needed.
