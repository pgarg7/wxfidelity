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
| CMORPH v1.0 ADJ daily 0.25° | NOAA NCEI (`hmas prepare cmorph`) | rainfall |
| ERA5 2 m temperature 1990–2023, hourly | ARCO-ERA5 (`hmas prepare reference`) | trend-aware T2M reference |
| Natural Earth 5.1.2, Liberation Sans 2.1.5 | `hmas prepare natural-earth`, `hmas prepare fonts` | figures |
| GFS forecasts | NOAA Open Data Dissemination | NWP baseline |
| AI model checkpoints | public (see the paper's model table) | the forecasts |

## Forecasts (`[forecasts]`)

One netCDF file per forecast member, at `{url}/{template}` with `template = "{model}/{model}_{init}_{member}.nc"`
(`init` as `YYYYMMDDTHHMMSSZ`, `member` as `m000`, `m001`, ...; per-model locations with `forecasts.overrides`).
`url` may be a local folder or an fsspec URL such as `s3://<bucket>/<prefix>` (the `[remote]` extra).

| Name | Shape | Content |
|---|---|---|
| `lead_hours` | (lead,) | 0, 6, ..., 360 |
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

## ERA5 per start date (`[era5]`)

`hmas prepare era5 --inits ...` builds the three per-start-date files from the public ARCO-ERA5 raw daily files (the
sources recorded in the paper's files; the rebuilt balance file of 2024-01-10 is identical to the paper's; the
verification and cyclone-surface files use the same reader), and
`hmas prepare climatology --inits ...` fills the climatology files for those start dates' days of year from WeatherBench 2.

| Setting | File | Content |
|---|---|---|
| `verification` | `era5_verif_{init}.nc` | `lead_hours`, `latitude`, `longitude`, `z500`, `t2m`, `u500`, `v500`, `t850`, `q700` at the forecast's valid times (same units as the forecasts) |
| `tc_surface` | `era5_tc_{init}.nc` | `lead_hours`, `msl`, `u10m`, `v10m` |
| `balance` | `era5_balance_{init}.nc` | `lead_hours` (72, 120, 360), the nine balance snapshot variables (`u850`, `v850`, `z850`, `t500`, `t600`, `t700`, `q500`, `q600`, `q850`) and `sp` |
| `climatology` | `{var}.nc` for z500, t2m, u500, v500, t850, q700 | variable `{var}` of shape (hour = 0, 6, 12, 18; dayofyear = 1..366; 721; 1440), WeatherBench 2 convention (`dayofyear` is the ordinal day of the valid date) |

## Reference folder (`paths.reference`)

| File or folder | Made by | Used by |
|---|---|---|
| `era5_static.nc` (`lsm`, 721 × 1440, `latitude` from 90°) | `hmas prepare static` (ERA5 land-sea mask) | extremes, maps, cyclone genesis, screening |
| `t2m_reference/d{doy:03d}_h{HH}.npz` (`a`, `b`, `centre_year`, `sigma`, `tmin`, `tmax`) | `hmas prepare reference` | extremes, tail calibration, maps, screening |
| `t2m_moments/` | `hmas prepare reference moments` | the reference step |
| `ibtracs.csv` | IBTrACS since-1980 CSV (two header rows) | cyclones, date selection |
| `cmorph/cmorph_YYYYMMDD.nc` | `hmas prepare cmorph` | rainfall, screening |
| `regions.json` (optional) | the packaged `hmas/data/regions.json` is used otherwise | extremes |

## Results from earlier runs

`hmas tables` and `hmas figures` need only the per-file records (and `hmas figures` only the tables), so anyone with
the deposited reduced diagnostics of the paper can rebuild every table and figure without the forecasts: point
`paths.results` at a folder that contains `run_a/`, `events_a/`, `events_b/`, `ensemble_a/`, `consensus_a/`,
`genesis_a/tracks/` and `maps_a/` (see [OUTPUTS.md](OUTPUTS.md)).
