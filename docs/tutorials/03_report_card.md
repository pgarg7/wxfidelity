# Tutorial 3 — a one-model report card

`wxfidelity report MODEL [--day 5]` collects every score of the paper for one forecast and places each against the rest
of the cohort: its value, the cohort median, the best forecast and the rank. It reads only the result tables, so it
works on any results folder: the demo's, one extended with `wxfidelity evaluate`, or the paper's deposited diagnostics.
Script: [examples/03_report_card.py](../../examples/03_report_card.py).

```bash
wxfidelity --config wxfidelity_demo/wxfidelity_mymodel.toml report mymodel
wxfidelity --config paper.toml report fcn3 --day 5 --out ./fcn3_report
```

## Outputs

`<results>/reports/MODEL/` (or `--out`) holds three kinds of file:

| File | Content |
|---|---|
| `report.md` | the report card as a document (below) |
| `report.json` | every number in the report, for your own analysis (`wxfidelity.report.collect` returns the same dictionary) |
| `components.png`, `spectra.png`, `skill.png`, `energy_balance.png`, `tails.png` | the model against the cohort |

## Sections

| Section | What it shows |
|---|---|
| Holistic Model Assessment Score | HMAS and rank at days 3, 5 and 15; HMAS_c (companion PCS); the range over the five weighting schemes; Kendall's W of the cohort's rankings |
| The seven components | SFI, SII, ℓ_eff, τ_d, EES, PCS, ASI against the cohort |
| Skill | global RMSE of Z500, T850 and T2M (and the difference from GFS); the lead at which NH Z500 ACC falls to 0.6 |
| Activity and information | SFI, SII, FI_band, effective and informative resolution, the position-error scale σ, and Q (0 = conditional mean, 1 = ideal sampler) |
| Balance and energy | geostrophic, divergence and thermal-wind residuals relative to ERA5; ASI; kinetic energy relative to ERA5; error-doubling time |
| Extremes | tail information FI_tail and tail calibration β_tail of 2 m temperature (warm and cold, 21 land regions); attenuation α; the 10 m wind tail |
| Ensemble | spread/error, fair CRPS, ensemble-mean RMSE, rank-histogram flatness (models with ≥ 2 members) |
| Shared error | the error correlation of Z500 with every other forecast (needs the shared-error records) |
| Tropical cyclones | genesis hit rate (all and ≥ 64 kt, with ERA5's for reference), false alarms, position and timing errors; depth retention of existing storms |
| Feasibility and Pareto position | whether the model is on the Pareto front of the seven components (and how robustly); ρ² as a fraction of its ceiling P; FI_band against its bound √(PR) |

Ranks are competition ranks: forecasts with equal values share the better rank. For the balance residuals, lower is
ranked better, as in PCS (ERA5 = 1); the companion HMAS_c instead rewards closeness to ERA5.

## Example: FCN3 on the paper's results

From `wxfidelity report fcn3` on the paper's deposited diagnostics (values match `model_tables.json` and
`hmas_tables.json`):

| Day | HMAS | Rank | HMAS_c | Rank_c |
|---|---|---|---|---|
| 3 | 0.825 | 1 of 14 | 0.883 | 1 |
| 5 | 0.807 | 1 of 14 | 0.866 | 1 |
| 15 | 0.709 | 1 of 14 | 0.765 | 1 |

FCN3 has the most realistic activity of the cohort: SFI 0.993, Q = 1.09 and the smallest position-error scale. Its
information is mid-table: SII 0.775, rank 11 of 14. This is the paper's distinction between activity and information.
