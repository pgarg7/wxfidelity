"""Evaluate a new forecast against a cohort: the demo's ``mymodel`` against condmean, sampler and gfs.

    python examples/02_evaluate_new_model.py [DIR]       # run 01_demo_end_to_end.py first (same DIR)

``mymodel`` is a point-estimate model that keeps half of an independent draw of the unpredictable part, so its activity
sits between the conditional mean and the sampler: R = P + (1 - P)/4 per degree, FI = P, hence Q = 0.25.

To evaluate your own model the steps are the same:
  1. write its forecasts in the format of docs/DATA.md where [forecasts] points, for the cohort's start dates;
  2. add it to the registry in wxfidelity.toml (the demo's wxfidelity_mymodel.toml does exactly this):

         [[registry.add]]
         name = "mymodel"            # letters and digits; files are {name}_{init}_{member}.nc
         label = "My model"
         objective = "point"         # point | distributional | nwp
         architecture = "transformer"
         color = "#7b3fbf"
         marker = "D"

  3. ``wxfidelity --config wxfidelity.toml evaluate mymodel``: the stages for that model only, every table with it
     included, and its report card (examples/03_report_card.py). Against the paper's cohort, point [paths] results at
     the paper's deposited reduced diagnostics and build the ERA5 inputs of the 30 start dates with
     ``wxfidelity prepare era5``.
"""
import sys
from pathlib import Path

from wxfidelity import load_config
from wxfidelity.evaluate import evaluate
from wxfidelity.io.results import read_json

root = Path(sys.argv[1] if len(sys.argv) > 1 else "wxfidelity_demo")
cfg = load_config(root / "wxfidelity_mymodel.toml")   # the demo cohort plus [[registry.add]] mymodel
print("cohort:", cfg.registry.forecasts)

result = evaluate(cfg, "mymodel")                      # stages for mymodel, then the tables, then the report card
assert result["failures"] == 0

A = cfg.layout.aggregate_a
T = read_json(A / "model_tables.json"); j = T["meta"]["days"].index(5); T = T["tables"]
Q = read_json(A / "activity_rank.json")["Q"]
print(f"\n{'forecast':10s} {'SFI':>6s} {'SII':>6s} {'Q':>6s}   (day 5)")
for m in ("condmean", "mymodel", "gfs", "sampler"):
    t = T[f"{m}/m000"]
    print(f"{m:10s} {t['SFI_u500'][j]:6.3f} {t['SII_u500'][j]:6.3f} {Q[f'{m}/m000']['u500']['Q_band'][j]:6.2f}")
q = Q["mymodel/m000"]["u500"]["Q_band"][j]
assert 0.1 < q < 0.45, f"Q of mymodel should be near 0.25, got {q:.2f}"
assert T["condmean/m000"]["SFI_u500"][j] < T["mymodel/m000"]["SFI_u500"][j] < T["sampler/m000"]["SFI_u500"][j]

H = read_json(A / "hmas_tables.json")
for d in ("3", "5", "15"):
    print(f"HMAS day {d:>2s}: " + ", ".join(f"{r['rank7']}. {r['model']} {r['HMAS7']:.3f}" for r in H[d]["rows"]))
print(f"\nreport card: {result['report']}")
