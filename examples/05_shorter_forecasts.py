"""Evaluate a forecast shorter than 15 days: a 10-day copy of the demo's ``mymodel`` against the cohort.

    python examples/05_shorter_forecasts.py [DIR]        # run 01 and 02 first (same DIR); ~2 minutes with a GPU

Many AI models run 7 or 10 days. wxfidelity scores such a forecast at every day it reaches:

- **Later days** are "not available" and have no rank.
- **HMAS** needs at least 120 h, because of the 24-120 h error-doubling fit, the day-5 extremes and the 120 h
  thermal-wind balance.
- **Stability (ASI)** is computed for the whole cohort over the window every forecast reaches, so the ranking stays
  fair (docs/METRICS.md, "Shorter forecasts").

``shortmodel`` is ``mymodel`` cut at 240 h, so the known answers are:

- identical scores up to day 10, and none at day 15;
- the same HMAS as ``mymodel`` at days 3 and 5, and no HMAS (no rank) at day 15;
- the cohort's ASI computed over 24-240 h (the demo's leads are daily).

The run uses a results folder of its own (DIR/shorter): the common ASI window changes the whole cohort's ASI, so it
must not overwrite the demo's results. The command-line steps are:

    wxfidelity demo export DIR --model mymodel --out DIR/shorter/shortmodel.zarr --max-lead 240
    wxfidelity --config DIR/shorter/wxfidelity.toml convert DIR/shorter/shortmodel.zarr --model shortmodel
    wxfidelity --config DIR/shorter/wxfidelity.toml validate shortmodel
    wxfidelity --config DIR/shorter/wxfidelity.toml evaluate shortmodel
"""
import shutil
import sys
from pathlib import Path

import numpy as np

from wxfidelity import demo, load_config
from wxfidelity.convert import convert, open_sources
from wxfidelity.evaluate import evaluate
from wxfidelity.io.results import read_json
from wxfidelity.report import collect
from wxfidelity.validate import validate

root = Path(sys.argv[1] if len(sys.argv) > 1 else "wxfidelity_demo").resolve()
work = root / "shorter"
if not (root / "results" / "run_a" / "per_file").is_dir() or not list((root / "results" / "run_a" / "per_file").glob("mymodel_*")):
    sys.exit(f"run examples/01_demo_end_to_end.py and 02_evaluate_new_model.py on {root} first")

# 1. settings of the shorter-forecast cohort: the demo's inputs and forecasts, its own results folder, and the 10-day
#    copy's files in a folder of its own (a per-model forecast location)
work.mkdir(exist_ok=True)
(work / "wxfidelity.toml").write_text(f"""# examples/05_shorter_forecasts.py: the demo cohort plus mymodel (15 days) and shortmodel (10 days)
[paths]
results = "{work / 'results'}"
reference = "{root / 'ref'}"
era5 = "{root / 'era5'}"

[forecasts]
url = "{root / 'forecasts'}"
overrides = {{shortmodel = {{url = "{work / 'forecasts'}"}}}}

[numerics]
device = "{load_config(root / 'wxfidelity.toml').numerics.device}"
bootstrap_resamples = 400

[registry]
file = "{root / 'registry.toml'}"

[[registry.add]]
name = "mymodel"
label = "My model"
objective = "point"
architecture = "transformer"
color = "#7b3fbf"
marker = "D"

[[registry.add]]
name = "shortmodel"
label = "My model, 10 days"
objective = "point"
architecture = "transformer"
color = "#c2410c"
marker = "s"
""")
cfg = load_config(work / "wxfidelity.toml")

# 2. the cohort's per-forecast records: reuse the demo's (the stand-in for downloaded diagnostics); the tables are rebuilt
if not (work / "results" / "run_a").exists():
    shutil.copytree(root / "results", work / "results", ignore=shutil.ignore_patterns("reports", "aggregate_a", "aggregate_b"))

# 3. the model output: mymodel cut at 240 h, as an Earth2Studio-style zarr store, converted to wxfidelity files
store = work / "shortmodel.zarr"
if not store.exists():
    demo.export_zarr(root, "mymodel", store, layout="earth2studio", max_lead=240)
r = convert(cfg, "shortmodel", open_sources([str(store)]))           # existing files are kept (overwrite=True redoes them)
print("convert:", next(w for w in r["warnings"] if "end at" in w))
v = validate(cfg, "shortmodel")
assert v["ok"], v["findings"]
print("validate:", next(f["message"] for f in v["findings"] if "end at" in f["message"]))

# 4. evaluate: the stages for shortmodel, every table with it included, its report card
res = evaluate(cfg, "shortmodel")
assert res["failures"] == 0

# 5. the known answers
A = cfg.layout.aggregate_a
MT = read_json(A / "model_tables.json"); days = MT["meta"]["days"]; T = MT["tables"]
assert MT["meta"]["asi_window_h"] == [24.0, 240.0], MT["meta"].get("asi_window_h")
m, s = T["mymodel/m000"], T["shortmodel/m000"]
upto = [j for j, d in enumerate(days) if 24 * d <= 240]
for k in ("SFI_u500", "SII_u500", "l_eff_u500", "rmse_z500_global", "KE_ratio_era5"):
    assert np.allclose(np.array(m[k])[upto], np.array(s[k])[upto], rtol=1e-12, atol=1e-12), k
    assert np.isnan(s[k][days.index(15)]), k
assert abs(m["ASI"] - s["ASI"]) < 1e-12
cards = {k: collect(cfg, k)["hmas"] for k in ("mymodel", "shortmodel")}      # report-card HMAS and rank (ties shared)
print(f"\nASI over {MT['meta']['asi_window_h'][0]:g}-{MT['meta']['asi_window_h'][1]:g} h for every forecast (the window they all reach)")
print(f"{'day':>4s} {'mymodel (15 days)':>22s} {'shortmodel (10 days)':>22s}")
for d in ("3", "5", "15"):
    a, b = cards["mymodel"][d], cards["shortmodel"][d]
    cell = lambda x: f"{x['HMAS']:.3f} (rank {x['rank']} of {x['of']})" if x["rank"] is not None else "– (not reached)"
    print(f"{d:>4s} {cell(a):>22s} {cell(b):>22s}")
    if d != "15":
        assert abs(a["HMAS"] - b["HMAS"]) < 1e-12 and a["rank"] == b["rank"]     # the same forecast up to day 10
    else:
        assert b["rank"] is None and np.isnan(b["HMAS"])
report = Path(res["report"])
assert "reaches day 10" in report.read_text()
print(f"\nreport card: {report}")
