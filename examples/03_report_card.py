"""One forecast's report card: every score of the paper for that forecast, placed against the rest of the cohort.

    python examples/03_report_card.py [DIR] [MODEL]      # default ./wxfidelity_demo and mymodel (after examples 01, 02)

Writes <results>/reports/MODEL/report.md (HMAS and rank, the seven components, skill, activity and information,
balance and energy, extremes, ensemble scores, shared error with every other forecast, cyclones, the Pareto position),
report.json (the same numbers) and five figures. It reads only the tables, so it works on any results folder; on the
paper's deposited diagnostics:

    wxfidelity --config paper.toml report fcn3    # or any of the 14 forecasts; --day 3|5|15
"""
import sys
from pathlib import Path

from wxfidelity import load_config
from wxfidelity.report import collect, write_report

root = Path(sys.argv[1] if len(sys.argv) > 1 else "wxfidelity_demo")
model = sys.argv[2] if len(sys.argv) > 2 else "mymodel"
cfg = load_config(root / ("wxfidelity_mymodel.toml" if model == "mymodel" else "wxfidelity.toml"))

path = write_report(cfg, model, day=5)                 # report.md, report.json, components/spectra/skill/... .png
print(path.read_text())

r = collect(cfg, model, day=5)                         # the same numbers as a dictionary
c = r["components"]
print(f"{model}: HMAS {r['hmas']['5']['HMAS']:.3f}, rank {r['hmas']['5']['rank']} of {r['hmas']['5']['of']}; "
      f"weakest component {min(c, key=lambda k: c[k]['value'])}, strongest {max(c, key=lambda k: c[k]['value'])}")
for f in ("components", "spectra", "skill", "energy_balance", "tails"):
    assert (path.parent / f"{f}.png").exists(), f
print(f"figures in {path.parent}")
