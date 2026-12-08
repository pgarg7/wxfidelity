"""Two tests that need the forecast fields themselves: average an ensemble's members, and look beyond the record.

    python examples/06_average_the_members.py [DIR]      # run 01 first (same DIR); ~3 minutes with a GPU

1. **What does the objective do, with the network held fixed?** The mean of M members of a sampler estimates the
   conditional mean, the optimum of a point-estimate objective. A forecast named ``<model>mean<M>`` in the registry is
   that mean: ``wxfidelity ensemble-mean`` reads the members, averages them and writes the records of an ordinary
   forecast, so every table and HMAS include it. Here ``samplermean2`` is the mean of the demo sampler's two members.
   Known answers: its activity is the common signal plus half the member noise, R = P + (1 - P)/2, so its activity
   position is Q = 0.5, halfway between the sampler (1) and the conditional mean (0); it carries the same information as
   a member (equal SII); and it has lost half of the kinetic energy that the conditional mean loses.

2. **Does a forecast fall short by more beyond the record?** Where ERA5 exceeds the local record every imperfect
   forecast is too mild, because those points are selected on what happened. ``wxfidelity record`` compares that error
   with the error at points that are just as anomalous but within the record. The demo's forecasts regress to the mean
   and nothing more, so the two errors agree: a shortfall beyond the record, and no additional one. (The demo's records
   lie 2 to 3.5 sigma from the mean, in blocks, so some places are beyond the record and others are not.)

The run uses a results folder of its own (DIR/means). The command-line steps are:

    wxfidelity --config DIR/means/wxfidelity.toml ensemble-mean  # samplermean2 from the sampler's members
    wxfidelity --config DIR/means/wxfidelity.toml record         # out-of-record temperatures, matched
    wxfidelity --config DIR/means/wxfidelity.toml tables
"""
import shutil
import sys
from pathlib import Path

import numpy as np

from wxfidelity import load_config
from wxfidelity.io.results import read_json
from wxfidelity.pipeline import tables
from wxfidelity.stages import ensmean, record

root = Path(sys.argv[1] if len(sys.argv) > 1 else "wxfidelity_demo").resolve()
work = root / "means"
if not (root / "results" / "aggregate_a" / "hmas_tables.json").exists():
    sys.exit(f"run examples/01_demo_end_to_end.py on {root} first")

# 1. settings: the demo's inputs and forecasts, a results folder of its own, and the mean of the sampler's two members
work.mkdir(exist_ok=True)
(work / "wxfidelity.toml").write_text(f"""# examples/06_average_the_members.py: the demo cohort plus the mean of the sampler's two members
[paths]
results = "{work / 'results'}"
reference = "{root / 'ref'}"
era5 = "{root / 'era5'}"

[forecasts]
url = "{root / 'forecasts'}"

[numerics]
device = "{load_config(root / 'wxfidelity.toml').numerics.device}"
bootstrap_block = 1
bootstrap_resamples = 400
attribution_permutations = 2000

[registry]
file = "{root / 'registry.toml'}"

[[registry.add]]
name = "samplermean2"
label = "Sampler, mean of 2"
objective = "point"
architecture = "transformer"
color = "#0f766e"
marker = "P"
""")
cfg = load_config(work / "wxfidelity.toml")
if not (work / "results" / "run_a").exists():          # the cohort's per-forecast records: reuse the demo's
    shutil.copytree(root / "results", work / "results", ignore=shutil.ignore_patterns("reports", "aggregate_a", "aggregate_b"))
inits = list(cfg.registry.inits)

# 2. the two stages that read the forecast fields, then every table
assert ensmean.run(cfg, inits, workers=1) == 0         # workers: processes that read the members (1: in this process)
assert record.run(cfg, inits, models=["condmean", "sampler", "gfs"]) == 0
tables(cfg)

# 3. the mean of two members, beside the member and the theory
A, B = cfg.layout.aggregate_a, cfg.layout.aggregate_b
EM = read_json(B / "ensemble_mean_tables.json"); days = EM["days"]; j = days.index(5)
e = EM["models"]["sampler"]; mem, mean, pred = e["member"], e["means"]["2"], e["predicted"]["2"]
T = read_json(A / "model_tables.json")["tables"]; cm = T["condmean/m000"]
print("Day 5, U500 anomalies: the sampler's member, the mean of its two members, and the conditional mean")
print(f"{'':28s} {'member':>8s} {'mean of 2':>10s} {'predicted':>10s} {'condmean':>9s}")
print(f"{'activity position Q':28s} {mem['Q'][j]:8.2f} {mean['Q'][j]:10.2f} {0.5:10.2f} {0.0:9.2f}")
print(f"{'SFI':28s} {mem['SFI_u500'][j]:8.3f} {mean['SFI_u500'][j]:10.3f} {pred['SFI_u500'][j]:10.3f} {cm['SFI_u500'][j]:9.3f}")
print(f"{'SII (information)':28s} {mem['SII_u500'][j]:8.3f} {mean['SII_u500'][j]:10.3f} {mem['SII_u500'][j]:10.3f} {cm['SII_u500'][j]:9.3f}")
print(f"{'kinetic energy / ERA5':28s} {mem['KE_ratio_of_means'][j]:8.3f} {mean['KE_ratio_of_means'][j]:10.3f} {pred['KE_ratio_own'][j]:10.3f} {cm['KE_ratio_era5'][j]:9.3f}")
print(f"{'HMAS':28s} {mem['hmas']['5']['HMAS7']:8.3f} {mean['hmas']['5']['HMAS7']:10.3f} {'':10s}")
assert abs(mean["Q"][j] - 0.5) < 0.1, "the mean of two members is halfway between the sampler and the conditional mean"
assert abs(mean["SFI_u500"][j] - pred["SFI_u500"][j]) < 0.03, "R_M = P_hat + (R_1 - P_hat)/M"
assert abs(mean["SII_u500"][j] - mem["SII_u500"][j]) < 0.02, "averaging adds no information"
assert abs(mean["KE_ratio_of_means"][j] - pred["KE_ratio_own"][j]) < 0.02, "half of the member noise energy is gone"
assert cm["SFI_u500"][j] < mean["SFI_u500"][j] < mem["SFI_u500"][j] and mean["hmas"]["5"]["HMAS7"] < mem["hmas"]["5"]["HMAS7"]

# 4. beyond the record: every forecast is too mild there, and no more so than at equally anomalous points within it
RT = read_json(B / "record_tables.json"); sel = [RT["days"].index(d) for d in range(3, 11)]; j10 = RT["days"].index(10)
print("\nWarm records, days 3-10: error where ERA5 is beyond the record and at equally anomalous points within it (sigma)")
for m in ("condmean", "sampler", "gfs"):
    r = RT["tables"][m]["warm"]["land"]                      # matched over all land (the demo's regions hold few records)
    beyond, within = (float(np.mean(np.array(r[q])[sel])) for q in ("error_record", "error_matched"))
    print(f"  {m:9s} beyond {beyond:+.2f}, within {within:+.2f}, difference {beyond - within:+.2f}; "
          f"at day 10 the forecast is beyond the record {RT['tables'][m]['warm']['forecast_record_ratio'][j10]:.2f} times as often as ERA5")
    assert beyond < -0.1, "selected on the observed outcome: every imperfect forecast is too mild there"
    assert abs(beyond - within) < 0.15, "the demo's forecasts regress to the mean and nothing more"
f = {m: RT["tables"][m]["warm"]["forecast_record_ratio"][j10] for m in ("condmean", "sampler")}
assert f["condmean"] < f["sampler"], "a conditional mean reaches a record less often than a sampler"
print(f"\nTables: {B / 'ensemble_mean_tables.json'} and {B / 'record_tables.json'}")
