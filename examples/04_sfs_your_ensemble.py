"""The Spectral Feasibility Score from your own ensemble: what any model could reach at each lead, before training.

    python examples/04_sfs_your_ensemble.py [DIR]        # default ./wxfidelity_demo (after example 01)

A calibrated ensemble estimates the predictable fraction of the truth per degree, P_hat(l) = <cov(f_i, f_j)> / E_a,
from member agreement. P_hat bounds every forecast (Theorem 1): a point-estimate (conditional-mean) model has activity
R = P_hat, so SFI_point = SFI(R = P_hat), while a distributional model can keep R = 1; both have information FI = P_hat
at best, so SII <= 1 - |1 - sum P_hat E_a / sum E_a|. SFS averages these ceilings with the predictable information
relative to day 1 (docs/METRICS.md). The paper uses the median P_hat of its five ensembles; here one ensemble's own.

Command line:  wxfidelity --config DIR/wxfidelity.toml sfs --ensemble sampler
"""
import sys
from pathlib import Path

import numpy as np

from wxfidelity import demo, load_config
from wxfidelity.io.results import read_json
from wxfidelity.sfs import ensemble_feasibility, feasibility, predictable_fraction

root = Path(sys.argv[1] if len(sys.argv) > 1 else "wxfidelity_demo")
cfg = load_config(root / "wxfidelity.toml")

# 1. from the tables: the ensemble stage has already written P_hat for every ensemble with >= 2 members
res = ensemble_feasibility(cfg, "sampler", var="u500")     # -> aggregate_a/sfs_feasibility_sampler_u500.json + figure
print(f"{'day':>3s} {'SFI point':>10s} {'SII':>6s} {'info/day1':>10s} {'SFS point':>10s} {'SFS dist.':>10s}")
for d in res["days"]:
    c = res["ceilings"][str(d)]
    print(f"{d:3d} {c['SFI_point']:10.3f} {c['SII']:6.3f} {c['info_rel_day1']:10.3f} {c['SFS_point']:10.3f} {c['SFS_distributional']:10.3f}")

# 2. the same from your own arrays: between-member covariance and truth energy per degree, one row per lead day
A = cfg.layout.aggregate_a
Ea = np.array(read_json(A / "era5_spectra.json")["u500"])  # (days, degrees) ERA5 anomaly energy at the table days
days = read_json(A / "ensemble_tables.json")["meta"]["days"]
P_true = np.array([demo.predictable_fraction(24 * d) for d in days])
cov_between = P_true * Ea                                  # what a perfect ensemble's members share
P_hat = predictable_fraction(cov_between, Ea)
mine = feasibility(P_hat, Ea, days)
print("\nWith the demo's true P (what an infinitely large ensemble would give):")
for d in days:
    print(f"day {d:2d}: SFS point {mine[d]['SFS_point']:.3f}, distributional {mine[d]['SFS_distributional']:.3f}")

# the two-member estimate is close to the truth's ceilings at day 5
est, true = res["ceilings"]["5"], mine[5]
print(f"\nday 5 SII ceiling: two-member estimate {est['SII']:.3f}, true {true['SII']:.3f}")
assert abs(est["SII"] - true["SII"]) < 0.08
assert true["SFS_distributional"] >= true["SFS_point"]     # a distributional objective is never less feasible
print(f"figure: {cfg.layout.figures / 'sfs_feasibility_sampler_u500.png'}")
