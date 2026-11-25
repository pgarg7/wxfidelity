"""Make the demo cohort, run every stage and table on it, and check what the theory predicts.

    python examples/01_demo_end_to_end.py [DIR]          # default ./hmas_demo; about 2 GB, ~10 minutes with a GPU

The demo (hmas.demo) is synthetic but complete: three start dates of forecasts and ERA5 on the 0.25 degree grid, built
so that the answers are known in advance. ``condmean`` forecasts only the predictable part of the truth (a conditional
mean), ``sampler`` adds a fresh draw of the unpredictable part (an ideal two-member ensemble), and ``gfs`` adds 80 % of
one. Theorem 1 of the paper then says: the conditional mean is too smooth (activity R = P, so low SFI) but exactly as
informative as the sampler (FI = P for both, so equal SII); Q is 0 for the conditional mean and 1 for the sampler; and
the sampler's member agreement P_hat recovers the predictable fraction P that built the demo.

The same with the command line:
    hmas demo make DIR
    hmas --config DIR/hmas.toml run
"""
import sys
from pathlib import Path

import numpy as np

from hmas import demo, load_config
from hmas.io.results import read_json

root = Path(sys.argv[1] if len(sys.argv) > 1 else "hmas_demo")
if not (root / "hmas.toml").exists():
    demo.make(root)                                    # writes forecasts/, era5/, ref/ and the settings files
cfg = load_config(root / "hmas.toml")
if not (cfg.layout.aggregate_a / "hmas_tables.json").exists():
    failures = demo.run_cohort(cfg)                    # every per-forecast stage, then every table
    assert failures == 0, f"{failures} stage failures (see {cfg.layout.logs})"

A = cfg.layout.aggregate_a
T = read_json(A / "model_tables.json"); days = T["meta"]["days"]; j = days.index(5); T = T["tables"]
Q = read_json(A / "activity_rank.json")["Q"]
print("Day 5, U500 anomalies, degrees 1-200")
print(f"{'forecast':10s} {'SFI':>6s} {'SII':>6s} {'Q':>6s}")
for m in ("condmean", "sampler", "gfs"):
    t = T[f"{m}/m000"]
    print(f"{m:10s} {t['SFI_u500'][j]:6.3f} {t['SII_u500'][j]:6.3f} {Q[f'{m}/m000']['u500']['Q_band'][j]:6.2f}")

c, s = T["condmean/m000"], T["sampler/m000"]
assert s["SFI_u500"][j] > c["SFI_u500"][j] + 0.2, "the sampler should have far more realistic activity"
assert abs(s["SII_u500"][j] - c["SII_u500"][j]) < 0.02, "Theorem 1: the same information"
assert abs(Q["condmean/m000"]["u500"]["Q_band"][j]) < 0.15 and abs(Q["sampler/m000"]["u500"]["Q_band"][j] - 1) < 0.15

# the sampler ensemble's member agreement recovers the P(l, tau) that built the demo
E = read_json(A / "ensemble_tables.json")
P_hat = np.array(E["tables"]["sampler"]["P_hat_u500"])
for k, d in enumerate(E["meta"]["days"]):
    P = demo.predictable_fraction(24 * d)
    err = np.mean(np.abs(P_hat[k][1:201] - P[1:201]))
    print(f"day {d:2d}: P_hat vs P, mean absolute difference over degrees 1-200: {err:.3f}")
    assert err < 0.12

H = read_json(A / "hmas_tables.json")
print("\nHMAS at day 5:", ", ".join(f"{r['model']} {r['HMAS7']:.3f} (rank {r['rank7']})" for r in H["5"]["rows"]))
print(f"\nAll tables are in {A}; next: examples/02_evaluate_new_model.py {root}")
