"""Make the demo cohort, run every stage and table on it, and check what the theory predicts.

    python examples/01_demo_end_to_end.py [DIR]          # default ./wxfidelity_demo; about 2 GB, ~10 minutes with a GPU

The demo (wxfidelity.demo) is synthetic but complete: three start dates of forecasts and ERA5 on the 0.25 degree grid,
built so that the answers are known in advance. ``condmean`` forecasts only the predictable part of the truth (a
conditional mean), ``sampler`` adds a fresh draw of the unpredictable part (an ideal two-member ensemble), and ``gfs``
adds 80 % of one. Theorem 1 of the paper then says: the conditional mean is too smooth (activity R = P, so low SFI) but
exactly as informative as the sampler (FI = P for both, so equal SII); Q is 0 for the conditional mean and 1 for the
sampler; and the sampler's member agreement P_hat recovers the predictable fraction P that built the demo. The tests of
the theory that use no fitted parameter (``wxfidelity theory``) are then checked against the same known answers: the
conditional mean loses exactly the unpredictable part of the anomaly kinetic energy, its squared correlation is P and a
member's is P^2, every pair of forecasts shares the same (unpredictable) error while a member adds as much noise again,
and the HMAS components that the theory fixes for the two optima are the ones the demo's two optima score.

The same with the command line:
    wxfidelity demo make DIR
    wxfidelity --config DIR/wxfidelity.toml run
"""
import sys
from pathlib import Path

import numpy as np

from wxfidelity import demo, load_config
from wxfidelity.io.results import read_json

root = Path(sys.argv[1] if len(sys.argv) > 1 else "wxfidelity_demo")
if not (root / "wxfidelity.toml").exists():
    demo.make(root)                                    # writes forecasts/, era5/, ref/ and the settings files
cfg = load_config(root / "wxfidelity.toml")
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

# ---- the tests of the theory without a fitted parameter, on a cohort whose answers are known
B = cfg.layout.aggregate_b
if not (B / "theory_tests.json").exists():             # results made by an earlier version: rebuild the tables only
    from wxfidelity.pipeline import tables
    tables(cfg)
TT = read_json(B / "theory_tests.json"); en = TT["energy"]
print("\nKinetic energy / ERA5 at days " + ", ".join(str(d) for d in TT["days"]))
print("  predicted for a conditional mean: " + " ".join(f"{x:.3f}" for x in en["predicted_exact"]))
print("  condmean, measured:               " + " ".join(f"{x:.3f}" for x in en["measured"]["condmean"]))
assert en["rms_departure"]["condmean"] < 0.04, "a conditional mean loses exactly the unpredictable anomaly energy"
assert abs(np.mean(en["measured"]["sampler"]) - 1) < 0.03, "a sampler keeps the energy of the truth"

band = TT["members"]["day5/l21-60"]; f = band["forecasts"]
print(f"Squared correlation, day 5, degrees 21-60: condmean {f['condmean']['rho2']:.3f} (theory: P_hat = {band['P_hat']:.3f}), "
      f"sampler {f['sampler']['rho2']:.3f} (theory: P_hat^2 = {band['P_hat_squared']:.3f})")
assert f["condmean"]["position"] > 0.75 and abs(f["sampler"]["position"]) < 0.25, "Corollary 1: rho^2 = P for the mean, P^2 for a member"

# shared error as energy: every pair shares the unpredictable error U; a conditional mean has no other error, and a
# member of an ideal sampler adds noise of the same size and no systematic error of its own
S = read_json(B / "shared_error.json")["z500/global"]["per_forecast"]["5"]; c, s = S["condmean"], S["sampler"]
print(f"Z500 error energy, day 5: condmean {c['error_energy']:.1f} = shared {c['shared_with_ai']:.1f} + own {c['specific']:.1f}; "
      f"sampler {s['error_energy']:.1f} = shared {s['shared_with_ai']:.1f} + own systematic {s['own_systematic']:.1f} + member noise {s['member_noise']:.1f}")
assert abs(c["specific"]) < 0.1 * c["shared_with_ai"] and abs(s["own_systematic"]) < 0.1 * s["shared_with_ai"]
assert abs(s["member_noise"] / s["shared_with_ai"] - 1) < 0.15, "a member's noise equals the unpredictable error"

# what HMAS rewards: the components that the theory fixes for the two optima, against the demo's two optima
ref = read_json(B / "hmas_reference.json")["reference"]["5"]; rows = {r["model"]: r for r in H["5"]["rows"]}
for name, model in (("conditional_mean", "condmean"), ("ideal_sampler", "sampler")):
    comp = ref[name]["components"]; fixed = [q for q in comp if q not in ref[name]["not_fixed_by_theory"]]
    print(f"HMAS components fixed by the theory, {name.replace('_', ' ')} (theory / {model}): "
          + ", ".join(f"{q} {comp[q]:.2f} / {rows[model][q]:.2f}" for q in fixed))
    assert all(abs(comp[q] - rows[model][q]) < 0.06 for q in fixed), f"{model} should score what the theory fixes for the {name}"
print(f"\nAll tables are in {A}; next: examples/02_evaluate_new_model.py {root}")
