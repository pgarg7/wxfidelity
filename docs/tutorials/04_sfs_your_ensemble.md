# Tutorial 4 — the Spectral Feasibility Score from your own ensemble

The Spectral Feasibility Score (SFS) asks, before training: *what could any model reach at this lead, given how much of
the atmosphere is predictable?* Theorem 1 of the paper turns the predictable fraction P(ℓ, τ) into ceilings for each
objective. Script: [examples/04_sfs_your_ensemble.py](../../examples/04_sfs_your_ensemble.py).

## The ceilings

The ceilings depend on the training objective:

- **Point-estimate (conditional-mean) model.** Activity R = P per degree, so its spectral fidelity is at most
  SFI_point = SFI(R = P).
- **Distributional model.** It can keep R = 1, so SFI_distributional = 1.
- **Any model.** Information is at most FI = P, so SII ≤ 1 − |1 − Σ P E_a / Σ E_a|.

SFS averages SFI, the SII ceiling and the predictable information relative to day 1, for each objective
([docs/METRICS.md](../METRICS.md)).

P is estimated from a calibrated ensemble by member agreement: P̂(ℓ) = ⟨cov(f_i, f_j)⟩ / E_a(ℓ), the between-member
covariance over the truth's energy. The paper uses the median P̂ of its five ensembles (`wxfidelity sfs`, the
`sfs_pareto_*` tables). This tutorial uses **one** ensemble's own P̂.

## From the tables

After the ensemble stage has run for your ensemble (it writes P̂ for every model with ≥ 2 members):

```bash
wxfidelity --config wxfidelity_demo/wxfidelity.toml sfs --ensemble sampler
```

This writes two files:

- `aggregate_a/sfs_feasibility_sampler_u500.json`: the ceilings and both SFS values per lead, and P̂(ℓ).
- `figures_e/sfs_feasibility_sampler_u500.png`: SFS and the SII ceiling against lead, and P̂(ℓ) at each day.

The other variable is `--var z500`.

## From your own arrays

You can also compute the ceilings directly, without running any stage:

```python
from wxfidelity.sfs import predictable_fraction, feasibility

# cov_between, E_a: (n_days, n_degrees) date means of the between-member covariance spectrum and the truth's
# anomaly energy spectrum (spherical-harmonic degrees 0..359)
P_hat = predictable_fraction(cov_between, E_a)       # clipped to [0, 0.999]
f = feasibility(P_hat, E_a, days=[1, 3, 5, 7, 10, 15])
f[5]["SFS_point"], f[5]["SFS_distributional"], f[5]["SII"], f[5]["SFI_point"]
```

## On the demo

The sampler has only two members and three dates, yet its ceilings are close to those of the true P that built the
demo:

- **SII ceiling at day 5:** within 0.08 of the truth's.
- **Objectives compared:** the distributional SFS is never below the point SFS.

On the paper's FCN3 ensemble (`wxfidelity sfs --ensemble fcn3`), day 5 gives SFI_point 0.38, SII 0.783, SFS_point 0.456
and SFS_distributional 0.662. The median over the five ensembles reproduces the paper's `sfs_pareto` ceilings exactly.
