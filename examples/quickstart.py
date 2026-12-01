"""Score definitions on synthetic spectra, and the HMAS of hand-made components (no data needed).

    python examples/quickstart.py
"""
import numpy as np

from wxfidelity.composite import SCHEMES7, W7, hmas_score
from wxfidelity.scores import activity_position, info_scores
from wxfidelity.stats import kendall_w

# Per-degree spectra of a truth with predictable fraction P(l): a conditional-mean forecast (Ef = C = P Ea) and an
# ideal sampler (Ef = Ea, C = P Ea) have the same information but different activity (Theorem 1, Corollary 1).
l = np.arange(360.0)
Ea = (l + 1.0) ** -1.5
P = np.exp(-(l / 80.0) ** 2)
for name, Ef, C in (("conditional mean", P * Ea, P * Ea), ("ideal sampler", Ea, P * Ea)):
    s = info_scores(Ef, Ea, C)
    q = activity_position(s["R"][1:201], s["FI"][1:201])
    print(f"{name:17s} SFI {float(s['SFI']):.3f}  SII {float(s['SII']):.3f}  l_eff {float(s['l_eff']):.2f}  "
          f"median Q {np.nanmedian(q):.2f}")

# HMAS of two hypothetical forecasts, and the concordance of their ranking over the five weighting schemes
a = {"SFI": 0.95, "SII": 0.90, "l_eff": 1.0, "tau_d": 0.75, "EES": 0.72, "PCS": 0.50, "ASI": 0.90}
b = {"SFI": 0.75, "SII": 0.90, "l_eff": 0.22, "tau_d": 0.76, "EES": 0.74, "PCS": 0.70, "ASI": 0.84}
print(f"HMAS a {hmas_score(a):.3f}, b {hmas_score(b):.3f} (weights {W7})")
ranks = [np.argsort(np.argsort([-hmas_score(x, w) for x in (a, b)])) + 1 for w in SCHEMES7.values()]
print(f"Kendall's W over the five schemes: {kendall_w(np.array(ranks)):.3f}")
