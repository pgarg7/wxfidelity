"""Synthetic check of three identities of the theory (information, tail attenuation, error split).
Truth a = mu + eps, where mu is predictable from the input and eps is unpredictable.
Forecasts: conditional mean f = mu; ideal sampler s = mu + eta (eta ~ eps, independent); ensemble mean of M samplers."""
import numpy as np
rng = np.random.default_rng(0)
n, var_mu, var_eps, M = 2_000_000, 1.0, 0.6, 10
mu = rng.normal(0, np.sqrt(var_mu), n); a = mu + rng.normal(0, np.sqrt(var_eps), n)
s = mu + rng.normal(0, np.sqrt(var_eps), n)
ens = mu + rng.normal(0, np.sqrt(var_eps), (M, n)).mean(0)
def stats(f):
    Ef, Ea, C = (f**2).mean(), (a**2).mean(), (f*a).mean()
    FI, R = C/Ea, Ef/Ea
    alpha = -np.polyfit(a, f - a, 1)[0]          # OLS slope of (f - a) on a, with intercept
    tail = a > 2*np.sqrt(var_mu+var_eps)          # observed-tail subset only
    alpha_tail = -np.polyfit(a[tail], (f-a)[tail], 1)[0]
    IE2 = (1-FI)**2*Ea; NE2 = ((f - FI*a)**2).mean(); mse = ((f-a)**2).mean()
    return dict(R=R, FI=FI, beta=C/Ef, alpha=alpha, alpha_tail=alpha_tail, one_minus_FI=1-FI, MSE=mse, IE2=IE2, NE2=NE2, IE2_plus_NE2=IE2+NE2)
print(f"predictable fraction Var(mu)/Var(a) = {var_mu/(var_mu+var_eps):.4f}; Theorem-1 deficit Var_eps/Var(a) = {var_eps/(var_mu+var_eps):.4f}")
for name, f in [("conditional mean", mu), ("ideal sampler", s), (f"ensemble mean M={M}", ens), ("climatology (f=0)", np.zeros(n))]:
    st = stats(f) if f.any() else None
    if st is None:
        print(f"{name:22s} alpha (OLS) = {-np.polyfit(a, -a, 1)[0]:.4f}  (expected 1)"); continue
    print(f"{name:22s} " + " ".join(f"{k}={v:.4f}" for k, v in st.items()))
# double-penalty crossover: displaced single mode vs zero forecast
d = np.linspace(0, np.pi, 100001); cross = d[np.argmin(np.abs((1-np.cos(d)) - 0.5))]
print(f"double-penalty crossover displacement = {cross:.5f} rad = pi/{np.pi/cross:.3f}  -> {cross/(2*np.pi):.4f} of a wavelength")
