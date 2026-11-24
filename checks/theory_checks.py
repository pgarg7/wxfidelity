"""Monte Carlo checks of the identities of the theory (manuscript Theorem 1, Corollary 1 and the Supplementary Notes).
Setup: truth anomaly a = mu(x) + eps, eps independent of x; forecasts f = h(x) + xi with xi independent of eps given x."""
import numpy as np
rng = np.random.default_rng(1)
n = 4_000_000
vm, ve = 1.0, 0.6
P = vm / (vm + ve)
mu = rng.normal(0, np.sqrt(vm), n); a = mu + rng.normal(0, np.sqrt(ve), n)
def mom(f):
    Ef, Ea, C = (f*f).mean(), (a*a).mean(), (f*a).mean()
    R, rho, FI, beta = Ef/Ea, C/np.sqrt(Ef*Ea), C/Ea, C/Ef
    IE2, NE2, mse = (1-FI)**2*Ea, Ef - C**2/Ea, ((f-a)**2).mean()
    return R, rho, FI, beta, IE2, NE2, mse
print(f"P = {P:.4f}  Var/E_a = {1-P:.4f}  Ea = {vm+ve:.3f}")
M = 10
cases = {"conditional mean": (mu, (P, np.sqrt(P), P, 1.0)),
         "ideal sampler": (mu + rng.normal(0, np.sqrt(ve), n), (1.0, P, P, P)),
         f"mean of {M} samples": (mu + rng.normal(0, np.sqrt(ve/M), n), (P+(1-P)/M, P/np.sqrt(P+(1-P)/M), P, P/(P+(1-P)/M))),
         "inflated mean k=1/P": (mu/P, (1/P, np.sqrt(P), 1.0, P))}
print("forecast              R(sim/th)      rho(sim/th)    FI(sim/th)     beta(sim/th)   MSE vs IE2+NE2   R==rho^2/beta^2")
for k, (f, th) in cases.items():
    R, rho, FI, beta, IE2, NE2, mse = mom(f)
    print(f"{k:20s} {R:.4f}/{th[0]:.4f}  {rho:.4f}/{th[1]:.4f}  {FI:.4f}/{th[2]:.4f}  {beta:.4f}/{th[3]:.4f}  {mse:.4f}={IE2+NE2:.4f}   {R:.4f}={rho**2/beta**2:.4f}")
# Prop 3 bound with partial-information deterministic forecast h = c*mu + d*z, z independent of a
z = rng.normal(0, 1, n); h = 0.8*mu + 0.5*z
R, rho, FI, beta, *_ = mom(h); Eh = (h*h).mean()
print(f"bound check: rho^2={rho**2:.4f} <= P*E_h/E_f={P:.4f} (deterministic, E_h=E_f)")
# three-term decomposition for a biased stochastic forecast
xi = rng.normal(0, 0.4, n); f = h + xi
mse = ((f-a)**2).mean(); terms = (ve, ((h-mu)**2).mean(), (xi**2).mean())
print(f"MSE={mse:.4f}  Var+sys+noise={sum(terms):.4f}  terms={tuple(round(t,4) for t in terms)}")
# tail regression: alpha (fit through origin on bins delta>=0.5 sigma of a) vs 1-FI, and forecast-conditioned slope
sd = a.std()
for name, f in [("conditional mean", mu), ("ideal sampler", cases["ideal sampler"][0]), ("partial-info det.", h)]:
    za, zf = a/sd, f/sd; FI = (zf*za).mean()/(za*za).mean()
    edges = np.arange(0.5, 4.01, 0.5); x, y = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (za >= lo) & (za < hi)
        if m.sum() > 50: x.append(za[m].mean()); y.append((zf-za)[m].mean())
    x, y = np.array(x), np.array(y); alpha = -(x*y).sum()/(x*x).sum()
    bf = -np.polyfit(zf, za - zf, 1)[0]
    print(f"tail {name:18s} alpha={alpha:.4f}  1-FI={1-FI:.4f}   forecast-conditioned slope of (a-f) on f = {-bf:+.4f} (beta-1={(zf*za).mean()/(zf*zf).mean()-1:+.4f})")
# ECR with shared truth error, shared bias, model-specific bias, independent noise
for Mm in (3, 10, 14):
    shared = rng.normal(0, 0.3, n)
    e = np.stack([(shared + rng.normal(0, 0.25, n)) + rng.normal(0, 0.5, n) - (a - mu) for _ in range(Mm)])
    eb = e.mean(0); S = (eb**2).mean(); V = ((e-eb)**2).mean(0).mean()
    th = (ve + 0.09 + (0.0625+0.25)/Mm) / (ve + 0.09 + 0.0625 + 0.25)
    pure = rng.normal(0, 1, (Mm, n)); pb = pure.mean(0)
    print(f"ECR M={Mm:2d}: sim={S/(S+V):.4f} theory={th:.4f} | pure-noise ECR={(pb**2).mean()/((pb**2).mean()+((pure-pb)**2).mean(0).mean()):.4f} vs 1/M={1/Mm:.4f}")
# pointwise-calibrated marginals do not fix the per-scale split: white-noise sampler with exact pointwise variance
L = 4096; k = np.fft.rfftfreq(L)*L; k[0] = 1
spec = k**-3.0; spec[0] = 0
def field(s):
    c = (rng.normal(size=(2000, s.size)) + 1j*rng.normal(size=(2000, s.size)))*np.sqrt(s/2)
    return np.fft.irfft(c, n=L, axis=1)
t = field(spec); white = rng.normal(0, t.std(), t.shape)
Et = (np.abs(np.fft.rfft(t, axis=1))**2).mean(0); Ew = (np.abs(np.fft.rfft(white, axis=1))**2).mean(0)
print(f"pointwise var truth={t.var():.4e} white={white.var():.4e}; spectral ratio at k=2:{Ew[2]/Et[2]:.3g}, k=1000:{Ew[1000]/Et[1000]:.3g}")
d = np.linspace(0, np.pi, 200001); print(f"double penalty: displaced worse than zero for d > {d[np.argmax(1-np.cos(d) > 0.5)]:.5f} = pi/3 ({np.pi/3:.5f}); optimal amplitude k* = E[cos(l*dtheta)] = rho")

# --- Gaussian position-error model: truth A cos(l*theta - phi), phi = l*dtheta ~ N(0, (l*s)^2); forecast k*A cos(l*theta)
th = np.linspace(0, 2*np.pi, 512, endpoint=False)
for l, s in [(5, 0.05), (20, 0.05), (40, 0.02)]:
    phi = rng.normal(0, l*s, 20000)
    truth = np.cos(l*th[None, :] - phi[:, None])
    ks = np.linspace(0, 1.2, 1201); mse = [((k*np.cos(l*th)[None, :] - truth)**2).mean() for k in ks]
    k_opt = ks[int(np.argmin(mse))]
    print(f"phase model l={l:2d} s={s}: k*={k_opt:.3f}  exp(-(l s)^2/2)={np.exp(-(l*s)**2/2):.3f}  R=k*^2={k_opt**2:.3f} vs exp(-(l s)^2)={np.exp(-(l*s)**2):.3f}")
print(f"half-power l_eff*s = sqrt(ln2) = {np.sqrt(np.log(2)):.4f}; wavelength/sigma_x = 2*pi/sqrt(ln2) = {2*np.pi/np.sqrt(np.log(2)):.2f}")
# --- balance-fidelity duality: linear constraint residual r = L u; conditional mean residual energy = truth - E Var(r|x)
Lmat = rng.normal(size=(3, 6)); X = rng.normal(size=(200000, 6)); A = rng.normal(size=(6, 6))
mu_u = X @ A.T; eps = rng.normal(0, 0.7, size=mu_u.shape); u = mu_u + eps
r_true = u @ Lmat.T; r_mean = mu_u @ Lmat.T
pred = (r_true**2).sum(1).mean() - ((eps @ Lmat.T)**2).sum(1).mean()
print(f"balance duality: E|L mu|^2 = {(r_mean**2).sum(1).mean():.4f}  vs E|L u|^2 - E Var(Lu|x) = {pred:.4f}  (truth residual {(r_true**2).sum(1).mean():.4f})")

# --- TC corollary: conditional mean of a Gaussian vortex under isotropic Gaussian position error (per-axis sigma)
g = np.linspace(-600, 600, 241); X, Y = np.meshgrid(g, g)
for r0, s in [(100., 50.), (100., 150.), (60., 200.)]:
    sh = rng.normal(0, s, (4000, 2))
    acc = np.zeros_like(X)
    for dx, dy in sh: acc += np.exp(-((X-dx)**2 + (Y-dy)**2)/(2*r0**2))
    acc /= len(sh)
    print(f"TC r0={r0:.0f} km, sigma={s:.0f} km: mean-vortex depth={acc.max():.3f}  theory r0^2/(r0^2+s^2)={r0**2/(r0**2+s**2):.3f}")
d_mean = np.hypot(*rng.normal(0, 1, (2, 200000))); d_mem = np.hypot(*(rng.normal(0, 1, (2, 200000)) - rng.normal(0, 1, (2, 200000))))
print(f"perfect ensemble: rms member-truth / rms centre-truth position error = {np.sqrt((d_mem**2).mean()/(d_mean**2).mean()):.4f} (theory sqrt2={np.sqrt(2):.4f})")
# --- noise and phase-randomisation controls: SFI-type ratio vs FI
f = mu + 0.0; noise = rng.normal(0, np.sqrt(ve), n)
for name, g_ in [("conditional mean", f), ("+ independent noise", f + noise)]:
    print(f"control {name:20s} R={(g_*g_).mean()/(a*a).mean():.4f}  FI={(g_*a).mean()/(a*a).mean():.4f}")
