"""Additional Monte Carlo checks of the theory (Supplementary Notes): ceilings, spread-error, damping, ECR closed forms."""
import numpy as np
rng = np.random.default_rng(7)
n = 2_000_000
vm, ve = 1.0, 0.6; P = vm/(vm+ve)
mu = rng.normal(0, 1, n); eps = rng.normal(0, np.sqrt(ve), n); a = mu + eps
# (1) information ceiling rho^2 <= P for a STOCHASTIC forecast with partial information
z = rng.normal(0, 1, n); f = 0.7*mu + 0.4*z + rng.normal(0, 0.8, n)
rho2 = (f*a).mean()**2/((f*f).mean()*(a*a).mean())
print(f"(1) stochastic partial-info forecast: rho^2={rho2:.4f} <= P={P:.4f}: {rho2 <= P}")
# (2) per-scale spread-error consistency of a perfect ensemble and the 'ratio of predictable components'
M = 10; mem = mu[None, :] + rng.normal(0, np.sqrt(ve), (M, n))
err2 = ((mem - a)**2).mean(); spread2 = ((mem[0]-mem[1])**2).mean()
emean = mem.mean(0); e_mean2 = ((emean - a)**2).mean(); var_within = mem.var(0, ddof=1).mean()
print(f"(2) perfect ens: E|f_i-a|^2={err2:.4f}  E|f_i-f_j|^2={spread2:.4f}  | E|mean-a|^2={e_mean2:.4f}  (1+1/M)*within-var={(1+1/M)*var_within:.4f}")
under = mu[None, :] + rng.normal(0, np.sqrt(ve/4), (M, n))
print(f"    under-dispersive: E|f_i-a|^2={((under-a)**2).mean():.4f} > E|f_i-f_j|^2={((under[0]-under[1])**2).mean():.4f}")
cov_ij = (mem[0]*mem[1]).mean(); C = (mem[0]*a).mean()
print(f"    cross-member cov={cov_ij:.4f} = forecast-truth cov={C:.4f} (both = E mu^2 = {vm:.4f}); estimate of P = cov_ij/E_a = {cov_ij/(a*a).mean():.4f}")
# (3) balance ratio under scale-dependent damping: two scales, residual fraction r_l, energy e_l, damping d_l applied to all variables
e = np.array([1.0, 0.3]); r = np.array([0.05, 0.40])   # large scale well balanced, small scale poorly balanced
for d in [(1, 1), (1, 0.5), (1, 0.1), (0.5, 0.5)]:
    d = np.array(d, float); ratio = (d**2*r*e).sum()/(d**2*e).sum()
    print(f"(3) damping {tuple(d)}: residual/energy ratio = {ratio:.4f}  (undamped {(r*e).sum()/e.sum():.4f})")
# differential damping between wind and mass at one scale: residual |d_v v - d_z v_g|^2 / |d_v v|^2 with v = v_g (perfect balance)
for dv, dz in [(1, 1), (0.5, 0.5), (0.5, 1.0), (1.0, 0.5)]:
    print(f"    wind damp {dv}, mass damp {dz}: AGR^2 = {(dv-dz)**2/dv**2:.4f}")
# (4) MSE-optimal error saturates at clim variance, single-member sampler at twice clim variance (P -> 0)
a0 = rng.normal(0, 1, n); s0 = rng.normal(0, 1, n)
print(f"(4) P=0: regression MSE={(a0**2).mean():.4f}, sampler MSE={((s0-a0)**2).mean():.4f} (ratio {((s0-a0)**2).mean()/(a0**2).mean():.3f})")
# (5) geometric median of a centrally symmetric distribution equals its mean (Weiszfeld, 2-D)
X = rng.standard_t(3, (200000, 2))*np.array([1, 3]) + np.array([2.0, -1.0])
g = X.mean(0)
for _ in range(200):
    w = 1/np.maximum(np.linalg.norm(X-g, axis=1), 1e-12); g = (X*w[:, None]).sum(0)/w.sum()
print(f"(5) symmetric heavy-tailed 2-D: mean={X.mean(0).round(3)}, geometric median={g.round(3)}, centre=(2,-1)")
Xs = np.column_stack([rng.gamma(2, 1, 200000), rng.gamma(2, 1, 200000)])
g = Xs.mean(0)
for _ in range(200):
    w = 1/np.maximum(np.linalg.norm(Xs-g, axis=1), 1e-12); g = (Xs*w[:, None]).sum(0)/w.sum()
print(f"    skewed (gamma): mean={Xs.mean(0).round(3)}, geometric median={g.round(3)}  -> differ when skewed")
# (6) Sobolev membership: E(l) ~ l^-p, sum_l l^(2s) E(l) converges iff s < (p-1)/2
for p in (3.0, 5/3, 5.0):
    l = np.arange(1, 10**6, dtype=float); s_crit = (p-1)/2
    print(f"(6) p={p:.3f}: s_crit={s_crit:.3f}; partial sums at s=s_crit-0.1: {np.sum(l[:10**4]**(2*(s_crit-0.1)-p)):.3f} vs {np.sum(l**(2*(s_crit-0.1)-p)):.3f} (converging)")
# (7) activity-information inequality R >= FI^2/P, equality only for a noiseless scaled conditional mean
for name, f in [("scaled cond. mean 0.8*mu", 0.8*mu), ("cond. mean + noise", mu + rng.normal(0, 0.5, n)),
                ("partial-info det.", 0.7*mu + 0.4*rng.normal(0, 1, n))]:
    Ea = (a*a).mean(); R = (f*f).mean()/Ea; FI = (f*a).mean()/Ea
    print(f"(7) {name:26s} R={R:.4f}  FI^2/P={FI**2/P:.4f}  FI=rho*sqrt(R): {FI:.4f}={(f*a).mean()/np.sqrt((f*f).mean()*Ea)*np.sqrt(R):.4f}")
# (8) iterated one-step conditional mean differs from the two-step conditional mean under nonlinear dynamics
x0 = rng.normal(0, 1, n); s = 0.8
step = lambda x: np.tanh(3*x) + rng.normal(0, s, x.shape)
x2 = step(step(x0))
it = np.tanh(3*np.tanh(3*x0))                                  # roll out the one-step conditional mean
xs = x0[:200000]; e_noise = rng.normal(0, s, (400, 1))          # true two-step conditional mean by Monte Carlo
two = np.tanh(3*(np.tanh(3*xs)[None, :] + e_noise)).mean(0)
print(f"(8) E[iterated mean^2]={np.mean(it[:200000]**2):.4f}  E[two-step cond. mean^2]={np.mean(two**2):.4f}  E[x2^2]={np.mean(x2**2):.4f}"
      f"  MSE iterated={np.mean((it[:200000]-x2[:200000])**2):.4f} vs optimal={np.mean((two-x2[:200000])**2):.4f}")
# (9) tower-property energy band: E|E[u|x]|^2 >= E|E[u|g(x)]|^2 (coarser information)
g = np.sign(x0)                                                   # coarse information
m_fine = mu; m_coarse = np.where(g > 0, mu[g > 0].mean(), mu[g <= 0].mean())
print(f"(9) energy band: E|E[a|coarse]|^2={np.mean(m_coarse**2):.4f} <= E|E[a|x]|^2={np.mean(m_fine**2):.4f} <= E|a|^2={np.mean(a**2):.4f}")
# (9 fixed) tower-property energy band with nested information sets: E|E[a|g(x)]|^2 <= E|E[a|x]|^2 <= E|a|^2
xx = rng.normal(0, 1, n); mu_x = np.tanh(2*xx) + 0.5*xx; aa = mu_x + rng.normal(0, 0.7, n)
bins = np.digitize(xx, [-1, 0, 1]); m_coarse = np.array([mu_x[bins == b].mean() for b in range(4)])[bins]
print(f"(9) energy band: E|E[a|coarse x]|^2={np.mean(m_coarse**2):.4f} <= E|E[a|x]|^2={np.mean(mu_x**2):.4f} <= E|a|^2={np.mean(aa**2):.4f}")
# (10) ECR for mixed cohorts: perfect regression models (error = -eps) and perfect samplers (error = xi_i - eps)
V = 1.0; eps0 = rng.normal(0, np.sqrt(V), n)
def ecr(errs):
    E = np.stack(errs); eb = E.mean(0); S = (eb**2).mean(); Vr = ((E-eb)**2).mean(0).mean(); return S/(S+Vr)
for n_reg, n_smp in [(10, 0), (0, 10), (7, 3), (8, 5)]:
    errs = [-eps0 for _ in range(n_reg)] + [rng.normal(0, np.sqrt(V), n) - eps0 for _ in range(n_smp)]
    M = n_reg + n_smp
    print(f"(10) ECR perfect models: {n_reg} regression + {n_smp} samplers = {ecr(errs):.4f}" + (f"  (samplers-only theory (1+1/M)/2 = {(1+1/M)/2:.4f})" if n_reg == 0 else ""))
# (11) ECR for the ACTUAL revision cohort sizes: 8 point-estimate (regression) + 5 distributional (sampler) AI models,
# optionally + GFS treated as a single-realisation (sampler-like) member. Closed form vs Monte Carlo.
def ecr_closed(n_r, n_s):
    M = n_r + n_s; S = 1 + n_s / M**2; Vr = n_s * (M - 1) / M**2
    return S / (S + Vr)
for n_r, n_s, label in [(8, 5, "13 AI models"), (8, 6, "13 AI + GFS"), (8, 0, "point-estimate only"), (0, 5, "distributional only")]:
    errs = [-eps0 for _ in range(n_r)] + [rng.normal(0, np.sqrt(V), n) - eps0 for _ in range(n_s)]
    print(f"(11) {label:20s} M={n_r+n_s:2d}: ECR sim={ecr(errs):.4f} closed={ecr_closed(n_r, n_s):.4f}   pure-noise floor 1/M={1/(n_r+n_s):.4f}")
