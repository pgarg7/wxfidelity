"""Monte Carlo checks of further statements of the paper: shared error as energy, averaging members, absolute error
under displacement, pointwise CRPS, attenuation, the energy of a conditional mean, the chance level of eta^2, and the
jackknife quantile. Setup as theory_checks.py: truth a = mu(x) + eps, eps independent of x; only numpy.
Run: python checks/theory_checks_3.py (a few seconds)."""
import itertools

import numpy as np

rng = np.random.default_rng(11)
n = 2_000_000
vm, ve = 1.0, 0.6; P = vm / (vm + ve); U = ve
mu = rng.normal(0, np.sqrt(vm), n); eps = rng.normal(0, np.sqrt(ve), n); a = mu + eps
corr = lambda x, y: (x * y).mean() / np.sqrt((x * x).mean() * (y * y).mean())
cov = lambda x, y: (x * y).mean()

# (1) shared error: covariance is the same for every pair of perfect forecasts, correlation is not
cm1, cm2 = mu - a, mu - a                                                        # two conditional means
s1, s2 = mu + rng.normal(0, np.sqrt(ve), n) - a, mu + rng.normal(0, np.sqrt(ve), n) - a   # two members of an ideal sampler
print(f"(1) perfect forecasts, U = {U:.3f}: shared error energy mean-mean {cov(cm1, cm2):.3f}, mean-member {cov(cm1, s1):.3f}, member-member {cov(s1, s2):.3f}")
print(f"    error correlation mean-mean {corr(cm1, cm2):.3f} (1), mean-member {corr(cm1, s1):.3f} (1/sqrt2 = {1 / np.sqrt(2):.3f}), member-member {corr(s1, s2):.3f} (1/2)")
# imperfect forecasts: h_i = mu + common + own_i, members add noise; budget identities of
# wxfidelity.aggregate.shared_error
common = rng.normal(0, 0.30, n); own = [rng.normal(0, 0.35, n) for _ in range(2)]; sig = 0.7
h = [mu + common + o for o in own]
e_det = [h[0] - a, h[1] - a]                                                     # two deterministic models
e_mem = [h[0] + rng.normal(0, sig, n) - a, h[0] + rng.normal(0, sig, n) - a]     # two members of model 0
print(f"    imperfect: two models share {cov(*e_det):.4f} = U + common^2 = {U + 0.09:.4f}; two members of one model share {cov(*e_mem):.4f} = U + common^2 + own^2 = {U + 0.09 + 0.1225:.4f}")
print(f"    budget of a member: noise {cov(e_mem[0], e_mem[0]) - cov(*e_mem):.4f} ({sig ** 2:.4f}), own systematic {cov(*e_mem) - cov(*e_det):.4f} (0.1225), shared {cov(*e_det):.4f}")
print(f"    yet correlations order the other way: two models {corr(*e_det):.3f} > two members {corr(*e_mem):.3f}, although the members share more error")

# (2) averaging M members: RMSE ratio sqrt((1 + 1/M)/2) at every P for a calibrated sampler; larger when the model has its own error
for Pv in (0.9, 0.5, 0.1):
    m_ = rng.normal(0, np.sqrt(Pv), 400_000); t_ = m_ + rng.normal(0, np.sqrt(1 - Pv), 400_000)
    mem = m_[None] + rng.normal(0, np.sqrt(1 - Pv), (10, 400_000))
    r = [np.sqrt(((mem[:M].mean(0) - t_) ** 2).mean() / ((mem[0] - t_) ** 2).mean()) for M in (2, 5, 10)]
    print(f"(2) P = {Pv}: ens-mean / member RMSE for M = 2, 5, 10: {r[0]:.3f} {r[1]:.3f} {r[2]:.3f}  theory {np.sqrt(0.75):.3f} {np.sqrt(0.6):.3f} {np.sqrt(0.55):.3f}")
Asys, S = 1.3, 1.0                                                               # floor A = U + systematic, member noise S
print(f"    with A/S = {Asys / S:.1f}: ratio for M = 10 is sqrt((A + S/10)/(A + S)) = {np.sqrt((Asys + S / 10) / (Asys + S)):.3f} > {np.sqrt(0.55):.3f}")

# (3) absolute error under displacement: the pointwise median is sharper than the mean and carries FI > P
th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
for ls in (0.3, 0.6, 1.0, 1.5):
    d = rng.normal(0, ls, 40000); f = np.cos(th[None, :] - d[:, None])
    mean, med = f.mean(0), np.median(f, 0)
    en = lambda g: 2 * np.mean(g ** 2); amp = lambda g: 2 * np.mean(g * np.cos(th))
    Pm = np.exp(-ls ** 2); fi = lambda g: amp(g) * np.exp(-ls ** 2 / 2)          # C / E_a with C = amp * E[cos(theta) a]
    print(f"(3) l*sigma = {ls}: P = {Pm:.3f} | conditional mean R = {en(mean):.3f}, FI = {fi(mean):.3f} | conditional median R = {en(med):.3f}, FI = {fi(med):.3f},"
          f" rho^2 = {fi(med) ** 2 / en(med):.3f}")
for s_over_r in (0.5, 1.0, 2.0):                                                 # central depth of a displaced Gaussian vortex
    print(f"    vortex, sigma/r0 = {s_over_r}: depth of the mean {1 / (1 + s_over_r ** 2):.3f}, of the pointwise median {2 ** (-s_over_r ** 2):.3f}")

# (4) the sum of pointwise CRPS cannot tell two samplers with the same marginals apart
L, N = 256, 4000
k = np.fft.rfftfreq(L) * L; spec = np.where(k > 0, np.maximum(k, 1) ** -3.0, 0.0)
def field(s, size):
    c = (rng.normal(size=(size, s.size)) + 1j * rng.normal(size=(size, s.size))) * np.sqrt(s / 2)
    x = np.fft.irfft(c, n=L, axis=1); return x
truth = field(spec, N); sd = truth.std()
def crps(members, obs):                                                          # fair CRPS, mean over points and cases
    M = members.shape[0]; t1 = np.abs(members - obs[None]).mean()
    t2 = np.mean([np.abs(members[i] - members[j]).mean() for i, j in itertools.combinations(range(M), 2)])
    return t1 - 0.5 * t2
right = np.stack([field(spec, N) for _ in range(8)]); white = rng.normal(0, sd, (8, N, L)); narrow = 0.5 * white
Et = (np.abs(np.fft.rfft(truth, axis=1)) ** 2).mean(0); Ew = (np.abs(np.fft.rfft(white[0], axis=1)) ** 2).mean(0)
print(f"(4) pointwise fair CRPS: sampler with the true spatial covariance {crps(right, truth):.4f}, white-noise sampler with the same marginals {crps(white, truth):.4f},"
      f" under-dispersive sampler {crps(narrow, truth):.4f}")
print(f"    activity of the white-noise sampler: R(k=2) = {Ew[2] / Et[2]:.3g}, R(k=100) = {Ew[100] / Et[100]:.3g}, total variance ratio {white.var() / truth.var():.3f}")

# (5) attenuation: alpha > 0 is not forced for an imperfect forecast, and alpha = 0 does not need a perfect one
sdv = a.std(); za = a / sdv; tail = za >= 2
for name, f in (("conditional mean", mu), ("ideal sampler", mu + rng.normal(0, np.sqrt(ve), n)), ("amplified mean, lambda = 1/P", mu / P),
                ("conditional mean + warm bias 0.9 sigma", mu + 0.9 * sdv), ("amplified, lambda = 1.9", 1.9 * mu)):
    zf = f / sdv; al = 1 - (zf[tail] * za[tail]).mean() / (za[tail] ** 2).mean()
    ft = zf >= 2; be = (zf[ft] * za[ft]).mean() / (zf[ft] ** 2).mean()
    print(f"(5) {name:38s} alpha = {al:+.3f}   beta_tail = {be:.3f}   (1 - P = {1 - P:.3f}, P = {P:.3f})")

# (6) energy of a conditional mean: KE_f = KE_a - (1 - Pbar) KE' also when the anomalies have a non-zero sample mean
m = 400_000; vbar = np.array([8.0, 1.0]); shift = np.array([0.8, -0.3])          # mean flow; non-zero mean anomaly
mup = rng.normal(0, [3.0, 2.0], (m, 2)) + shift; ep = rng.normal(0, [2.0, 2.5], (m, 2))
ke = lambda v: 0.5 * (v ** 2).sum(1).mean()
KEa, KEf, KEpr = ke(vbar + mup + ep), ke(vbar + mup), ke(mup + ep)
Pbar = ke(mup) / KEpr
print(f"(6) KE_f / KE_a = {KEf / KEa:.4f}; exact form 1 - (1 - Pbar) KE'/KE_a = {1 - (1 - Pbar) * KEpr / KEa:.4f}; floor form kappa + (1 - kappa) Pbar = "
      f"{ke(vbar[None] + 0 * mup) / KEa + (1 - ke(vbar[None] + 0 * mup) / KEa) * Pbar:.4f} (differs by the cross term {((vbar * shift).sum()) / KEa:+.4f} x (1 - Pbar))")

# (7) chance level of eta^2 for k groups among n models: (k - 1)/(n - 1)
def eta2(v, g):
    return sum((g == G).sum() * (v[g == G].mean() - v.mean()) ** 2 for G in np.unique(g)) / ((v - v.mean()) ** 2).sum()
g2 = np.array([0] * 8 + [1] * 5); g4 = np.array([0] * 3 + [1] * 6 + [2] * 2 + [3] * 2)
e2 = np.mean([eta2(rng.normal(size=13), g2) for _ in range(20000)]); e4 = np.mean([eta2(rng.normal(size=13), g4) for _ in range(20000)])
print(f"(7) eta^2 of pure noise, 13 models: two groups {e2:.3f} (1/12 = {1 / 12:.3f}), four groups {e4:.3f} (3/12 = {3 / 12:.3f})")

# (8) delete-one-block jackknife with ten blocks: coverage of the nominal 90% interval with the normal and the t quantile
reps, nd, blk = 40000, 30, 3
x = rng.gamma(4.0, 1.0, (reps, nd)); y = 0.6 * x + rng.gamma(4.0, 1.0, (reps, nd))        # ratio of means of two positive variables
sx, sy = x.sum(1), y.sum(1); full = sx / sy
bx = x.reshape(reps, nd // blk, blk).sum(2); by = y.reshape(reps, nd // blk, blk).sum(2)
jk = (sx[:, None] - bx) / (sy[:, None] - by); g_ = nd // blk
se = np.sqrt((g_ - 1) / g_ * ((jk - jk.mean(1, keepdims=True)) ** 2).sum(1)); true = 4.0 / (0.6 * 4.0 + 4.0)
for name, q in (("normal 1.645", 1.6448536269514722), ("t(9) 1.833", 1.833112932656237)):
    print(f"(8) jackknife 90% interval, {name}: coverage {np.mean(np.abs(full - true) <= q * se):.3f}")
