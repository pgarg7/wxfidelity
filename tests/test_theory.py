"""Monte Carlo checks of the theory (manuscript Theorem 1, Corollary 1, Supplementary Notes), as assertions.

Truth a = mu + eps with mu predictable and eps unpredictable (Var mu = 1, Var eps = 0.6, P = 0.625). The scripts in
checks/ print the same comparisons with larger samples."""
import numpy as np
import pytest

N = 1_000_000
VM, VE = 1.0, 0.6
P = VM / (VM + VE)


@pytest.fixture(scope="module")
def truth():
    rng = np.random.default_rng(1)
    mu = rng.normal(0, np.sqrt(VM), N)
    return rng, mu, mu + rng.normal(0, np.sqrt(VE), N)


def moments(f, a):
    Ef, Ea, C = (f * f).mean(), (a * a).mean(), (f * a).mean()
    return dict(R=Ef / Ea, rho=C / np.sqrt(Ef * Ea), FI=C / Ea, beta=C / Ef, IE2=(1 - C / Ea) ** 2 * Ea,
                NE2=Ef - C ** 2 / Ea, MSE=((f - a) ** 2).mean())


def test_theorem1_and_corollary1(truth):
    rng, mu, a = truth
    M = 10
    cases = {"conditional mean": (mu, (P, np.sqrt(P), P, 1.0)),
             "ideal sampler": (mu + rng.normal(0, np.sqrt(VE), N), (1.0, P, P, P)),
             "mean of 10 samples": (mu + rng.normal(0, np.sqrt(VE / M), N),
                                    (P + (1 - P) / M, P / np.sqrt(P + (1 - P) / M), P, P / (P + (1 - P) / M))),
             "inflated mean": (mu / P, (1 / P, np.sqrt(P), 1.0, P))}
    for name, (f, th) in cases.items():
        m = moments(f, a)
        assert np.allclose([m["R"], m["rho"], m["FI"], m["beta"]], th, atol=0.01), name
        assert m["IE2"] + m["NE2"] == pytest.approx(m["MSE"], rel=1e-10), name          # IE^2 + NE^2 = MSE exactly


def test_information_ceiling(truth):
    rng, mu, a = truth
    for f in (0.8 * mu + 0.5 * rng.normal(size=N), 0.7 * mu + 0.4 * rng.normal(size=N) + rng.normal(0, 0.8, N)):
        m = moments(f, a)
        assert m["rho"] ** 2 <= P + 0.005                                 # rho^2 <= P (Theorem 1b)
        assert m["R"] >= m["FI"] ** 2 / P - 0.005                         # R >= FI^2 / P


def test_tail_attenuation_alpha_equals_one_minus_fi(truth):
    rng, mu, a = truth
    sd = a.std()
    for f in (mu, mu + rng.normal(0, np.sqrt(VE), N), 0.8 * mu + 0.5 * rng.normal(size=N)):
        za, zf = a / sd, f / sd
        FI = (zf * za).mean() / (za * za).mean()
        x, y = [], []
        for lo in np.arange(0.5, 4.0, 0.5):
            m = (za >= lo) & (za < lo + 0.5)
            if m.sum() > 50:
                x.append(za[m].mean()); y.append((zf - za)[m].mean())
        x, y = np.array(x), np.array(y)
        assert -(x * y).sum() / (x * x).sum() == pytest.approx(1 - FI, abs=0.03)
    assert -np.polyfit(a, -a, 1)[0] == pytest.approx(1.0)               # climatology: alpha = 1


def _ecr(errs):
    E = np.stack(errs); eb = E.mean(0); S = (eb ** 2).mean(); V = ((E - eb) ** 2).mean(0).mean()
    return S / (S + V)


def test_ecr_closed_forms():
    rng = np.random.default_rng(7)
    n = 400_000
    a_minus_mu = rng.normal(0, np.sqrt(VE), n)
    for M in (3, 10, 14):
        shared = rng.normal(0, 0.3, n)
        e = [shared + rng.normal(0, 0.25, n) + rng.normal(0, 0.5, n) - a_minus_mu for _ in range(M)]
        assert _ecr(e) == pytest.approx((VE + 0.09 + (0.0625 + 0.25) / M) / (VE + 0.09 + 0.0625 + 0.25), abs=0.01)
        assert _ecr([rng.normal(size=n) for _ in range(M)]) == pytest.approx(1 / M, abs=0.01)   # pure-noise floor
    eps0 = rng.normal(size=n)
    closed = lambda nr, ns: (1 + ns / (nr + ns) ** 2) / (1 + ns / (nr + ns) ** 2 + ns * (nr + ns - 1) / (nr + ns) ** 2)
    for nr, ns in ((8, 5), (8, 6), (8, 0), (0, 5)):
        e = [-eps0 for _ in range(nr)] + [rng.normal(size=n) - eps0 for _ in range(ns)]
        assert _ecr(e) == pytest.approx(closed(nr, ns), abs=0.005)
    assert round(closed(8, 5), 3) == 0.744                               # the perfect-forecast ECR of the cohort


def test_double_penalty_crossover():
    d = np.linspace(0, np.pi, 200001)
    assert d[np.argmax(1 - np.cos(d) > 0.5)] == pytest.approx(np.pi / 3, abs=1e-4)


def test_phase_error_law():
    rng = np.random.default_rng(1)
    th = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    for l, s in ((5, 0.05), (20, 0.05), (40, 0.02)):
        phi = rng.normal(0, l * s, 20000)
        truth = np.cos(l * th[None, :] - phi[:, None])
        ks = np.linspace(0, 1.2, 1201)
        k_opt = ks[int(np.argmin([((k * np.cos(l * th)[None, :] - truth) ** 2).mean() for k in ks]))]
        assert k_opt == pytest.approx(np.exp(-(l * s) ** 2 / 2), abs=0.01)


def test_vortex_depth_and_ensemble_position_error():
    rng = np.random.default_rng(1)
    g = np.linspace(-600, 600, 241); X, Y = np.meshgrid(g, g)
    for r0, s in ((100.0, 50.0), (100.0, 150.0)):
        acc = np.zeros_like(X)
        for dx, dy in rng.normal(0, s, (1500, 2)):
            acc += np.exp(-((X - dx) ** 2 + (Y - dy) ** 2) / (2 * r0 ** 2))
        assert acc.max() / 1500 == pytest.approx(r0 ** 2 / (r0 ** 2 + s ** 2), abs=0.015)
    d_mean = np.hypot(*rng.normal(0, 1, (2, 200000)))
    d_mem = np.hypot(*(rng.normal(0, 1, (2, 200000)) - rng.normal(0, 1, (2, 200000))))
    assert np.sqrt((d_mem ** 2).mean() / (d_mean ** 2).mean()) == pytest.approx(np.sqrt(2), abs=0.01)


def test_ensembles_spread_error_and_predictable_fraction(truth):
    rng, mu, a = truth
    n = 400_000
    mem = mu[None, :n] + rng.normal(0, np.sqrt(VE), (10, n))
    assert ((mem - a[:n]) ** 2).mean() == pytest.approx(((mem[0] - mem[1]) ** 2).mean(), rel=0.01)   # perfect ensemble
    assert (mem[0] * mem[1]).mean() / (a[:n] ** 2).mean() == pytest.approx(P, abs=0.01)              # P-hat
    a0, s0 = rng.normal(size=n), rng.normal(size=n)
    assert ((s0 - a0) ** 2).mean() / (a0 ** 2).mean() == pytest.approx(2.0, abs=0.02)                # P = 0 sampler


def test_balance_duality():
    rng = np.random.default_rng(1)
    L = rng.normal(size=(3, 6)); X = rng.normal(size=(200000, 6)); A = rng.normal(size=(6, 6))
    mu_u = X @ A.T; eps = rng.normal(0, 0.7, size=mu_u.shape); u = mu_u + eps
    pred = ((u @ L.T) ** 2).sum(1).mean() - ((eps @ L.T) ** 2).sum(1).mean()
    assert ((mu_u @ L.T) ** 2).sum(1).mean() == pytest.approx(pred, rel=0.01)


def test_ensemble_mean_rmse_ratio_is_the_same_at_every_predictability():
    """Corollary 1: the mean of M members of a calibrated sampler has sqrt((1 + 1/M)/2) of a member's RMSE at every P."""
    rng = np.random.default_rng(21); n = 200_000
    for P in (0.9, 0.5, 0.1):
        mu = rng.normal(0, np.sqrt(P), n); a = mu + rng.normal(0, np.sqrt(1 - P), n); mem = mu[None] + rng.normal(0, np.sqrt(1 - P), (10, n))
        for M in (2, 5, 10):
            ratio = np.sqrt(((mem[:M].mean(0) - a) ** 2).mean() / ((mem[0] - a) ** 2).mean())
            assert ratio == pytest.approx(np.sqrt((1 + 1 / M) / 2), abs=0.01)


def test_absolute_error_optimum_is_sharper_than_the_mean_under_displacement():
    """A mode displaced by a random phase: the pointwise median keeps more amplitude than the mean and carries FI > P,
    while its squared correlation stays at the ceiling P (Theorem 1b)."""
    rng = np.random.default_rng(22); th = np.linspace(0, 2 * np.pi, 720, endpoint=False); ls = 1.0
    f = np.cos(th[None, :] - rng.normal(0, ls, 20000)[:, None]); mean, med = f.mean(0), np.median(f, 0)
    en = lambda g: 2 * np.mean(g ** 2); fi = lambda g: 2 * np.mean(g * np.cos(th)) * np.exp(-ls ** 2 / 2); P = np.exp(-ls ** 2)
    assert en(mean) == pytest.approx(P, abs=0.02) and fi(mean) == pytest.approx(P, abs=0.02)
    assert en(med) > 1.5 * P and fi(med) > 1.2 * P
    assert fi(med) ** 2 / en(med) == pytest.approx(P, abs=0.02)


def test_pointwise_crps_does_not_fix_the_spectrum():
    """Two samplers with the same pointwise distribution and different spatial covariance have the same pointwise CRPS."""
    rng = np.random.default_rng(23); L, N = 128, 3000
    k = np.fft.rfftfreq(L) * L; spec = np.where(k > 0, np.maximum(k, 1) ** -3.0, 0.0)
    def field(size):
        c = (rng.normal(size=(size, spec.size)) + 1j * rng.normal(size=(size, spec.size))) * np.sqrt(spec / 2)
        return np.fft.irfft(c, n=L, axis=1)
    truth = field(N); sd = truth.std()
    def crps(members):
        M = members.shape[0]; t1 = np.abs(members - truth[None]).mean()
        t2 = np.mean([np.abs(members[i] - members[j]).mean() for i in range(M) for j in range(i + 1, M)])
        return t1 - 0.5 * t2
    right = np.stack([field(N) for _ in range(6)]); white = rng.normal(0, sd, (6, N, L))
    assert crps(white) == pytest.approx(crps(right), rel=0.02) and crps(0.5 * white) > 1.05 * crps(right)
    Et = (np.abs(np.fft.rfft(truth, axis=1)) ** 2).mean(0); Ew = (np.abs(np.fft.rfft(white[0], axis=1)) ** 2).mean(0)
    assert Ew[2] / Et[2] < 0.5 and Ew[50] / Et[50] > 100


def test_attenuation_is_not_positive_for_every_imperfect_forecast(truth):
    """alpha = 1 - lambda P for a forecast that scales its signal by lambda: amplification by 1/P removes the attenuation,
    at the price of unreliable forecast extremes (beta_tail = P)."""
    _, mu, a = truth; sd = a.std(); za = a / sd; tail = za >= 2
    def alpha_beta(f):
        zf = f / sd; ft = zf >= 2
        return 1 - (zf[tail] * za[tail]).mean() / (za[tail] ** 2).mean(), (zf[ft] * za[ft]).mean() / (zf[ft] ** 2).mean()
    al, be = alpha_beta(mu)
    assert al == pytest.approx(1 - P, abs=0.01) and be == pytest.approx(1.0, abs=0.01)
    al, be = alpha_beta(mu / P)
    assert al == pytest.approx(0.0, abs=0.01) and be == pytest.approx(P, abs=0.01)
    assert alpha_beta(1.9 * mu)[0] < -0.1


def test_kinetic_energy_of_a_conditional_mean():
    """KE_f = KE_a - (1 - Pbar) KE', also when the anomalies have a non-zero mean over the sample."""
    rng = np.random.default_rng(24); m = 200_000; vbar = np.array([8.0, 1.0])
    mup = rng.normal(0, [3.0, 2.0], (m, 2)) + np.array([0.8, -0.3]); ep = rng.normal(0, [2.0, 2.5], (m, 2))
    ke = lambda v: 0.5 * (v ** 2).sum(1).mean()
    KEa, KEf, KEp = ke(vbar + mup + ep), ke(vbar + mup), ke(mup + ep); Pbar = ke(mup) / KEp
    assert KEf / KEa == pytest.approx(1 - (1 - Pbar) * KEp / KEa, abs=3e-3)
    kappa = ke(vbar[None] + 0 * mup) / KEa
    assert abs(KEf / KEa - (kappa + (1 - kappa) * Pbar)) > 0.03                  # the floor form needs zero-mean anomalies


def test_jackknife_coverage_needs_the_t_quantile():
    """Ten blocks: the nominal 90% interval of a ratio of means covers about 86% with the normal quantile, 90% with t(9)."""
    rng = np.random.default_rng(25); reps, nd, blk = 20000, 30, 3
    x = rng.gamma(4.0, 1.0, (reps, nd)); y = 0.6 * x + rng.gamma(4.0, 1.0, (reps, nd))
    sx, sy = x.sum(1), y.sum(1); full = sx / sy
    bx = x.reshape(reps, nd // blk, blk).sum(2); by = y.reshape(reps, nd // blk, blk).sum(2)
    jk = (sx[:, None] - bx) / (sy[:, None] - by); g = nd // blk
    se = np.sqrt((g - 1) / g * ((jk - jk.mean(1, keepdims=True)) ** 2).sum(1)); true = 4.0 / (0.6 * 4.0 + 4.0)
    from wxfidelity.stats import t95
    cover = lambda q: np.mean(np.abs(full - true) <= q * se)
    assert cover(t95(9)) == pytest.approx(0.90, abs=0.012) and cover(1.6448536) < 0.875
