#!/usr/bin/env python3
"""Structural trend / genuine-cycle / irregular-shock model of asset and option prices.

Version 2 (manuscript version).  Changes relative to the pilot prototype:
  * The risk-neutral Monte Carlo uses ONE Brownian shock W^U in both log P and U,
    as the model requires (log P = f + x + u).  The pilot drew them independently.
  * The cycle block (x, v) and the diffusive part of U are discretised exactly.
  * Particle filter with a jump-mixture proposal (exact zero-truncated Poisson
    reweighting) in addition to the bootstrap (prior) proposal.
  * Oracle Kalman filter: the best linear filter, which by Proposition 5 of the paper
    coincides with the Beveridge-Nelson trend in log units.
  * Whittle estimator of the linear second-moment parameters (Proposition 6).
  * Fourier (Gil-Pelaez) pricer for the Levy restriction (Proposition 3).
  * Good-deal (Sharpe-ratio) diagnostics (Proposition 4).
All components are reported in native price units.  Nothing here uses market data.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace

import numpy as np
from scipy.linalg import expm
from scipy.stats import norm, poisson
from scipy.optimize import minimize, brentq
from scipy.integrate import quad


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class Params:
    days_per_year: int = 252
    s0: float = 100.0
    mu_f: float = .08
    r: float = .04
    q: float = .01
    sigma0: float = .17
    beta_x: float = 4.0
    beta_u: float = 1.0
    omega: float = 2 * np.pi / .55
    zeta: float = .20
    eta: float = .95
    kappa_u: float = 28.
    sigma_u: float = .045
    lam0: float = 6.
    beta_lam_x: float = 6.
    gamma_p: float = .50
    k_plus: float = 2.
    theta_plus: float = .024
    k_minus: float = 2.5
    theta_minus: float = .0192
    sig_floor: float = .025
    sig_cap: float = 1.0
    lam_cap: float = 35.

    @property
    def dt(self):
        return 1.0 / self.days_per_year

    @property
    def m_j(self):
        """E[e^Z - 1] for the signed-Gamma jump law; requires theta_plus < 1."""
        assert self.theta_plus < 1.0
        return (self.gamma_p * (1. - self.theta_plus) ** (-self.k_plus)
                + (1. - self.gamma_p) * (1. + self.theta_minus) ** (-self.k_minus) - 1.)

    @property
    def ez(self):
        return self.gamma_p * self.k_plus * self.theta_plus - (1 - self.gamma_p) * self.k_minus * self.theta_minus

    @property
    def ez2(self):
        return (self.gamma_p * self.k_plus * (self.k_plus + 1) * self.theta_plus ** 2
                + (1 - self.gamma_p) * self.k_minus * (self.k_minus + 1) * self.theta_minus ** 2)


def calibration(name: str) -> Params:
    """H = pilot ('high-signal') calibration; A = good-deal-admissible calibration."""
    if name == 'H':
        return Params()
    if name == 'A':
        return Params(omega=2 * np.pi / 1.0, zeta=.15, eta=.150, kappa_u=4., sigma_u=.03, lam0=3.)
    raise ValueError(name)


def linear_restriction(p: Params) -> Params:
    """beta = 0: constant volatility and jump intensity (Levy log-price under Q)."""
    return replace(p, beta_x=0., beta_u=0., beta_lam_x=0.)


def bsm_restriction(p: Params) -> Params:
    return replace(p, eta=0., sigma_u=0., lam0=0., beta_x=0., beta_u=0., beta_lam_x=0.)


def sig_f(x, u, p: Params):
    return np.clip(p.sigma0 * np.exp(np.clip(p.beta_x * x + p.beta_u * u, -4., 4.)), p.sig_floor, p.sig_cap)


def intensity(x, p: Params):
    return np.clip(p.lam0 * np.exp(np.clip(p.beta_lam_x * x, -4., 4.)), 0., p.lam_cap)


# --------------------------------------------------------------------------- exact linear blocks
def cycle_discretisation(p: Params, dt: float):
    """Exact transition (Phi, Qd) of the damped oscillator (x, v) over dt (Van Loan)."""
    A = np.array([[0., 1.], [-p.omega ** 2, -2 * p.zeta * p.omega]])
    GG = np.array([[0., 0.], [0., p.eta ** 2]])
    M = np.zeros((4, 4))
    M[:2, :2] = -A
    M[:2, 2:] = GG
    M[2:, 2:] = A.T
    E = expm(M * dt)
    Phi = E[2:, 2:].T
    Qd = Phi @ E[:2, 2:]
    Qd = .5 * (Qd + Qd.T)
    return Phi, Qd


def stationary_moments(p: Params):
    """Exact stationary variances (continuous time) of X, V, U; Cov(X,V)=Cov(.,U)=0."""
    var_x = p.eta ** 2 / (4 * p.zeta * p.omega ** 3) if p.eta > 0 else 0.
    var_v = p.eta ** 2 / (4 * p.zeta * p.omega) if p.eta > 0 else 0.
    lam_bar = expected_intensity(p)
    var_u = (p.sigma_u ** 2 + lam_bar * p.ez2) / (2 * p.kappa_u)
    return dict(var_x=var_x, var_v=var_v, var_u=var_u, lam_bar=lam_bar)


def expected_intensity(p: Params, n=200001):
    """E[lambda(X)] with X ~ N(0, var_x) stationary (Gauss-Hermite free quadrature)."""
    if p.eta == 0 or p.beta_lam_x == 0:
        return float(intensity(0., p))
    sd = np.sqrt(p.eta ** 2 / (4 * p.zeta * p.omega ** 3))
    z = np.linspace(-8, 8, n)
    w = norm.pdf(z)
    return float(np.trapezoid(intensity(sd * z, p) * w, z))


# --------------------------------------------------------------------------- jumps
def _signed_gamma(rng, m, p: Params):
    pos = rng.random(m) < p.gamma_p
    out = np.empty(m)
    k = int(pos.sum())
    out[pos] = rng.gamma(p.k_plus, p.theta_plus, size=k)
    out[~pos] = -rng.gamma(p.k_minus, p.theta_minus, size=m - k)
    return out


def sum_jumps(rng, counts, p: Params):
    tot = np.zeros(len(counts))
    ix = np.repeat(np.arange(len(counts)), counts)
    if len(ix):
        np.add.at(tot, ix, _signed_gamma(rng, len(ix), p))
    return tot


# --------------------------------------------------------------------------- one transition step
class Stepper:
    """Common transition for x, v, u (exact linear parts, jumps at end of step)."""

    def __init__(self, p: Params, dt: float):
        self.p, self.dt = p, dt
        self.Phi, self.Qd = cycle_discretisation(p, dt) if p.eta > 0 or p.omega > 0 else (np.eye(2), np.zeros((2, 2)))
        self.Lq = np.linalg.cholesky(self.Qd + 1e-300 * np.eye(2)) if p.eta > 0 else np.zeros((2, 2))
        self.a = np.exp(-p.kappa_u * dt)
        self.su = p.sigma_u * np.sqrt((1 - self.a ** 2) / (2 * p.kappa_u)) if p.kappa_u > 0 else p.sigma_u * np.sqrt(dt)

    def xvu(self, x, v, u, zx, zv, zu, jumps):
        Phi, L = self.Phi, self.Lq
        xn = Phi[0, 0] * x + Phi[0, 1] * v + L[0, 0] * zx
        vn = Phi[1, 0] * x + Phi[1, 1] * v + L[1, 0] * zx + L[1, 1] * zv
        un = self.a * u + self.su * zu + jumps
        return xn, vn, un


# --------------------------------------------------------------------------- physical simulation
def simulate_physical(p: Params, n: int, seed: int, burn: int = 252):
    """Latent positive price P = F exp(X+U) generated directly in price units.
    The sample starts after `burn` days from the zero state, so X,V,U are near-stationary."""
    rng = np.random.default_rng(seed)
    st = Stepper(p, p.dt)
    N = n + burn
    f = np.log(p.s0)
    x = v = u = 0.
    out = np.zeros((N + 1, 4))
    out[0] = f, x, v, u
    jumps = np.zeros(N + 1)
    counts = np.zeros(N + 1, int)
    for k in range(1, N + 1):
        sf = float(sig_f(x, u, p))
        lam = float(intensity(x, p))
        c = rng.poisson(lam * p.dt)
        js = float(_signed_gamma(rng, c, p).sum()) if c else 0.
        z = rng.normal(size=4)
        xn, vn, un = st.xvu(x, v, u, z[0], z[1], z[2], js)
        f = f + (p.mu_f - .5 * sf * sf) * p.dt + sf * np.sqrt(p.dt) * z[3]
        x, v, u = xn, vn, un
        out[k] = f, x, v, u
        jumps[k], counts[k] = js, c
    out, jumps, counts = out[burn:], jumps[burn:], counts[burn:]
    T, C, I = components(out[:, 0], out[:, 1], out[:, 3])
    return dict(price=T + C + I, trend=T, cycle=C, irregular=I, jump=jumps, jump_count=counts,
                f=out[:, 0], x=out[:, 1], v=out[:, 2], u=out[:, 3])


def components(f, x, u):
    """Exact price-unit decomposition P = T + C + I."""
    t = np.exp(f)
    return t, t * np.expm1(x), np.exp(f + x) * np.expm1(u)


# --------------------------------------------------------------------------- particle filter
def _systematic(rng, w):
    n = len(w)
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, (rng.random() + np.arange(n)) / n, side='left')


def particle_filter(prices, p: Params, seed=0, n_particles=2000, proposal='jump', q_jump=.25):
    """Causal price-level particle filter (known or plug-in parameters).

    proposal='prior': bootstrap filter, jumps proposed at the model intensity.
    proposal='jump' : each particle proposes >=1 jump with prob q_jump (zero-truncated
                      Poisson count, model jump law); importance weights corrected exactly.
    Initial (x,v,u) drawn from the stationary law; f0 = log P0 - x0 - u0 (no oracle state).
    Returns filtered price-unit components, ESS, jump probabilities and log-likelihood."""
    prices = np.asarray(prices, float)
    if np.any(prices <= 0):
        raise ValueError('positive prices required')
    rng = np.random.default_rng(seed)
    st = Stepper(p, p.dt)
    n, N = len(prices), n_particles
    mom = stationary_moments(p)
    x = rng.normal(0, np.sqrt(mom['var_x']), N)
    v = rng.normal(0, np.sqrt(mom['var_v']), N)
    u = rng.normal(0, np.sqrt(mom['var_u']), N)
    f = np.log(prices[0]) - x - u
    est = np.zeros((n, 3))
    tr, cy, ir = components(f, x, u)
    est[0] = tr.mean(), cy.mean(), ir.mean()
    ess = np.full(n, float(N))
    pj = np.zeros(n)
    loglik = 0.
    rt = np.sqrt(p.dt)
    for k in range(1, n):
        sf = sig_f(x, u, p)
        lam = intensity(x, p)
        ld = lam * p.dt
        if proposal == 'prior':
            cnt = rng.poisson(ld)
            lr = np.zeros(N)
        else:
            jump = rng.random(N) < q_jump
            cnt = np.zeros(N, int)
            if jump.any():
                l = ld[jump]
                p0 = np.exp(-l)
                uu = p0 + rng.random(jump.sum()) * (1 - p0)
                cnt[jump] = np.maximum(poisson.ppf(uu, l).astype(int), 1)
            lr = np.where(jump, np.log(-np.expm1(-ld)) - np.log(q_jump), -ld - np.log1p(-q_jump))
        j = sum_jumps(rng, cnt, p)
        xn, vn, un = st.xvu(x, v, u, rng.normal(size=N), rng.normal(size=N), rng.normal(size=N), j)
        fn = np.log(prices[k]) - xn - un
        sd = sf * rt
        z = (fn - f - (p.mu_f - .5 * sf ** 2) * p.dt) / sd
        lw = -.5 * z * z - np.log(sd) - .5 * np.log(2 * np.pi) + lr
        mx = lw.max()
        w = np.exp(lw - mx)
        sw = w.sum()
        loglik += mx + np.log(sw / N)
        w /= sw
        ess[k] = 1. / (w @ w)
        tr, cy, ir = components(fn, xn, un)
        est[k] = w @ tr, w @ cy, w @ ir
        pj[k] = w @ (cnt > 0)
        idx = _systematic(rng, w)
        f, x, v, u = fn[idx], xn[idx], vn[idx], un[idx]
    return dict(trend=est[:, 0], cycle=est[:, 1], irregular=est[:, 2], ess=ess,
                jump_probability=pj, loglik=loglik)


# --------------------------------------------------------------------------- Kalman (best linear) filter
def linear_innovation_var_u(p: Params):
    """Per-step innovation variance of u in the discrete model (diffusion + jumps)."""
    a = np.exp(-p.kappa_u * p.dt)
    return p.sigma_u ** 2 * (1 - a ** 2) / (2 * p.kappa_u) + expected_intensity(p) * p.dt * p.ez2


def kalman_filter(prices, p: Params, sigma_f=None, var_u_innov=None):
    """Kalman filter for the linear restriction, state (f, x, v, u), exact observation y=f+x+u.
    Jumps enter only through their variance.  Returns price-unit components computed from the
    Gaussian posterior with exact log-normal moments; I = P - E[e^{f+x}] keeps P = T+C+I."""
    y = np.log(np.asarray(prices, float))
    sf = p.sigma0 if sigma_f is None else sigma_f
    wu = linear_innovation_var_u(p) if var_u_innov is None else var_u_innov
    dt = p.dt
    Phi, Qd = cycle_discretisation(p, dt)
    a = np.exp(-p.kappa_u * dt)
    T = np.zeros((4, 4))
    T[0, 0] = 1
    T[1:3, 1:3] = Phi
    T[3, 3] = a
    Q = np.zeros((4, 4))
    Q[0, 0] = sf ** 2 * dt
    Q[1:3, 1:3] = Qd
    Q[3, 3] = wu
    c = np.array([(p.mu_f - .5 * sf ** 2) * dt, 0, 0, 0])
    Z = np.array([1., 1., 0., 1.])
    mom = stationary_moments(p)
    S0 = np.diag([0, mom['var_x'], mom['var_v'], wu / (1 - a ** 2)])
    A = np.array([[0, -1, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
    m = np.array([y[0], 0, 0, 0.])
    P = A @ S0 @ A.T
    n = len(y)
    est = np.zeros((n, 3))
    aT = np.array([1., 0, 0, 0])
    aTX = np.array([1., 1, 0, 0])

    def comp(m, P, yk):
        et = np.exp(aT @ m + .5 * aT @ P @ aT)
        etx = np.exp(aTX @ m + .5 * aTX @ P @ aTX)
        return et, etx - et, np.exp(yk) - etx

    est[0] = comp(m, P, y[0])
    for k in range(1, n):
        m = T @ m + c
        P = T @ P @ T.T + Q
        e = y[k] - Z @ m
        S = Z @ P @ Z
        K = P @ Z / S
        m = m + K * e
        P = P - np.outer(K, K) * S
        P = .5 * (P + P.T)
        est[k] = comp(m, P, y[k])
    return dict(trend=est[:, 0], cycle=est[:, 1], irregular=est[:, 2])


# --------------------------------------------------------------------------- spectral model / Whittle
def dy_spectrum(nu, sigma_f, eta, omega, zeta, kappa, wu, dt):
    """Spectral density of sampled increments Delta y_t (linear restriction), per unit 1/(2 pi).
    wu = per-step innovation variance of u.  Exact for the discrete-time simulator."""
    pp = Params(omega=omega, zeta=zeta, eta=eta)
    Phi, _ = cycle_discretisation(pp, dt)
    var_x, var_v = eta ** 2 / (4 * zeta * omega ** 3), eta ** 2 / (4 * zeta * omega)
    Sig = np.diag([var_x, var_v])
    lam, Pm = np.linalg.eig(Phi)
    cm = (Pm[0, :]) * (np.linalg.solve(Pm, Sig[:, 0]))
    z = np.exp(-1j * nu)
    sx = np.zeros_like(nu, dtype=complex)
    for i in range(2):
        sx += cm[i] * (1 - lam[i] ** 2) / ((1 - lam[i] * z) * (1 - lam[i] / z))
    a = np.exp(-kappa * dt)
    su = wu / np.abs(1 - a * z) ** 2
    d2 = 2 - 2 * np.cos(nu)
    return (sigma_f ** 2 * dt + d2 * (sx.real + su)) / (2 * np.pi)


def dy_autocov(theta, dt, nlags, nfft=1 << 16):
    nu = 2 * np.pi * np.arange(nfft) / nfft
    nu[0] = 1e-12
    g = dy_spectrum(nu, *theta, dt=dt) * 2 * np.pi
    return np.fft.ifft(g).real[:nlags + 1]


_NAMES = ['sigma_f', 'eta', 'omega', 'zeta', 'kappa_u', 'w_u']


# Compact parameter space (required by the consistency result; Proposition 6):
#   sigma_f in [.02, 1.5], eta in [1e-3, 5], cycle period in [0.1, 10] years,
#   zeta in [ZETA_MIN, .95], kappa_u in [.25, 126] (half-life >= 1 trading day), w_u in [1e-10, 1e-2].
ZETA_MIN = .03
BOUNDS = dict(sigma_f=(.02, 1.5), eta=(1e-3, 5.), omega=(2 * np.pi / 10., 2 * np.pi / .1),
              zeta=(ZETA_MIN, .95), kappa_u=(.25, 126.), w_u=(1e-10, 1e-2))


def _to_box(t, lo, hi, log=True):
    s = 1 / (1 + np.exp(-t))
    if log:
        return float(np.exp(np.log(lo) + s * (np.log(hi) - np.log(lo))))
    return float(lo + s * (hi - lo))


def _from_box(x, lo, hi, log=True):
    s = (np.log(x) - np.log(lo)) / (np.log(hi) - np.log(lo)) if log else (x - lo) / (hi - lo)
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return float(np.log(s / (1 - s)))


def _unpack(t):
    return tuple(_to_box(t[i], *BOUNDS[k], log=(k != 'zeta')) for i, k in enumerate(_NAMES))


def _pack(vals):
    return np.array([_from_box(vals[i], *BOUNDS[k], log=(k != 'zeta')) for i, k in enumerate(_NAMES)])


def whittle_estimate(prices, dt=1 / 252, starts=None):
    """Whittle (frequency-domain QML) estimator of (sigma_f, eta, omega, zeta, kappa_u, w_u).
    Consistent for the linear restriction with jumps (Hannan, 1973) under Proposition 6's
    identification conditions.  Multi-start over the cycle frequency and the reversion rate."""
    dy = np.diff(np.log(prices))
    dy = dy - dy.mean()
    n = len(dy)
    J = (n - 1) // 2
    I = np.abs(np.fft.fft(dy)[1:J + 1]) ** 2 / (2 * np.pi * n)
    nu = 2 * np.pi * np.arange(1, J + 1) / n
    sd = dy.std()

    def obj(t):
        try:
            g = dy_spectrum(nu, *_unpack(t), dt=dt)
        except Exception:
            return 1e10
        if not np.all(np.isfinite(g)) or np.any(g <= 0):
            return 1e10
        return float(np.mean(np.log(g) + I / g))

    if starts is None:
        starts = [(om, ka) for om in 2 * np.pi / np.array([.25, .5, 1., 2.]) for ka in (4., 25.)]
    best = None
    for om, ka in starts:
        t0 = _pack([sd / np.sqrt(dt) * .8, .3, om, .2, ka, (sd * .3) ** 2])
        r = minimize(obj, t0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10))
        r = minimize(obj, r.x, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-7, fatol=1e-12))
        if best is None or r.fun < best.fun:
            best = r
    est = dict(zip(_NAMES, _unpack(best.x)))
    est['objective'] = best.fun
    return est


def true_whittle_params(p: Params):
    return dict(sigma_f=p.sigma0, eta=p.eta, omega=p.omega, zeta=p.zeta, kappa_u=p.kappa_u,
                w_u=linear_innovation_var_u(p))


# --------------------------------------------------------------------------- option pricing
def black_scholes_call(s0, k, r, q, vol, tau):
    if tau == 0:
        return max(s0 - k, 0.)
    if vol == 0:
        return max(s0 * np.exp(-q * tau) - k * np.exp(-r * tau), 0.)
    d1 = (np.log(s0 / k) + (r - q + .5 * vol ** 2) * tau) / (vol * np.sqrt(tau))
    return float(s0 * np.exp(-q * tau) * norm.cdf(d1) - k * np.exp(-r * tau) * norm.cdf(d1 - vol * np.sqrt(tau)))


def implied_vol(price, s0, k, r, q, tau):
    lo = max(s0 * np.exp(-q * tau) - k * np.exp(-r * tau), 0.)
    if price <= lo + 1e-10:
        return np.nan
    return brentq(lambda s: black_scholes_call(s0, k, r, q, s, tau) - price, 1e-4, 5.)


def risk_neutral_mc(p: Params, spot, strikes, tau, state=(0., 0., 0.), paths=100000, steps=63,
                    seed=123, shared_wu=True):
    """Risk-neutral MC of European calls conditional on (x0, v0, u0) and spot P0.
    Q-dynamics of (x, v, u) equal the P-dynamics (Proposition 2).  log P increment uses the
    exact one-step compensator; shared_wu=False reproduces the pilot's (incorrect) independent draw."""
    strikes = np.atleast_1d(np.asarray(strikes, float))
    rng = np.random.default_rng(seed)
    dt = tau / steps
    st = Stepper(p, dt)
    x = np.full(paths, state[0], float)
    v = np.full(paths, state[1], float)
    u = np.full(paths, state[2], float)
    lp = np.full(paths, np.log(spot))
    rt = np.sqrt(dt)
    # Joint law of (int_0^dt dW^U, int_0^dt e^{-kappa(dt-s)} dW^U): the first enters log P,
    # the second (scaled) is the exact OU shock of u.  Same Brownian path, exact covariance.
    ku = p.kappa_u
    v_ou = (1 - np.exp(-2 * ku * dt)) / (2 * ku)
    c_ou = (1 - np.exp(-ku * dt)) / ku
    b1 = c_ou / np.sqrt(v_ou)
    b2 = np.sqrt(max(dt - b1 ** 2, 0.))
    for _ in range(steps):
        sf = sig_f(x, u, p)
        lam = intensity(x, p)
        cnt = rng.poisson(lam * dt)
        j = sum_jumps(rng, cnt, p)
        zf, zx, zv, zu, zp = (rng.normal(size=paths) for _ in range(5))
        dW_u = b1 * zu + b2 * zp if shared_wu else rt * rng.normal(size=paths)
        lp += ((p.r - p.q - lam * p.m_j - .5 * (sf * sf + p.sigma_u ** 2)) * dt
               + sf * rt * zf + p.sigma_u * dW_u + j)
        x, v, u = st.xvu(x, v, u, zx, zv, zu, j)
    S = np.exp(lp)
    disc = np.exp(-p.r * tau)
    pay = disc * np.maximum(S[:, None] - strikes[None, :], 0.)
    fwd = disc * S
    # control variate: discounted terminal price has known mean spot*exp(-q tau) (Proposition 2)
    target = spot * np.exp(-p.q * tau)
    fc = fwd - fwd.mean()
    beta = (fc[:, None] * (pay - pay.mean(0))).mean(0) / (fc @ fc / paths)
    adj = pay - beta[None, :] * (fwd - target)[:, None]
    return dict(call=pay.mean(0), call_se=pay.std(0, ddof=1) / np.sqrt(paths),
                call_cv=adj.mean(0), call_cv_se=adj.std(0, ddof=1) / np.sqrt(paths),
                disc_spot=float(fwd.mean()), disc_spot_se=float(fwd.std(ddof=1) / np.sqrt(paths)),
                target=float(spot * np.exp(-p.q * tau)), strikes=strikes, state=tuple(state))


def levy_call_fourier(p: Params, spot, k, tau):
    """Exact call price in the Levy restriction (beta = 0) via Gil-Pelaez inversion.
    log P_T = log P_0 + (r-q-nu/2-lam m_J) tau + sqrt(nu) W_tau + J_tau,  nu = sigma0^2 + sigma_u^2."""
    nu_ = p.sigma0 ** 2 + p.sigma_u ** 2
    lam = p.lam0
    x0 = np.log(spot)
    drift = (p.r - p.q - .5 * nu_ - lam * p.m_j) * tau

    def psi(w):
        return (p.gamma_p * (1 - 1j * p.theta_plus * w) ** (-p.k_plus)
                + (1 - p.gamma_p) * (1 + 1j * p.theta_minus * w) ** (-p.k_minus))

    def cf(w):
        return np.exp(1j * w * (x0 + drift) - .5 * nu_ * w * w * tau + lam * tau * (psi(w) - 1))

    lk = np.log(k)
    fwd = spot * np.exp((p.r - p.q) * tau)
    i2 = quad(lambda w: (np.exp(-1j * w * lk) * cf(w) / (1j * w)).real, 1e-10, 400, limit=800)[0]
    i1 = quad(lambda w: (np.exp(-1j * w * lk) * cf(w - 1j) / (1j * w * fwd)).real, 1e-10, 400, limit=800)[0]
    P2 = .5 + i2 / np.pi
    P1 = .5 + i1 / np.pi
    return float(spot * np.exp(-p.q * tau) * P1 - k * np.exp(-p.r * tau) * P2)


# --------------------------------------------------------------------------- good-deal diagnostics
def good_deal_diagnostics(p: Params, years=400, seed=7, h=1.0):
    """Instantaneous P-excess return e_t and the market price of risk it requires.
    theta_F = e/sigma_F is the kernel of the paper's Q (all premium on W^F);
    theta_min = e/sqrt(sigma_F^2+sigma_u^2) is the minimal-norm diffusive kernel."""
    sim = simulate_physical(p, years * p.days_per_year, seed, burn=252)
    x, u, v = sim['x'], sim['u'], sim['v']
    sf = sig_f(x, u, p)
    e = (p.mu_f - (p.r - p.q) + v - p.kappa_u * u + .5 * p.sigma_u ** 2 + intensity(x, p) * p.m_j)
    th_f = e / sf
    th_min = e / np.sqrt(sf ** 2 + p.sigma_u ** 2)
    mom = stationary_moments(p)
    sig_bar_med = float(np.sqrt(np.median(sf ** 2) + p.sigma_u ** 2))
    lhs = mom['var_v'] + p.kappa_u ** 2 * mom['var_u']
    R = p.eta ** 2 / (4 * p.zeta ** 2 * p.omega ** 2 * p.sigma0 ** 2)
    return dict(rms_theta_F=float(np.sqrt(np.mean(th_f ** 2))), rms_theta_min=float(np.sqrt(np.mean(th_min ** 2))),
                sd_theta_min=float(th_min.std()),
                sd_x=np.sqrt(mom['var_x']), sd_v=np.sqrt(mom['var_v']), sd_u=np.sqrt(mom['var_u']),
                var_v_plus_k2var_u=lhs, sd_e_theory=float(np.sqrt(lhs)),
                bound_rhs_h1=sig_bar_med ** 2 * h ** 2, sig_bar_median=sig_bar_med,
                sd_x_bound=h * sig_bar_med / p.omega, sd_u_bound=h * sig_bar_med / p.kappa_u,
                spectral_peak_ratio=R, peak_ratio_bound=h ** 2 * sig_bar_med ** 2 / (p.zeta * p.omega * p.sigma0 ** 2),
                emp_sd_x=float(x.std()), emp_sd_v=float(v.std()), emp_sd_u=float(u.std()))


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def params_dict(p: Params):
    return asdict(p)
