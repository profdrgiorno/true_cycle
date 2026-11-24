#!/usr/bin/env python3
"""Paper V: recovery of a known true cycle, and the response of each method to a permanent 5% shock.

python code/paperV_recovery.py --out results_paperV --reps 100 --workers 2

Part 1 (true cycle known): quarterly DGP 'Random walk + genuine cycle' of filters.py (period 5 years,
zeta = 0.1, sd of cycle 2.5%, AR(1) irregular).  For each replication we compare with the TRUE cycle x_t:
  HP (lambda = 1600, two-sided), Hamilton (h = 8, p = 4, one-sided), and the structural model
  (Whittle estimates, then the Kalman filter = real time, and the RTS smoother = two-sided).
Statistics: correlation with x_t, correlation with the increment dx_t, and the ratio sd(estimate)/sd(x).
The same statistics are computed for the 'Random walk' DGP, where the true cycle is zero: there we report
the sd of each estimated cycle (any non-zero value is spurious).
Part 2 (deterministic): a series that is flat and then rises permanently by 5% at t = 100 (no noise).
The true cycle is zero at every date.  We plot HP and Hamilton 'cycles'.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from statsmodels.tsa.filters.hp_filter import hpfilter

import structural_pricing as S
from filters import DGPS, DT, hamilton, set_bounds, simulate, whittle_null

CV95 = 9.59291062936979  # bootstrap 95% critical value of the cycle LR under the random walk, n = 300 (filters_summary.json)

H, P = 8, 4


def simulate_with_truth(dgp, n, rng):
    """Same DGP as filters.simulate, but also returns the true cycle x_t."""
    f = np.cumsum(dgp['sig_f'] * rng.normal(size=n))
    from scipy.signal import lfilter
    u = lfilter([1.], [1., -dgp['rho_u']], dgp['sig_u'] * rng.normal(size=n)) if dgp['sig_u'] > 0 else np.zeros(n)
    x = np.zeros(n)
    if dgp['eta'] > 0:
        om = 2 * np.pi / dgp['period'] / np.sqrt(1 - dgp['zeta'] ** 2)
        eta = dgp['sd_x'] * np.sqrt(4 * dgp['zeta'] * om ** 3)
        p = S.Params(omega=om, zeta=dgp['zeta'], eta=eta)
        Phi, Qd = S.cycle_discretisation(p, DT)
        L = np.linalg.cholesky(Qd)
        s = np.zeros(2)
        for t in range(n):
            s = Phi @ s + L @ rng.normal(size=2)
            x[t] = s[0]
    return f + x + u, x


def kalman_cycle(y, a):
    """State (f, x, v, u); y = f + x + u exactly.  Returns filtered and RTS-smoothed cycle x_t."""
    p = S.Params(omega=a['omega'], zeta=a['zeta'], eta=a['eta'])
    Phi, Qd = S.cycle_discretisation(p, DT)
    al = np.exp(-a['kappa_u'] * DT)
    T = np.zeros((4, 4)); T[0, 0] = 1; T[1:3, 1:3] = Phi; T[3, 3] = al
    Q = np.zeros((4, 4)); Q[0, 0] = a['sigma_f'] ** 2 * DT; Q[1:3, 1:3] = Qd; Q[3, 3] = a['w_u']
    mu = float(np.mean(np.diff(y)))
    c = np.array([mu, 0, 0, 0])
    Z = np.array([1., 1., 0., 1.])
    vx = a['eta'] ** 2 / (4 * a['zeta'] * a['omega'] ** 3)
    vv = a['eta'] ** 2 / (4 * a['zeta'] * a['omega'])
    vu = a['w_u'] / max(1 - al ** 2, 1e-12)
    m = np.array([y[0], 0, 0, 0.])
    Pm = np.diag([vx + vu, vx, vv, vu])
    Pm[0, 1] = Pm[1, 0] = -vx; Pm[0, 3] = Pm[3, 0] = -vu
    n = len(y)
    mf = np.zeros((n, 4)); Pf = np.zeros((n, 4, 4)); mp = np.zeros((n, 4)); Pp = np.zeros((n, 4, 4))
    mf[0], Pf[0] = m, Pm
    for k in range(1, n):
        mp[k] = T @ mf[k - 1] + c
        Pp[k] = T @ Pf[k - 1] @ T.T + Q
        e = y[k] - Z @ mp[k]
        Sk = Z @ Pp[k] @ Z
        K = Pp[k] @ Z / Sk
        mf[k] = mp[k] + K * e
        Pf[k] = Pp[k] - np.outer(K, K) * Sk
        Pf[k] = .5 * (Pf[k] + Pf[k].T)
    ms = mf.copy()
    for k in range(n - 2, -1, -1):
        G = Pf[k] @ T.T @ np.linalg.pinv(Pp[k + 1])
        ms[k] = mf[k] + G @ (ms[k + 1] - mp[k + 1])
    return mf[:, 1], ms[:, 1]


def stats(est, x):
    est = np.asarray(est); x = np.asarray(x)
    out = dict(sd=float(np.std(est)))
    if np.std(x) > 0:
        out['corr_level'] = float(np.corrcoef(est, x)[0, 1])
        out['corr_incr'] = float(np.corrcoef(np.diff(est), np.diff(x))[0, 1])
        out['sd_ratio'] = float(np.std(est) / np.std(x))
    return out


def job(args):
    name, seed, n = args
    rng = np.random.default_rng(seed)
    y, x = simulate_with_truth(DGPS[name], n, rng)
    set_bounds()
    starts = [(2 * np.pi / pp, ka) for pp in (2., 4., 8., 15.) for ka in (.5, 5.)]
    a = S.whittle_estimate(np.exp(y - y[0]), dt=DT, starts=starts)
    xf, xs = kalman_cycle(y, a)
    n0 = whittle_null(np.diff(y))
    J = (len(y) - 2) // 2
    lr = float(max(2 * J * (n0['objective'] - a['objective']), 0.))
    detected = lr > CV95
    hp = hpfilter(y, 1600)[0]
    ham = hamilton(y, H, P)
    off = H + P - 1
    burn = 20  # drop the Kalman start-up
    r = {'HP': stats(hp[off:], x[off:]), 'Hamilton': stats(ham, x[off:]),
         'Structural (real time)': stats(xf[off:], x[off:]), 'Structural (smoothed)': stats(xs[off:], x[off:])}
    r['HP_full'] = stats(hp[burn:], x[burn:])
    z = np.zeros(len(x) - off)
    if detected:
        r['Structural (test, then smooth)'] = stats(xs[off:], x[off:])
    elif np.std(x) == 0:
        r['Structural (test, then smooth)'] = dict(sd=0.)
    else:
        r['Structural (test, then smooth)'] = dict(sd=0., corr_level=0., corr_incr=0., sd_ratio=0.)
    r['detected'] = dict(rate=float(detected))
    return name, r


def summarise(rows):
    out = {}
    for name, r in rows:
        for m, d in r.items():
            for k, v in d.items():
                out.setdefault(name, {}).setdefault(m, {}).setdefault(k, []).append(v)
    return {nm: {m: {k: dict(median=float(np.median(v)), mean=float(np.mean(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)))
                     for k, v in d.items()} for m, d in blk.items()} for nm, blk in out.items()}


def step_demo(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n, t0, jump = 200, 100, np.log(1.05)
    y = np.where(np.arange(n) >= t0, jump, 0.)
    hp = hpfilter(y, 1600)[0]
    X = np.column_stack([np.ones(n - H - P + 1)] + [y[P - 1 - j:n - H - j] for j in range(P)])
    # with a noiseless step the Hamilton regression is collinear; use the population projection for a
    # random walk (coefficient 1 on y_{t-h}, 0 elsewhere), which is Hamilton's own benchmark case
    ham = np.full(n, np.nan)
    ham[H:] = y[H:] - y[:-H]
    t = np.arange(n) - t0
    d = dict(t=t.tolist(), hp=hp.tolist(), hamilton=[None if np.isnan(v) else float(v) for v in ham],
             hp_quarter_before=float(hp[t0 - 1]), hp_8_before=float(hp[t0 - 8]), hp_8_after=float(hp[t0 + 8]),
             hp_before_shock_max=float(np.max(np.abs(hp[:t0]))), hp_at_shock=float(hp[t0]),
             hp_cum_abs=float(np.sum(np.abs(hp))), hamilton_quarters_nonzero=int(np.sum(np.abs(np.nan_to_num(ham)) > 1e-12)))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.axhline(0, color='#888888', lw=.8)
    ax.plot(t, 100 * hp, color='#2a6fb0', lw=2, label='HP cycle ($\\lambda=1600$)')
    ax.plot(t, 100 * ham, color='#c4572a', lw=2, label='Hamilton cycle ($h=8$)')
    ax.plot(t, np.zeros(n), color='#222222', lw=1.2, ls='--', label='True cycle (zero)')
    ax.axvline(0, color='#888888', lw=.8, ls=':')
    ax.set_xlim(-40, 40)
    ax.set_xlabel('Quarters relative to the permanent 5% shock')
    ax.set_ylabel('Reported cycle (%)')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / 'fig_step_response.pdf'); fig.savefig(out / 'fig_step_response.png', dpi=180)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('results_paperV'))
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(nm, 20261123 + 1000 * i + s, a.n) for i, nm in enumerate(['Random walk + genuine cycle', 'Random walk'])
            for s in range(a.reps)]
    with Pool(a.workers) as pool:
        rows = pool.map(job, jobs, chunksize=2)
    res = dict(reps=a.reps, n_quarters=a.n, recovery=summarise(rows), step=step_demo(a.out))
    (a.out / 'paperV_recovery.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['recovery'], indent=1)[:4000])
    print({k: v for k, v in res['step'].items() if k not in ('t', 'hp', 'hamilton')})


if __name__ == '__main__':
    main()
