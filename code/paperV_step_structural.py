#!/usr/bin/env python3
"""Paper V, open case 3: response of our structural model to a permanent 5% shock.

python code/paperV_step_structural.py      (run from the package root)

Parameters: oscillation-restricted Whittle estimates for US real GDP, data to 2019 (as in macro_figure.py).
Input: a series that is flat and then rises permanently by log(1.05) at t0 (no noise, no drift).
Output: filtered (real time) and smoothed means of the trend f, the cycle x and the irregular part u,
with the posterior standard deviation of x (band = +/- 1.96 s.d.).  The true cycle is zero.
Saves results_paperV/step_structural.json and redraws fig_step_response with the structural responses.
"""
import json
from pathlib import Path

import numpy as np

import macro_controls as M
import structural_pricing as S

OUT = Path('results_paperV')
DT = .25


def estimate_gdp():
    fname, fk, lg, st, _ = M.SERIES['US_GDP']
    y_pre, _ = M.load(Path('data_macro') / f'{fname}.csv', fk, lg, st, '2019-12-31')
    y_pre = np.asarray(y_pre)
    c = .01 / np.diff(y_pre).std()
    M.set_bounds(); S.BOUNDS['zeta'] = (.03, M.ZETA_OSC)
    starts = [(2 * np.pi / pp, ka) for pp in (2., 4., 8., 15.) for ka in (.5, 5.)]
    e = S.whittle_estimate(np.exp(c * (y_pre - y_pre[0])), dt=DT, starts=starts)
    M.set_bounds()
    return e, c


def kalman_states(y, a, mu=0.):
    """State (f, x, v, u); exact observation y = f + x + u.  Returns filtered/smoothed means and variances."""
    p = S.Params(omega=a['omega'], zeta=a['zeta'], eta=a['eta'])
    Phi, Qd = S.cycle_discretisation(p, DT)
    al = np.exp(-a['kappa_u'] * DT)
    T = np.zeros((4, 4)); T[0, 0] = 1; T[1:3, 1:3] = Phi; T[3, 3] = al
    Q = np.zeros((4, 4)); Q[0, 0] = a['sigma_f'] ** 2 * DT; Q[1:3, 1:3] = Qd; Q[3, 3] = a['w_u']
    c = np.array([mu, 0, 0, 0]); Z = np.array([1., 1., 0., 1.])
    vx = a['eta'] ** 2 / (4 * a['zeta'] * a['omega'] ** 3); vv = a['eta'] ** 2 / (4 * a['zeta'] * a['omega'])
    vu = a['w_u'] / max(1 - al ** 2, 1e-12)
    n = len(y)
    mf = np.zeros((n, 4)); Pf = np.zeros((n, 4, 4)); mp = np.zeros((n, 4)); Pp = np.zeros((n, 4, 4))
    m = np.array([y[0], 0, 0, 0.]); P = np.diag([vx + vu, vx, vv, vu]); P[0, 1] = P[1, 0] = -vx; P[0, 3] = P[3, 0] = -vu
    mf[0], Pf[0] = m, P
    for k in range(1, n):
        mp[k] = T @ mf[k - 1] + c; Pp[k] = T @ Pf[k - 1] @ T.T + Q
        e = y[k] - Z @ mp[k]; Sk = Z @ Pp[k] @ Z; K = Pp[k] @ Z / Sk
        mf[k] = mp[k] + K * e; Pf[k] = Pp[k] - np.outer(K, K) * Sk; Pf[k] = .5 * (Pf[k] + Pf[k].T)
    ms = mf.copy(); Ps = Pf.copy()
    for k in range(n - 2, -1, -1):
        G = Pf[k] @ T.T @ np.linalg.pinv(Pp[k + 1])
        ms[k] = mf[k] + G @ (ms[k + 1] - mp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return mf, Pf, ms, Ps


def main():
    e, c = estimate_gdp()
    n, t0, jump = 200, 100, np.log(1.05)
    y = np.where(np.arange(n) >= t0, jump, 0.) * c
    mf, Pf, ms, Ps = kalman_states(y, e)
    k = 100 / c
    t = np.arange(n) - t0
    res = dict(params=dict((kk, float(v)) for kk, v in e.items() if isinstance(v, (int, float))), scale=float(c),
               t=t.tolist(),
               cycle_rt=(k * mf[:, 1]).tolist(), cycle_rt_sd=(k * np.sqrt(np.maximum(Pf[:, 1, 1], 0))).tolist(),
               cycle_sm=(k * ms[:, 1]).tolist(), cycle_sm_sd=(k * np.sqrt(np.maximum(Ps[:, 1, 1], 0))).tolist(),
               trend_rt=(k * mf[:, 0]).tolist(), irr_rt=(k * mf[:, 3]).tolist(),
               trend_sm=(k * ms[:, 0]).tolist(), irr_sm=(k * ms[:, 3]).tolist())
    i0 = t0
    res['summary'] = dict(
        cycle_rt_at_shock=float(k * mf[i0, 1]), trend_rt_at_shock=float(k * mf[i0, 0]), irr_rt_at_shock=float(k * mf[i0, 3]),
        cycle_rt_after_8q=float(k * mf[i0 + 8, 1]), trend_rt_after_8q=float(k * mf[i0 + 8, 0]),
        cycle_sm_before=float(k * ms[i0 - 1, 1]), cycle_sm_at_shock=float(k * ms[i0, 1]),
        max_abs_cycle_rt=float(np.max(np.abs(k * mf[:, 1]))), max_abs_cycle_sm=float(np.max(np.abs(k * ms[:, 1]))),
        band_sd_rt_steady=float(k * np.sqrt(Pf[i0 + 40, 1, 1])), band_sd_sm_mid=float(k * np.sqrt(Ps[i0 + 40, 1, 1])),
        trend_rt_after_20q=float(k * mf[i0 + 20, 0]), period=float(2 * np.pi / (e['omega'] * np.sqrt(1 - e['zeta'] ** 2))),
        zeta=float(e['zeta']))
    (OUT / 'step_structural.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['summary'], indent=1))


if __name__ == '__main__':
    main()
