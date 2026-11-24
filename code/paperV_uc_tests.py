#!/usr/bin/env python3
"""Paper V, open case 6: fair tests for the Clark and Harvey models.

python code/paperV_uc_tests.py --part harvey --series US_GDP --boot 99     (run from the package root)
python code/paperV_uc_tests.py --part mnz
python code/paperV_uc_tests.py --part summary

(i) Harvey (1989): likelihood-ratio test of 'no cycle' (cycle shock variance zero, which removes the cycle)
    against the damped stochastic cycle, with a parametric bootstrap from the fitted null model
    (local linear trend + irregular), the same logic as our structural test.  Full samples and samples to 2019.
(ii) Clark (1987) with correlated trend and cycle shocks, as in Morley, Nelson and Zivot (2003):
    y_t = tau_t + c_t, tau_t = mu + tau_{t-1} + eta_t, c_t = phi1 c_{t-1} + phi2 c_{t-2} + e_t, corr(eta, e) = rho.
    Exact Gaussian MLE (Kalman filter), standard errors from the numerical Hessian.
"""
from __future__ import annotations

import argparse
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
from scipy.optimize import minimize
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC

import macro_controls as M
from us_jumps import load_prices

OUT = Path('results_paperV')


def proper_init(m):
    """Exact diffuse start for the trend (level and slope); stationary start for the cycle states, from their
    long-run variance.  The statsmodels default (approximate diffuse for all states) lets a deterministic damped
    wave with free initial values fit the first years of the sample."""
    from statsmodels.tsa.statespace.initialization import Initialization
    ks = m.k_states
    init = Initialization(ks)
    init.set((0, 2), 'diffuse')
    if ks > 2:
        init.set((2, ks), 'stationary')
    m.ssm.initialization = init
    return m
PB = {'q': (6, 48), 'm': (18, 144)}
FK = {'SP500': 'q', 'US_GDP': 'q', 'US_INDPRO': 'm', 'US_UNRATE': 'm'}


def load_series(key, end=None):
    if key == 'SP500':
        px = load_prices('data/us/GSPC.csv').resample('QE').last().dropna()
        if end:
            px = px[px.index <= end]
        return 100 * np.log(px.values)
    fname, fk, lg, st, _ = M.SERIES[key]
    y, _ = M.load(Path('data_macro') / f'{fname}.csv', fk, lg, st, end)
    return np.asarray(y) * (100 if lg else 1)


# ---------------------------------------------------------------- (i) Harvey with a test
def fit_best(m, v, kind):
    best = None
    shares = (.1, .5, .9) if kind == 'alt' else (.1, .5)
    for share in shares:
        sp = np.array(m.start_params, float)
        for i, n in enumerate(m.param_names):
            sp[i] = {'sigma2.level': v * (1 - share), 'sigma2.trend': v * .01, 'sigma2.cycle': v * share,
                     'sigma2.irregular': v * (.1 if kind == 'alt' else share), 'damping.cycle': .9}.get(n, sp[i])
        try:
            r = m.fit(start_params=sp, disp=False, maxiter=1000)
        except Exception:
            continue
        if np.isfinite(r.llf) and (best is None or r.llf > best.llf):
            best = r
    return best


def harvey_lr(y, pb):
    v = np.var(np.diff(y))
    alt = UC(y, level=True, stochastic_level=True, trend=True, stochastic_trend=True, cycle=True, stochastic_cycle=True,
             damped_cycle=True, irregular=True, cycle_period_bounds=pb)
    null = UC(y, level=True, stochastic_level=True, trend=True, stochastic_trend=True, irregular=True)
    proper_init(alt); proper_init(null)
    ra, r0 = fit_best(alt, v, 'alt'), fit_best(null, v, 'null')
    # the null is nested (zero cycle shocks): also start the null fit from the alternative's trend/irregular
    # estimates, so that a failed null optimization cannot inflate the statistic
    pa = dict(zip(alt.param_names, ra.params))
    st = np.array([pa['sigma2.irregular'], pa['sigma2.level'], pa['sigma2.trend']])
    try:
        r1 = null.fit(start_params=np.maximum(st, 1e-8), disp=False, maxiter=1000)
        if np.isfinite(r1.llf) and r1.llf > r0.llf:
            r0 = r1
    except Exception:
        pass
    return max(2 * (ra.llf - r0.llf), 0.), ra, r0, null


def _boot(args):
    params, n, y0, pb, seed = args
    rng = np.random.default_rng(seed)
    sl, st, si = params
    lvl, tr = y0
    ys = np.empty(n)
    for t in range(n):
        ys[t] = lvl + np.sqrt(si) * rng.normal()
        lvl = lvl + tr + np.sqrt(sl) * rng.normal()
        tr = tr + np.sqrt(st) * rng.normal()
    return harvey_lr(ys, pb)[0]


def run_harvey(key, end, boot, workers):
    y = load_series(key, end)
    pb = PB[FK[key]]
    lr, ra, r0, null = harvey_lr(y, pb)
    p0 = dict(zip(null.param_names, map(float, r0.params)))
    pa = dict(zip(ra.model.param_names, map(float, ra.params)))
    params = (p0['sigma2.level'], p0['sigma2.trend'], p0['sigma2.irregular'])
    y0 = (float(y[0]), float(np.mean(np.diff(y))))
    with Pool(workers) as p:
        bb = np.array(p.map(_boot, [(params, len(y), y0, pb, 9000 + b) for b in range(boot)], chunksize=2))
    dt = {'q': 4, 'm': 12}[FK[key]]
    np.save(OUT / f'harvey_boot_{key}{"_" + end[:4] if end else ""}.npy', bb)
    return dict(series=key, end=end, n=len(y), lr=float(lr), boot_p=float((1 + np.sum(bb >= lr)) / (boot + 1)),
                boot_median=float(np.median(bb)), boot_max=float(np.max(bb)),
                boot_q95=float(np.quantile(bb, .95)), alt_params=pa, null_params=p0,
                period_years=float(2 * np.pi / pa['frequency.cycle'] / dt), damping=pa['damping.cycle'],
                cycle_var=pa['sigma2.cycle'])


# ---------------------------------------------------------------- (ii) Clark with correlated shocks (MNZ)
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.tools import constrain_stationary_univariate, unconstrain_stationary_univariate


class MNZ(MLEModel):
    """y_t = tau_t + c_t; tau_t = mu + tau_{t-1} + eta_t; c_t = phi1 c_{t-1} + phi2 c_{t-2} + e_t; corr(eta, e) = rho.
    rho = 0 gives the Clark model with a random-walk trend; free rho is Morley, Nelson and Zivot (2003)."""

    def __init__(self, y, free_rho=True):
        super().__init__(y, k_states=3, k_posdef=2)
        self.free_rho = free_rho
        self['design'] = np.array([[1., 1., 0.]])
        self['obs_cov'] = np.zeros((1, 1))
        self['selection'] = np.array([[1., 0.], [0., 1.], [0., 0.]])
        self['transition', 2, 1] = 1.
        self['transition', 0, 0] = 1.
        from statsmodels.tsa.statespace.initialization import Initialization
        init = Initialization(3)
        init.set(0, 'diffuse')
        init.set((1, 3), 'stationary')
        self.ssm.initialization = init
        dy = np.diff(np.asarray(y))
        self._start = np.array([dy.mean(), dy.std(), dy.std() * .5, -.5 if free_rho else 0., 1.3, -.5])

    @property
    def param_names(self):
        return ['mu', 'sigma.eta', 'sigma.e', 'rho', 'phi1', 'phi2']

    @property
    def start_params(self):
        return self._start

    def transform_params(self, u):
        c = np.array(u, float).copy()
        c[1:3] = np.abs(u[1:3])
        c[3] = np.tanh(u[3]) if self.free_rho else 0.
        c[4:6] = -constrain_stationary_univariate(np.array(u[4:6]))[::1] * -1
        return c

    def untransform_params(self, c):
        u = np.array(c, float).copy()
        u[3] = np.arctanh(np.clip(c[3], -.999, .999)) if self.free_rho else 0.
        u[4:6] = unconstrain_stationary_univariate(np.array(c[4:6]))
        return u

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        mu, se, sc, rho, p1, p2 = params
        self['state_intercept'] = np.array([[mu], [0.], [0.]])
        self['transition', 1, 1] = p1
        self['transition', 1, 2] = p2
        self['state_cov'] = np.array([[se ** 2, rho * se * sc], [rho * se * sc, sc ** 2]])


def fit_mnz(y, free_rho):
    m = MNZ(y, free_rho)
    dy = np.diff(y)
    best = None
    for rho0 in ((-.9, -.5, 0., .5) if free_rho else (0.,)):
        for ph in ((1.3, -.5), (.5, 0.), (1.5, -.7), (.9, .05)):
            st = np.array([dy.mean(), dy.std() * .9, dy.std() * .5, rho0, ph[0], ph[1]])
            try:
                r = m.fit(start_params=st, disp=False, maxiter=2000, method='nm')
                r = m.fit(start_params=r.params, disp=False, maxiter=500, method='bfgs')
            except Exception:
                continue
            if np.isfinite(r.llf) and (best is None or r.llf > best.llf):
                best = r
    return best


def run_mnz(key, end=None):
    y = load_series(key, end)
    r1, r0 = fit_mnz(y, True), fit_mnz(y, False)
    p = r1.params
    C = np.asarray(r1.cov_params())
    phi1, phi2, rho = float(p[4]), float(p[5]), float(p[3])
    g = np.array([2 * phi1, 4.])
    se_disc = float(np.sqrt(max(g @ C[4:6, 4:6] @ g, 0))) if np.all(np.isfinite(C[4:6, 4:6])) else float('nan')
    rt = np.roots([1, -phi1, -phi2]); cx = bool(np.any(np.abs(rt.imag) > 1e-12))
    dtn = {'q': 4, 'm': 12}[FK[key]]
    bse = np.sqrt(np.clip(np.diag(C), 0, None))
    return dict(series=key, end=end, n=len(y), llf=float(r1.llf), llf_rho0=float(r0.llf), lr_rho=float(2 * (r1.llf - r0.llf)),
                mu=float(p[0]), sigma_eta=float(p[1]), sigma_e=float(p[2]), rho=rho, se_rho=float(bse[3]),
                phi1=phi1, se1=float(bse[4]), phi2=phi2, se2=float(bse[5]),
                disc=float(phi1 ** 2 + 4 * phi2), se_disc=se_disc, complex=cx,
                period_years=float(2 * np.pi / abs(np.angle(rt[0])) / dtn) if cx else None,
                roots=[[float(z.real), float(z.imag)] for z in rt],
                clark_rw_phi1=float(r0.params[4]), clark_rw_phi2=float(r0.params[5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True)
    ap.add_argument('--series', default='SP500,US_GDP,US_INDPRO,US_UNRATE')
    ap.add_argument('--boot', type=int, default=99)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--end', default='')
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    end = a.end or None
    if a.part == 'harvey':
        for key in a.series.split(','):
            r = run_harvey(key, end, a.boot, a.workers)
            (OUT / f'harvey_test_{key}{"_" + end[:4] if end else ""}.json').write_text(json.dumps(r, indent=1))
            print(key, end, round(r['lr'], 2), r['boot_p'], round(r['period_years'], 2), r['cycle_var'], flush=True)
    elif a.part == 'mnz':
        res = {}
        for key in a.series.split(','):
            for e in (None, '2019-12-31'):
                r = run_mnz(key, e)
                res[f'{key}{"_2019" if e else ""}'] = r
                print(key, e, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('roots',)}, flush=True)
        (OUT / 'mnz.json').write_text(json.dumps(res, indent=1))
    else:
        summ = {'harvey': {}, 'mnz': json.load(open(OUT / 'mnz.json')) if (OUT / 'mnz.json').exists() else {}}
        for f in sorted(OUT.glob('harvey_test_*.json')):
            k = f.stem.replace('harvey_test_', '')
            r = json.load(open(f))
            bb = np.load(OUT / f'harvey_boot_{k}.npy')
            ok = bb[bb < 500]  # draws above 500 are numerical failures (degenerate likelihood with damping at 1)
            r['boot_failed'] = int(len(bb) - len(ok))
            r['boot_p_valid'] = float((1 + np.sum(ok >= r['lr'])) / (len(ok) + 1))
            r['boot_q95_valid'] = float(np.quantile(ok, .95))
            summ['harvey'][k] = r
        (OUT / 'uc_tests_summary.json').write_text(json.dumps(summ, indent=1))
        for k, v in summ['harvey'].items():
            print(k, round(v['lr'], 1), v['boot_p'], round(v['boot_p_valid'], 3), v['boot_failed'], round(v['boot_q95_valid'], 1),
                  round(v['period_years'], 2), round(v['alt_params']['damping.cycle'], 3), v['cycle_var'])


if __name__ == '__main__':
    main()
