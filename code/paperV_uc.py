#!/usr/bin/env python3
"""Paper V: Clark (1987) and Harvey (1989) unobserved-components models under the same controls.

python code/paperV_uc.py --part mc       # random walk and planted cycle (known truth)
python code/paperV_uc.py --part placebo  # S&P 500 and US series, real vs shuffled
python code/paperV_uc.py --part summary  # merge into results_paperV/uc_summary.json
python code/paperV_uc.py --part clark    # AR(2) estimates, standard errors and roots of the Clark cycle (Table 6)

Clark (1987): local linear trend (stochastic level and slope) + AR(2) cycle, independent shocks.
Harvey (1989), Harvey and Jaeger (1993): the same trend + damped stochastic trigonometric cycle + irregular.
Both are estimated by exact Gaussian maximum likelihood (Kalman filter, statsmodels), from three starting
points that put 10%, 50% and 90% of the growth-rate variance on the cycle; the best likelihood is kept.
The cycle is the smoothed (two-sided) state.  Series are in 100 x log (unemployment: percentage points).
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
from statsmodels.tsa.statespace.structural import UnobservedComponents as UC

import macro_controls as M
from us_jumps import load_prices
from paperV_recovery import simulate_with_truth
from filters import DGPS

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


def fit(y, kind, pbounds):
    if kind == 'Clark':
        m = UC(y, level=True, stochastic_level=True, trend=True, stochastic_trend=True, autoregressive=2)
        proper_init(m)
    else:
        m = UC(y, level=True, stochastic_level=True, trend=True, stochastic_trend=True, cycle=True, stochastic_cycle=True,
               damped_cycle=True, irregular=True, cycle_period_bounds=pbounds)
    proper_init(m)
    v = np.var(np.diff(y))
    best = None
    for share in (.1, .5, .9):
        sp = np.array(m.start_params, float)
        for i, n in enumerate(m.param_names):
            sp[i] = {'sigma2.level': v * (1 - share), 'sigma2.trend': v * .01, 'sigma2.ar': v * share, 'sigma2.cycle': v * share,
                     'sigma2.irregular': v * .1, 'ar.L1': 1.3, 'ar.L2': -.5, 'damping.cycle': .9}.get(n, sp[i])
        try:
            r = m.fit(start_params=sp, disp=False, maxiter=1000)
        except Exception:
            continue
        if np.isfinite(r.llf) and (best is None or r.llf > best.llf):
            best = r
    c = best.autoregressive.smoothed if kind == 'Clark' else best.cycle.smoothed
    p = dict(zip(m.param_names, map(float, best.params)))
    if kind == 'Clark':
        a1, a2 = p['ar.L1'], p['ar.L2']
        period = float(2 * np.pi / np.arccos(a1 / (2 * np.sqrt(-a2)))) if (a1 ** 2 + 4 * a2 < 0 and a2 < 0) else np.nan
    else:
        period = float(2 * np.pi / p['frequency.cycle'])
    return np.asarray(c), period, p


# ---------------------------------------------------------------- known truth
def mc_job(args):
    name, seed, n = args
    rng = np.random.default_rng(seed)
    y, x = simulate_with_truth(DGPS[name], n, rng)
    y, x = 100 * y, 100 * x
    out = dict(dgp=name, seed=seed)
    for k in ('Clark', 'Harvey'):
        c, per, _ = fit(y, k, (6, 48))
        out[f'{k}_sd'] = float(np.std(c))
        out[f'{k}_period_years'] = per / 4
        if np.std(x) > 0:
            out[f'{k}_corr_level'] = float(np.corrcoef(c, x)[0, 1])
            out[f'{k}_corr_incr'] = float(np.corrcoef(np.diff(c), np.diff(x))[0, 1])
            out[f'{k}_sd_ratio'] = float(np.std(c) / np.std(x))
    return out


# ---------------------------------------------------------------- placebo
SER = {'SP500': ('sp', 'q', (6, 48), 'S&P 500 (quarterly, 1928-2026)'),
       'US_GDP': ('US_GDP_real_q', 'q', (6, 48), 'US real GDP (quarterly, 1947-2026)'),
       'US_INDPRO': ('US_INDPRO_sa', 'm', (18, 144), 'US industrial production (monthly, 1948-2026)'),
       'US_UNRATE': ('US_UNRATE_sa', 'm', (18, 144), 'US unemployment rate (monthly, 1948-2026)'),
       'US_INDPRO_1919': ('US_INDPRO_sa', 'm', (18, 144), 'US industrial production (monthly, 1919-2026)'),
       'US_GDP_ANNUAL': ('US_GDP_annual', 'a', (2, 12), 'US real GDP (annual, 1947-2025)')}


def load_series(key):
    if key == 'SP500':
        px = load_prices('data/us/GSPC.csv')
        return 100 * np.log(px.resample('QE').last().dropna().values)
    if key == 'US_GDP_ANNUAL':
        y, _ = M.load(Path('data_macro/US_GDP_annual.csv'), 'a', True, '1947')
        return 100 * np.asarray(y)
    fname, fk, lg, st, lab = M.SERIES[key]
    y, _ = M.load(Path('data_macro') / f'{fname}.csv', fk, lg, st)
    return np.asarray(y) * (100 if lg else 1)


def placebo_job(args):
    key, s = args
    y = load_series(key)
    pb = SER[key][2]
    if s >= 0:
        r = np.diff(y)
        y = y[0] + np.concatenate([[0.], np.cumsum(np.random.default_rng(777 + s).permutation(r))])
    out = dict(series=key, shuffle=s)
    for k in ('Clark', 'Harvey'):
        c, per, p = fit(y, k, pb)
        out[f'{k}_sd'] = float(np.std(c))
        out[f'{k}_period'] = per
        if s < 0:
            out[f'{k}_params'] = p
    return out


def hetero_job(args):
    key, variant, s = args
    from paperV_hetero import shuffled_returns, load as hload
    y_raw, idx = hload(key)
    fk = {'SP500': 'q', 'US_GDP': 'q', 'US_INDPRO': 'm', 'US_UNRATE': 'm', 'US_GDP_ANNUAL': 'a'}[key]
    rng = np.random.default_rng(31_000 + s + (0 if variant == 'decade' else 500_000))
    r = np.diff(y_raw)
    rs = shuffled_returns(r, idx, variant, M.FREQ[fk]['lam'], rng)
    ys = y_raw[0] + np.concatenate([[0.], np.cumsum(rs)])
    ys = ys * (1 if key == 'US_UNRATE' else 100)
    out = dict(series=key, variant=variant, shuffle=s)
    for k in ('Clark', 'Harvey'):
        c, per, _ = fit(ys, k, SER[key][2])
        out[f'{k}_sd'] = float(np.std(c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True)
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--shuffles', type=int, default=100)
    ap.add_argument('--series', default='SP500,US_GDP,US_INDPRO,US_UNRATE')
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.part == 'mc':
        jobs = [(nm, 20261123 + 1000 * i + s, 300) for i, nm in enumerate(['Random walk + genuine cycle', 'Random walk'])
                for s in range(a.reps)]
        with Pool(a.workers) as p:
            rows = p.map(mc_job, jobs, chunksize=4)
        pd.DataFrame(rows).to_csv(OUT / 'uc_mc.csv', index=False)
    elif a.part == 'placebo':
        for key in a.series.split(','):
            jobs = [(key, s) for s in [-1] + list(range(a.shuffles))]
            with Pool(a.workers) as p:
                rows = p.map(placebo_job, jobs, chunksize=4)
            pd.DataFrame(rows).to_json(OUT / f'uc_placebo_{key}.json', orient='records', indent=1)
            print(key, 'done', flush=True)
    elif a.part == 'hetero':
        for key in a.series.split(','):
            for v in ('decade', 'volpath'):
                jobs = [(key, v, s_) for s_ in range(a.shuffles)]
                with Pool(a.workers) as p:
                    rows = p.map(hetero_job, jobs, chunksize=4)
                pd.DataFrame(rows).to_csv(OUT / f'uc_hetero_{key}_{v}.csv', index=False)
                print(key, v, 'done', flush=True)
    elif a.part == 'clark':
        from scipy.stats import norm  # noqa: F401
        out = {}
        for key in ('SP500', 'US_GDP', 'US_INDPRO', 'US_UNRATE'):
            y = load_series(key)
            m = UC(y, level=True, stochastic_level=True, trend=True, stochastic_trend=True, autoregressive=2)
            proper_init(m)
            v = np.var(np.diff(y)); best = None
            for share in (.1, .5, .9):
                sp = np.array(m.start_params, float)
                for i, n in enumerate(m.param_names):
                    sp[i] = {'sigma2.level': v * (1 - share), 'sigma2.trend': v * .01, 'sigma2.ar': v * share, 'ar.L1': 1.3, 'ar.L2': -.5}.get(n, sp[i])
                r = m.fit(start_params=sp, disp=False, maxiter=1000)
                if best is None or r.llf > best.llf:
                    best = r
            nm = list(m.param_names); i1, i2 = nm.index('ar.L1'), nm.index('ar.L2')
            a1, a2 = float(best.params[i1]), float(best.params[i2])
            C = np.asarray(best.cov_params())[np.ix_([i1, i2], [i1, i2])]
            g = np.array([2 * a1, 4.])
            rt = np.roots([1, -a1, -a2]); cx = bool(np.any(np.abs(rt.imag) > 1e-12))
            out[key] = dict(phi1=a1, se1=float(np.sqrt(C[0, 0])), phi2=a2, se2=float(np.sqrt(C[1, 1])),
                            root1_re=float(rt[0].real), root1_im=float(rt[0].imag), root2_re=float(rt[1].real), root2_im=float(rt[1].imag),
                            modulus=float(np.max(np.abs(rt))), complex=cx, period=float(2 * np.pi / abs(np.angle(rt[0]))) if cx else None,
                            disc=a1 ** 2 + 4 * a2, se_disc=float(np.sqrt(g @ C @ g)), n=len(y))
        (OUT / 'clark_ar2.json').write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
    else:
        summ = {}
        mc = pd.read_csv(OUT / 'uc_mc.csv')
        summ['mc'] = {d: {c: float(g[c].median()) for c in g.columns if c not in ('dgp', 'seed')} for d, g in mc.groupby('dgp')}
        summ['placebo'] = {}
        for key in SER:
            f = OUT / f'uc_placebo_{key}.json'
            if not f.exists():
                continue
            d = pd.read_json(f)
            real = d[d.shuffle < 0].iloc[0]
            sh = d[d.shuffle >= 0]
            summ['placebo'][key] = {k: dict(real_sd=float(real[f'{k}_sd']), shuffled_sd_median=float(sh[f'{k}_sd'].median()),
                                            ratio=float(sh[f'{k}_sd'].median() / real[f'{k}_sd']),
                                            real_period=float(real[f'{k}_period']) if pd.notna(real[f'{k}_period']) else None,
                                            params=real[f'{k}_params'])
                                    for k in ('Clark', 'Harvey')}
            summ['placebo'][key]['label'] = SER[key][3]
            summ['placebo'][key]['n_shuffles'] = int(len(sh))
        for key in SER:
            for v in ('decade', 'volpath'):
                f = OUT / f'uc_hetero_{key}_{v}.csv'
                if f.exists() and key in summ['placebo']:
                    d = pd.read_csv(f)
                    for k in ('Clark', 'Harvey'):
                        summ['placebo'][key][k][f'{v}_ratio'] = float(d[f'{k}_sd'].median() / summ['placebo'][key][k]['real_sd'])
        (OUT / 'uc_summary.json').write_text(json.dumps(summ, indent=1, default=float))
        print(json.dumps(summ, indent=1, default=float)[:5000])


if __name__ == '__main__':
    main()
