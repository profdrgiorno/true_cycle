#!/usr/bin/env python3
"""Papers VI and VII: the full control experiment applied to macroeconomic series.

python code/macro_controls.py --data data/macro --out results_macro --boot 99 --shuffles 100 --workers 2

For each series (log levels; the unemployment rate in levels):
  (1) structural Whittle LR test of a genuine cycle, bootstrap under the fitted no-cycle null with the
      empirical volatility path (Great Moderation, COVID);
  (2) shuffled-growth placebo: same growth rates in random order (no time dependence by construction);
  (3) HP, Baxter-King, Christiano-Fitzgerald and Hamilton filters on the real and shuffled series;
  (4) the filtered genuine cycle (Kalman, structural parameters) next to the HP cycle.
Robustness: pre-COVID samples (ending 2019) and seasonally unadjusted versions (LR and period only).
The series is scaled so that sd(diff) = 0.01 before fitting; periods, damping and the admissibility
ratio are scale-free, and cycle amplitudes are converted back to the original units.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.filters.bk_filter import bkfilter
from statsmodels.tsa.filters.cf_filter import cffilter

import structural_pricing as S

FREQ = {'q': dict(dt=.25, hp=1600, bk=(6, 32, 12), cf=(6, 32), ham=(8, 4), lam=.94 ** 3),
        'm': dict(dt=1 / 12, hp=129600, bk=(18, 96, 36), cf=(18, 96), ham=(24, 12), lam=.94),
        'a': dict(dt=1., hp=100, bk=(2, 8, 3), cf=(2, 8), ham=(2, 1), lam=.7)}
PERIOD_MIN = {'q': 1.5, 'm': 1.5, 'a': 2.5}
_PMIN = [1.5]

SERIES = {  # name: (file, frequency, log?, start, label)
    'US_GDP': ('US_GDP_real_q', 'q', True, '1947', 'US real GDP (quarterly, 1947-2026)'),
    'US_INDPRO': ('US_INDPRO_sa', 'm', True, '1948', 'US industrial production (monthly, 1948-2026)'),
    'US_INDPRO_1919': ('US_INDPRO_sa', 'm', True, '1919', 'US industrial production (monthly, 1919-2026)'),
    'US_UNRATE': ('US_UNRATE_sa', 'm', False, '1948', 'US unemployment rate (monthly, 1948-2026)'),
    'BR_IBCBR': ('IBCBR_sa', 'm', True, '2003', 'Brazil IBC-Br (monthly, 2003-2026)'),
}
NSA = {'US_INDPRO': 'US_INDPRO_nsa', 'US_UNRATE': 'US_UNRATE_nsa', 'BR_IBCBR': 'IBCBR_nsa'}


def set_bounds():
    S.BOUNDS.update(sigma_f=(.002, 1.5), eta=(1e-4, 5.), omega=(2 * np.pi / 20., 2 * np.pi / _PMIN[0]),
                    zeta=(.03, .95), kappa_u=(.05, 50.), w_u=(1e-10, 5e-2))


def load(path, freq, log, start, end=None):
    s = pd.read_csv(path, index_col=0, parse_dates=True)['Close'].astype(float)
    s = s.resample({'q': 'QS', 'm': 'MS', 'a': 'YS'}[freq]).mean().interpolate()
    s = s[s.index >= start]
    if end:
        s = s[s.index <= end]
    return (np.log(s) if log else s), s.index


# ---------------------------------------------------------------- structural test
def whittle_null(dy, dt):
    d = dy - dy.mean()
    nu = 2 * np.pi * np.arange(1, (len(d) - 1) // 2 + 1) / len(d)
    I = np.abs(np.fft.fft(d)[1:len(nu) + 1]) ** 2 / (2 * np.pi * len(d))
    names = ['sigma_f', 'kappa_u', 'w_u']

    def unpack(t):
        return [S._to_box(t[i], *S.BOUNDS[k]) for i, k in enumerate(names)]

    def obj(t):
        sf, ka, wu = unpack(t)
        g = S.dy_spectrum(nu, sf, 0., 2 * np.pi, .5, ka, wu, dt)
        return 1e10 if (np.any(g <= 0) or not np.all(np.isfinite(g))) else float(np.mean(np.log(g) + I / g))

    best = None
    sd = d.std()
    for ka in (.2, 1., 4., 20.):
        t0 = np.array([S._from_box(v, *S.BOUNDS[k]) for v, k in zip([sd / np.sqrt(dt) * .8, ka, (sd * .3) ** 2], names)])
        r = minimize(obj, t0, method='Nelder-Mead', options=dict(maxiter=2500, xatol=1e-7, fatol=1e-12))
        if best is None or r.fun < best.fun:
            best = r
    out = dict(zip(names, unpack(best.x)))
    out['objective'] = float(best.fun)
    return out


ZETA_OSC = .5   # a genuine (visibly oscillating) cycle: amplitude falls by at most ~84% per half period


def structural(y, dt, osc=False):
    """y already scaled. Returns LR, cycle-model estimates and null estimates.
    osc=True also returns the LR of the oscillatory alternative (zeta <= ZETA_OSC)."""
    set_bounds()
    starts = [(2 * np.pi / pp, ka) for pp in (max(2., _PMIN[0] * 1.2), 4., 8., 15.) for ka in (.5, 5.)]
    a = S.whittle_estimate(np.exp(y - y[0]), dt=dt, starts=starts)
    n0 = whittle_null(np.diff(y), dt)
    J = (len(y) - 2) // 2
    lr = float(max(2 * J * (n0['objective'] - a['objective']), 0.))
    if not osc:
        return lr, a, n0
    S.BOUNDS['zeta'] = (.03, ZETA_OSC)
    ao = S.whittle_estimate(np.exp(y - y[0]), dt=dt, starts=starts)
    set_bounds()
    lro = float(max(2 * J * (n0['objective'] - ao['objective']), 0.))
    return lr, a, n0, lro, ao


def ewma_vol(r, lam):
    v = np.empty(len(r))
    v[0] = np.var(r[:min(24, len(r))])
    for t in range(1, len(r)):
        v[t] = lam * v[t - 1] + (1 - lam) * r[t - 1] ** 2
    v = np.sqrt(v)
    return v / np.sqrt(np.mean(v ** 2))


def _boot(args):
    n0, n, dt, vol, seed = args
    rng = np.random.default_rng(seed)
    a = np.exp(-n0['kappa_u'] * dt)
    df = n0['sigma_f'] * np.sqrt(dt) * rng.normal(size=n)
    u = lfilter([1.], [1., -a], np.sqrt(n0['w_u']) * rng.normal(size=n + 1))
    dy = (df + np.diff(u)) * np.roll(vol, rng.integers(len(vol)))[:n]
    r = structural(np.concatenate([[0.], np.cumsum(dy)]), dt, osc=True)
    return r[0], r[3]


# ---------------------------------------------------------------- filters
def hamilton(y, h, p):
    n = len(y)
    X = np.column_stack([np.ones(n - h - p + 1)] + [y[p - 1 - j:n - h - j] for j in range(p)])
    Y = y[h + p - 1:]
    return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]


def filter_cycles(y, f):
    return {'HP': hpfilter(y, f['hp'])[0], 'BK': bkfilter(y, *f['bk']), 'CF': cffilter(y, *f['cf'], drift=True)[0],
            'Hamilton': hamilton(y, *f['ham'])}


def peak_period(c, dt, smooth=5):
    c = np.asarray(c) - np.mean(c)
    I = np.convolve(np.abs(np.fft.rfft(c)) ** 2, np.ones(smooth) / smooth, 'same')
    fr = np.fft.rfftfreq(len(c), d=dt)
    return float(1 / fr[np.argmax(I[1:]) + 1])


def _shuffle(args):
    r, y0, dt, fkey, seed = args
    f = FREQ[fkey]
    rng = np.random.default_rng(seed)
    y = y0 + np.concatenate([[0.], np.cumsum(rng.permutation(r))])
    out = {f'{m}_sd': float(np.std(c)) for m, c in filter_cycles(y, f).items()}
    out.update({f'{m}_period': peak_period(c, f['dt']) for m, c in filter_cycles(y, f).items()})
    rr = structural(y, f['dt'], osc=True)
    out['struct_lr'], out['struct_lr_osc'] = rr[0], rr[3]
    return out


# ---------------------------------------------------------------- per-series analysis
def analyse(name, path, fkey, log, start, boot, shuffles, workers, end=None, seed0=0):
    f = FREQ[fkey]
    dt = f['dt']
    _PMIN[0] = PERIOD_MIN[fkey]
    y_raw, idx = load(path, fkey, log, start, end)
    y_raw = y_raw.to_numpy()
    r_raw = np.diff(y_raw)
    c = .01 / r_raw.std()                      # scale factor: sd(diff) = 0.01
    y = y_raw * c
    lr, a, n0, lro, ao = structural(y, dt, osc=True)
    res = dict(lr_osc=lro, period_osc=float(2 * np.pi / (ao['omega'] * np.sqrt(1 - ao['zeta'] ** 2))), zeta_osc=float(ao['zeta']),
               sd_cycle_osc_orig=float(np.sqrt(ao['eta'] ** 2 / (4 * ao['zeta'] * ao['omega'] ** 3)) / (.01 / np.diff(y_raw).std())),
               name=name, n=int(len(y)), years=float(len(y) * dt), first=str(idx[0].date()), last=str(idx[-1].date()),
               lr=lr, period=float(2 * np.pi / (a['omega'] * np.sqrt(1 - a['zeta'] ** 2))), zeta=float(a['zeta']),
               at_bound=[k for k in S._NAMES if min(abs(a[k] / S.BOUNDS[k][0] - 1), abs(a[k] / S.BOUNDS[k][1] - 1)) < 1e-3],
               cycle=a, null=n0, scale=float(c))
    # amplitude of the structural cycle in original units, and admissibility ratio "if traded"
    var_x = a['eta'] ** 2 / (4 * a['zeta'] * a['omega'] ** 3)
    var_v = a['eta'] ** 2 / (4 * a['zeta'] * a['omega'])
    ak = np.exp(-a['kappa_u'] * dt)
    s_u2 = a['w_u'] * 2 * a['kappa_u'] / (1 - ak ** 2)
    sig_bar = np.sqrt(a['sigma_f'] ** 2 + s_u2)
    res['sd_cycle_orig'] = float(np.sqrt(var_x) / c)
    res['implied_h_cycle'] = float(np.sqrt(var_v) / sig_bar)
    res['bound_sd_x_h1_orig'] = float(sig_bar / a['omega'] / c)
    R = a['eta'] ** 2 / (4 * a['zeta'] ** 2 * a['omega'] ** 2 * a['sigma_f'] ** 2)
    res['R_C'] = float(R)
    res['info_index'] = float(R ** 2 * a['zeta'] * a['omega'] * res['years'] / np.pi)
    if boot:
        vol = ewma_vol(np.diff(y), f['lam'])
        with Pool(workers) as pool:
            bb = np.array(pool.map(_boot, [(n0, len(y) - 1, dt, vol, seed0 + b) for b in range(boot)], chunksize=2))
        res['boot_p'] = float((1 + np.sum(bb[:, 0] >= lr)) / (boot + 1))
        res['boot_q95'] = float(np.quantile(bb[:, 0], .95))
        res['boot_p_osc'] = float((1 + np.sum(bb[:, 1] >= lro)) / (boot + 1))
        res['boot_q95_osc'] = float(np.quantile(bb[:, 1], .95))
    # filters on the real series (original units)
    fc = filter_cycles(y_raw, f)
    res['filters_real'] = {m: dict(sd=float(np.std(cc)), period=peak_period(cc, dt)) for m, cc in fc.items()}
    if shuffles:
        with Pool(workers) as pool:
            sh = pool.map(_shuffle, [(r_raw * c, y[0], dt, fkey, seed0 + 10_000 + s) for s in range(shuffles)], chunksize=2)
        sh = pd.DataFrame(sh)
        res['filters_shuffled'] = {m: dict(sd_median=float(sh[f'{m}_sd'].median() / c), period_median=float(sh[f'{m}_period'].median()),
                                           period_iqr=[float(sh[f'{m}_period'].quantile(.25)), float(sh[f'{m}_period'].quantile(.75))])
                                   for m in ('HP', 'BK', 'CF', 'Hamilton')}
        if 'boot_q95' in res:
            res['struct_false_alarm_shuffled'] = float((sh['struct_lr'] > res['boot_q95']).mean())
            res['struct_false_alarm_shuffled_osc'] = float((sh['struct_lr_osc'] > res['boot_q95_osc']).mean())
        res['struct_lr_shuffled_median'] = float(sh['struct_lr'].median())
    # filtered structural cycle (Kalman with the fitted parameters), in original units
    p = replace(S.Params(), days_per_year=int(round(1 / dt)), s0=1., mu_f=float(np.mean(np.diff(y)) / dt + .5 * a['sigma_f'] ** 2),
                sigma0=a['sigma_f'], eta=a['eta'], omega=a['omega'], zeta=a['zeta'], kappa_u=a['kappa_u'],
                sigma_u=float(np.sqrt(s_u2)), lam0=0., beta_x=0., beta_u=0., beta_lam_x=0.)
    kf = S.kalman_filter(np.exp(y - y[0]), p, var_u_innov=a['w_u'])
    cyc = np.log((kf['trend'] + kf['cycle']) / kf['trend']) / c
    res['_series'] = dict(date=[str(d.date()) for d in idx], y=y_raw.tolist(), struct_cycle=cyc.tolist(),
                          hp_cycle=np.asarray(fc['HP']).tolist())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_macro'))
    ap.add_argument('--boot', type=int, default=99)
    ap.add_argument('--shuffles', type=int, default=100)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for i, (name, (fname, fkey, log, start, label)) in enumerate(SERIES.items()):
        r = analyse(name, a.data / f'{fname}.csv', fkey, log, start, a.boot, a.shuffles, a.workers, seed0=1000 * i)
        r['label'] = label
        # pre-COVID robustness
        rp = analyse(name, a.data / f'{fname}.csv', fkey, log, start, max(a.boot // 2, 49), 0, a.workers, end='2019-12-31', seed0=50_000 + 1000 * i)
        r['pre_covid'] = {k: rp[k] for k in ('n', 'lr', 'boot_p', 'boot_q95', 'period', 'zeta', 'at_bound', 'sd_cycle_orig',
                                             'lr_osc', 'boot_p_osc', 'period_osc', 'zeta_osc')}
        allres[name] = r
        print(f"{name:15s} OSC: LR={r['lr_osc']:.2f} p={r.get('boot_p_osc')} period={r['period_osc']:.2f} zeta={r['zeta_osc']:.2f} | "
              f"ANY: LR={r['lr']:7.2f} p={r.get('boot_p')} period={r['period']:.2f}y zeta={r['zeta']:.3f} "
              f"sd_cycle={r['sd_cycle_orig']:.4f} h_if_traded={r['implied_h_cycle']:.2f} bounds={r['at_bound']} | "
              f"preCOVID LR={rp['lr']:.2f} p={rp.get('boot_p')} period={rp['period']:.2f}", flush=True)
    # seasonally unadjusted versions (LR and period only)
    for name, fname in NSA.items():
        _, fkey, log, start, _ = SERIES[name]
        rn = analyse(name, a.data / f'{fname}.csv', fkey, log, start, 0, 0, a.workers)
        allres[name]['nsa'] = {k: rn[k] for k in ('lr', 'period', 'zeta', 'at_bound', 'lr_osc', 'period_osc', 'zeta_osc')}
    series_out = {k: v.pop('_series') for k, v in allres.items()}
    (a.out / 'macro_summary.json').write_text(json.dumps(allres, indent=2, default=float))
    (a.out / 'macro_series.json').write_text(json.dumps(series_out))
    # ------------------------------------------------ figure: structural cycle vs HP cycle
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SER = ['#2a78d6', '#eb6834']
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'legend.frameon': False})
    names = ['US_GDP', 'US_INDPRO', 'US_UNRATE', 'BR_IBCBR']
    fig, axs = plt.subplots(len(names), 1, figsize=(8, 9), constrained_layout=True)
    for ax, n in zip(axs, names):
        s = series_out[n]
        d = pd.to_datetime(s['date'])
        k = 100 if SERIES[n][2] else 1
        ax.plot(d, k * np.array(s['hp_cycle']), color=SER[1], lw=1, label='HP filter "cycle"')
        ax.plot(d, k * np.array(s['struct_cycle']), color=SER[0], lw=1.6, label='Structural genuine cycle (filtered)')
        ax.axhline(0, color='#52514e', lw=.6)
        r = allres[n]
        ax.set_title(f"{r['label']}: cycle test p = {r.get('boot_p'):.2f}, period {r['period']:.1f} years", loc='left', fontsize=9)
        ax.set_ylabel('% of level' if SERIES[n][2] else 'points')
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.grid(color='#e4e3df', lw=.5)
    axs[0].legend(loc='lower left', fontsize=7.5, ncol=2)
    fig.savefig(a.out / 'fig_macro_cycles.png', dpi=180)
    fig.savefig(a.out / 'fig_macro_cycles.pdf')


if __name__ == '__main__':
    main()
