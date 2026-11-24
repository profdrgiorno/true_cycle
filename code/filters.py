#!/usr/bin/env python3
"""Paper VII: do trend-cycle filters measure genuine cycles or accumulated random walks?

python code/filters.py --prices data/us/GSPC.csv --out results_filters --reps 200 --workers 2

Part 1 (known truth): quarterly Monte Carlo with three DGPs (random walk; random walk + irregular;
random walk + genuine cycle + irregular). Part 2 (placebo): S&P 500 quarterly 1928-2026 and shuffled versions.
Methods: Hodrick-Prescott (lambda=1600), Baxter-King and Christiano-Fitzgerald band-pass (6-32 quarters),
Hamilton (2018) regression filter (h=8, p=4), and the structural Whittle test of a genuine cycle.
For each filter we record the cycle's standard deviation and the period at the peak of its spectrum.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.filters.bk_filter import bkfilter
from statsmodels.tsa.filters.cf_filter import cffilter

import structural_pricing as S
from us_jumps import load_prices

DT = .25   # quarterly


def set_bounds():
    S.BOUNDS.update(sigma_f=(.002, 1.5), omega=(2 * np.pi / 25., 2 * np.pi / 1.), kappa_u=(.05, 50.), w_u=(1e-10, 5e-2),
                    eta=(1e-4, 5.))


# ---------------------------------------------------------------- filters
def hamilton(y, h=8, p=4):
    n = len(y)
    X = np.column_stack([np.ones(n - h - p + 1)] + [y[p - 1 - j:n - h - j] for j in range(p)])
    Y = y[h + p - 1:]
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    return Y - X @ b


def cycles(y):
    return {'HP': hpfilter(y, 1600)[0], 'BK': bkfilter(y, 6, 32, 12), 'CF': cffilter(y, 6, 32, drift=True)[0],
            'Hamilton': hamilton(y)}


def peak_period(c, smooth=5):
    """Period (years) at the peak of the smoothed periodogram of an extracted cycle."""
    c = np.asarray(c) - np.mean(c)
    n = len(c)
    I = np.abs(np.fft.rfft(c)) ** 2
    I = np.convolve(I, np.ones(smooth) / smooth, 'same')
    f = np.fft.rfftfreq(n, d=DT)  # cycles per year
    k = np.argmax(I[1:]) + 1
    return float(1 / f[k])


def ar2_complex(c):
    """Fit AR(2) by OLS to the extracted cycle: do its roots indicate an oscillation, and with what period?"""
    c = np.asarray(c) - np.mean(c)
    X = np.column_stack([c[1:-1], c[:-2]])
    b = np.linalg.lstsq(X, c[2:], rcond=None)[0]
    disc = b[0] ** 2 + 4 * b[1]
    if disc < 0:
        rho = np.sqrt(-b[1])
        per = 2 * np.pi / np.arccos(np.clip(b[0] / (2 * rho), -1, 1)) * DT
        return True, float(per)
    return False, np.nan


# ---------------------------------------------------------------- structural test
def whittle_null(dy):
    nu = 2 * np.pi * np.arange(1, (len(dy) - 1) // 2 + 1) / len(dy)
    d = dy - dy.mean()
    I = np.abs(np.fft.fft(d)[1:len(nu) + 1]) ** 2 / (2 * np.pi * len(d))
    names = ['sigma_f', 'kappa_u', 'w_u']
    from scipy.optimize import minimize

    def unpack(t):
        return [S._to_box(t[i], *S.BOUNDS[k]) for i, k in enumerate(names)]

    def obj(t):
        sf, ka, wu = unpack(t)
        g = S.dy_spectrum(nu, sf, 0., 2 * np.pi, .5, ka, wu, DT)
        return 1e10 if (np.any(g <= 0) or not np.all(np.isfinite(g))) else float(np.mean(np.log(g) + I / g))

    best = None
    sd = d.std()
    for ka in (.2, 1., 4., 20.):
        t0 = np.array([S._from_box(v, *S.BOUNDS[k]) for v, k in zip([sd / np.sqrt(DT) * .8, ka, (sd * .3) ** 2], names)])
        r = minimize(obj, t0, method='Nelder-Mead', options=dict(maxiter=2500, xatol=1e-7, fatol=1e-12))
        if best is None or r.fun < best.fun:
            best = r
    out = dict(zip(names, unpack(best.x)))
    out['objective'] = float(best.fun)
    return out


def structural_lr(y):
    set_bounds()
    dy = np.diff(y)
    starts = [(2 * np.pi / pp, ka) for pp in (2., 4., 8., 15.) for ka in (.5, 5.)]
    a = S.whittle_estimate(np.exp(y - y[0]), dt=DT, starts=starts)
    n0 = whittle_null(dy)
    J = (len(dy) - 1) // 2
    lr = float(max(2 * J * (n0['objective'] - a['objective']), 0.))
    per = float(2 * np.pi / (a['omega'] * np.sqrt(1 - a['zeta'] ** 2)))
    return lr, per, a, n0


# ---------------------------------------------------------------- Monte Carlo DGPs (quarterly, in logs)
DGPS = {
    'Random walk': dict(sig_f=.02, eta=0., rho_u=0., sig_u=0.),
    'Random walk + irregular': dict(sig_f=.015, eta=0., rho_u=.8, sig_u=.01),
    'Random walk + genuine cycle': dict(sig_f=.01, eta=1., rho_u=.8, sig_u=.005, period=5., zeta=.1, sd_x=.025),
}


def simulate(dgp, n, rng):
    f = np.cumsum(dgp['sig_f'] * rng.normal(size=n))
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
    return f + x + u


def _mc_job(args):
    name, rep, n = args
    rng = np.random.default_rng(1000 * rep + hash(name) % 997)
    y = simulate(DGPS[name], n, rng)
    out = dict(dgp=name, rep=rep)
    for m, c in cycles(y).items():
        out[f'{m}_period'] = peak_period(c)
        out[f'{m}_sd'] = float(np.std(c))
        cx, per = ar2_complex(c)
        out[f'{m}_ar2_complex'] = cx
    lr, per, a, _ = structural_lr(y)
    out['struct_lr'] = lr
    out['struct_period'] = per
    out['struct_zeta'] = a['zeta']
    return out


def _null_boot_job(args):
    n0, n, seed = args
    set_bounds()
    rng = np.random.default_rng(seed)
    aa = np.exp(-n0['kappa_u'] * DT)
    df = n0['sigma_f'] * np.sqrt(DT) * rng.normal(size=n)
    u = lfilter([1.], [1., -aa], np.sqrt(n0['w_u']) * rng.normal(size=n))
    return structural_lr(np.cumsum(df) + u)[0]


def _shuffle_job(args):
    r, y0, seed = args
    rng = np.random.default_rng(seed)
    y = y0 + np.concatenate([[0.], np.cumsum(rng.permutation(r))])
    out = {}
    for m, c in cycles(y).items():
        out[f'{m}_period'] = peak_period(c)
        out[f'{m}_sd'] = float(np.std(c))
        out[f'{m}_ar2_complex'] = ar2_complex(c)[0]
    out['struct_lr'] = structural_lr(y)[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prices', required=True)
    ap.add_argument('--out', type=Path, default=Path('results_filters'))
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    set_bounds()
    # Part 1
    jobs = [(name, r, a.n) for name in DGPS for r in range(a.reps)]
    with Pool(a.workers) as pool:
        rows = pool.map(_mc_job, jobs, chunksize=4)
    mc = pd.DataFrame(rows)
    mc.to_csv(a.out / 'mc_reps.csv', index=False)
    # critical value of the structural test from the random walk + irregular null
    cv = float(np.quantile(mc.loc[mc.dgp == 'Random walk + irregular', 'struct_lr'], .95))
    summ = {'critical_value_95': cv, 'n_quarters': a.n, 'reps': a.reps, 'dgps': {}}
    for name in DGPS:
        d = mc[mc.dgp == name]
        blk = {'structural_detection_rate': float((d['struct_lr'] > cv).mean()),
               'structural_period_median_when_detected': float(d.loc[d['struct_lr'] > cv, 'struct_period'].median()) if (d['struct_lr'] > cv).any() else None}
        for m in ('HP', 'BK', 'CF', 'Hamilton'):
            blk[m] = dict(period_median=float(d[f'{m}_period'].median()), period_iqr=[float(d[f'{m}_period'].quantile(.25)), float(d[f'{m}_period'].quantile(.75))],
                          sd_median=float(d[f'{m}_sd'].median()), ar2_complex_share=float(d[f'{m}_ar2_complex'].mean()))
        summ['dgps'][name] = blk
    # Part 2: placebo
    px = load_prices(a.prices)
    q = px.resample('QE').last().dropna()
    y = np.log(q.to_numpy())
    real = {}
    for m, c in cycles(y).items():
        real[m] = dict(period=peak_period(c), sd=float(np.std(c)), ar2_complex=ar2_complex(c)[0], ar2_period=ar2_complex(c)[1])
    lr, per, est, n0 = structural_lr(y)
    # bootstrap null for the real S&P quarterly series: parametric from the fitted null (Gaussian)
    with Pool(a.workers) as pool:
        boot = pool.map(_null_boot_job, [(n0, len(y), 5000 + b) for b in range(199)], chunksize=4)
    real['structural'] = dict(lr=lr, period=per, zeta=est['zeta'], boot_p=float((1 + np.sum(np.array(boot) >= lr)) / 200),
                              boot_q95=float(np.quantile(boot, .95)))
    r = np.diff(y)
    with Pool(a.workers) as pool:
        sh = pool.map(_shuffle_job, [(r, y[0], 77 + s) for s in range(a.reps)], chunksize=4)
    sh = pd.DataFrame(sh)
    sh.to_csv(a.out / 'placebo_shuffled.csv', index=False)
    plac = {'real': real, 'shuffled': {}}
    for m in ('HP', 'BK', 'CF', 'Hamilton'):
        plac['shuffled'][m] = dict(period_median=float(sh[f'{m}_period'].median()), period_iqr=[float(sh[f'{m}_period'].quantile(.25)), float(sh[f'{m}_period'].quantile(.75))],
                                   sd_median=float(sh[f'{m}_sd'].median()), ar2_complex_share=float(sh[f'{m}_ar2_complex'].mean()))
    plac['shuffled']['structural_rejection_rate_at_real_q95'] = float((sh['struct_lr'] > real['structural']['boot_q95']).mean())
    summ['placebo_sp500_quarterly'] = plac
    summ['sp500_quarters'] = int(len(y))
    (a.out / 'filters_summary.json').write_text(json.dumps(summ, indent=2, default=float))
    # ------------------------------------------------ figures
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
    INK2, GRID = '#52514e', '#e4e3df'
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'legend.frameon': False})
    # Fig 1: filtered "cycles" for the real S&P and one shuffled S&P
    ys = y[0] + np.concatenate([[0.], np.cumsum(np.random.default_rng(77).permutation(r))])
    fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True, constrained_layout=True)
    for ax, series, title in ((axs[0], y, 'S&P 500 (real), quarterly log level'), (axs[1], ys, 'Same quarterly returns, shuffled (no cycle by construction)')):
        cs = cycles(series)
        idx = q.index
        for i, (m, c) in enumerate(cs.items()):
            off = len(idx) - len(c)
            xi = idx[off:] if m == 'Hamilton' else (idx[12:len(idx) - 12] if m == 'BK' else idx)
            ax.plot(xi, 100 * np.asarray(c), color=SER[i], lw=1, label=m)
        ax.axhline(0, color=INK2, lw=.6)
        ax.set_title(title, loc='left')
        ax.set_ylabel('"Cycle" (% of level)')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=.5)
    axs[0].legend(ncol=4, loc='upper left', fontsize=7.5)
    fig.savefig(a.out / 'fig_filters_real_vs_shuffled.png', dpi=180)
    fig.savefig(a.out / 'fig_filters_real_vs_shuffled.pdf')
    plt.close(fig)
    # Fig 2: periods reported by each filter, by DGP / placebo
    fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
    groups = list(DGPS) + ['S&P 500 shuffled']
    for gi, gname in enumerate(groups):
        d = mc[mc.dgp == gname] if gname in DGPS else sh
        for mi, m in enumerate(('HP', 'BK', 'CF', 'Hamilton')):
            v = d[f'{m}_period'].clip(upper=30)
            pos = gi * 5 + mi
            bp = ax.boxplot([v], positions=[pos], widths=.7, patch_artist=True, showfliers=False, medianprops=dict(color='k'))
            bp['boxes'][0].set_facecolor(SER[mi])
            bp['boxes'][0].set_edgecolor('#fcfcfb')
    ax.axhline(5, color=INK2, lw=1, ls='--')
    ax.text(-0.6, 3.6, 'dashed line: true period of the genuine-cycle DGP (5 years)', ha='left', fontsize=7, color=INK2)
    ax.set_xticks([gi * 5 + 1.5 for gi in range(len(groups))])
    ax.set_xticklabels(['Random walk', 'RW + irregular', 'RW + genuine cycle\n(period 5 years)', 'S&P 500 returns\nshuffled'], fontsize=8)
    ax.set_ylabel('Period at spectral peak\nof filtered cycle (years)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SER[i], label=m) for i, m in enumerate(('HP', 'BK', 'CF', 'Hamilton'))], ncol=4, loc='upper left', fontsize=7.5)
    ax.set_ylim(1.5, 31)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=.5, axis='y')
    fig.savefig(a.out / 'fig_filter_periods.png', dpi=180)
    fig.savefig(a.out / 'fig_filter_periods.pdf')
    print(json.dumps({k: v for k, v in summ.items() if k != 'placebo_sp500_quarterly'}, indent=1, default=float))
    print(json.dumps(summ['placebo_sp500_quarterly'], indent=1, default=float))


if __name__ == '__main__':
    main()
