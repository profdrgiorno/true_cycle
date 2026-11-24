#!/usr/bin/env python3
"""Figure: oscillatory structural cycle (zeta <= 0.5) estimated on data to 2019, filtered through 2026, vs HP.
python code/macro_figure.py --data data/macro --out results_macro"""
import argparse, json
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
import structural_pricing as S
import macro_controls as M

ap = argparse.ArgumentParser(); ap.add_argument('--data', type=Path, required=True); ap.add_argument('--out', type=Path, default=Path('results_macro')); ap.add_argument('--names', default='US_GDP,US_INDPRO,US_UNRATE,BR_IBCBR'); ap.add_argument('--tag', default='precovid'); ap.add_argument('--ours', action='store_true', help='original series + our trend (top) and our cycle (bottom), no HP')
a = ap.parse_args()
summ = json.loads((a.out / 'macro_summary.json').read_text())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'legend.frameon': False})
names = a.names.split(',')
if a.ours:
    fig, axs2 = plt.subplots(2 * len(names), 1, figsize=(8, 3.3 * len(names)), constrained_layout=True,
                             gridspec_kw=dict(height_ratios=[1.25, 1] * len(names)))
    axs = axs2[1::2]
else:
    fig, axs = plt.subplots(len(names), 1, figsize=(8, 2.35 * len(names)), constrained_layout=True)
out = {}
for i_n, (ax, n) in enumerate(zip(axs, names)):
    fname, fk, lg, st, lab = M.SERIES[n]; dt = M.FREQ[fk]['dt']
    y_all, idx = M.load(a.data / f'{fname}.csv', fk, lg, st); y_all = y_all.to_numpy()
    y_pre, _ = M.load(a.data / f'{fname}.csv', fk, lg, st, '2019-12-31'); y_pre = y_pre.to_numpy()
    c = .01 / np.diff(y_pre).std()
    M.set_bounds(); S.BOUNDS['zeta'] = (.03, M.ZETA_OSC)
    starts = [(2 * np.pi / pp, ka) for pp in (2., 4., 8., 15.) for ka in (.5, 5.)]
    e = S.whittle_estimate(np.exp(c * (y_pre - y_pre[0])), dt=dt, starts=starts); M.set_bounds()
    ak = np.exp(-e['kappa_u'] * dt); s_u2 = e['w_u'] * 2 * e['kappa_u'] / (1 - ak ** 2)
    y = c * (y_all - y_all[0])
    p = replace(S.Params(), days_per_year=int(round(1 / dt)), s0=1., mu_f=float(np.mean(np.diff(c * y_pre)) / dt + .5 * e['sigma_f'] ** 2),
                sigma0=e['sigma_f'], eta=e['eta'], omega=e['omega'], zeta=e['zeta'], kappa_u=e['kappa_u'], sigma_u=float(np.sqrt(s_u2)),
                lam0=0., beta_x=0., beta_u=0., beta_lam_x=0.)
    kf = S.kalman_filter(np.exp(y), p, var_u_innov=e['w_u'])
    cyc = np.log((kf['trend'] + kf['cycle']) / kf['trend']) / c
    hp = M.filter_cycles(y_all, M.FREQ[fk])['HP']
    k = 100 if lg else 1
    pc = summ[n]['pre_covid']; per = 2 * np.pi / (e['omega'] * np.sqrt(1 - e['zeta'] ** 2))
    if a.ours:
        top = axs2[2 * i_n]
        trend = y_all[0] + np.log(kf['trend']) / c
        top.plot(idx, k * y_all if lg else y_all, color='#0b0b0b', lw=1.1, label='Original series')
        top.plot(idx, k * trend if lg else trend, color='#2a78d6', lw=1.3, ls='--', label='Our trend (real time)')
        top.set_title(f"{lab}: oscillation test to 2019, p = {pc['boot_p_osc']:.2f}; period {per:.1f} years", loc='left', fontsize=8.8)
        top.set_ylabel('100 x log' if lg else 'percent')
        top.axvline(pd.Timestamp('2020-01-01'), color='#52514e', lw=.6, ls=':')
        for sp in ('top', 'right'): top.spines[sp].set_visible(False)
        top.grid(color='#e4e3df', lw=.5)
        if i_n == 0:
            top.legend(loc='upper left', fontsize=7.5)
        ax.fill_between(idx, 0, k * cyc, where=cyc >= 0, color='#2a78d6', alpha=.25, lw=0)
        ax.fill_between(idx, 0, k * cyc, where=cyc < 0, color='#eb6834', alpha=.25, lw=0)
        ax.plot(idx, k * cyc, color='#2a78d6', lw=1.4, label='Our cycle (real time)')
    else:
        ax.plot(idx, k * np.asarray(hp), color='#eb6834', lw=1, label='HP filter "cycle"')
        ax.plot(idx, k * cyc, color='#2a78d6', lw=1.7, label='Structural genuine cycle (filtered, real time)')
    ax.axhline(0, color='#52514e', lw=.6); ax.axvline(pd.Timestamp('2020-01-01'), color='#52514e', lw=.6, ls=':')
    if not a.ours:
        ax.set_title(f"{lab}: oscillating-cycle test to 2019, p = {pc['boot_p_osc']:.2f}; period {per:.1f} years", loc='left', fontsize=8.8)
    ax.set_ylabel(('cycle, % of level' if a.ours else '% of level') if lg else ('cycle, points' if a.ours else 'points'))
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.grid(color='#e4e3df', lw=.5)
    out[n] = dict(period=float(per), zeta=float(e['zeta']), sd_cycle=float(np.std(cyc)), corr_with_hp=float(np.corrcoef(cyc, hp)[0, 1]))
axs[0].legend(loc='lower left', fontsize=7.5, ncol=2)
fig.savefig(a.out / f'fig_macro_cycles_{a.tag}.png', dpi=180); fig.savefig(a.out / f'fig_macro_cycles_{a.tag}.pdf')
(a.out / f'macro_figure_params_{a.tag}.json').write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
