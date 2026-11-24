#!/usr/bin/env python3
"""Paper V figures: (1) placebo ratio for HP and Hamilton on US series; (2) the permanent-shock response.

python code/paperV_figures.py   (run from the package root; reads results_filters, results_macro, results_paperV)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, INK2, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#d9d8d4'
root = Path('.')
out = root / 'results_paperV'
out.mkdir(exist_ok=True)

fs = json.load(open(root / 'results_filters/filters_summary.json'))
ms = json.load(open(root / 'results_macro/macro_summary.json'))
an = json.load(open(root / 'results_macro/annual_summary.json'))

FILT = [('HP', 'HP', '#2a78d6', 'o'), ('BK', 'Baxter–King', '#1baf7a', '^'), ('CF', 'Christiano–Fitzgerald', '#eda100', 'D'),
        ('Hamilton', 'Hamilton', '#eb6834', 's'), ('Clark', 'Clark', '#7a5bd6', 'v'), ('Harvey', 'Harvey', '#b5473b', 'P'),
        ('D10', 'Dias–Dias (2010)', '#52514e', 'X')]
ucp = json.load(open(root / 'results_paperV/uc_summary.json'))['placebo']
d10p = json.load(open(root / 'results_paperV/dias2010_tests.json'))['placebo']


def share(m, key, r):
    if m in ('Clark', 'Harvey'):
        return ucp[key][m]['ratio']
    if m == 'D10':
        return d10p[key]['ratio']
    return r['filters_shuffled'][m]['sd_median'] / r['filters_real'][m]['sd']


rows = []
sp = fs['placebo_sp500_quarterly']
spr = dict(filters_real={m: {'sd': sp['real'][m]['sd']} for m in ('HP', 'BK', 'CF', 'Hamilton')},
           filters_shuffled={m: {'sd_median': sp['shuffled'][m]['sd_median']} for m in ('HP', 'BK', 'CF', 'Hamilton')})
rows.append(('S&P 500, quarterly 1928–2026\n(placebo 2: true cycle = 0)', [share(m, 'SP500', spr) for m, *_ in FILT]))
for key, lab in [('US_GDP', 'Real GDP, quarterly 1947–2026'), ('US_INDPRO', 'Industrial production, monthly 1948–2026'),
                 ('US_INDPRO_1919', 'Industrial production, monthly 1919–2026'), ('US_UNRATE', 'Unemployment rate, monthly 1948–2026')]:
    rows.append((lab, [share(m, key, ms[key]) for m, *_ in FILT]))
rows.append(('Real GDP, annual 1947–2025', [share(m, 'US_GDP_ANNUAL', an['US_GDP_1947']) for m, *_ in FILT]))
json.dump([dict(series=a, **{m: v for (m, *_), v in zip(FILT, vals)}) for a, vals in rows], open(out / 'placebo_ratios.json', 'w'), indent=1)

fig, ax = plt.subplots(figsize=(6.8, 4.3))
yy = np.arange(len(rows))[::-1]
ax.axvline(100, color=INK2, lw=1, ls='--')
ax.text(101, -.75, 'shuffled = real', fontsize=7.5, color=INK2, va='bottom')
ax.set_ylim(-.9, len(rows) - .5)
for y, (lab, vals) in zip(yy, rows):
    ax.plot([min(vals) * 100, max(vals) * 100], [y, y], color=GRID, lw=1.5, zorder=1)
    for (m, name, col, mk), v in zip(FILT, vals):
        ax.scatter(v * 100, y, s=40, marker=mk, color=col, edgecolor='white', linewidth=1.1, zorder=3,
                   label=name if y == yy[0] else None)
ax.set_yticks(yy)
ax.set_yticklabels([r[0] for r in rows], fontsize=7.5, color=INK)
ax.set_xlabel('Cycle amplitude in shuffled data, % of amplitude in the real data', fontsize=8, color=INK)
ax.set_xlim(0, 135)
ax.tick_params(axis='x', labelsize=7.5, colors=INK2)
ax.grid(axis='x', color=GRID, lw=.6)
ax.set_axisbelow(True)
for s_ in ('top', 'right', 'left'):
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(.45, 1.02), ncol=4, handletextpad=.3, columnspacing=1.0)
fig.tight_layout()
fig.savefig(out / 'fig_placebo_ratio.pdf')
fig.savefig(out / 'fig_placebo_ratio.png', dpi=180)

# permanent-shock response (with our model, open case 3)
st = json.load(open(out / 'paperV_recovery.json'))['step']
ss = json.load(open(out / 'step_structural.json'))
t = np.array(st['t'])
hp = np.array(st['hp'])
ham = np.array([np.nan if v is None else v for v in st['hamilton']])
cr = np.array(ss['cycle_rt']); crs = np.array(ss['cycle_rt_sd'])
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.fill_between(t, cr - 1.96 * crs, cr + 1.96 * crs, color='#1baf7a', alpha=.15, lw=0, label='Our model: 95% band')
ax.axhline(0, color=INK, lw=1.4, ls='--', label='True cycle (zero at every date)')
ax.plot(t, 100 * hp, color=BLUE, lw=2, label='HP cycle ($\\lambda=1600$)')
ax.plot(t, 100 * ham, color=ORANGE, lw=2, label='Hamilton cycle ($h=8$)')
ax.plot(t, cr, color='#1baf7a', lw=2, label='Our cycle (real time)')
ax.axvline(0, color=INK2, lw=.8, ls=':')
ax.text(.5, 5.6, 'shock', fontsize=7.5, color=INK2)
ax.set_xlim(-40, 40)
ax.set_ylim(-7.6, 6.2)
ax.set_xlabel('Quarters relative to a permanent 5% shock', fontsize=8, color=INK)
ax.set_ylabel('Reported cycle (%)', fontsize=8, color=INK)
ax.tick_params(labelsize=7.5, colors=INK2)
ax.grid(axis='y', color=GRID, lw=.6)
ax.set_axisbelow(True)
for s_ in ('top', 'right'):
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc='lower center', ncol=3)
fig.tight_layout()
fig.savefig(out / 'fig_step_response.pdf')
fig.savefig(out / 'fig_step_response.png', dpi=180)

# filter periods (redrawn from saved replications; label moved off the boxes)
import pandas as pd
from matplotlib.patches import Patch
SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
mc = pd.read_csv(root / 'results_filters/mc_reps.csv')
sh = pd.read_csv(root / 'results_filters/placebo_shuffled.csv')
groups = ['Random walk', 'Random walk + irregular', 'Random walk + genuine cycle', 'S&P 500 shuffled']
fig, ax = plt.subplots(figsize=(6.8, 3.2), constrained_layout=True)
for gi, g in enumerate(groups):
    d = mc[mc.dgp == g] if g in set(mc.dgp) else sh
    for mi, m in enumerate(('HP', 'BK', 'CF', 'Hamilton')):
        bp = ax.boxplot([d[f'{m}_period'].clip(upper=30)], positions=[gi * 5 + mi], widths=.7, patch_artist=True,
                        showfliers=False, medianprops=dict(color=INK))
        bp['boxes'][0].set_facecolor(SER[mi]); bp['boxes'][0].set_edgecolor('#fcfcfb')
ax.axhline(5, color=INK2, lw=1, ls='--')
ax.text(10.0, 2.2, 'dashed line: true period of the planted cycle (5 years)', ha='center', fontsize=7, color=INK2)
ax.set_xticks([gi * 5 + 1.5 for gi in range(4)])
ax.set_xticklabels(['Random walk', 'RW + irregular', 'RW + planted cycle', 'S&P 500, shuffled'], fontsize=7.5)
ax.set_ylabel('Period at the spectral peak\nof the reported cycle (years)', fontsize=8)
ax.tick_params(axis='y', labelsize=7.5, colors=INK2)
ax.legend(handles=[Patch(color=SER[i], label=m) for i, m in enumerate(('HP', 'Baxter–King', 'Christiano–Fitzgerald', 'Hamilton'))],
          ncol=4, loc='upper left', fontsize=7, frameon=False)
ax.set_ylim(1.5, 31)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(color=GRID, lw=.5, axis='y')
fig.savefig(out / 'fig_filter_periods.pdf'); fig.savefig(out / 'fig_filter_periods.png', dpi=180)
