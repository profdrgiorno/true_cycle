#!/usr/bin/env python3
"""Jump-response tests on the S&P 500 with the Baker-Bloom-Davis-Sammon (BBDS) newspaper jump codings.

python code/us_jumps.py --prices data/us/GSPC.csv --bbds data/us/WSJ.xlsx --out results_us

For each group of jump days (|return| > 2.5%, coded by WSJ journalists' attributed cause and clarity):
  beta_h = sum(z * r_{t->t+h}) / sum(z^2),  r_{t->t+h} = log P_{t+h} - log P_t - h * mean daily return
Mixed jump model (paper, extension): beta_h = -phi (1 - exp(-kappa h Delta)); phi = transitory share.
Inference: cluster bootstrap by calendar month (jumps cluster in crises).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

DT = 1 / 252
H = np.array([1, 2, 5, 10, 20, 40, 60, 120, 250])


def load_prices(path):
    with open(path) as fh:
        first = fh.readline()
        second = fh.readline()
    skip = [1, 2] if second.startswith('Ticker') else None
    g = pd.read_csv(path, skiprows=skip)
    dc = 'Price' if 'Price' in g.columns else [c for c in g.columns if c.lower() in ('date', 'datetime')][0]
    g['Date'] = pd.to_datetime(g[dc])
    cc = 'Adj Close' if 'Adj Close' in g.columns else 'Close'
    return g.set_index('Date')[cc].astype(float).dropna()


def load_bbds(path):
    w = pd.read_excel(path, sheet_name='jumps by day (wsj)')
    c = pd.read_excel(path, sheet_name='clarity index (all papers)')[['date', 'ClarityIndex']]
    w = w.merge(c, on='date', how='left')
    w['date'] = pd.to_datetime(w['date'])
    return w


def fit_phi(beta, se, h):
    f = least_squares(lambda p: (beta + p[0] * (1 - np.exp(-np.exp(p[1]) * h * DT))) / se,
                      x0=[.3, np.log(10.)], bounds=([-2., np.log(.2)], [3., np.log(2000.)]))
    return float(f.x[0]), float(np.exp(f.x[1]))


def response(lc, mu, pos, z, months, nboot=999, seed=0):
    rng = np.random.default_rng(seed)
    beta = []
    for h in H:
        ok = pos + h < len(lc)
        y = lc[pos[ok] + h] - lc[pos[ok]] - h * mu
        beta.append(np.sum(z[ok] * y) / np.sum(z[ok] ** 2))
    beta = np.array(beta)
    um = np.unique(months)
    groups = {m: np.where(months == m)[0] for m in um}
    bb = np.zeros((nboot, len(H)))
    phis = []
    for b in range(nboot):
        pick = np.concatenate([groups[m] for m in rng.choice(um, len(um))])
        for j, h in enumerate(H):
            k = pick[pos[pick] + h < len(lc)]
            y = lc[pos[k] + h] - lc[pos[k]] - h * mu
            bb[b, j] = np.sum(z[k] * y) / np.sum(z[k] ** 2)
    se = bb.std(0)
    m = H <= 120
    phi, kappa = fit_phi(beta[m], se[m], H[m])
    for b in range(min(nboot, 300)):
        phis.append(fit_phi(bb[b, m], se[m], H[m])[0])
    return dict(n=int(len(z)), beta=beta.tolist(), se=se.tolist(),
                lo=np.quantile(bb, .025, 0).tolist(), hi=np.quantile(bb, .975, 0).tolist(),
                phi=phi, phi_ci=[float(np.quantile(phis, .05)), float(np.quantile(phis, .95))], kappa=kappa)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prices', required=True)
    ap.add_argument('--bbds', required=True)
    ap.add_argument('--out', type=Path, default=Path('results_us'))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    px = load_prices(a.prices)
    lc = np.log(px.to_numpy())
    mu = float(np.mean(np.diff(lc)))
    idx = {d: i for i, d in enumerate(px.index)}
    w = load_bbds(a.bbds)
    w = w[w['date'].isin(idx.keys())].copy()
    w['pos'] = w['date'].map(idx)
    w['z'] = [lc[p] - lc[p - 1] for p in w['pos']]
    w['month'] = w['date'].dt.to_period('M').astype(str)
    med = w['ClarityIndex'].median()
    era = pd.cut(w['date'].dt.year, [1927, 1945, 1996, 2030], labels=['1928-45', '1946-96', '1997-2022'])
    groups = {
        'All jumps': w.index,
        'Down jumps': w.index[w['z'] < 0],
        'Up jumps': w.index[w['z'] > 0],
        'Clear news (clarity > median)': w.index[w['ClarityIndex'] > med],
        'Unclear news (clarity <= median)': w.index[w['ClarityIndex'] <= med],
        'No identifiable cause (unknown >= 0.5)': w.index[w['unknown'] >= .5],
        'Policy news (policy >= 0.5)': w.index[w['policy'] >= .5],
        'Macro news (macro >= 0.5)': w.index[w['macro'] >= .5],
        'Era 1928-45': w.index[era == '1928-45'],
        'Era 1946-96': w.index[era == '1946-96'],
        'Era 1997-2022': w.index[era == '1997-2022'],
    }
    res = dict(n_matched=int(len(w)), clarity_median=float(med), horizons=H.tolist(), groups={})
    for k, ix in groups.items():
        g = w.loc[ix]
        if len(g) < 25:
            continue
        res['groups'][k] = response(lc, mu, g['pos'].to_numpy(), g['z'].to_numpy(), g['month'].to_numpy())
        r = res['groups'][k]
        print(f"{k:42s} n={r['n']:4d} phi={r['phi']:+.2f} [{r['phi_ci'][0]:+.2f},{r['phi_ci'][1]:+.2f}] "
              + ' '.join(f"h{h}:{b:+.2f}" for h, b in zip(H, r['beta'])), flush=True)
    (a.out / 'us_jump_response.json').write_text(json.dumps(res, indent=2))
    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6250d6']
    INK2, GRID = '#52514e', '#e4e3df'
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'legend.frameon': False})
    panels = [('By news clarity', ['Clear news (clarity > median)', 'Unclear news (clarity <= median)', 'No identifiable cause (unknown >= 0.5)']),
              ('By direction', ['Down jumps', 'Up jumps']),
              ('By era', ['Era 1928-45', 'Era 1946-96', 'Era 1997-2022'])]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), constrained_layout=True, sharey=True)
    for ax, (title, keys) in zip(axs, panels):
        for i, k in enumerate(keys):
            if k not in res['groups']:
                continue
            r = res['groups'][k]
            off = (i - (len(keys) - 1) / 2) * .04
            xs = np.log(H) + off
            ax.fill_between(xs, r['lo'], r['hi'], color=SER[i], alpha=.12, lw=0)
            ax.plot(xs, r['beta'], color=SER[i], lw=2, marker='o', ms=3.5, label=f"{k.split(' (')[0]} (n={r['n']})")
        ax.axhline(0, color=INK2, lw=1, ls='--')
        ax.axhline(-1, color=INK2, lw=.7, ls=':')
        ax.set_xticks(np.log(H))
        ax.set_xticklabels(H, fontsize=7.5)
        ax.set_xlabel('Trading days after the jump')
        ax.set_title(title)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=.5)
        ax.legend(loc='lower left', fontsize=7)
    axs[0].set_ylabel('Return to t+h per unit jump\n(0 = lasting, -1 = fully reversed)')
    axs[0].set_ylim(-1.6, 1.0)
    fig.savefig(a.out / 'fig_us_jump_response.png', dpi=200)
    fig.savefig(a.out / 'fig_us_jump_response.pdf')


if __name__ == '__main__':
    main()
