#!/usr/bin/env python3
"""Paper V, open case 1: placebo tests that keep the volatility path.

python code/paperV_hetero.py --series US_GDP --shuffles 100      (run from the package root)
python code/paperV_hetero.py --summary

Two variants of the shuffle, both destroying the order of growth rates while keeping when the economy was calm
and when it was volatile:
  'decade': growth rates are shuffled only within each calendar decade (the 1950s stay in the 1950s, 2020 stays
            in the 2020s, the Great Moderation stays after the mid-1980s);
  'volpath': growth rates are standardized by an EWMA volatility estimated on the real series (as in the
            volatility-path bootstrap of the structural test), the standardized values are shuffled, and each is
            multiplied back by the real volatility of its new date.
For each shuffled copy we record the standard deviation of the HP, Baxter-King, Christiano-Fitzgerald and
Hamilton cycles, and the structural cycle statistic (oscillation test for the macro series; the same statistic
and critical value as in the S&P 500 placebo of filters.py for the index).
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import filters as F
import macro_controls as M
from us_jumps import load_prices

OUT = Path('results_paperV')
SER = {'SP500': 'q', 'US_GDP': 'q', 'US_INDPRO': 'm', 'US_UNRATE': 'm', 'US_GDP_ANNUAL': 'a'}


def load(key):
    if key == 'SP500':
        px = load_prices('data/us/GSPC.csv').resample('QE').last().dropna()
        return np.log(px.values), px.index
    if key == 'US_GDP_ANNUAL':
        y, idx = M.load(Path('data_macro/US_GDP_annual.csv'), 'a', True, '1947')
        return np.asarray(y), idx
    fname, fk, lg, st, _ = M.SERIES[key]
    y, idx = M.load(Path('data_macro') / f'{fname}.csv', fk, lg, st)
    return np.asarray(y), idx


def shuffled_returns(r, idx, variant, lam, rng):
    if variant == 'decade':
        dec = (pd.DatetimeIndex(idx[1:]).year // 10).values
        out = r.copy()
        for d in np.unique(dec):
            pos = np.where(dec == d)[0]
            out[pos] = r[rng.permutation(pos)]
        return out
    mu = r.mean()
    v = M.ewma_vol(r - mu, lam)
    z = (r - mu) / v
    return mu + v * z[rng.permutation(len(z))]


def job(args):
    key, variant, s = args
    y, idx = load(key)
    fk = SER[key]
    f = M.FREQ[fk]
    r = np.diff(y)
    rng = np.random.default_rng(31_000 + s + (0 if variant == 'decade' else 500_000))
    rs = shuffled_returns(r, idx, variant, f['lam'], rng)
    ys = y[0] + np.concatenate([[0.], np.cumsum(rs)])
    out = dict(series=key, variant=variant, shuffle=s)
    for m, c in M.filter_cycles(ys, f).items():
        out[f'{m}_sd'] = float(np.std(c))
    if key == 'SP500':
        out['struct_lr'] = F.structural_lr(ys)[0]
    else:
        M._PMIN[0] = M.PERIOD_MIN[fk]
        c = .01 / r.std()
        out['struct_lr_osc'] = M.structural(ys * c, f['dt'], osc=True)[3]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', default='')
    ap.add_argument('--variants', default='decade,volpath')
    ap.add_argument('--shuffles', type=int, default=100)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.summary:
        for key in a.series.split(','):
            jobs = [(key, v, s) for v in a.variants.split(',') for s in range(a.shuffles)]
            with Pool(a.workers) as p:
                rows = p.map(job, jobs, chunksize=2)
            tag = '' if a.variants == 'decade,volpath' else '_' + a.variants.replace(',', '_')
            pd.DataFrame(rows).to_csv(OUT / f'hetero_{key}{tag}.csv', index=False)
            print(key, 'done', flush=True)
        return
    ms = json.load(open('results_macro/macro_summary.json'))
    an = json.load(open('results_macro/annual_summary.json'))
    fs = json.load(open('results_filters/filters_summary.json'))
    summ = {}
    for key, fk in SER.items():
        files = [x for x in (OUT / f'hetero_{key}.csv', OUT / f'hetero_{key}_decade.csv', OUT / f'hetero_{key}_volpath.csv') if x.exists()]
        if not files:
            continue
        d = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
        if key == 'SP500':
            real = {m: fs['placebo_sp500_quarterly']['real'][m]['sd'] for m in ('HP', 'BK', 'CF', 'Hamilton')}
            iid = {m: fs['placebo_sp500_quarterly']['shuffled'][m]['sd_median'] for m in real}
            q95, iid_fa = fs['placebo_sp500_quarterly']['real']['structural']['boot_q95'], fs['placebo_sp500_quarterly']['shuffled']['structural_rejection_rate_at_real_q95']
            stat = 'struct_lr'
            lr_real = fs['placebo_sp500_quarterly']['real']['structural']['lr']
        else:
            r = an['US_GDP_1947'] if key == 'US_GDP_ANNUAL' else ms[key]
            real = {m: r['filters_real'][m]['sd'] for m in ('HP', 'BK', 'CF', 'Hamilton')}
            iid = {m: r['filters_shuffled'][m]['sd_median'] for m in real}
            q95, iid_fa = r['boot_q95_osc'], r['struct_false_alarm_shuffled_osc']
            stat = 'struct_lr_osc'
            lr_real = r['lr_osc']
        blk = dict(iid={m: iid[m] / real[m] for m in real}, iid_struct=iid_fa)
        for v, g in d.groupby('variant'):
            blk[v] = {m: float(g[f'{m}_sd'].median() / real[m]) for m in real}
            blk[f'{v}_struct'] = float((g[stat] > q95).mean())
            blk[f'{v}_n'] = int(len(g))
            blk[f'{v}_perm_p'] = float((1 + (g[stat] >= lr_real).sum()) / (len(g) + 1))
        summ[key] = blk
    (OUT / 'hetero_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
