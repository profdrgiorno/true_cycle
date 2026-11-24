#!/usr/bin/env python3
"""The Dias and Dias (2010) cycle estimator, rebuilt from the published description
(Brazilian Review of Econometrics 30(1), Section 3, eqs. 15-18), and the replication of its Monte Carlo.

Method (as published):
  For every candidate break date n (and once with no break), estimate by OLS the Vogelsang (1997)-type trend
  regression
      y_t = a0 + a1*d1_t + b1*t + b2*tbar_t + delta*y_{t-1} + sum_{j=1..k} c_j*dy_{t-j} + e_t,      (eq. 15-17)
  where d1_t = 1{t >= n} (intercept break) and tbar_t = max(t - n, 0) (slope break; dropped when it is
  collinear with d1, i.e. at the last date).  The residual vectors of all regressions are stacked in a matrix
  (rows = dates, columns = break dates).  For each date, mu_e,t and sigma_e,t are the mean and the standard
  deviation of the residuals across break dates, and the cycle measure is
      ECL_t = mu_e,t + sigma_e,t                                                                  (eq. 18)
  with the sign of b*(L)e_t (the paper notes that the cycle carries a negative sign; we report the sign
  convention explicitly wherever it matters).
Not specified in the paper and chosen here: the number of augmentation lags k (default 2; k = 0 and 4 as
robustness), OLS (the paper also mentions 'MMSE'), and no trimming of break dates (the paper uses all dates).

python code/dias2010.py --part replicate --reps 1000      (Models I-III of the 2010 paper, N = 100)
python code/dias2010.py --part tests --reps 200           (Paper V: planted cycle, random walk, placebo on US data)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from statsmodels.tsa.filters.hp_filter import hpfilter

OUT = Path('results_paperV')


def ecl(y, k=2, use_sd=True):
    """Returns (dates, mu, sigma, ECL) with dates the indices of y covered by the residuals."""
    y = np.asarray(y, float)
    n = len(y)
    dy = np.diff(y)
    t0 = k + 1                                   # first usable date (needs y_{t-1} and k lags of dy)
    idx = np.arange(t0, n)
    T = len(idx)
    base = [np.ones(T), idx.astype(float), y[idx - 1]] + [dy[idx - 1 - j] for j in range(1, k + 1)]
    Xb = np.column_stack(base)
    Y = y[idx]
    cols = []
    for brk in [None] + list(range(t0 + 1, n)):
        if brk is None:
            X = Xb
        else:
            d1 = (idx >= brk).astype(float)
            tb = np.maximum(idx - brk, 0).astype(float)
            X = np.column_stack([Xb, d1]) if tb.sum() == 0 else np.column_stack([Xb, d1, tb])
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        cols.append(Y - X @ beta)
    E = np.column_stack(cols)                    # T x (number of break dates + 1)
    mu = E.mean(axis=1)
    sd = E.std(axis=1, ddof=1)
    return idx, mu, sd, (mu + sd if use_sd else mu)


# ---------------------------------------------------------------- replication of the 2010 Monte Carlo
def model(i, rng, N=100):
    T = np.arange(1, N + 1, dtype=float)
    er = rng.normal(0, .5, N)
    if i == 1:
        dt = (1 + .5) * T
        st = np.cumsum(er)                         # Beveridge-Nelson stochastic trend; printed as 'T*ER' (variant 1b below)
        cl = -.5 * er
    elif i == 11:
        dt = (1 + .5) * T
        st = T * er                                # literally as printed
        cl = -.5 * er
    elif i == 2:
        dt = (1 + .5) * T
        st = (1 + .5 * T * er) / (1 + .5 * T)
        cl = -.25 * er
    else:
        dt = np.where(T <= 50, 2 + 2 * (.5 * T), 1 + 2 * (.5 * T))
        st = np.where(T <= 50, 1 + .5 * T, .5 * T)
        cl = -.25 * er
    return dt + st + cl + er, cl + er


def replicate(reps, k):
    rng = np.random.default_rng(2010)
    out = {}
    for i in (1, 11, 2, 3):
        c_ecl, c_mu, c_hp = [], [], []
        for _ in range(reps):
            y, cte = model(i, rng)
            idx, mu, sd, e = ecl(y, k)
            c_ecl.append(np.corrcoef(e, cte[idx])[0, 1])
            c_mu.append(np.corrcoef(mu, cte[idx])[0, 1])
            hp = hpfilter(y, 1600)[0]
            c_hp.append(np.corrcoef(hp, cte)[0, 1])
        out['Model 1b (printed)' if i == 11 else f'Model {i}'] = dict(corr_ecl_mu_plus_sd=float(np.mean(c_ecl)), corr_mu=float(np.mean(c_mu)), corr_hp=float(np.mean(c_hp)))
    return out


def mc(reps, k):
    import sys
    sys.path.insert(0, 'code')
    from paperV_recovery import simulate_with_truth
    from filters import DGPS
    rows = []
    for i, nm in enumerate(['Random walk + genuine cycle', 'Random walk']):
        for s in range(reps):
            rng = np.random.default_rng(20261123 + 1000 * i + s)
            sim = DGPS[nm]
            y, x = simulate_with_truth(sim, 300, rng)
            idx, mu, sd, e = ecl(y, k)
            r = dict(dgp=nm, sd=float(np.std(e)))
            if np.std(x) > 0:
                r['corr_level'] = float(np.corrcoef(e, x[idx])[0, 1])
                r['corr_incr'] = float(np.corrcoef(e, np.diff(x)[idx - 1])[0, 1])
                r['sd_ratio'] = float(np.std(e) / np.std(x))
            rows.append(r)
    import pandas as pd
    d = pd.DataFrame(rows)
    return {nm: {c: float(g[c].median()) for c in g.columns if c != 'dgp'} for nm, g in d.groupby('dgp')}


def placebo(shuffles, k):
    import sys
    sys.path.insert(0, 'code')
    import paperV_uc as U
    out = {}
    for key in ('SP500', 'US_GDP', 'US_INDPRO', 'US_INDPRO_1919', 'US_UNRATE', 'US_GDP_ANNUAL'):
        y = U.load_series(key)
        real = float(np.std(ecl(y, k)[3]))
        r = np.diff(y)
        sh = []
        for s in range(shuffles):
            ys = y[0] + np.concatenate([[0.], np.cumsum(np.random.default_rng(777 + s).permutation(r))])
            sh.append(float(np.std(ecl(ys, k)[3])))
        out[key] = dict(real_sd=real, shuffled_sd_median=float(np.median(sh)), ratio=float(np.median(sh) / real))
    # shuffles that keep the volatility path (as in paperV_hetero.py)
    from paperV_hetero import shuffled_returns, load as hload
    import macro_controls as M
    fkm = {'SP500': 'q', 'US_GDP': 'q', 'US_INDPRO': 'm', 'US_UNRATE': 'm', 'US_GDP_ANNUAL': 'a'}
    for key, fk in fkm.items():
        y_raw, idx = hload(key)
        sc = 1 if key == 'US_UNRATE' else 100
        real = float(np.std(ecl(sc * y_raw, k)[3]))
        r = np.diff(y_raw)
        for v in ('decade', 'volpath'):
            sh = []
            for s_ in range(shuffles):
                rng = np.random.default_rng(31_000 + s_ + (0 if v == 'decade' else 500_000))
                rs = shuffled_returns(r, idx, v, M.FREQ[fk]['lam'], rng)
                ys = y_raw[0] + np.concatenate([[0.], np.cumsum(rs)])
                sh.append(float(np.std(ecl(sc * ys, k)[3])))
            out[key][f'{v}_ratio'] = float(np.median(sh) / real)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='replicate')
    ap.add_argument('--reps', type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.part == 'replicate':
        res = {f'k={k}': replicate(a.reps, k) for k in (0, 2, 4)}
        res['paper'] = {'Model 1': 0.99, 'Model 2': 0.99, 'Model 3': 0.79}
        (OUT / 'dias2010_replication.json').write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    elif a.part == 'tests':
        res = dict(mc=mc(a.reps, 2), placebo=placebo(100, 2))
        (OUT / 'dias2010_tests.json').write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
