#!/usr/bin/env python3
"""Paper V, open case 5 (online appendix): the pandemic as jumps.

python code/paperV_pandemic.py --boot 99 --workers 2      (run from the package root)

For US real GDP, industrial production and unemployment, the pandemic is modelled as one jump J at t0
(2020Q2; April 2020 for the monthly series), split as in the structural model: a share 1 - phi is permanent
and a share phi fades at speed kappa_J.  Relative to the pre-pandemic path (a linear trend fitted to
2015-2019 for the log series; the 2019 average for the unemployment rate), the deviation after t0 is
        d_t = (1 - phi) J + phi J exp(-kappa_J (t - t0)),
fitted by nonlinear least squares on t0 .. 2021 (end of 2021).  The jump component is then removed from
the series from t0 on, and the full-sample oscillation test is run again on the adjusted series, with the
same volatility-path bootstrap as in the paper (99 draws).
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import macro_controls as M

OUT = Path('results_paperV')
T0 = {'US_GDP': '2020-04-01', 'US_INDPRO': '2020-04-01', 'US_UNRATE': '2020-04-01'}


def fit_jump(key):
    fname, fk, lg, st, lab = M.SERIES[key]
    y, idx = M.load(Path('data_macro') / f'{fname}.csv', fk, lg, st)
    y = np.asarray(y); idx = pd.DatetimeIndex(idx)
    dt = M.FREQ[fk]['dt']
    i0 = int(np.argmax(idx >= pd.Timestamp(T0[key])))
    pre = (idx >= pd.Timestamp('2015-01-01')) & (idx < pd.Timestamp('2020-01-01'))
    tt = np.arange(len(y)) * dt
    if lg:
        b = np.polyfit(tt[pre], y[pre], 1)
        base = np.polyval(b, tt)
    else:
        base = np.full(len(y), y[(idx >= pd.Timestamp('2019-01-01')) & (idx < pd.Timestamp('2020-01-01'))].mean())
    win = (np.arange(len(y)) >= i0) & (idx < pd.Timestamp('2022-01-01'))
    d = (y - base)[win]
    s = (tt[win] - tt[i0])

    def resid(th):
        J, phi, kap = th
        return (1 - phi) * J + phi * J * np.exp(-kap * s) - d

    J0 = d[0]
    r = least_squares(resid, x0=[J0, .8, 4.], bounds=([-np.inf, 0., .01], [np.inf, 1., 100.]))
    J, phi, kap = map(float, r.x)
    comp = np.zeros(len(y))
    sa = tt[i0:] - tt[i0]
    comp[i0:] = (1 - phi) * J + phi * J * np.exp(-kap * sa)
    return dict(key=key, label=lab, fk=fk, log=lg, J=J, phi=phi, kappa=kap, half_life_years=float(np.log(2) / kap),
                t0=str(idx[i0].date()), rmse=float(np.sqrt(np.mean(r.fun ** 2)))), y, comp, idx


def test_series(y, fk, boot, workers, seed0=0):
    f = M.FREQ[fk]; dt = f['dt']
    M._PMIN[0] = M.PERIOD_MIN[fk]
    c = .01 / np.diff(y).std()
    ys = y * c
    lr, a, n0, lro, ao = M.structural(ys, dt, osc=True)
    vol = M.ewma_vol(np.diff(ys), f['lam'])
    with Pool(workers) as pool:
        bb = np.array(pool.map(M._boot, [(n0, len(ys) - 1, dt, vol, seed0 + b) for b in range(boot)], chunksize=2))
    return dict(lr_osc=float(lro), boot_p_osc=float((1 + np.sum(bb[:, 1] >= lro)) / (boot + 1)),
                period_osc=float(2 * np.pi / (ao['omega'] * np.sqrt(1 - ao['zeta'] ** 2))), zeta_osc=float(ao['zeta']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=99)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--series', default='US_GDP,US_INDPRO,US_UNRATE')
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    fpath = OUT / 'pandemic_jumps.json'
    res = json.load(open(fpath)) if fpath.exists() else {}
    for key in a.series.split(','):
        info, y, comp, idx = fit_jump(key)
        t = test_series(y - comp, info['fk'], a.boot, a.workers)
        info.update({f'adjusted_{k}': v for k, v in t.items()})
        res[key] = info
        print(json.dumps(info), flush=True)
        fpath.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
