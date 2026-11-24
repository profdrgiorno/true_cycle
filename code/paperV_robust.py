#!/usr/bin/env python3
"""Paper V, open case 4 (online appendix): robustness of the known-truth simulations.

python code/paperV_robust.py --reps 100 --workers 2      (run from the package root)

Designs (300 quarters):
  RW      random walk (true cycle zero), as in Table 1;
  C01     random walk + irregular + planted cycle, period 5 years, zeta = 0.1 (as in Table 2);
  C05     the same with zeta = 0.5, the damping estimated in US data;
  SHARED  one shock drives trend and cycle (the Ito pair): the cycle shock is minus the trend shock,
          zeta = 0.5, period 5 years.
Methods: HP with lambda = 400, 1600, 6400 (two-sided); one-sided HP (lambda = 1600; the last point of the
filter run on data up to each date); Hamilton with h = 4, 8, 12 (p = 4); our model (test at 5%, then smoother).
Statistics: in RW, the s.d. of the reported cycle and its peak period; with a planted cycle, the correlations
with the true cycle and with its change, and the s.d. relative to the true cycle; for our model, the share of
samples in which the test finds a cycle.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from statsmodels.tsa.filters.hp_filter import hpfilter

import structural_pricing as S
from filters import DT, hamilton, peak_period, set_bounds, whittle_null
from paperV_recovery import kalman_cycle, CV95

OUT = Path('results_paperV')


def sim(design, n, rng):
    if design == 'RW':
        y = np.cumsum(.02 * rng.normal(size=n))
        return y, np.zeros(n)
    zeta = .1 if design == 'C01' else .5
    period, sd_x = 5., .025
    om = 2 * np.pi / period / np.sqrt(1 - zeta ** 2)
    eta = sd_x * np.sqrt(4 * zeta * om ** 3)
    p = S.Params(omega=om, zeta=zeta, eta=eta)
    Phi, Qd = S.cycle_discretisation(p, DT)
    L = np.linalg.cholesky(Qd)
    if design == 'SHARED':
        z = rng.normal(size=(n, 2))
        f = np.cumsum(.01 * z[:, 0])
        # cycle shock: minus the trend shock (perfect negative correlation), scaled to the cycle variance
        zz = np.column_stack([-z[:, 0], rng.normal(size=n)])
        u = lfilter([1.], [1., -.8], .005 * rng.normal(size=n))
    else:
        f = np.cumsum(.01 * rng.normal(size=n))
        zz = rng.normal(size=(n, 2))
        u = lfilter([1.], [1., -.8], .005 * rng.normal(size=n))
    x = np.zeros(n); s = np.zeros(2)
    for t in range(n):
        s = Phi @ s + L @ zz[t]
        x[t] = s[0]
    return f + x + u, x


def one_sided_hp(y, lam=1600, start=20):
    c = np.full(len(y), np.nan)
    for t in range(start, len(y)):
        c[t] = hpfilter(y[:t + 1], lam)[0][-1]
    return c


def stats(est, x, off):
    est = np.asarray(est)[off:]; x = np.asarray(x)[off:]
    ok = np.isfinite(est)
    est, x = est[ok], x[ok]
    out = dict(sd=float(np.std(est)))
    if np.std(x) > 0 and np.std(est) > 0:
        out['corr_level'] = float(np.corrcoef(est, x)[0, 1])
        out['corr_incr'] = float(np.corrcoef(np.diff(est), np.diff(x))[0, 1])
        out['sd_ratio'] = float(np.std(est) / np.std(x))
    else:
        out['period'] = float(peak_period(est)) if np.std(est) > 0 else float('nan')
    return out


def job(args):
    design, seed, n = args
    rng = np.random.default_rng(seed)
    y, x = sim(design, n, rng)
    off = 20
    r = {}
    for lam in (400, 1600, 6400):
        r[f'HP{lam}'] = stats(hpfilter(y, lam)[0], x, off)
    r['HP1600_onesided'] = stats(one_sided_hp(y), x, off)
    for h in (4, 8, 12):
        c = np.full(n, np.nan); hc = hamilton(y, h, 4); c[h + 3:] = hc
        r[f'Hamilton_h{h}'] = stats(c, x, max(off, h + 3))
    # our model: test, then smoother
    set_bounds()
    starts = [(2 * np.pi / pp, ka) for pp in (2., 4., 8., 15.) for ka in (.5, 5.)]
    a = S.whittle_estimate(np.exp(y - y[0]), dt=DT, starts=starts)
    n0 = whittle_null(np.diff(y))
    J = (len(y) - 2) // 2
    lr = float(max(2 * J * (n0['objective'] - a['objective']), 0.))
    det = lr > CV95
    xf, xs = kalman_cycle(y, a)
    r['Ours_detect'] = dict(rate=float(det))
    if np.std(x) > 0:
        r['Ours_smoother'] = stats(xs if det else np.zeros(n), x, off) if det else dict(corr_level=0., corr_incr=0., sd_ratio=0., sd=0.)
        r['Ours_realtime'] = stats(xf if det else np.zeros(n), x, off) if det else dict(corr_level=0., corr_incr=0., sd_ratio=0., sd=0.)
        r['Ours_smoother_notest'] = stats(xs, x, off)   # without the test: what the model would report anyway
    return design, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--designs', default='RW,C01,C05,SHARED')
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = [(d, 20261124 + 1000 * ['RW', 'C01', 'C05', 'SHARED'].index(d) + s, 300) for d in a.designs.split(',') for s in range(a.reps)]
    with Pool(a.workers) as p:
        rows = p.map(job, jobs, chunksize=2)
    summ = {}
    for d, r in rows:
        for m, st in r.items():
            for k, v in st.items():
                summ.setdefault(d, {}).setdefault(m, {}).setdefault(k, []).append(v)
    res = {d: {m: {k: (float(np.nanmean(v)) if k == 'rate' else float(np.nanmedian(v))) for k, v in st.items()} for m, st in b.items()}
           for d, b in summ.items()}
    fpath = OUT / 'robust_summary.json'
    old = json.load(open(fpath)) if fpath.exists() else {}
    old.update(res)
    fpath.write_text(json.dumps(old, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == '__main__':
    main()
