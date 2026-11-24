#!/usr/bin/env python3
"""Power of the annual oscillating-cycle test: plant the US quarterly GDP cycle (estimated to 2019), average to annual,
and count detections with 79 and 125 years. Size-corrected: critical value from the same design without the cycle.
python code/annual_power.py --data data/macro --out results_macro --reps 60 --workers 2"""
import argparse, json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import structural_pricing as S
import macro_controls as M

ap = argparse.ArgumentParser(); ap.add_argument('--data', type=Path, required=True); ap.add_argument('--out', type=Path, default=Path('results_macro'))
ap.add_argument('--reps', type=int, default=60); ap.add_argument('--workers', type=int, default=2)
a = ap.parse_args()
# 1. estimate the oscillating cycle on US quarterly GDP to 2019 (scaled units)
M._PMIN[0] = 1.5
y, _ = M.load(a.data / 'US_GDP_real_q.csv', 'q', True, '1947', '2019-12-31'); y = y.to_numpy(); c = .01 / np.diff(y).std(); y = c * y
M.set_bounds(); S.BOUNDS['zeta'] = (.03, M.ZETA_OSC)
est = S.whittle_estimate(np.exp(y - y[0]), dt=.25, starts=[(2 * np.pi / pp, ka) for pp in (2., 4., 8., 15.) for ka in (.5, 5.)]); M.set_bounds()
print('US quarterly osc estimate:', {k: round(v, 5) for k, v in est.items()}, flush=True)


def sim_quarterly(n_q, eta, rng):
    p = S.Params(omega=est['omega'], zeta=est['zeta'], eta=max(eta, 1e-12))
    Phi, Qd = S.cycle_discretisation(p, .25)
    L = np.linalg.cholesky(Qd + 1e-18 * np.eye(2))
    s = np.zeros(2); x = np.zeros(n_q)
    for t in range(n_q):
        s = Phi @ s + (L @ rng.normal(size=2) if eta > 0 else 0.)
        x[t] = s[0]
    f = np.cumsum(est['sigma_f'] * np.sqrt(.25) * rng.normal(size=n_q))
    aa = np.exp(-est['kappa_u'] * .25); u = np.zeros(n_q)
    for t in range(1, n_q):
        u[t] = aa * u[t - 1] + np.sqrt(est['w_u']) * rng.normal()
    return f + x + u


def job(args):
    years, eta, seed = args
    rng = np.random.default_rng(seed)
    q = sim_quarterly(4 * years + 40, eta, rng)[40:]
    ann = np.log(np.exp(q).reshape(years, 4).mean(1))
    ann = ann * (.01 / np.diff(ann).std())
    M._PMIN[0] = 2.5
    r = M.structural(ann, 1., osc=True)
    return r[3]


out = {}
for years in (79, 125):
    with Pool(a.workers) as pool:
        null = np.array(pool.map(job, [(years, 0., 1000 * years + i) for i in range(a.reps)]))
        alt = np.array(pool.map(job, [(years, est['eta'], 5000 * years + i) for i in range(a.reps)]))
    cv = float(np.quantile(null, .95))
    out[years] = dict(critical_value=cv, power=float((alt > cv).mean()), median_lr_alt=float(np.median(alt)), median_lr_null=float(np.median(null)))
    print(years, out[years], flush=True)
# same check on quarterly data (US-length) for reference
(a.out / 'annual_power.json').write_text(json.dumps(dict(estimate=est, results=out), indent=2, default=float))
