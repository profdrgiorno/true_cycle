#!/usr/bin/env python3
"""Annual real GDP (Brazil from the Global Macro Database; US annual averages of FRED GDPC1) through the full control experiment.
python code/annual_controls.py --data data/macro --out results_macro --boot 199 --shuffles 200 --workers 2"""
import argparse, json
from pathlib import Path
import macro_controls as M

RUNS = {  # name: (file, start, end, label)
    'BR_GDP_1900': ('BR_GDP_annual', '1900', None, 'Brazil real GDP, annual 1900-2025'),
    'BR_GDP_1850': ('BR_GDP_annual', '1850', None, 'Brazil real GDP, annual 1850-2025'),
    'BR_GDP_1947': ('BR_GDP_annual', '1947', None, 'Brazil real GDP, annual 1947-2025'),
    'BR_GDP_1900_2019': ('BR_GDP_annual', '1900', '2019-12-31', 'Brazil real GDP, annual 1900-2019'),
    'US_GDP_1947': ('US_GDP_annual', '1947', None, 'US real GDP, annual 1947-2025'),
}
ap = argparse.ArgumentParser()
ap.add_argument('--data', type=Path, required=True); ap.add_argument('--out', type=Path, default=Path('results_macro'))
ap.add_argument('--boot', type=int, default=199); ap.add_argument('--shuffles', type=int, default=200); ap.add_argument('--workers', type=int, default=2)
a = ap.parse_args()
res = {}
for i, (n, (fn, st, en, lab)) in enumerate(RUNS.items()):
    r = M.analyse(n, a.data / f'{fn}.csv', 'a', True, st, a.boot, a.shuffles, a.workers, end=en, seed0=400_000 + 1000 * i)
    r['label'] = lab
    r.pop('_series')
    res[n] = r
    print(f"{n:17s} n={r['n']} OSC LR={r['lr_osc']:.2f} p={r['boot_p_osc']:.3f} period={r['period_osc']:.2f} zeta={r['zeta_osc']:.2f} sd={r['sd_cycle_osc_orig']:.4f} | "
          f"ANY LR={r['lr']:.2f} p={r['boot_p']:.3f} period={r['period']:.2f} zeta={r['zeta']:.2f} bounds={r['at_bound']} | "
          f"false alarm osc={r['struct_false_alarm_shuffled_osc']:.3f} | HP real {r['filters_real']['HP']['sd']:.4f} shuffled {r['filters_shuffled']['HP']['sd_median']:.4f}", flush=True)
(a.out / 'annual_summary.json').write_text(json.dumps(res, indent=2, default=float))
