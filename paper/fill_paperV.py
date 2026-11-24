#!/usr/bin/env python3
"""Fill template_paperV.tex with numbers from the results JSONs.  Run from the package root:
python paper/fill_paperV.py  ->  paper/paperV/Giorno_PaperV_True_Cycles.tex (+ figures copied next to it)"""
import json, shutil
import numpy as np
from pathlib import Path

R = Path('.')
fs = json.load(open(R / 'results_filters/filters_summary.json'))
ms = json.load(open(R / 'results_macro/macro_summary.json'))
an = json.load(open(R / 'results_macro/annual_summary.json'))
pw = json.load(open(R / 'results_macro/annual_power.json'))
rc = json.load(open(R / 'results_paperV/paperV_recovery.json'))
st = rc['step']
rec = rc['recovery']
fp = json.load(open(R / 'results_macro/macro_figure_params_us.json'))

f1 = lambda x: f'{100 * x:.1f}'
f2 = lambda x: f'{x:.2f}'
pct0 = lambda x: f'{100 * x:.0f}'
V = {}
V['DATE'] = '23 November 2026'
sp = fs['placebo_sp500_quarterly']
for m, k in (('HP', 'HP'), ('BK', 'BK'), ('CF', 'CF'), ('Hamilton', 'HAM')):
    V[f'SP_{k}_REAL'] = f1(sp['real'][m]['sd'])
    V[f'SP_{k}_SH'] = f1(sp['shuffled'][m]['sd_median'])
    V[f'SP_{k}_PR'] = f'{sp["real"][m]["period"]:.1f}'
    V[f'SP_{k}_PS'] = f'{sp["shuffled"][m]["period_median"]:.1f}'
V['SP_ST_P'] = f2(sp['real']['structural']['boot_p'])
V['SP_ST_FA'] = pct0(sp['shuffled']['structural_rejection_rate_at_real_q95'])
V['SP_N'] = str(fs['sp500_quarters'])


def ratio(r, m):
    return r['filters_shuffled'][m]['sd_median'] / r['filters_real'][m]['sd']


V['GDP_HP_RATIO'] = pct0(ratio(ms['US_GDP'], 'HP')); V['GDP_HAM_RATIO'] = pct0(ratio(ms['US_GDP'], 'Hamilton'))
V['UN_HP_RATIO'] = pct0(ratio(ms['US_UNRATE'], 'HP')); V['UN_HAM_RATIO'] = pct0(ratio(ms['US_UNRATE'], 'Hamilton'))
V['IP_HP_RATIO'] = pct0(ratio(ms['US_INDPRO'], 'HP')); V['IP_HAM_RATIO'] = pct0(ratio(ms['US_INDPRO'], 'Hamilton'))
V['IP19_HP_RATIO'] = pct0(ratio(ms['US_INDPRO_1919'], 'HP')); V['IP19_HAM_RATIO'] = pct0(ratio(ms['US_INDPRO_1919'], 'Hamilton'))
ua = an['US_GDP_1947']
V['AN_HP_RATIO'] = pct0(ratio(ua, 'HP')); V['AN_HAM_RATIO'] = pct0(ratio(ua, 'Hamilton'))
for key, tag in (('US_GDP', 'GDP'), ('US_UNRATE', 'UN'), ('US_INDPRO', 'IP')):
    V[f'{tag}_BK_RATIO'] = pct0(ratio(ms[key], 'BK')); V[f'{tag}_CF_RATIO'] = pct0(ratio(ms[key], 'CF'))
V['AN_BK_RATIO'] = pct0(ratio(ua, 'BK')); V['AN_CF_RATIO'] = pct0(ratio(ua, 'CF'))
V['AN_P'] = f2(ua['boot_p_osc'])
V['UN_FULL_P'] = f2(ms['US_UNRATE']['boot_p_osc'])
V['POW79'] = pct0(pw['results']['79']['power'])
fa = [ms[k]['struct_false_alarm_shuffled_osc'] for k in ('US_GDP', 'US_INDPRO', 'US_INDPRO_1919', 'US_UNRATE')]
V['SH_FA_MAX'] = pct0(max(fa))
allfa = fa + [sp['shuffled']['structural_rejection_rate_at_real_q95']]
V['SH_FA_RANGE'] = f'{pct0(min(allfa))}--{pct0(max(allfa))}\\%'
V['CORR_HP_GDP'] = f2(fp['US_GDP']['corr_with_hp']); V['CORR_HP_IP'] = f2(fp['US_INDPRO']['corr_with_hp']); V['CORR_HP_UN'] = f2(fp['US_UNRATE']['corr_with_hp'])

# step response
V['STEP_HP_BEFORE'] = f1(abs(st['hp_quarter_before']))
V['STEP_HP_BEFORE_SIGNED'] = f1(st['hp_quarter_before'])
V['STEP_HP_AT'] = f1(st['hp_at_shock'])

# Table 1
dg = fs['dgps']
names = ['Random walk', 'Random walk + irregular', 'Random walk + genuine cycle']
for i, nm in enumerate(names, 1):
    for m, k in (('HP', 'HP'), ('BK', 'BK'), ('CF', 'CF'), ('Hamilton', 'HAM')):
        b = dg[nm][m]
        V[f'T1_{k}_P{i}'] = f'{b["period_median"]:.1f} [{b["period_iqr"][0]:.1f}, {b["period_iqr"][1]:.1f}]'
        V[f'T1_{k}_S{i}'] = f1(b['sd_median'])
    V[f'T1_ST_D{i}'] = f'{pct0(dg[nm]["structural_detection_rate"])}\\%'
V['T1_ST_P3'] = f'{dg[names[2]]["structural_period_median_when_detected"]:.1f}'
V['T1_HAM_P1MED'] = f'{dg[names[0]]["Hamilton"]["period_median"]:.0f}'
V['MC_RW_FA'] = pct0(dg['Random walk']['structural_detection_rate'])
V['CV95'] = f'{fs["critical_value_95"]:.2f}'

# Table 2 (recovery)
g = rec['Random walk + genuine cycle']; rw = rec['Random walk']
for m, k in (('HP', 'HP'), ('Hamilton', 'HAM'), ('Structural (real time)', 'ST_F'), ('Structural (smoothed)', 'ST_S'),
             ('Structural (test, then smooth)', 'TS')):
    V[f'REC_{k}_LEVEL'] = f2(g[m]['corr_level']['median'])
    V[f'REC_{k}_INCR'] = f2(g[m]['corr_incr']['median'])
    V[f'REC_{k}_SDR'] = f2(g[m]['sd_ratio']['median'])
V['REC_RW_HP'] = f1(rw['HP']['sd']['median'])
V['REC_RW_HAM'] = f1(rw['Hamilton']['sd']['median'])
V['REC_RW_TS'] = f'{100 * rw["Structural (test, then smooth)"]["sd"]["mean"]:.2f}'
V['REC_RW_FOUND'] = pct0(rw['detected']['rate']['mean'])
V['REC_RW_ZERO'] = pct0(1 - rw['detected']['rate']['mean'])

# Clark (1987) and Harvey (1989) unobserved-components models
import pandas as pd
uc = json.load(open(R / 'results_paperV/uc_summary.json'))
ucmc = pd.read_csv(R / 'results_paperV/uc_mc.csv')
g = uc['mc']['Random walk + genuine cycle']; rwm = ucmc[ucmc.dgp == 'Random walk']
for k, tag in (('Clark', 'CL'), ('Harvey', 'HA')):
    V[f'UC_{tag}_LEVEL'] = f2(g[f'{k}_corr_level']); V[f'UC_{tag}_INCR'] = f2(g[f'{k}_corr_incr'])
    V[f'UC_{tag}_SDR'] = f2(g[f'{k}_sd_ratio']); V[f'UC_{tag}_PER'] = f'{g[f"{k}_period_years"]:.1f}'
    V[f'UC_{tag}_RW_SD'] = f'{rwm[f"{k}_sd"].median():.2f}'
    V[f'UC_{tag}_RW_SHARE'] = pct0((rwm[f'{k}_sd'] > .5).mean())
    for key, s in (('SP500', 'SP'), ('US_GDP', 'GDP'), ('US_INDPRO', 'IP'), ('US_UNRATE', 'UN')):
        b = uc['placebo'][key][k]
        fm = (lambda x: f'{x:.2f}') if key == 'US_UNRATE' else (lambda x: f'{x:.1f}')
        V[f'UC_{tag}_{s}_REAL'] = fm(b['real_sd']); V[f'UC_{tag}_{s}_SH'] = fm(b['shuffled_sd_median'])
        V[f'UC_{tag}_{s}_RATIO'] = pct0(b['ratio'])
pc = uc['placebo']
V['UC_CL_GDP_PER'] = f"{pc['US_GDP']['Clark']['real_period'] / 4:.1f}"
V['UC_HA_IP_PER'] = f"{pc['US_INDPRO']['Harvey']['real_period'] / 12:.1f}"
V['UC_HA_UN_PER'] = f"{pc['US_UNRATE']['Harvey']['real_period'] / 12:.1f}"
spd = pd.read_json(R / 'results_paperV/uc_placebo_SP500.json'); sps = spd[spd.shuffle >= 0]; spr = spd[spd.shuffle < 0].iloc[0]
V['UC_HA_SP_PR'] = f"{spr['Harvey_period'] / 4:.1f}"; V['UC_HA_SP_PS'] = f"{sps['Harvey_period'].median() / 4:.1f}"
V['UC_CL_SP_NOOSC'] = pct0(sps['Clark_period'].isna().mean())
ca = json.load(open(R / 'results_paperV/clark_ar2.json'))
from scipy.stats import norm
def star(b, se):
    p = 2 * (1 - norm.cdf(abs(b / se)))
    return '^{***}' if p < .01 else '^{**}' if p < .05 else '^{*}' if p < .1 else ''
def rts(d):
    if d['complex']:
        return f"${d['root1_re']:.2f}\\pm{abs(d['root1_im']):.2f}i$"
    return f"${d['root1_re']:.2f}$, ${d['root2_re']:.2f}$"
crow = []
for key, lab in (('SP500', 'S\\&P 500, quarterly, 1928--2026'), ('US_GDP', 'Real GDP, quarterly, 1947--2026'),
                 ('US_INDPRO', 'Industrial production, monthly, 1948--2026'), ('US_UNRATE', 'Unemployment rate, monthly, 1948--2026')):
    d = ca[key]
    disc = d['disc']
    per = f"{d['period'] / (4 if key in ('SP500', 'US_GDP') else 12):.1f}" if d['complex'] else ''
    osc = ('no' if not d['complex'] else (f'yes, period {per} years' if abs(disc / d['se_disc']) > 1.645
                                           else f'not significant (period {per} years)'))
    crow.append(f"{lab} & ${d['phi1']:.3f}{star(d['phi1'], d['se1'])}$ & ${d['phi2']:.3f}{star(d['phi2'], d['se2'])}$ & {rts(d)} & "
                f"${disc:.2f}{star(disc, d['se_disc'])}$ & {osc} \\\\\n"
                f" & ({d['se1']:.3f}) & ({d['se2']:.3f}) & & ({d['se_disc']:.2f}) & \\\\")
V['CLARK_ROWS'] = '\n'.join(crow)
V['CL_SP_R1'] = f"{ca['SP500']['root1_re']:.2f}"; V['CL_SP_R2'] = f"{ca['SP500']['root2_re']:.2f}"
V['CL_SP_DISC'] = f"{ca['SP500']['disc']:.2f}"; V['CL_SP_DISC_SE'] = f"{ca['SP500']['se_disc']:.2f}"
V['CL_GDP_DISC'] = f"{ca['US_GDP']['disc']:.2f}"; V['CL_GDP_DISC_SE'] = f"{ca['US_GDP']['se_disc']:.2f}"
V['CL_IP_DISC'] = f"{ca['US_INDPRO']['disc']:.2f}"; V['CL_IP_DISC_SE'] = f"{ca['US_INDPRO']['se_disc']:.2f}"
V['CL_UN_DISC'] = f"{ca['US_UNRATE']['disc']:.2f}"; V['CL_UN_DISC_SE'] = f"{ca['US_UNRATE']['se_disc']:.2f}"
import math
def hl(d, per_year):
    return math.log(.5) / math.log(d['modulus']) / per_year
V['CL_SP_HL'] = f"{hl(ca['SP500'], 4):.1f}"; V['CL_IP_HL'] = f"{hl(ca['US_INDPRO'], 12):.1f}"; V['CL_UN_HL'] = f"{hl(ca['US_UNRATE'], 12):.1f}"
V['CL_SP_P1'] = f"{ca['SP500']['phi1']:.2f}"; V['CL_SP_P2'] = f"{ca['SP500']['phi2']:.2f}"
V['CL_UN_P1'] = f"{ca['US_UNRATE']['phi1']:.2f}"; V['CL_UN_P2'] = f"{ca['US_UNRATE']['phi2']:.2f}"
V['CL_GDP_P1'] = f"{ca['US_GDP']['phi1']:.2f}"; V['CL_GDP_P2'] = f"{ca['US_GDP']['phi2']:.2f}"
V['CL_GDP_THR'] = f"{-ca['US_GDP']['phi1'] ** 2 / 4:.2f}"
V['UC_CL_SP_REALROOTS'] = pct0(sps['Clark_period'].isna().mean())
V['UC_N_MC'] = str(int((ucmc.dgp == 'Random walk').sum()))

# placebo tests that keep the volatility path
het = json.load(open(R / 'results_paperV/hetero_summary.json'))
hrows = []
for key, lab in (('SP500', 'S\\&P 500, quarterly'), ('US_GDP', 'Real GDP, quarterly'), ('US_INDPRO', 'Industrial production, monthly'),
                 ('US_UNRATE', 'Unemployment rate, monthly'), ('US_GDP_ANNUAL', 'Real GDP, annual')):
    h = het[key]
    cells = [lab] + [pct0(h[v][m]) for m in ('HP', 'BK', 'CF', 'Hamilton') for v in ('decade', 'volpath')]
    cells += [f"{pct0(h['decade_struct'])}\\%", f"{pct0(h['volpath_struct'])}\\%", f2(h['decade_perm_p']), f2(h['volpath_perm_p'])]
    hrows.append(' & '.join(cells) + r' \\')
V['HET_ROWS'] = '\n'.join(hrows)
allv = [het[k][v][m] for k in het for v in ('decade', 'volpath') for m in ('HP', 'BK', 'CF', 'Hamilton')]
V['HET_MIN'] = pct0(min(allv)); V['HET_MAX'] = pct0(max(allv))
mac = [het[k][f'{v}_struct'] for k in ('US_GDP', 'US_INDPRO', 'US_UNRATE', 'US_GDP_ANNUAL') for v in ('decade', 'volpath')]
V['HET_MAC_FA_MAX'] = pct0(max(mac))
V['HET_SP_FA_DEC'] = pct0(het['SP500']['decade_struct']); V['HET_SP_FA_VOL'] = pct0(het['SP500']['volpath_struct'])
V['HET_SP_P_DEC'] = f2(het['SP500']['decade_perm_p']); V['HET_SP_P_VOL'] = f2(het['SP500']['volpath_perm_p'])
V['HET_GDP_P_DEC'] = f2(het['US_GDP']['decade_perm_p']); V['HET_GDP_P_VOL'] = f2(het['US_GDP']['volpath_perm_p'])
V['HET_IP_P_DEC'] = f2(het['US_INDPRO']['decade_perm_p']); V['HET_IP_P_VOL'] = f2(het['US_INDPRO']['volpath_perm_p'])
V['HET_GDP_HP_VOL'] = pct0(het['US_GDP']['volpath']['HP']); V['HET_GDP_HAM_VOL'] = pct0(het['US_GDP']['volpath']['Hamilton'])
V['HET_UN_HAM_VOL'] = pct0(het['US_UNRATE']['volpath']['Hamilton'])

# fair tests for Clark and Harvey (open case 6)
ut = json.load(open(R / 'results_paperV/uc_tests_summary.json'))
hv, mz = ut['harvey'], ut['mnz']
def hcell(k):
    if k not in hv:
        return ['--'] * 4
    h = hv[k]
    return [f"{h['lr']:.1f}", f2(h['boot_p_valid']), f"{h['period_years']:.1f}", f"{h['alt_params']['damping.cycle']:.3f}"]
hrows2 = []
for key, lab in (('SP500', 'S\\&P 500, quarterly'), ('US_GDP', 'Real GDP, quarterly'), ('US_INDPRO', 'Industrial production, monthly'),
                 ('US_UNRATE', 'Unemployment rate, monthly')):
    ours_full = f2(fs['placebo_sp500_quarterly']['real']['structural']['boot_p']) if key == 'SP500' else f2(ms[key]['boot_p_osc'])
    ours_19 = '--' if key == 'SP500' else f2(ms[key]['pre_covid']['boot_p_osc'])
    hrows2.append(' & '.join([lab] + hcell(key) + hcell(key + '_2019') + [ours_full, ours_19]) + r' \\')
V['HARVEY_ROWS'] = '\n'.join(hrows2)
def mcell(k):
    d = mz[k]
    per = f"{d['period_years']:.1f}" if d['complex'] else 'real roots'
    return [f"${d['rho']:.2f}$", f"${d['phi1']:.2f}$", f"${d['phi2']:.2f}$", f"${d['disc']:.2f}{star(d['disc'], d['se_disc'])}$ ({d['se_disc']:.2f})", per]
mrows = []
for key, lab in (('SP500', 'S\\&P 500, quarterly'), ('US_GDP', 'Real GDP, quarterly'), ('US_INDPRO', 'Industrial production, monthly'),
                 ('US_UNRATE', 'Unemployment rate, monthly')):
    mrows.append(' & '.join([lab] + mcell(key) + mcell(key + '_2019')) + r' \\')
V['MNZ_ROWS'] = '\n'.join(mrows)
V['HV_SP_P'] = f2(hv['SP500']['boot_p_valid']); V['HV_SP_PER'] = f"{hv['SP500']['period_years']:.1f}"
V['HV_GDP_PER'] = f"{hv['US_GDP']['period_years']:.1f}"; V['HV_UN19_PER'] = f"{hv['US_UNRATE_2019']['period_years']:.1f}"
V['HV_GDP_VAR'] = f"{hv['US_GDP']['cycle_var']:.3f}"; V['HV_GDP_DAMP'] = f"{hv['US_GDP']['alt_params']['damping.cycle']:.3f}"
V['HV_UN_P'] = f2(hv['US_UNRATE']['boot_p_valid'])
V['HV_P19_MAX'] = f2(max(hv[k]['boot_p_valid'] for k in ('US_GDP_2019', 'US_INDPRO_2019', 'US_UNRATE_2019')))
V['HV_FAILED_MAX'] = str(max(h['boot_failed'] for h in hv.values()))
V['MZ_SP_PER'] = f"{mz['SP500']['period_years']:.1f}"; V['MZ_SP_DISC'] = f"{mz['SP500']['disc']:.2f}"; V['MZ_SP_DISC_SE'] = f"{mz['SP500']['se_disc']:.2f}"
V['MZ_GDP19_RHO'] = f"{mz['US_GDP_2019']['rho']:.2f}"; V['MZ_GDP19_P1'] = f"{mz['US_GDP_2019']['phi1']:.2f}"; V['MZ_GDP19_P2'] = f"{mz['US_GDP_2019']['phi2']:.2f}"
V['MZ_GDP19_PER'] = f"{mz['US_GDP_2019']['period_years']:.1f}"
V['MZ_N_BOUND'] = str(sum(abs(d['rho']) > .99 for d in mz.values()))
V['MZ_N'] = str(len(mz))

# Dias and Dias (2010) estimator (open case 2)
dr = json.load(open(R / 'results_paperV/dias2010_replication.json'))['k=2']
dt_ = json.load(open(R / 'results_paperV/dias2010_tests.json'))
V['D10_M1'] = f2(dr['Model 1']['corr_ecl_mu_plus_sd']); V['D10_M1_HP'] = f2(dr['Model 1']['corr_hp'])
V['D10_M1B'] = f2(dr['Model 1b (printed)']['corr_ecl_mu_plus_sd']); V['D10_M1B_HP'] = f2(dr['Model 1b (printed)']['corr_hp'])
V['D10_M2'] = f2(dr['Model 2']['corr_ecl_mu_plus_sd']); V['D10_M2_HP'] = f2(dr['Model 2']['corr_hp'])
V['D10_M3'] = f2(dr['Model 3']['corr_ecl_mu_plus_sd']); V['D10_M3_HP'] = f2(dr['Model 3']['corr_hp'])
g10 = dt_['mc']['Random walk + genuine cycle']; rw10 = dt_['mc']['Random walk']
V['D10_LEVEL'] = f2(g10['corr_level']); V['D10_INCR'] = f2(g10['corr_incr']); V['D10_SDR'] = f2(g10['sd_ratio'])
V['D10_SD_CYC'] = f1(g10['sd']); V['D10_SD_RW'] = f1(rw10['sd'])
pl10 = dt_['placebo']
V['D10_SP_RATIO'] = pct0(pl10['SP500']['ratio']); V['D10_GDP_RATIO'] = pct0(pl10['US_GDP']['ratio'])
V['D10_IP_RATIO'] = pct0(pl10['US_INDPRO']['ratio']); V['D10_UN_RATIO'] = pct0(pl10['US_UNRATE']['ratio'])

# Table 3 rows
def row(lab, r, ann=False, pc=True, unit=1):
    fm = (lambda x: f'{x:.2f}') if unit == 'pp' else f1
    cells = [lab, str(r['n']), fm(r['filters_real']['HP']['sd']), fm(r['filters_shuffled']['HP']['sd_median']),
             fm(r['filters_real']['Hamilton']['sd']), fm(r['filters_shuffled']['Hamilton']['sd_median']),
             f2(r['boot_p_osc'])]
    if pc and 'pre_covid' in r:
        cells += [f2(r['pre_covid']['boot_p_osc']), f'{r["pre_covid"]["period_osc"]:.1f}']
    else:
        cells += ['--', '--']
    cells.append(f'{100 * r["struct_false_alarm_shuffled_osc"]:.1f}\\%')
    return ' & '.join(cells) + r' \\'

rows = [row('Real GDP, quarterly, 1947--2026', ms['US_GDP']),
        row('Industrial production, monthly, 1948--2026', ms['US_INDPRO']),
        row('Industrial production, monthly, 1919--2026', ms['US_INDPRO_1919']),
        row('Unemployment rate (pp), monthly, 1948--2026', ms['US_UNRATE'], unit='pp'),
        row('Real GDP, annual, 1947--2025', ua, pc=False)]
V['MACRO_ROWS'] = '\n'.join(rows)

# ---- split tables for the restructured paper
def _lab(key):
    return {'US_GDP': 'Real GDP, quarterly, 1947--2026', 'US_INDPRO': 'Industrial production, monthly, 1948--2026',
            'US_INDPRO_1919': 'Industrial production, monthly, 1919--2026', 'US_UNRATE': 'Unemployment rate (pp), monthly, 1948--2026',
            'ANN': 'Real GDP, annual, 1947--2025'}[key]
frows, srows = [], []
for key in ('US_GDP', 'US_INDPRO', 'US_INDPRO_1919', 'US_UNRATE', 'ANN'):
    r = ua if key == 'ANN' else ms[key]
    fm = (lambda x: f'{x:.2f}') if key == 'US_UNRATE' else f1
    ucr = uc['placebo'].get(key, None)
    cl = pct0(ucr['Clark']['ratio']) if ucr else '--'
    hv_ = pct0(ucr['Harvey']['ratio']) if ucr else '--'
    frows.append(' & '.join([_lab(key), str(r['n']), fm(r['filters_real']['HP']['sd']), fm(r['filters_shuffled']['HP']['sd_median']),
                             fm(r['filters_real']['Hamilton']['sd']), fm(r['filters_shuffled']['Hamilton']['sd_median']),
                             pct0(ratio(r, 'BK')), pct0(ratio(r, 'CF')), cl, hv_]) + r' \\')
    hk = {'US_GDP': 'US_GDP', 'US_INDPRO': 'US_INDPRO', 'US_UNRATE': 'US_UNRATE', 'ANN': 'US_GDP_ANNUAL'}.get(key)
    hp_dec = f2(het[hk]['decade_perm_p']) if hk else '--'
    hp_vol = f2(het[hk]['volpath_perm_p']) if hk else '--'
    pc19 = (f2(r['pre_covid']['boot_p_osc']), f"{r['pre_covid']['period_osc']:.1f}") if (key != 'ANN' and 'pre_covid' in r) else ('--', '--')
    srows.append(' & '.join([_lab(key), f2(r['boot_p_osc']), pc19[0], pc19[1], f"{100 * r['struct_false_alarm_shuffled_osc']:.1f}\\%",
                             hp_dec, hp_vol]) + r' \\')
V['MACRO_FILT_ROWS'] = '\n'.join(frows)
V['MACRO_ST_ROWS'] = '\n'.join(srows)
hf, hs = [], []
for key, lab in (('SP500', 'S\\&P 500, quarterly'), ('US_GDP', 'Real GDP, quarterly'), ('US_INDPRO', 'Industrial production, monthly'),
                 ('US_UNRATE', 'Unemployment rate, monthly'), ('US_GDP_ANNUAL', 'Real GDP, annual')):
    h = het[key]
    hf.append(' & '.join([lab] + [pct0(h[v][m]) for m in ('HP', 'BK', 'CF', 'Hamilton') for v in ('decade', 'volpath')]) + r' \\')
    hs.append(' & '.join([lab, f"{pct0(h['decade_struct'])}\\%", f"{pct0(h['volpath_struct'])}\\%", f2(h['decade_perm_p']), f2(h['volpath_perm_p'])]) + r' \\')
V['HET_FILT_ROWS'] = '\n'.join(hf)
V['HET_ST_ROWS'] = '\n'.join(hs)

# ---- all-model placebo tables (Placebo 1 i.i.d., Placebo 1 volatility path, Placebo 2)
d10p = json.load(open(R / 'results_paperV/dias2010_tests.json'))['placebo']
ucp = uc['placebo']
mac_keys = [('US_GDP', ms.get('US_GDP')), ('US_INDPRO', ms.get('US_INDPRO')), ('US_INDPRO_1919', ms.get('US_INDPRO_1919')),
            ('US_UNRATE', ms.get('US_UNRATE')), ('US_GDP_ANNUAL', ua)]
methods = [('HP', 'HP ($\\lambda$ as in the text)'), ('BK', 'Baxter--King'), ('CF', 'Christiano--Fitzgerald'), ('Hamilton', 'Hamilton'),
           ('Clark', 'Clark (1987)'), ('Harvey', 'Harvey (1989)'), ('D10', 'Dias and Dias (2010)')]
def share_iid(meth, key, r):
    if meth in ('HP', 'BK', 'CF', 'Hamilton'):
        return ratio(r, meth)
    if meth in ('Clark', 'Harvey'):
        return ucp[key][meth]['ratio']
    return d10p[key]['ratio']
def share_het(meth, key, v):
    hk = key
    if meth in ('HP', 'BK', 'CF', 'Hamilton'):
        return het[hk][v][meth]
    if meth in ('Clark', 'Harvey'):
        return ucp[key][meth][f'{v}_ratio']
    return d10p[key][f'{v}_ratio']
p1 = []
for meth, lab in methods:
    p1.append(' & '.join([lab] + [pct0(share_iid(meth, k, r)) for k, r in mac_keys]) + r' \\')
V['P1_ROWS'] = '\n'.join(p1)
p1v = []
for meth, lab in methods:
    cells = [lab]
    for k in ('US_GDP', 'US_INDPRO', 'US_UNRATE', 'US_GDP_ANNUAL'):
        cells += [pct0(share_het(meth, k, 'decade')), pct0(share_het(meth, k, 'volpath'))]
    p1v.append(' & '.join(cells) + r' \\')
V['P1V_ROWS'] = '\n'.join(p1v)
spp = fs['placebo_sp500_quarterly']
p2 = []
for meth, lab in methods:
    if meth in ('HP', 'BK', 'CF', 'Hamilton'):
        real, sh, per = spp['real'][meth]['sd'] * 100, spp['shuffled'][meth]['sd_median'] * 100, f"{spp['real'][meth]['period']:.1f}"
    elif meth in ('Clark', 'Harvey'):
        real, sh = ucp['SP500'][meth]['real_sd'], ucp['SP500'][meth]['shuffled_sd_median']
        per = 'real roots' if meth == 'Clark' else f"{ucp['SP500'][meth]['real_period'] / 4:.1f}"
    else:
        real, sh, per = d10p['SP500']['real_sd'], d10p['SP500']['shuffled_sd_median'], '--'
    p2.append(' & '.join([lab, f'{real:.1f}', f'{sh:.1f}', pct0(sh / real), pct0(share_het(meth, 'SP500', 'decade')),
                          pct0(share_het(meth, 'SP500', 'volpath')), per]) + r' \\')
V['P2_ROWS'] = '\n'.join(p2)
for meth, tag in (('Clark', 'CL'), ('Harvey', 'HA')):
    V[f'UCV_{tag}_GDP_VOL'] = pct0(ucp['US_GDP'][meth]['volpath_ratio']); V[f'UCV_{tag}_AN'] = pct0(ucp['US_GDP_ANNUAL'][meth]['ratio'])
    V[f'UCV_{tag}_IP19'] = pct0(ucp['US_INDPRO_1919'][meth]['ratio'])
    V[f'UCV_{tag}_SP_DEC'] = pct0(ucp['SP500'][meth]['decade_ratio']); V[f'UCV_{tag}_SP_VOL'] = pct0(ucp['SP500'][meth]['volpath_ratio'])
    V[f'UCV_{tag}_SP_RATIO'] = pct0(ucp['SP500'][meth]['ratio'])
    mons = [ucp[k][meth][v] for k in ('US_INDPRO', 'US_UNRATE') for v in ('ratio', 'decade_ratio', 'volpath_ratio')]
    V[f'UCV_{tag}_MON_MAX'] = pct0(max(mons))
d10all = [d10p[k][x] for k in d10p for x in ('ratio', 'decade_ratio', 'volpath_ratio') if x in d10p[k]]
V['D10_ALL_MIN'] = pct0(min(d10all)); V['D10_ALL_MAX'] = pct0(max(d10all))
V['D10_SP_REAL'] = f"{d10p['SP500']['real_sd']:.1f}"; V['D10_SP_SH'] = f"{d10p['SP500']['shuffled_sd_median']:.1f}"

# ---- open cases 3, 4, 5
sst = json.load(open(R / 'results_paperV/step_structural.json'))['summary']
V['ST_STEP_TREND'] = f"{sst['trend_rt_at_shock']:.1f}"; V['ST_STEP_CYC'] = f"{sst['cycle_rt_at_shock']:.1f}"
V['ST_STEP_MAX'] = f"{sst['max_abs_cycle_rt']:.1f}"; V['ST_STEP_BAND'] = f"{1.96 * sst['band_sd_rt_steady']:.1f}"
V['ST_STEP_TREND_SHARE'] = pct0(sst['trend_rt_at_shock'] / (100 * np.log(1.05)))
rb = json.load(open(R / 'results_paperV/robust_summary.json'))
rrows = []
for m, lab in (('HP400', 'HP, $\\lambda=400$'), ('HP1600', 'HP, $\\lambda=1600$'), ('HP6400', 'HP, $\\lambda=6400$'),
               ('HP1600_onesided', 'HP, $\\lambda=1600$, one-sided'), ('Hamilton_h4', 'Hamilton, $h=4$'),
               ('Hamilton_h8', 'Hamilton, $h=8$'), ('Hamilton_h12', 'Hamilton, $h=12$'),
               ('Ours_realtime', 'Our model, real time (test first)'), ('Ours_smoother', 'Our model, two-sided (test first)')):
    rw_ = rb['RW'].get(m, {})
    cells = [lab, f1(rw_['sd']) if 'sd' in rw_ else '--', f"{rw_['period']:.1f}" if 'period' in rw_ else '--']
    for d in ('C01', 'C05', 'SHARED'):
        b = rb[d].get(m, {})
        cells += [f2(b['corr_level']) if 'corr_level' in b else '--', f2(b['corr_incr']) if 'corr_incr' in b else '--']
    rrows.append(' & '.join(cells) + r' \\')
rrows.append(r'\midrule')
rrows.append(' & '.join(['Our test: share of samples with a cycle found', pct0(rb['RW']['Ours_detect']['rate']) + r'\%', '',
                         pct0(rb['C01']['Ours_detect']['rate']) + r'\%', '', pct0(rb['C05']['Ours_detect']['rate']) + r'\%', '',
                         pct0(rb['SHARED']['Ours_detect']['rate']) + r'\%', '']) + r' \\')
V['ROB_ROWS'] = '\n'.join(rrows)
V['ROB_HP_RW_PMIN'] = f"{rb['RW']['HP400']['period']:.1f}"; V['ROB_HP_RW_PMAX'] = f"{rb['RW']['HP6400']['period']:.1f}"
V['ROB_HAM_RW_PMIN'] = f"{rb['RW']['Hamilton_h4']['period']:.1f}"; V['ROB_HAM_RW_PMAX'] = f"{rb['RW']['Hamilton_h12']['period']:.1f}"
V['ROB_OS_LEVEL'] = f2(rb['C01']['HP1600_onesided']['corr_level']); V['ROB_OS_INCR'] = f2(rb['C01']['HP1600_onesided']['corr_incr'])
V['ROB_C05_DET'] = pct0(rb['C05']['Ours_detect']['rate']); V['ROB_C05_OURS_L'] = f2(rb['C05']['Ours_smoother']['corr_level'])
V['ROB_C05_OURS_I'] = f2(rb['C05']['Ours_smoother']['corr_incr']); V['ROB_C05_HP_L'] = f2(rb['C05']['HP1600']['corr_level'])
V['ROB_C05_HP_I'] = f2(rb['C05']['HP1600']['corr_incr'])
V['ROB_SH_DET'] = pct0(rb['SHARED']['Ours_detect']['rate'])
V['ROB_SH_NT_L'] = f2(rb['SHARED']['Ours_smoother_notest']['corr_level']); V['ROB_SH_NT_I'] = f2(rb['SHARED']['Ours_smoother_notest']['corr_incr'])
V['ROB_SH_HP_L'] = f2(rb['SHARED']['HP1600']['corr_level']); V['ROB_SH_HP_I'] = f2(rb['SHARED']['HP1600']['corr_incr'])
V['ROB_SH_NT_SDR'] = f2(rb['SHARED']['Ours_smoother_notest']['sd_ratio'])
V['ROB_RW_DET'] = pct0(rb['RW']['Ours_detect']['rate'])
pj = json.load(open(R / 'results_paperV/pandemic_jumps.json'))
prows = []
for key, lab in (('US_GDP', 'Real GDP, quarterly'), ('US_INDPRO', 'Industrial production, monthly'), ('US_UNRATE', 'Unemployment rate, monthly')):
    d = pj[key]
    J = f"{100 * d['J']:.1f}\\%" if d['log'] else f"{d['J']:.1f} pp"
    perm = f"{100 * (1 - d['phi']) * d['J']:.1f}\\%" if d['log'] else f"{(1 - d['phi']) * d['J']:.1f} pp"
    prows.append(' & '.join([lab, J, f2(d['phi']), perm, f"{12 * d['half_life_years']:.1f}", f2(ms[key]['boot_p_osc']),
                             f2(d['adjusted_boot_p_osc']), f"{d['adjusted_period_osc']:.1f}"]) + r' \\')
V['PAN_ROWS'] = '\n'.join(prows)
V['PAN_PHI_MIN'] = pct0(min(pj[k]['phi'] for k in pj)); V['PAN_PHI_MAX'] = pct0(max(pj[k]['phi'] for k in pj))
V['PAN_P_MAX'] = f2(max(pj[k]['adjusted_boot_p_osc'] for k in pj))
V['PAN_PER_GDP'] = f"{pj['US_GDP']['adjusted_period_osc']:.1f}"; V['PAN_PER_IP'] = f"{pj['US_INDPRO']['adjusted_period_osc']:.1f}"
V['PAN_PER_UN'] = f"{pj['US_UNRATE']['adjusted_period_osc']:.1f}"

out = R / 'paper/paperV'
out.mkdir(parents=True, exist_ok=True)
for tpl, dst in (('template_paperV.tex', 'Giorno_PaperV_True_Cycles.tex'), ('template_paperV_OA.tex', 'Giorno_PaperV_Online_Appendix.tex')):
    if not (R / 'paper' / tpl).exists():
        continue
    t = open(R / 'paper' / tpl).read()
    for k, v in V.items():
        t = t.replace(f'@@{k}@@', v)
    assert '@@' not in t, (tpl, [l for l in t.splitlines() if '@@' in l][:5])
    (out / dst).write_text(t)
for f in ('results_paperV/fig_placebo_ratio.pdf', 'results_paperV/fig_step_response.pdf', 'results_paperV/fig_filter_periods.pdf',
          'results_macro/fig_macro_cycles_ours.pdf'):
    shutil.copy(R / f, out)
json.dump(V, open(out / 'filled_values.json', 'w'), indent=1)
print('ok', len(V))
