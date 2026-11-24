[README.md](https://github.com/user-attachments/files/35380884/README.md)
# A New Methodology for True Cycles: Why We Should Never Use the HP, Hamilton or Any Other Filter

**J. Giorno** (Maringá State University, UEM, and PhDRisk Ltda) and **Maria Helena Parolin Ambrosio Giorno**

Replication repository and online appendix for Paper V. Every number in the paper and in the online appendix comes from the scripts and data in this repository.

## Contents

| Folder | What it holds |
|---|---|
| `paper/paperV/` | Paper (`Giorno_PaperV_True_Cycles.tex/.pdf`), online appendix (`Giorno_PaperV_Online_Appendix.tex/.pdf`) and figures |
| `paper/` | Templates with placeholders and `fill_paperV.py`, which fills every number from the results files |
| `code/` | All Python scripts |
| `data_macro/` | US series from FRED: real GDP (GDPC1, quarterly and annual), industrial production (INDPRO), unemployment rate (UNRATE). The folder also keeps the Brazilian series read by the shared scripts (used in the companion paper, not in Paper V) |
| `data/us/` | S&P 500 daily closing values from 1928 (`GSPC.csv`) |
| `results_paperV/`, `results_macro/`, `results_filters/` | Results files (JSON/CSV) and figures |

## The two placebo tests

1. **Placebo 1, the shuffle.** Apply a method to the real series and to at least 100 copies with the growth rates shuffled: at random, within decades, and with the volatility path kept. Report the share of the cycle that the shuffled copies reproduce.
2. **Placebo 2, no free lunch.** Apply the method to a long stock index (the S&P 500 since 1928). Its true cycle is zero, so any cycle reported there is false.

Add a planted, damped cycle of known period to check that the method finds a cycle when one exists, and report how often the method says "no cycle" in random walks.

## How to reproduce

Python 3.10+ with the packages in `requirements.txt`. Run every command from the repository root.

```bash
pip install -r requirements.txt
export PYTHONPATH=code

# Mechanical filters: simulations and S&P 500 placebo (Table 1, Table 5, Table 8 panel A)
python code/filters.py --prices data/us/GSPC.csv --out results_filters

# Recovery of a known cycle and the permanent shock (Table 2, Table 8 panel B, Figure 1)
python code/paperV_recovery.py --out results_paperV --reps 200
python code/paperV_step_structural.py

# US macroeconomic placebo and our test (Tables 3 and 9); annual GDP; power of the annual test
python code/macro_controls.py --data data_macro --out results_macro
python code/annual_controls.py --data data_macro
python code/annual_power.py --data data_macro

# Clark (1987) and Harvey (1989): simulations, placebo, volatility-path shuffles, AR(2) table (Tables 2, 3, 5, 6)
python code/paperV_uc.py --part mc --reps 100
python code/paperV_uc.py --part placebo --shuffles 100 --series SP500,US_GDP,US_INDPRO,US_INDPRO_1919,US_UNRATE,US_GDP_ANNUAL
python code/paperV_uc.py --part hetero --shuffles 100 --series SP500,US_GDP,US_INDPRO,US_UNRATE,US_GDP_ANNUAL
python code/paperV_uc.py --part summary
python code/paperV_uc.py --part clark

# Harvey with a bootstrap test; Clark with correlated shocks (Table 7; online appendix OA4)
python code/paperV_uc_tests.py --part harvey --boot 99
python code/paperV_uc_tests.py --part harvey --boot 99 --series US_GDP,US_INDPRO,US_UNRATE --end 2019-12-31
python code/paperV_uc_tests.py --part mnz
python code/paperV_uc_tests.py --part summary

# Shuffles that keep the volatility path (Table 4; online appendix OA3)
python code/paperV_hetero.py --series SP500,US_GDP,US_INDPRO,US_UNRATE,US_GDP_ANNUAL --shuffles 100
python code/paperV_hetero.py --summary

# Dias and Dias (2010) estimator: replication and tests (online appendix OA5)
python code/dias2010.py --part replicate --reps 1000
python code/dias2010.py --part tests --reps 200

# Robustness of the simulations (online appendix OA1) and the pandemic as jumps (OA2)
python code/paperV_robust.py --reps 100
python code/paperV_pandemic.py --boot 99

# Figures and the filled paper
python code/macro_figure.py --data data_macro --out results_macro --names US_GDP,US_INDPRO,US_UNRATE --tag ours --ours
python code/paperV_figures.py
python paper/fill_paperV.py
```

Random seeds are fixed in each script. Some steps take several minutes on two cores.

## Notes

- The Clark and Harvey models start the trend with an exact diffuse initialization and the cycle with its stationary distribution (`proper_init` in `code/paperV_uc.py`). The approximate diffuse default of common software creates a false decaying wave at the start of the S&P 500 sample (online appendix OA8).
- The 2010 estimator is rebuilt from its published description (Dias and Dias, 2010, *Brazilian Review of Econometrics* 30(1)), because the original code is no longer available.

## Data sources and terms

- FRED, Federal Reserve Bank of St. Louis: GDPC1, INDPRO, UNRATE (US government data).
- S&P 500 daily closing values: [source and terms of use to be confirmed before making the repository public].

## Citation and license

[To be added by the authors.]
