#!/usr/bin/env python3
"""
Download the macro series for Papers VI and VII and save them as CSV files
in the format the pipeline reads (columns: Date, Close).

Brazil : Banco Central do Brasil SGS (python-bcb, with a direct-API fallback)
USA    : FRED (optional; public CSV download, no API key needed)

Install:  pip install python-bcb pandas requests
Run:      python get_macro_series.py            # Brazil + USA
          python get_macro_series.py --no-fred  # Brazil only
Output:   folder macro_data/  (one CSV per series + a combined file + a log)
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# 1. BCB SGS series: add or replace codes here.
#    sa = seasonally adjusted (com ajuste sazonal); nsa = not adjusted.
#    IBC-Br codes confirmed on dadosabertos.bcb.gov.br (24363 nsa, 24364 sa).
#    Fill in your industrial-production and any other codes below.
# ---------------------------------------------------------------------------
BCB_SERIES = {
    "IBCBR_nsa": 24363,   # IBC-Br, sem ajuste sazonal (monthly, from 2003)
    "IBCBR_sa": 24364,    # IBC-Br, com ajuste sazonal (monthly, from 2003)
    # "PIM_nsa": 00000,   # <- your industrial production code (not adjusted)
    # "PIM_sa":  00000,   # <- your industrial production code (adjusted)
}

# ---------------------------------------------------------------------------
# 2. FRED series (USA).  Seasonally adjusted versions are FRED's defaults.
# ---------------------------------------------------------------------------
FRED_SERIES = {
    "US_GDP_real_q": "GDPC1",      # real GDP, quarterly, SA annual rate
    "US_INDPRO_sa": "INDPRO",      # industrial production, monthly, SA
    "US_INDPRO_nsa": "IPB50001N",  # industrial production, monthly, NSA
    "US_UNRATE_sa": "UNRATE",      # unemployment rate, monthly, SA
    "US_UNRATE_nsa": "UNRATENSA",  # unemployment rate, monthly, NSA
}

START = "1940-01-01"   # earlier than any series; each starts at its own first date
OUT = Path("macro_data")


# ---------------------------------------------------------------------------
def bcb_direct(code: int, start: str, end: str) -> pd.DataFrame:
    """Fallback: BCB open-data API, in 10-year windows (the API limits long requests)."""
    frames = []
    s = pd.Timestamp(start)
    e_final = pd.Timestamp(end)
    while s <= e_final:
        e = min(s + pd.DateOffset(years=10) - pd.Timedelta(days=1), e_final)
        url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
               f"?formato=json&dataInicial={s:%d/%m/%Y}&dataFinal={e:%d/%m/%Y}")
        r = requests.get(url, timeout=60)
        if r.status_code == 200 and r.text.strip().startswith("["):
            d = pd.DataFrame(r.json())
            if len(d):
                frames.append(d)
        s = e + pd.Timedelta(days=1)
        time.sleep(0.5)
    if not frames:
        raise RuntimeError(f"no data returned for SGS {code}")
    d = pd.concat(frames, ignore_index=True)
    d["Date"] = pd.to_datetime(d["data"], format="%d/%m/%Y")
    d["Close"] = pd.to_numeric(d["valor"].astype(str).str.replace(",", "."), errors="coerce")
    return d[["Date", "Close"]].dropna().drop_duplicates("Date").sort_values("Date")


def get_bcb(name: str, code: int, start: str, end: str) -> pd.DataFrame:
    """Try python-bcb first (10-year chunks), then the direct API."""
    try:
        from bcb import sgs
        frames = []
        s = pd.Timestamp(start)
        e_final = pd.Timestamp(end)
        while s <= e_final:
            e = min(s + pd.DateOffset(years=10) - pd.Timedelta(days=1), e_final)
            try:
                d = sgs.get({name: code}, start=s.strftime("%Y-%m-%d"), end=e.strftime("%Y-%m-%d"))
                if d is not None and len(d):
                    frames.append(d)
            except Exception:
                pass  # windows before the series starts return errors; skip them
            s = e + pd.Timedelta(days=1)
        if not frames:
            raise RuntimeError("python-bcb returned nothing")
        d = pd.concat(frames).sort_index()
        d = d[~d.index.duplicated()]
        return pd.DataFrame({"Date": pd.to_datetime(d.index), "Close": d[name].astype(float).values})
    except Exception as exc:
        print(f"  python-bcb failed for {name} ({exc}); trying the direct API")
        return bcb_direct(code, start, end)


def get_fred(series_id: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    d.columns = ["Date", "Close"]
    d["Date"] = pd.to_datetime(d["Date"])
    d["Close"] = pd.to_numeric(d["Close"], errors="coerce")   # FRED marks missing values with "."
    return d.dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fred", action="store_true", help="skip the US series")
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log, wide = [], []

    jobs = [("BCB", n, c) for n, c in BCB_SERIES.items()]
    if not a.no_fred:
        jobs += [("FRED", n, c) for n, c in FRED_SERIES.items()]

    for src, name, code in jobs:
        print(f"{src} {name} ({code}) ...")
        try:
            d = get_bcb(name, code, a.start, a.end) if src == "BCB" else get_fred(code)
            d.to_csv(OUT / f"{name}.csv", index=False)
            wide.append(d.set_index("Date")["Close"].rename(name))
            log.append(dict(source=src, name=name, code=code, obs=len(d),
                            first=d["Date"].min().date(), last=d["Date"].max().date()))
            print(f"  {len(d)} obs, {d['Date'].min().date()} to {d['Date'].max().date()}")
        except Exception as exc:
            log.append(dict(source=src, name=name, code=code, obs=0, first=None, last=None, error=str(exc)))
            print(f"  FAILED: {exc}")

    if wide:
        pd.concat(wide, axis=1).sort_index().to_csv(OUT / "all_series_wide.csv")
    pd.DataFrame(log).to_csv(OUT / "download_log.csv", index=False)
    print(f"\nSaved to {OUT.resolve()}  (see download_log.csv)")


if __name__ == "__main__":
    main()
