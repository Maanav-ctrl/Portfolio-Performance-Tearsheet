"""Data loading for the portfolio tearsheet.

This file is plumbing, not an exercise. It hands your functions clean, aligned
tables in one of two ways:

    load_offline()                       the bundled 2020-2024 IWM/SPY CSV
    load_live(tickers, start, end)       prices from yfinance, factors from
                                         Kenneth French's Data Library

Both return a MarketData object with the same shape:

    prices    DataFrame, dates as index, one column per ticker, adjusted closes
    rf        Series, daily risk-free return in decimals (0.0001 = 0.01%)
    factors3  DataFrame, Fama-French 3 factors in decimals: Mkt-RF, SMB, HML
    factors5  DataFrame, Fama-French 5 factors in decimals: + RMW, CMA
    reference DataFrame of check balances (offline only, else None)
    note      text to show the user, e.g. when factor data ends early
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
# The sample CSV lives one folder up; a copy next to this file (e.g. in a hosted
# copy of the tearsheet) takes priority.
OFFLINE_CSV = next((p for p in (HERE / "portfolio_inputs.csv", HERE.parent / "portfolio_inputs.csv")
                    if p.exists()), HERE.parent / "portfolio_inputs.csv")

FF3_COLS = ["Mkt-RF", "SMB", "HML"]
FF5_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FF3 = FRENCH_BASE + "F-F_Research_Data_Factors_daily_CSV.zip"
FRENCH_FF5 = FRENCH_BASE + "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"

MIN_OBSERVATIONS = 60


class DataError(ValueError):
    """Raised with a message meant to be shown to the user as-is."""


@dataclass
class MarketData:
    prices: pd.DataFrame
    rf: pd.Series
    factors3: pd.DataFrame
    factors5: pd.DataFrame
    reference: pd.DataFrame | None
    source: str
    note: str = ""


# ---------------------------------------------------------------- offline ---

def load_offline(start: str | date | None = None,
                 end: str | date | None = None) -> MarketData:
    """Load the bundled IWM/SPY + Fama-French CSV, optionally sliced to dates."""
    raw = pd.read_csv(OFFLINE_CSV, index_col="date", parse_dates=["date"]).sort_index()
    raw = raw.loc[start:end]
    if len(raw) < MIN_OBSERVATIONS:
        raise DataError(f"Only {len(raw)} trading days in that range; need at least "
                        f"{MIN_OBSERVATIONS}. The offline data covers 2020-01-02 to 2024-12-31.")

    prices = raw[["IWM", "SPY"]].copy()
    factors3 = raw[[f"ff3_{c}" for c in FF3_COLS]].div(100)
    factors3.columns = FF3_COLS
    factors5 = raw[[f"ff5_{c}" for c in FF5_COLS]].div(100)
    factors5.columns = FF5_COLS
    rf = raw["ff3_RF"].div(100).rename("RF")

    reference = raw[["check_portfolio", "check_benchmark"]].copy()
    reference.columns = ["Portfolio", "SPY"]

    return MarketData(prices, rf, factors3, factors5, reference, source="offline")


# ------------------------------------------------------------------- live ---

def _parse_french_zip(content: bytes, wanted: list[str]) -> pd.DataFrame:
    """Read one of Ken French's daily CSV zips into a decimal DataFrame."""
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")

    header, rows = None, []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if header is None and "Mkt-RF" in parts:
            header = parts
        elif header is not None and re.fullmatch(r"\d{8}", parts[0] or ""):
            rows.append(parts)
        elif header is not None and rows and not parts[0]:
            break                                   # end of the daily table
    if header is None or not rows:
        raise DataError("Couldn't read the Fama-French file; its format may have changed.")

    df = pd.DataFrame(rows, columns=["date"] + header[1:])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float).div(100)   # published in percent
    return df[wanted + ["RF"]]


def _download_french() -> tuple[pd.DataFrame, pd.DataFrame]:
    import requests
    out = []
    for url, cols in ((FRENCH_FF3, FF3_COLS), (FRENCH_FF5, FF5_COLS)):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
        except Exception as exc:  # network, 404, timeout
            raise DataError(f"Couldn't download Fama-French data ({exc}). "
                            "Try offline mode.") from exc
        out.append(_parse_french_zip(resp.content, cols))
    return out[0], out[1]


def _download_prices(tickers: list[str], start, end) -> pd.DataFrame:
    import yfinance as yf
    end_exclusive = pd.Timestamp(end) + timedelta(days=1)     # yfinance's end is exclusive
    raw = yf.download(tickers, start=pd.Timestamp(start), end=end_exclusive,
                      auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise DataError("No price data came back. Check the tickers and dates.")
    closes = raw["Close"]
    if isinstance(closes, pd.Series):                         # one ticker, old yfinance
        closes = closes.to_frame(tickers[0])
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None).normalize()
    missing = [t for t in tickers if t not in closes.columns or closes[t].isna().all()]
    if missing:
        raise DataError(f"No price data for: {', '.join(missing)}. Check the ticker symbols.")
    return closes[tickers]


def load_live(tickers: list[str], start, end) -> MarketData:
    """Download adjusted closes and Fama-French factors, aligned to common dates."""
    tickers = clean_tickers(tickers)
    raw_prices = _download_prices(tickers, start, end)
    prices = raw_prices.dropna()
    ff3, ff5 = _download_french()

    notes = []
    # A ticker that started trading after the requested start date shortens everything
    first = raw_prices.apply(pd.Series.first_valid_index)
    late = first[first > pd.Timestamp(start) + timedelta(days=7)].sort_values()
    if len(late):
        listed = ", ".join(f"{t} ({d:%d %b %Y})" for t, d in late.items())
        notes.append(f"Price history starts later than the chosen start date for {listed}, "
                     f"so the analysis starts on {late.iloc[-1]:%d %b %Y}.")
    common = prices.index.intersection(ff3.index).intersection(ff5.index)
    if len(common) and common[-1] < prices.index[-1]:
        notes.append(f"Fama-French data is only published up to {common[-1]:%Y-%m-%d}, "
                     f"so the analysis ends on that date.")
    note = " ".join(notes)
    prices = prices.loc[common]
    if len(prices) < MIN_OBSERVATIONS:
        raise DataError(f"Only {len(prices)} trading days with both prices and factor data; "
                        f"need at least {MIN_OBSERVATIONS}. Widen the date range.")

    return MarketData(
        prices=prices,
        rf=ff3.loc[common, "RF"].rename("RF"),
        factors3=ff3.loc[common, FF3_COLS],
        factors5=ff5.loc[common, FF5_COLS],
        reference=None,
        source="live",
        note=note,
    )


# ------------------------------------------------------------- validation ---

def clean_tickers(tickers) -> list[str]:
    out = []
    for t in tickers:
        t = str(t).strip().upper()
        if t and t not in out:
            out.append(t)
    if not out:
        raise DataError("Enter at least one ticker.")
    return out


def make_weights(tickers, percents) -> pd.Series:
    """Turn ticker/percentage pairs into a weights Series that totals 1."""
    pairs = {}
    for t, p in zip(tickers, percents):
        t = str(t).strip().upper()
        if not t:
            continue
        try:
            p = float(p)
        except (TypeError, ValueError):
            raise DataError(f"The weight for {t} isn't a number.")
        if p < 0:
            raise DataError(f"The weight for {t} is negative. Short positions aren't supported.")
        pairs[t] = pairs.get(t, 0.0) + p
    if not pairs:
        raise DataError("Enter at least one ticker with a weight.")
    total = sum(pairs.values())
    if abs(total - 100) > 1e-6:
        raise DataError(f"Weights add up to {total:g}%. They need to total 100%.")
    return pd.Series(pairs, name="weight") / 100
