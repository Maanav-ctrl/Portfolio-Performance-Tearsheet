"""Checks for each section of workbook.ipynb.

Call from the last cell of a section:

    run_checks(1, globals())

`globals()` hands over everything defined in the notebook, so the checker can
find your functions by name. Each check prints PASS, FAIL (with what it
expected and what it got), or NOT WRITTEN YET.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import load_offline


class CheckFailed(AssertionError):
    """A check found a wrong answer. The message says what was expected."""


# ------------------------------------------------------------------ helpers ---

def _fn(ns: dict, name: str):
    fn = ns.get(name)
    if fn is None or not callable(fn):
        raise CheckFailed(f"No function called `{name}` found. Run its cell first, "
                          f"and check the spelling matches exactly.")
    return fn


def _num(x) -> str:
    return "NaN" if pd.isna(x) else f"{x:.10g}"


def _same_type(got, expected, what: str) -> None:
    if not isinstance(got, type(expected)):
        raise CheckFailed(f"{what}: expected a {type(expected).__name__}, "
                          f"got a {type(got).__name__}.")


def _same_index(got, expected, what: str) -> None:
    if len(got) != len(expected):
        extra = ""
        if len(got) == len(expected) + 1 and pd.isna(_first_value(got)):
            extra = (" Your first row is NaN: the first date has no previous price, "
                     "so it has no return. Remove that row.")
        elif len(got) == len(expected) - 1 and len(got) and got.index[0] == expected.index[1]:
            extra = (f" Your result starts on {got.index[0]:%Y-%m-%d}, but it should start on "
                     f"{expected.index[0]:%Y-%m-%d}, the first date, with the starting capital.")
        raise CheckFailed(f"{what}: expected {len(expected)} rows, got {len(got)}.{extra}")
    if not got.index.equals(expected.index):
        g, e = got.index[0], expected.index[0]
        raise CheckFailed(f"{what}: the dates don't match. Expected the first date to be "
                          f"{e:%Y-%m-%d}, got {g:%Y-%m-%d}." if g != e else
                          f"{what}: the dates don't match the expected dates.")


def _first_value(obj):
    return obj.iloc[0, 0] if isinstance(obj, pd.DataFrame) else obj.iloc[0]


def assert_close(got, expected, what: str, tol: float = 1e-9) -> None:
    """Compare two Series or two DataFrames: type, dates, columns, then values."""
    _same_type(got, expected, what)
    _same_index(got, expected, what)
    if isinstance(expected, pd.DataFrame):
        if list(got.columns) != list(expected.columns):
            raise CheckFailed(f"{what}: expected columns {list(expected.columns)}, "
                              f"got {list(got.columns)}.")
        pairs = [(c, got[c], expected[c]) for c in expected.columns]
    else:
        pairs = [(None, got, expected)]
    for col, g, e in pairs:
        for date, gv, ev in zip(e.index, g.to_numpy(), e.to_numpy()):
            bad = (pd.isna(gv) != pd.isna(ev)) or (not pd.isna(ev) and abs(gv - ev) > tol)
            if bad:
                where = f"{col} on {date:%Y-%m-%d}" if col else f"{date:%Y-%m-%d}"
                raise CheckFailed(f"{what}: wrong value for {where}. "
                                  f"Expected {_num(ev)}, got {_num(gv)}.")


def assert_unchanged(before, after, fn_name: str) -> None:
    if not before.equals(after):
        raise CheckFailed(f"`{fn_name}` changed the table it was given. Work on new "
                          f"objects (results of calculations) instead of adding columns "
                          f"to, or overwriting, the input.")


def _dates(*days: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(days)), name="date")


# -------------------------------------------------------------- Section 1 ---

def _s1_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {"fund": [100.0, 110.0, 99.0, 99.0], "benchmark": [50.0, 51.0, 50.0, 52.0]},
        index=_dates("2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10"),
    )


def s1_hand_example(ns):
    got = _fn(ns, "simple_returns")(_s1_prices())
    expected = pd.DataFrame(
        {"fund": [0.10, -0.10, 0.0], "benchmark": [0.02, 50 / 51 - 1, 0.04]},
        index=_dates("2025-03-06", "2025-03-07", "2025-03-10"),
    )
    assert_close(got, expected, "Hand example")


def s1_series_input(ns):
    prices = _s1_prices()["fund"]
    got = _fn(ns, "simple_returns")(prices)
    expected = pd.Series([0.10, -0.10, 0.0], name="fund",
                         index=_dates("2025-03-06", "2025-03-07", "2025-03-10"))
    assert_close(got, expected, "Series input")


def s1_input_unchanged(ns):
    prices = _s1_prices()
    before = prices.copy()
    _fn(ns, "simple_returns")(prices)
    assert_unchanged(before, prices, "simple_returns")


def s1_real_data(ns):
    prices = load_offline().prices
    got = _fn(ns, "simple_returns")(prices)
    _same_type(got, pd.DataFrame(), "Real data")
    if got.shape != (1257, 2):
        hint = (" Your result still has the first date, which has no return."
                if got.shape[0] == 1258 else "")
        raise CheckFailed(f"Real data: expected 1257 rows and 2 columns, got "
                          f"{got.shape[0]} rows and {got.shape[1]} columns.{hint}")
    if got.isna().any().any():
        raise CheckFailed("Real data: the result contains NaN values.")
    spot = {
        ("2020-01-03", "IWM"): -0.003920683495788224,
        ("2020-01-03", "SPY"): -0.007572473750680375,
        ("2020-03-16", "IWM"): -0.1326692823986777,
        ("2020-03-16", "SPY"): -0.10942364154202733,
        ("2024-12-31", "IWM"): 0.0012688262454598753,
        ("2024-12-31", "SPY"): -0.003638177012703858,
    }
    for (day, col), ev in spot.items():
        gv = got.loc[day, col]
        if abs(gv - ev) > 1e-12:
            raise CheckFailed(f"Real data: wrong value for {col} on {day}. "
                              f"Expected {_num(ev)}, got {_num(gv)}.")


# -------------------------------------------------------------- Section 2 ---

_HAND_DATES = ("2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10")


def _s2_weights() -> pd.Series:
    return pd.Series({"fund": 0.6, "benchmark": 0.4})


def _series(values, *days) -> pd.Series:
    return pd.Series(values, index=_dates(*days), dtype=float)


def s2_bh_hand(ns):
    got = _fn(ns, "buy_and_hold_value")(_s1_prices(), _s2_weights(), 100.0)
    assert_close(got, _series([100.0, 106.8, 99.4, 101.0], *_HAND_DATES), "Hand example")


def s2_bh_order(ns):
    weights = pd.Series({"benchmark": 0.4, "fund": 0.6})      # opposite order to the columns
    got = _fn(ns, "buy_and_hold_value")(_s1_prices(), weights, 100.0)
    assert_close(got, _series([100.0, 106.8, 99.4, 101.0], *_HAND_DATES),
                 "Weights listed in a different order from the columns")


def s2_bh_capital(ns):
    got = _fn(ns, "buy_and_hold_value")(_s1_prices(), _s2_weights(), 1000.0)
    assert_close(got, _series([1000.0, 1068.0, 994.0, 1010.0], *_HAND_DATES),
                 "Starting capital of $1,000")


def _assert_inputs_unchanged(ns, name):
    prices, weights = _s1_prices(), _s2_weights()
    p0, w0 = prices.copy(), weights.copy()
    _fn(ns, name)(prices, weights, 100.0)
    assert_unchanged(p0, prices, name)
    assert_unchanged(w0, weights, name)


def s2_bh_unchanged(ns):
    _assert_inputs_unchanged(ns, "buy_and_hold_value")


def s2_bh_real(ns):
    data = load_offline()
    got = _fn(ns, "buy_and_hold_value")(data.prices[["IWM", "SPY"]],
                                         pd.Series({"IWM": 0.6, "SPY": 0.4}), 100.0)
    expected = data.reference["Portfolio"].rename(None)
    assert_close(got, expected, "Real data, 60% IWM / 40% SPY", tol=1e-6)


def s2_bh_benchmark(ns):
    data = load_offline()
    got = _fn(ns, "buy_and_hold_value")(data.prices[["SPY"]], pd.Series({"SPY": 1.0}), 100.0)
    expected = data.reference["SPY"].rename(None)
    assert_close(got, expected, "Real data, 100% SPY", tol=1e-6)


def s2_reb_hand(ns):
    got = _fn(ns, "rebalanced_value")(_s1_prices(), _s2_weights(), 100.0)
    expected = _series([100.0, 106.80000000000001, 99.55435294117648, 101.1472225882353],
                       *_HAND_DATES)
    assert_close(got, expected, "Hand example")


def s2_reb_one_asset(ns):
    data = load_offline()
    got = _fn(ns, "rebalanced_value")(data.prices[["SPY"]], pd.Series({"SPY": 1.0}), 100.0)
    expected = data.reference["SPY"].rename(None)
    assert_close(got, expected, "One asset (100% SPY): nothing to rebalance, so it "
                                "should equal buy and hold", tol=1e-6)


def s2_reb_unchanged(ns):
    _assert_inputs_unchanged(ns, "rebalanced_value")


def s2_reb_real(ns):
    data = load_offline()
    got = _fn(ns, "rebalanced_value")(data.prices[["IWM", "SPY"]],
                                       pd.Series({"IWM": 0.6, "SPY": 0.4}), 100.0)
    _same_type(got, pd.Series(dtype=float), "Real data")
    if len(got) != 1258:
        raise CheckFailed(f"Real data: expected 1258 values (every date, including the "
                          f"first), got {len(got)}.")
    if not got.index.equals(data.prices.index):
        raise CheckFailed("Real data: the dates don't match the price dates.")
    spot = {"2020-01-02": 100.0, "2020-03-23": 63.674825083590804,
            "2021-12-31": 143.5247526640012, "2024-12-31": 163.06590079597902}
    for day, ev in spot.items():
        gv = got.loc[day]
        if abs(gv - ev) > 1e-8:
            raise CheckFailed(f"Real data: wrong value on {day}. Expected {_num(ev)}, "
                              f"got {_num(gv)}.")


# -------------------------------------------------------------- Section 3 ---

def _ts(day):
    return None if day is None else pd.Timestamp(day)


_S3_A = _series([100.0, 120.0, 90.0, 108.0],
                "2025-03-03", "2025-03-04", "2025-03-05", "2025-03-07")
_S3_B = _series([100.0, 120.0, 90.0, 108.0, 125.0, 110.0],
                "2025-03-03", "2025-03-04", "2025-03-05", "2025-03-07", "2025-03-10", "2025-03-11")
_S3_C = _series([100.0, 120.0, 90.0, 120.0],
                "2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06")
_S3_D = _series([100.0, 95.0, 110.0, 80.0, 115.0, 100.0],
                "2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10")

MAXDD_KEYS = ["depth", "peak_date", "trough_date", "recovery_date",
              "days_peak_to_trough", "days_trough_to_recovery"]


def _check_maxdd(got, expected: dict, what: str) -> None:
    if not isinstance(got, dict):
        raise CheckFailed(f"{what}: expected a dictionary, got a {type(got).__name__}.")
    missing = [k for k in MAXDD_KEYS if k not in got]
    if missing:
        raise CheckFailed(f"{what}: the dictionary is missing these keys: {missing}. "
                          f"It should have exactly {MAXDD_KEYS}.")
    for key in MAXDD_KEYS:
        gv, ev = got[key], expected[key]
        if key == "depth":
            if not isinstance(gv, (int, float)) or abs(gv - ev) > 1e-9:
                raise CheckFailed(f"{what}: wrong depth. Expected {_num(ev)}, got {gv!r}.")
        elif key.endswith("_date"):
            if ev is None:
                if gv is not None:
                    raise CheckFailed(f"{what}: {key} should be None (it never recovered), "
                                      f"got {gv!r}.")
            elif gv is None or pd.Timestamp(gv) != ev:
                raise CheckFailed(f"{what}: wrong {key}. Expected {ev:%Y-%m-%d}, got {gv!r}.")
        else:   # day counts
            if ev is None:
                if gv is not None:
                    raise CheckFailed(f"{what}: {key} should be None because it never "
                                      f"recovered, got {gv!r}.")
            elif isinstance(gv, pd.Timedelta):
                raise CheckFailed(f"{what}: {key} is a Timedelta ({gv}). Use `.days` to turn "
                                  f"it into a whole number of days.")
            elif gv != ev:
                raise CheckFailed(f"{what}: wrong {key}. Expected {ev}, got {gv!r}.")


def s3_dd_hand(ns):
    got = _fn(ns, "drawdown_series")(_S3_A)
    assert_close(got, _series([0.0, 0.0, -0.25, -0.10], *map(str, _S3_A.index.date)),
                 "Hand example (100, 120, 90, 108)")


def s3_dd_running_peak(ns):
    got = _fn(ns, "drawdown_series")(_S3_D)
    expected = _series([0.0, -0.05, 0.0, 80 / 110 - 1, 0.0, 100 / 115 - 1],
                       *map(str, _S3_D.index.date))
    assert_close(got, expected, "Highest value comes late (100, 95, 110, 80, 115, 100). "
                                "Each date compares with the peak so far, not the overall peak")


def s3_dd_unchanged(ns):
    v = _S3_B.copy()
    _fn(ns, "drawdown_series")(v)
    assert_unchanged(_S3_B, v, "drawdown_series")


def s3_dd_real(ns):
    v = load_offline().reference["Portfolio"]
    got = _fn(ns, "drawdown_series")(v)
    _same_type(got, pd.Series(dtype=float), "Real data")
    if len(got) != 1258:
        raise CheckFailed(f"Real data: expected 1258 values, got {len(got)}.")
    if got.iloc[0] != 0:
        raise CheckFailed(f"Real data: the first value should be 0, got {_num(got.iloc[0])}.")
    if got.max() > 1e-12:
        raise CheckFailed(f"Real data: a drawdown can't be positive, but the largest value "
                          f"is {_num(got.max())} on {got.idxmax():%Y-%m-%d}.")
    spot = {"2020-03-23": -0.37851306026990994, "2022-09-30": -0.2776334282997618,
            "2024-12-31": -0.057832871644113215}
    for day, ev in spot.items():
        if abs(got.loc[day] - ev) > 1e-9:
            raise CheckFailed(f"Real data: wrong value on {day}. Expected {_num(ev)}, "
                              f"got {_num(got.loc[day])}.")


def s3_mdd_unrecovered(ns):
    got = _fn(ns, "max_drawdown")(_S3_A)
    _check_maxdd(got, {"depth": -0.25, "peak_date": _ts("2025-03-04"),
                       "trough_date": _ts("2025-03-05"), "recovery_date": None,
                       "days_peak_to_trough": 1, "days_trough_to_recovery": None},
                 "Never recovers (100, 120, 90, 108)")


def s3_mdd_recovered(ns):
    got = _fn(ns, "max_drawdown")(_S3_B)
    _check_maxdd(got, {"depth": -0.25, "peak_date": _ts("2025-03-04"),
                       "trough_date": _ts("2025-03-05"), "recovery_date": _ts("2025-03-10"),
                       "days_peak_to_trough": 1, "days_trough_to_recovery": 5},
                 "Recovers across a weekend (… 90, 108, 125, 110)")


def s3_mdd_exact(ns):
    got = _fn(ns, "max_drawdown")(_S3_C)
    _check_maxdd(got, {"depth": -0.25, "peak_date": _ts("2025-03-04"),
                       "trough_date": _ts("2025-03-05"), "recovery_date": _ts("2025-03-06"),
                       "days_peak_to_trough": 1, "days_trough_to_recovery": 1},
                 "Climbs back to exactly the old peak (100, 120, 90, 120): that counts")


def s3_mdd_late_high(ns):
    got = _fn(ns, "max_drawdown")(_S3_D)
    _check_maxdd(got, {"depth": 80 / 110 - 1, "peak_date": _ts("2025-03-05"),
                       "trough_date": _ts("2025-03-06"), "recovery_date": _ts("2025-03-07"),
                       "days_peak_to_trough": 1, "days_trough_to_recovery": 1},
                 "Highest value comes after the trough (100, 95, 110, 80, 115, 100). The "
                 "peak is the highest value on or before the trough")


def s3_mdd_unchanged(ns):
    v = _S3_B.copy()
    _fn(ns, "max_drawdown")(v)
    assert_unchanged(_S3_B, v, "max_drawdown")


def s3_mdd_real(ns):
    ref = load_offline().reference
    fn = _fn(ns, "max_drawdown")
    _check_maxdd(fn(ref["Portfolio"]), {
        "depth": -0.37851306026990994, "peak_date": _ts("2020-02-19"),
        "trough_date": _ts("2020-03-23"), "recovery_date": _ts("2020-10-09"),
        "days_peak_to_trough": 33, "days_trough_to_recovery": 200}, "Real data, portfolio")
    _check_maxdd(fn(ref["SPY"]), {
        "depth": -0.337172703054077, "peak_date": _ts("2020-02-19"),
        "trough_date": _ts("2020-03-23"), "recovery_date": _ts("2020-08-10"),
        "days_peak_to_trough": 33, "days_trough_to_recovery": 140}, "Real data, SPY")


# -------------------------------------------------------------- Section 4 ---

def _assert_number(got, expected: float, what: str, hints: dict | None = None,
                   tol: float = 1e-9) -> None:
    """Compare one number; `hints` maps a known wrong answer to an explanation."""
    if isinstance(got, (pd.Series, pd.DataFrame)):
        raise CheckFailed(f"{what}: expected a single number, got a {type(got).__name__}.")
    try:
        gv = float(got)
    except (TypeError, ValueError):
        raise CheckFailed(f"{what}: expected a single number, got {got!r}.")
    if abs(gv - expected) <= tol:
        return
    for wrong, why in (hints or {}).items():
        if abs(gv - wrong) <= 1e-9:
            raise CheckFailed(f"{what}: expected {_num(expected)}, got {_num(gv)}. {why}")
    raise CheckFailed(f"{what}: expected {_num(expected)}, got {_num(gv)}.")


def _real_values():
    return load_offline().reference


def s4_tr_hand(ns):
    fn = _fn(ns, "total_return")
    _assert_number(fn(_series([100.0, 125.0, 100.0], "2025-03-03", "2025-03-04", "2025-03-05")),
                   0.0, "Up 25% then down 20% (100, 125, 100)")
    _assert_number(fn(_series([100.0, 110.0, 99.0], "2025-03-03", "2025-03-04", "2025-03-05")),
                   -0.01, "Up 10% then down 10% (100, 110, 99)")


def s4_tr_real(ns):
    ref = _real_values()
    fn = _fn(ns, "total_return")
    _assert_number(fn(ref["Portfolio"]), 0.6312773475200002, "Real data, portfolio", tol=1e-8)
    _assert_number(fn(ref["SPY"]), 0.94584891487, "Real data, SPY", tol=1e-8)


def s4_tr_unchanged(ns):
    v = _series([100.0, 125.0, 100.0], "2025-03-03", "2025-03-04", "2025-03-05")
    before = v.copy()
    _fn(ns, "total_return")(v)
    assert_unchanged(before, v, "total_return")


def s4_cagr_exact(ns):
    v = _series([100.0, 300.0, 146.41], "2020-01-01", "2021-06-15", "2024-01-01")
    _assert_number(_fn(ns, "cagr")(v), 0.10,
                   "$100 to $146.41 over exactly 4 years (1,461 days), with a $300 spike in the "
                   "middle that shouldn't matter")


def s4_cagr_negative(ns):
    v = _series([100.0, 65.61], "2020-01-01", "2024-01-01")
    _assert_number(_fn(ns, "cagr")(v), -0.10, "$100 to $65.61 over exactly 4 years")


def s4_cagr_real(ns):
    ref = _real_values()
    fn = _fn(ns, "cagr")
    hint = ("That's the trading-day count (returns ÷ 252). The spec counts years as "
            "calendar days ÷ 365.25.")
    _assert_number(fn(ref["Portfolio"]), 0.10289628663967854, "Real data, portfolio",
                   {0.103079989591085: hint}, tol=1e-9)
    _assert_number(fn(ref["SPY"]), 0.1425137285393756, "Real data, SPY",
                   {0.14277261059456858: hint}, tol=1e-9)


def s4_cagr_unchanged(ns):
    v = _series([100.0, 300.0, 146.41], "2020-01-01", "2021-06-15", "2024-01-01")
    before = v.copy()
    _fn(ns, "cagr")(v)
    assert_unchanged(before, v, "cagr")


_VOL_HINTS_HAND = {
    0.1774823934929885: "That uses n in the denominator (ddof=0). The spec uses the sample "
                        "standard deviation, n − 1 (ddof=1). Note np.std defaults to ddof=0.",
    0.012909944487358056: "That's the daily volatility. Multiply by √252 to annualise.",
    0.012909944487358056 * 252: "That multiplied by 252. Volatility scales with the square "
                                "root of time, so multiply by √252.",
}


def s4_vol_hand(ns):
    r = _series([0.01, -0.01, 0.02, 0.0], "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07")
    _assert_number(_fn(ns, "annualised_volatility")(r), 0.20493901531919198,
                   "Hand example (0.01, −0.01, 0.02, 0.0)", _VOL_HINTS_HAND)


def s4_vol_real(ns):
    ref = _real_values()
    fn = _fn(ns, "annualised_volatility")
    port = ref["Portfolio"].pct_change().iloc[1:]
    spy = ref["SPY"].pct_change().iloc[1:]
    _assert_number(fn(port), 0.2383362011670533, "Real data, portfolio returns",
                   {0.2382413787240057: _VOL_HINTS_HAND[0.1774823934929885]}, tol=1e-9)
    _assert_number(fn(spy), 0.20997283949481022, "Real data, SPY returns", tol=1e-9)


def s4_vol_unchanged(ns):
    r = _series([0.01, -0.01, 0.02, 0.0], "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07")
    before = r.copy()
    _fn(ns, "annualised_volatility")(r)
    assert_unchanged(before, r, "annualised_volatility")


# -------------------------------------------------------------- Section 5 ---

_S5_RF = _series([0.0001, 0.0002, 0.0001, 0.0003],
                 "2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10")
_S5_DATES = ("2025-03-06", "2025-03-07", "2025-03-10")
_S5_ZERO_RF = _series([0.0, 0.0, 0.0, 0.0], "2025-03-05", *_S5_DATES)


def _s5_returns() -> pd.Series:
    return _series([0.02, -0.01, 0.005], *_S5_DATES)


def _real_returns_and_rf():
    data = load_offline()
    return data.reference["Portfolio"].pct_change().iloc[1:], data.reference["SPY"].pct_change().iloc[1:], data.rf


def _extra_date_hint(got, n_expected: int, what: str) -> None:
    if isinstance(got, (pd.Series, pd.DataFrame)) and len(got) == n_expected + 1:
        raise CheckFailed(f"{what}: expected {n_expected} rows, got {len(got)}. `rf` has a date "
                          f"that `returns` doesn't (the day before the first return), and "
                          f"subtracting keeps every date from both. Keep only the dates in "
                          f"`returns`, e.g. with `rf.reindex(returns.index)`.")


def s5_ex_series(ns):
    got = _fn(ns, "excess_returns")(_s5_returns(), _S5_RF)
    _extra_date_hint(got, 3, "Series of returns")
    assert_close(got, _series([0.0198, -0.0101, 0.0047], *_S5_DATES), "Series of returns",
                 tol=1e-12)


def s5_ex_frame(ns):
    returns = pd.DataFrame({"A": [0.02, -0.01, 0.005], "B": [0.01, 0.0, -0.02]},
                           index=_dates(*_S5_DATES))
    got = _fn(ns, "excess_returns")(returns, _S5_RF)
    if isinstance(got, pd.DataFrame) and list(got.columns) != ["A", "B"]:
        raise CheckFailed("DataFrame of returns: expected columns ['A', 'B'], got "
                          f"{len(got.columns)} columns. Subtracting a Series from a DataFrame "
                          "matches the Series' labels against the COLUMNS. Use "
                          "`.sub(..., axis=0)` to match by dates instead.")
    _extra_date_hint(got, 3, "DataFrame of returns")
    expected = pd.DataFrame({"A": [0.0198, -0.0101, 0.0047], "B": [0.0098, -0.0001, -0.0203]},
                            index=_dates(*_S5_DATES))
    assert_close(got, expected, "DataFrame of returns", tol=1e-12)


def s5_ex_unchanged(ns):
    r, rf = _s5_returns(), _S5_RF.copy()
    r0, rf0 = r.copy(), rf.copy()
    _fn(ns, "excess_returns")(r, rf)
    assert_unchanged(r0, r, "excess_returns")
    assert_unchanged(rf0, rf, "excess_returns")


def s5_ex_real(ns):
    port, _, rf = _real_returns_and_rf()
    got = _fn(ns, "excess_returns")(port, rf)
    _extra_date_hint(got, 1257, "Real data")
    _same_type(got, pd.Series(dtype=float), "Real data")
    if len(got) != 1257:
        raise CheckFailed(f"Real data: expected 1257 rows, got {len(got)}.")
    for day, ev in {"2020-01-03": -0.005481399599999948, "2020-03-16": -0.12267978650994406,
                    "2024-12-31": -0.001278491786080882}.items():
        if abs(got.loc[day] - ev) > 1e-12:
            raise CheckFailed(f"Real data: wrong value on {day}. Expected {_num(ev)}, "
                              f"got {_num(got.loc[day])}.")


def _assert_nan(got, what: str, why: str) -> None:
    try:
        gv = float(got)
    except (TypeError, ValueError):
        raise CheckFailed(f"{what}: expected NaN (a single number), got {got!r}.")
    if not pd.isna(gv):
        extra = (" Dividing by zero gave infinity. Check the denominator first and return "
                 "`float('nan')` when it's zero." if gv in (float("inf"), float("-inf")) else "")
        raise CheckFailed(f"{what}: expected NaN, got {gv!r}. {why}{extra}")


def s5_sharpe_hand(ns):
    got = _fn(ns, "sharpe_ratio")(_s5_returns(), _S5_ZERO_RF)
    _assert_number(got, 5.291502622129182, "Hand example (0.02, −0.01, 0.005, risk-free 0)",
                   {6.480740698407861: "That divides by n (ddof=0). Use the sample standard "
                                       "deviation, n − 1, as in Section 4."})


def s5_sharpe_flat(ns):
    r = _series([0.01, 0.01, 0.01], *_S5_DATES)
    _assert_nan(_fn(ns, "sharpe_ratio")(r, _S5_ZERO_RF), "Identical returns every day",
                "The standard deviation is zero, so the ratio is undefined.")


def s5_sharpe_real(ns):
    port, spy, rf = _real_returns_and_rf()
    fn = _fn(ns, "sharpe_ratio")
    _assert_number(fn(port, rf), 0.4313061358903671, "Real data, portfolio",
                   {0.5316990173932366: "That ignores the risk-free rate. Sharpe uses "
                                        "excess returns: returns minus rf."})
    _assert_number(fn(spy, rf), 0.6272842953866006, "Real data, SPY")


def s5_sharpe_unchanged(ns):
    r, rf = _s5_returns(), _S5_ZERO_RF.copy()
    r0, rf0 = r.copy(), rf.copy()
    _fn(ns, "sharpe_ratio")(r, rf)
    assert_unchanged(r0, r, "sharpe_ratio")
    assert_unchanged(rf0, rf, "sharpe_ratio")


_DOUBLE_HINT = ("That's the daily Sortino: √252 was applied twice, once to the downside "
                "deviation and once to the ratio, so the two cancel. Annualise once.")


def s5_sortino_hand(ns):
    got = _fn(ns, "sortino_ratio")(_s5_returns(), _S5_ZERO_RF)
    _assert_number(got, 13.74772708486752, "Hand example (0.02, −0.01, 0.005, risk-free 0)",
                   {0.8660254037844386: _DOUBLE_HINT})


def s5_sortino_no_losses(ns):
    r = _series([0.01, 0.02, 0.03], *_S5_DATES)
    _assert_nan(_fn(ns, "sortino_ratio")(r, _S5_ZERO_RF), "No day below the risk-free rate",
                "There are no shortfalls, so the downside deviation is zero.")


def s5_sortino_real(ns):
    port, spy, rf = _real_returns_and_rf()
    fn = _fn(ns, "sortino_ratio")
    _assert_number(fn(port, rf), 0.5959753747279787, "Real data, portfolio",
                   {0.5559575234094449: "That's the other convention: the standard deviation "
                                        "of only the negative days. The spec squares "
                                        "min(excess, 0) and averages over ALL days.",
                    0.0375429197392562: _DOUBLE_HINT})
    _assert_number(fn(spy, rf), 0.8734758785987019, "Real data, SPY")


def s5_sortino_unchanged(ns):
    r, rf = _s5_returns(), _S5_ZERO_RF.copy()
    r0, rf0 = r.copy(), rf.copy()
    _fn(ns, "sortino_ratio")(r, rf)
    assert_unchanged(r0, r, "sortino_ratio")
    assert_unchanged(rf0, rf, "sortino_ratio")


def s5_rolling_hand(ns):
    days = ("2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10")
    r = _series([0.01, -0.02, 0.03, 0.0, 0.01], *days)
    rf = _series([0.0] * 6, "2025-03-03", *days)
    got = _fn(ns, "rolling_sharpe")(r, rf, 3)
    if isinstance(got, pd.Series) and len(got) == 3:
        raise CheckFailed("Window of 3: expected 5 values (one per date, the first two NaN), "
                          "got 3. Keep the NaN rows so the dates line up with the returns.")
    expected = _series([float("nan"), float("nan"), 4.205259864302774, 2.1026299321513866,
                        13.856406460551016], *days)
    assert_close(got, expected, "Window of 3 on five returns")


def s5_rolling_real(ns):
    port, _, rf = _real_returns_and_rf()
    fn = _fn(ns, "rolling_sharpe")
    got = fn(port, rf, 63)
    _same_type(got, pd.Series(dtype=float), "Real data, 63-day window")
    if len(got) != 1257:
        raise CheckFailed(f"Real data, 63-day window: expected 1257 values, got {len(got)}. "
                          "Keep the NaN rows at the start.")
    if int(got.isna().sum()) != 62:
        raise CheckFailed(f"Real data, 63-day window: expected the first 62 values to be NaN, "
                          f"got {int(got.isna().sum())} NaN values.")
    for day, ev in {"2020-04-02": -2.230168278555548, "2022-06-30": -2.4830013003904674,
                    "2024-12-31": 0.38105966813408193}.items():
        if abs(got.loc[day] - ev) > 1e-9:
            raise CheckFailed(f"Real data, 63-day window: wrong value on {day}. Expected "
                              f"{_num(ev)}, got {_num(got.loc[day])}.")
    got21 = fn(port, rf, 21)
    if abs(got21.loc["2022-06-30"] - (-3.1672006063454132)) > 1e-9:
        raise CheckFailed(f"Real data, 21-day window: wrong value on 2022-06-30. Expected "
                          f"-3.167200606, got {_num(got21.loc['2022-06-30'])}. Is the window "
                          f"argument being used?")


def s5_rolling_unchanged(ns):
    r, rf = _s5_returns(), _S5_ZERO_RF.copy()
    r0, rf0 = r.copy(), rf.copy()
    _fn(ns, "rolling_sharpe")(r, rf, 2)
    assert_unchanged(r0, r, "rolling_sharpe")
    assert_unchanged(rf0, rf, "rolling_sharpe")


# -------------------------------------------------------------- Section 6 ---

CAPM_KEYS = ["alpha", "alpha_annual", "beta", "r2", "fitted", "residuals"]


def _check_capm(got, expected: dict, what: str, hints: dict | None = None,
                tol: float = 1e-9) -> None:
    """Numbers compared within tol; Series compared with assert_close. hints: key -> {wrong: why}."""
    if not isinstance(got, dict):
        raise CheckFailed(f"{what}: expected a dictionary, got a {type(got).__name__}.")
    missing = [k for k in CAPM_KEYS if k not in got]
    if missing:
        raise CheckFailed(f"{what}: the dictionary is missing these keys: {missing}. "
                          f"It should have exactly {CAPM_KEYS}.")
    for key, ev in expected.items():
        if isinstance(ev, pd.Series):
            got_s = got[key]
            if isinstance(got_s, pd.Series) and len(got_s) > len(ev):
                raise CheckFailed(f"{what}: `{key}` has {len(got_s)} rows, expected {len(ev)}. "
                                  f"Use only dates where BOTH return series exist, e.g. "
                                  f"`pd.concat([...], axis=1).dropna()`.")
            assert_close(got_s, ev, f"{what}, `{key}`", tol=1e-12)
        else:
            _assert_number(got[key], ev, f"{what}, `{key}`", (hints or {}).get(key), tol=tol)


_S6_DATES = ("2025-03-04", "2025-03-05", "2025-03-06")
_S6_RF = _series([0.0, 0.0, 0.0, 0.0], "2025-03-03", *_S6_DATES)


def _s6_hand_expected() -> dict:
    return {"beta": 1.2, "alpha": 0.001, "alpha_annual": 0.252, "r2": 0.9795918367346939,
            "fitted": _series([-0.011, 0.001, 0.013], *_S6_DATES),
            "residuals": _series([0.001, -0.002, 0.001], *_S6_DATES)}


def s6_hand(ns):
    asset = _series([-0.010, -0.001, 0.014], *_S6_DATES)
    market = _series([-0.010, 0.000, 0.010], *_S6_DATES)
    got = _fn(ns, "capm")(asset, market, _S6_RF)
    _check_capm(got, _s6_hand_expected(), "Hand example (market −1%, 0%, +1%)", tol=1e-12)


def s6_shared_dates(ns):
    asset = _series([-0.010, -0.001, 0.014, 0.02], *_S6_DATES, "2025-03-07")
    market = _series([-0.010, 0.000, 0.010], *_S6_DATES)
    rf = _series([0.0] * 5, "2025-03-03", *_S6_DATES, "2025-03-07")
    got = _fn(ns, "capm")(asset, market, rf)
    try:
        _check_capm(got, _s6_hand_expected(), "The asset has a date the benchmark doesn't",
                    tol=1e-12)
    except CheckFailed as exc:
        raise CheckFailed(f"{exc} The asset has an extra day (7 March) with no benchmark "
                          f"return. Keep only the dates both series share, e.g. "
                          f"`pd.concat([y, x], axis=1, keys=['y', 'x']).dropna()`.") from None


def s6_self(ns):
    data = load_offline()
    spy = data.reference["SPY"].pct_change().iloc[1:]
    got = _fn(ns, "capm")(spy, spy, data.rf)
    if not isinstance(got, dict):
        raise CheckFailed(f"SPY against itself: expected a dictionary, got {type(got).__name__}.")
    for key, ev in (("beta", 1.0), ("alpha", 0.0), ("r2", 1.0)):
        if key not in got:
            raise CheckFailed(f"SPY against itself: missing key `{key}`.")
        _assert_number(got[key], ev, f"SPY against itself, `{key}`", tol=1e-9)


def s6_real(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    spy = data.reference["SPY"].pct_change().iloc[1:]
    got = _fn(ns, "capm")(port, spy, data.rf)
    hints = {"beta": {
        0.8325592364842487: "x and y are the wrong way round. Divide by the variance of the "
                            "BENCHMARK's excess returns, not the asset's.",
        1.0735998952296513: "The covariance and variance use different ddof (np.var defaults to "
                            "n, pandas .cov to n − 1). Use .cov() and .var() from pandas so both "
                            "divide by n − 1.",
        1.0726946644468212: "That's from raw returns. Both sides should be EXCESS returns "
                            "(returns minus rf)."}}
    _check_capm(got, {"beta": 1.072745798256517, "alpha": -0.00015276851480266617,
                      "alpha_annual": -0.03849766573027187, "r2": 0.8931244227381357},
                "Real data, portfolio vs SPY", hints)
    for key in ("fitted", "residuals"):
        s = got[key]
        _same_type(s, pd.Series(dtype=float), f"Real data, `{key}`")
        if len(s) != 1257:
            raise CheckFailed(f"Real data: `{key}` should have 1257 values, got {len(s)}.")
    spot = {"2020-03-16": (-0.11764379478855412, -0.0050359917213899374),
            "2024-12-31": (-0.004270156777501632, 0.0029916649914207504)}
    for day, (ef, er) in spot.items():
        for key, ev in (("fitted", ef), ("residuals", er)):
            gv = got[key].loc[day]
            if abs(gv - ev) > 1e-9:
                raise CheckFailed(f"Real data: wrong `{key}` on {day}. Expected {_num(ev)}, "
                                  f"got {_num(gv)}.")


def s6_unchanged(ns):
    asset = _series([-0.010, -0.001, 0.014], *_S6_DATES)
    market = _series([-0.010, 0.000, 0.010], *_S6_DATES)
    rf = _S6_RF.copy()
    a0, m0, rf0 = asset.copy(), market.copy(), rf.copy()
    _fn(ns, "capm")(asset, market, rf)
    assert_unchanged(a0, asset, "capm")
    assert_unchanged(m0, market, "capm")
    assert_unchanged(rf0, rf, "capm")


# -------------------------------------------------------------- Section 7 ---

OLS_KEYS = ["coefficients", "fitted", "residuals", "r2", "n"]
_S7_DATES = ("2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07", "2025-03-10")


def _s7_X() -> pd.DataFrame:
    return pd.DataFrame({"a": [0.01, -0.02, 0.015, 0.0, -0.01, 0.02],
                         "b": [0.005, 0.0, -0.01, 0.01, 0.002, -0.004]},
                        index=_dates(*_S7_DATES))


def _check_ols(got, what: str, coef: dict | None = None, r2: float | None = None,
               n: int | None = None, fitted=None, residuals=None, tol: float = 1e-9,
               coef_hints: dict | None = None) -> None:
    if not isinstance(got, dict):
        raise CheckFailed(f"{what}: expected a dictionary, got a {type(got).__name__}.")
    missing = [k for k in OLS_KEYS if k not in got]
    if missing:
        raise CheckFailed(f"{what}: the dictionary is missing these keys: {missing}. "
                          f"It should have exactly {OLS_KEYS}.")
    c = got["coefficients"]
    if not isinstance(c, pd.Series):
        raise CheckFailed(f"{what}: `coefficients` should be a Series labelled by name, got a "
                          f"{type(c).__name__}. Wrap the numpy result: "
                          f"`pd.Series(b, index=X.columns)`.")
    if coef is not None:
        if list(c.index) != list(coef):
            hint = (" There's no 'alpha': add a column of 1s named 'alpha' as the FIRST column "
                    "before solving." if "alpha" not in c.index else "")
            raise CheckFailed(f"{what}: expected coefficient labels {list(coef)}, got "
                              f"{list(c.index)}.{hint}")
        for name, ev in coef.items():
            _assert_number(c[name], ev, f"{what}, coefficient `{name}`",
                           (coef_hints or {}).get(name), tol=tol)
    if r2 is not None:
        _assert_number(got["r2"], r2, f"{what}, `r2`", tol=tol)
    if n is not None and got["n"] != n:
        raise CheckFailed(f"{what}: `n` should be {n}, the number of dates used, got "
                          f"{got['n']!r}.")
    if fitted is not None:
        assert_close(got["fitted"], fitted, f"{what}, `fitted`", tol=1e-12)
    if residuals is not None:
        assert_close(got["residuals"], residuals, f"{what}, `residuals`", tol=1e-12)


def s7_ols_exact(ns):
    X = _s7_X()
    y = (0.002 + 1.5 * X["a"] - 0.5 * X["b"]).rename(None)
    got = _fn(ns, "ols")(y, X)
    _check_ols(got, "y built exactly as 0.002 + 1.5a − 0.5b (the recipe should come back out)",
               coef={"alpha": 0.002, "a": 1.5, "b": -0.5}, r2=1.0, n=6)


def s7_ols_noisy(ns):
    X = _s7_X()
    y = _series([0.015, -0.029, 0.0297, -0.0022, -0.0143, 0.0338], *_S7_DATES)
    got = _fn(ns, "ols")(y, X)
    _check_ols(got, "The same recipe plus noise",
               coef={"alpha": 0.001882502031694435, "a": 1.5340501828524988,
                     "b": -0.43525497765136095},
               r2=0.9998148503160157, n=6,
               fitted=_series([0.015046728971962619, -0.028798501625355542,
                               0.029245804550995527, -0.0024700477448191746,
                               -0.014328509752133275, 0.03430452559934986], *_S7_DATES),
               residuals=_series([-4.672897196261738e-05, -0.0002014983746444557,
                                  0.0004541954490044735, 0.0002700477448191745,
                                  2.8509752133277014e-05, -0.0005045255993498532], *_S7_DATES))


def s7_ols_matches_capm(ns):
    data = load_offline()
    rf = data.rf
    y = data.reference["Portfolio"].pct_change().iloc[1:]
    x = data.reference["SPY"].pct_change().iloc[1:]
    y = y - rf.reindex(y.index)
    x = x - rf.reindex(x.index)
    got = _fn(ns, "ols")(y, x.to_frame("SPY"))
    _check_ols(got, "One predictor (SPY excess returns): should match your Section 6 CAPM",
               coef={"alpha": -0.00015276851480266617, "SPY": 1.072745798256517},
               r2=0.8931244227381357, n=1257)


def s7_ols_unchanged(ns):
    X = _s7_X()
    y = _series([0.015, -0.029, 0.0297, -0.0022, -0.0143, 0.0338], *_S7_DATES)
    X0, y0 = X.copy(), y.copy()
    _fn(ns, "ols")(y, X)
    if list(X.columns) != list(X0.columns):
        raise CheckFailed(f"`ols` changed the X it was given: its columns are now "
                          f"{list(X.columns)}. `insert` changes a DataFrame in place, so call "
                          f"it on a copy: `X = X.copy()` first.")
    assert_unchanged(X0, X, "ols")
    assert_unchanged(y0, y, "ols")


FF3 = ["Mkt-RF", "SMB", "HML"]
FF5 = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]


def s7_fr_ff3(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    got = _fn(ns, "factor_regression")(port, data.factors3, data.rf, FF3)
    _check_ols(got, "Real data, portfolio, FF3",
               coef={"alpha": -9.484478067758043e-05, "Mkt-RF": 0.9946914164307464,
                     "SMB": 0.4414221447410226, "HML": 0.15792465905544759},
               r2=0.9910893298012697, n=1257,
               coef_hints={"alpha": {7.79e-08: "That's from raw returns. y should be the "
                                               "asset's EXCESS return (returns minus rf)."}})


def s7_fr_ff5(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    got = _fn(ns, "factor_regression")(port, data.factors5, data.rf, FF5)
    _check_ols(got, "Real data, portfolio, FF5",
               coef={"alpha": -7.938616601622108e-05, "Mkt-RF": 0.9950306657810333,
                     "SMB": 0.43678431744309737, "HML": 0.05854337755045489,
                     "RMW": -0.033131490509106284, "CMA": 0.025328876824140416},
               r2=0.9925429547693402, n=1257)


def s7_fr_names(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    got = _fn(ns, "factor_regression")(port, data.factors5, data.rf, ["Mkt-RF"])
    _check_ols(got, "Only the factors named in `names` (here just Mkt-RF, from the FF5 table)",
               coef={"alpha": -0.00014281216644726412, "Mkt-RF": 1.0477026399127105},
               r2=0.9243499287708822, n=1257)


def s7_fr_gap(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    gappy = data.factors3.drop(pd.Timestamp("2022-06-16"))
    try:
        got = _fn(ns, "factor_regression")(port, gappy, data.rf, FF3)
    except np.linalg.LinAlgError as exc:
        raise CheckFailed(f"A factor day is missing (16 June 2022), and lstsq failed ({exc}). "
                          "Either a NaN row reached ols, or y and X had different numbers of "
                          "rows. Combine them with pd.concat([...], axis=1).dropna(), then take "
                          "BOTH y and X out of that one cleaned table.") from None
    _check_ols(got, "One factor day missing (16 June 2022): use the other 1,256 days",
               coef={"alpha": -9.457537958114102e-05, "Mkt-RF": 0.9946486375855225,
                     "SMB": 0.4413926028762092, "HML": 0.1579224272898888}, n=1256)


def s7_fr_unchanged(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    f, rf = data.factors3.copy(), data.rf.copy()
    p0, f0, rf0 = port.copy(), f.copy(), rf.copy()
    _fn(ns, "factor_regression")(port, f, rf, FF3)
    assert_unchanged(p0, port, "factor_regression")
    assert_unchanged(f0, f, "factor_regression")
    assert_unchanged(rf0, rf, "factor_regression")


# -------------------------------------------------------------- Section 8 ---

_S8_DAYS = ("2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07",
            "2025-03-10", "2025-03-11", "2025-03-12", "2025-03-13", "2025-03-14")


def _s8_inputs():
    """Ten days. y = 0.001 + (1.0 a for the first five days, 2.0 a for the last five) + 0.5 b."""
    X = pd.DataFrame({"a": [0.010, -0.020, 0.015, 0.000, -0.010,
                            0.020, -0.005, 0.012, -0.015, 0.008],
                      "b": [0.005, 0.000, -0.010, 0.010, 0.002,
                            -0.004, 0.006, -0.008, 0.003, 0.001]},
                     index=_dates(*_S8_DAYS))
    y = _series([0.0135, -0.019, 0.011, 0.006, -0.008,
                 0.039, -0.006, 0.021, -0.0275, 0.0175], *_S8_DAYS)
    rf = _series([0.0] * 11, "2025-02-28", *_S8_DAYS)     # like the real rf: one extra day
    return y, X, rf


def _check_rolling_shape(got, columns: list, n: int, what: str, window: int, first_day,
                         n_days: int) -> None:
    """Shape problems, each with a hint for the usual cause."""
    if isinstance(got, list):
        raise CheckFailed(f"{what}: expected a DataFrame, got a list. Build the DataFrame once "
                          f"at the end: `pd.DataFrame(rows).set_index('date')`.")
    if not isinstance(got, pd.DataFrame):
        raise CheckFailed(f"{what}: expected a DataFrame, got a {type(got).__name__}.")
    cols = list(got.columns)
    if "alpha" in cols:
        raise CheckFailed(f"{what}: the result has an 'alpha' column. Keep only the factor "
                          f"loadings: `coefficients[names]`.")
    if cols != list(columns):
        raise CheckFailed(f"{what}: expected columns {list(columns)}, got {cols}.")
    if len(got) == n - 1:
        raise CheckFailed(f"{what}: expected {n} rows, got {n - 1}, one short. `range` stops "
                          f"BEFORE its end, so `range(window, len(data))` never reaches the "
                          f"last window. Use `range(window, len(data) + 1)`.")
    if len(got) == n_days and got.isna().any().any():
        raise CheckFailed(f"{what}: expected {n} rows, got {n_days} with NaN rows at the start. "
                          f"Only record full windows: start the loop at i = window.")
    if len(got) != n:
        raise CheckFailed(f"{what}: expected {n} rows (one per full window of {window} days), "
                          f"got {len(got)}.")
    if len(got) and got.index[0] == first_day:
        raise CheckFailed(f"{what}: the first row is labelled {got.index[0]:%Y-%m-%d}, the "
                          f"FIRST day of its window. Label each row with the window's LAST day "
                          f"(`win.index[-1]`): that's the first day you could have calculated "
                          f"it, using only the past.")
    if len(got) > 1 and (got.nunique() == 1).all():
        raise CheckFailed(f"{what}: every row has the same loadings, so every regression saw "
                          f"the same data. Run `ols` on the window "
                          f"(`win = data.iloc[i - window:i]`), not on the whole table.")


def _call_rolling(ns, *args):
    """Call rolling_betas; explain the KeyError an empty `rows` list causes."""
    try:
        return _fn(ns, "rolling_betas")(*args)
    except KeyError as exc:
        if "date" in str(exc):
            raise CheckFailed(f"Your code raised KeyError: {exc}. That usually means `rows` was "
                              f"empty, so `pd.DataFrame(rows)` had no 'date' column: the loop "
                              f"never recorded a window. Check the `range(...)` and that the "
                              f"`window` argument is used.") from None
        raise
    except np.linalg.LinAlgError as exc:
        raise CheckFailed(f"lstsq failed ({exc}): a NaN row reached ols. The tables don't share "
                          f"exactly the same dates (here: the factors start a day before the "
                          f"returns, or a factor day is missing). Line everything up and "
                          f"dropna ONCE, before the loop, then slide the window over that "
                          f"cleaned table.") from None


def s8_hand(ns):
    y, X, rf = _s8_inputs()
    got = _call_rolling(ns, y, X, rf, ["a", "b"], 4)
    expected = pd.DataFrame(
        {"a": [0.9999999999999992, 1.0, 1.6397652237710931, 1.5777777777777773,
               1.5983086680761092, 1.9999999999999987, 1.9999999999999982],
         "b": [0.49999999999999956, 0.5000000000000002, 0.8741746148202505,
               -0.2222222222222223, 0.034883720930232336, 0.5000000000000003,
               0.49999999999999956]},
        index=_dates(*_S8_DAYS[3:]))
    what = "Hand example, window of 4"
    _check_rolling_shape(got, ["a", "b"], 7, what, 4, pd.Timestamp(_S8_DAYS[0]), 10)
    assert_close(got, expected, what, tol=1e-9)


def _s8_real_spots(got, spots: dict, what: str, tol: float = 1e-8) -> None:
    for day, values in spots.items():
        if pd.Timestamp(day) not in got.index:
            raise CheckFailed(f"{what}: there's no row for the window ending {day}.")
        for col, ev in zip(FF3, values):
            gv = got.loc[day, col]
            if abs(gv - ev) > tol:
                raise CheckFailed(f"{what}: wrong {col} loading for the window ending {day}. "
                                  f"Expected {_num(ev)}, got {_num(gv)}.")


def s8_real(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    what = "Real data, FF3, 63-day window"
    got = _call_rolling(ns, port, data.factors3, data.rf, FF3, 63)
    _check_rolling_shape(got, FF3, 1195, what, 63, port.index[0], 1257)
    if not got.index.equals(pd.DatetimeIndex(port.index[62:])):
        raise CheckFailed(f"{what}: expected the rows to run from 2020-04-02 to 2024-12-31, "
                          f"one per trading day; got {got.index[0]:%Y-%m-%d} to "
                          f"{got.index[-1]:%Y-%m-%d}.")
    _s8_real_spots(got, {"2020-04-02": (0.9791593258148427, 0.2806585074124277,
                                        0.10504798005852019),
                         "2022-06-30": (1.0040870558143509, 0.4356418683686217,
                                        0.1350755032980555),
                         "2024-12-31": (0.9510324466408183, 0.46578928869729547,
                                        0.1825273960251831)}, what)
    got21 = _call_rolling(ns, port, data.factors3, data.rf, FF3, 21)
    if isinstance(got21, pd.DataFrame) and len(got21) == len(got):
        raise CheckFailed(f"Real data, 21-day window: expected 1237 rows, got {len(got21)}, the "
                          f"same as for 63 days. Is the `window` argument being used, or is "
                          f"63 typed into the function?")
    if not isinstance(got21, pd.DataFrame) or len(got21) != 1237:
        raise CheckFailed(f"Real data, 21-day window: expected a DataFrame with 1237 rows.")
    ev, gv = 0.41334120893923115, got21.loc["2022-06-30", "SMB"]
    if abs(gv - ev) > 1e-8:
        raise CheckFailed(f"Real data, 21-day window: wrong SMB loading for the window ending "
                          f"2022-06-30. Expected {_num(ev)}, got {_num(gv)}.")


def s8_gap(ns):
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    gappy = data.factors3.drop(pd.Timestamp("2022-06-16"))
    got = _call_rolling(ns, port, gappy, data.rf, FF3, 63)
    what = "One factor day missing (16 June 2022)"
    if isinstance(got, pd.DataFrame) and len(got) == 1195:
        raise CheckFailed(f"{what}: expected 1194 rows, got 1195. The windows were cut before "
                          f"the missing day was dropped, so the windows around 16 June have "
                          f"only 62 usable days. Clean first (concat + dropna), then slide the "
                          f"window, so every window has exactly 63 days.")
    _check_rolling_shape(got, FF3, 1194, what, 63, port.index[0], 1256)
    if pd.Timestamp("2022-06-16") in got.index:
        raise CheckFailed(f"{what}: there's a row for 16 June 2022, a day with no factor data.")
    _s8_real_spots(got, {"2022-06-30": (1.0041223220868745, 0.44033612138239714,
                                        0.13625711693076578),
                         "2022-09-30": (1.0071377862228441, 0.4245144276062325,
                                        0.2046043795042915)}, what)


def s8_unchanged(ns):
    y, X, rf = _s8_inputs()
    y0, X0, rf0 = y.copy(), X.copy(), rf.copy()
    _call_rolling(ns, y, X, rf, ["a", "b"], 4)
    assert_unchanged(y0, y, "rolling_betas")
    assert_unchanged(X0, X, "rolling_betas")
    assert_unchanged(rf0, rf, "rolling_betas")


# -------------------------------------------------------------- Section 9 ---

INF_COLS = ["coefficient", "std_error", "t_stat", "p_value"]
_S9_DAYS = ("2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06", "2025-03-07",
            "2025-03-10", "2025-03-11", "2025-03-12")


def _s9_inputs():
    """Eight days: y = 0.003 + 1.2a + noise."""
    X = pd.DataFrame({"a": [0.010, -0.020, 0.015, 0.000, -0.010, 0.020, -0.005, 0.012]},
                     index=_dates(*_S9_DAYS))
    y = _series([0.019, -0.027, 0.022, 0.008, -0.012, 0.023, 0.003, 0.0154], *_S9_DAYS)
    return y, X


def _inf_close(got: float, expected: float, rel: float) -> bool:
    return abs(got - expected) <= 1e-12 + rel * abs(expected)


def _check_inference(got, what: str, n: int, k: int, expected: dict) -> None:
    """expected: {term: (coefficient, std_error, t_stat, p_value)}. Checks a column at a time,
    so a wrong standard error is reported before the t-stats and p-values it feeds."""
    from scipy.stats import t as tdist

    terms = list(expected)
    if not isinstance(got, pd.DataFrame):
        raise CheckFailed(f"{what}: expected a DataFrame (one row per coefficient), got a "
                          f"{type(got).__name__}.")
    if list(got.columns) != INF_COLS:
        raise CheckFailed(f"{what}: expected columns {INF_COLS}, got {list(got.columns)}.")
    if list(got.index) != terms:
        hint = (" There's no 'alpha' row: the design matrix needs the column of 1s first, as "
                "in ols." if "alpha" not in got.index else "")
        raise CheckFailed(f"{what}: expected rows {terms}, got {list(got.index)}.{hint}")
    for i, col in enumerate(INF_COLS):
        for term in terms:
            ev = expected[term][i]
            try:
                gv = float(got.loc[term, col])
            except (TypeError, ValueError):
                raise CheckFailed(f"{what}: {col} for {term} should be a number, got "
                                  f"{got.loc[term, col]!r}.") from None
            if _inf_close(gv, ev, 1e-6 if col == "p_value" else 1e-7):
                continue
            msg = f"{what}: wrong {col} for `{term}`. Expected {_num(ev)}, got {_num(gv)}."
            if col == "coefficient":
                msg += " The coefficients should be exactly what your ols gives."
            elif col == "std_error":
                for wrong, why in (
                        (ev * np.sqrt((n - k) / n),
                         f"That's dividing the squared residuals by n ({n}). Divide by n - k "
                         f"({n} - {k} = {n - k}), where k counts every coefficient."),
                        (ev * np.sqrt((n - k) / (n - k + 1)),
                         f"That's dividing by {n - k + 1}. k should count alpha too: it's the "
                         f"number of columns in the design matrix, {k} here."),
                        (ev ** 2, "That's the variance. The standard error is its square root."),
                ):
                    if _inf_close(gv, wrong, 1e-6):
                        msg += " " + why
                        break
            elif col == "p_value":
                t_ev = expected[term][2]
                if gv < 0 or gv > 1:
                    msg += (" A p-value is a probability, so it must be between 0 and 1. Use "
                            "the size of t, ignoring its sign: `t.abs()`.")
                else:
                    for wrong, why in (
                            (2 * tdist.sf(abs(t_ev), n - k),
                             "That's from the t-distribution (what statsmodels uses). The spec "
                             "uses the normal distribution: `2 * norm.sf(t.abs())`."),
                            (ev / 2, "That's one tail. A two-sided p-value counts both tails: "
                                     "multiply by 2."),
                            (1 - ev, "That's 1 − p, the chance of landing CLOSER to 0 than t. "
                                     "Use `norm.sf` (the tail beyond |t|), not `norm.cdf`."),
                    ):
                        if _inf_close(gv, wrong, 1e-6):
                            msg += " " + why
                            break
            raise CheckFailed(msg)


def s9_hand(ns):
    y, X = _s9_inputs()
    got = _fn(ns, "ols_inference")(y, X)
    _check_inference(got, "Hand example: eight days, one predictor", n=8, k=2, expected={
        "alpha": (0.0029842519685039396, 0.0017422779183799044, 1.7128449698076367,
                  0.086741064476218),
        "a": (1.2511811023622041, 0.13198696394205417, 9.47958089945539,
              2.5530639374319276e-21)})


def _s9_real_y():
    data = load_offline()
    port = data.reference["Portfolio"].pct_change().iloc[1:]
    return data, port - data.rf.reindex(port.index)


def s9_mean_only(ns):
    data, y = _s9_real_y()
    X = pd.DataFrame(index=y.index)                   # no factors at all
    got = _fn(ns, "ols_inference")(y, X)
    _check_inference(got, "No factors (X has no columns): alpha is the mean excess return, its "
                          "standard error is std / √n", n=1257, k=1, expected={
        "alpha": (0.00040796102723158936, 0.0004235119524594049, 0.9632810239769888,
                  0.33540651354934203)})


def s9_capm(ns):
    data, y = _s9_real_y()
    spy = data.reference["SPY"].pct_change().iloc[1:]
    X = (spy - data.rf.reindex(spy.index)).to_frame("SPY")
    got = _fn(ns, "ols_inference")(y, X)
    _check_inference(got, "Real data, portfolio on SPY (CAPM)", n=1257, k=2, expected={
        "alpha": (-0.0001527685148026668, 0.00013861714027817566, -1.1020896441528967,
                  0.27042270110076017),
        "SPY": (1.072745798256519, 0.010475100859709041, 102.4091140146135, 0.0)})


def s9_ff3(ns):
    data, y = _s9_real_y()
    X = data.factors3[FF3].reindex(y.index)
    got = _fn(ns, "ols_inference")(y, X)
    _check_inference(got, "Real data, portfolio on FF3", n=1257, k=4, expected={
        "alpha": (-9.484478067758043e-05, 4.00592830991019e-05, -2.367610534690442,
                  0.01790337119721742),
        "Mkt-RF": (0.9946914164307464, 0.0030017798251038325, 331.3672135818088, 0.0),
        "SMB": (0.4414221447410226, 0.005292687678700271, 83.40226583130311, 0.0),
        "HML": (0.15792465905544759, 0.0034914607550158685, 45.231686716962635, 0.0)})


def s9_ff5(ns):
    data, y = _s9_real_y()
    X = data.factors5[FF5].reindex(y.index)
    got = _fn(ns, "ols_inference")(y, X)
    _check_inference(got, "Real data, portfolio on FF5", n=1257, k=6, expected={
        "alpha": (-7.938616601622108e-05, 3.6725277897608135e-05, -2.1616219280233517,
                  0.03064732983707098),
        "Mkt-RF": (0.9950306657810333, 0.0028641902255638987, 347.40383404008463, 0.0),
        "SMB": (0.43678431744309737, 0.005544137091487271, 78.78310190304575, 0.0),
        "HML": (0.05854337755045489, 0.004801632049334748, 12.192391451270387,
                3.4125765363432225e-34),
        "RMW": (-0.033131490509106284, 0.0070333011441433314, -4.710660020109485,
                2.4691583996838232e-06),
        "CMA": (0.025328876824140416, 0.008214430457056646, 3.083461106226972,
                0.002046078535788016)})


def s9_unchanged(ns):
    y, X = _s9_inputs()
    y0, X0 = y.copy(), X.copy()
    _fn(ns, "ols_inference")(y, X)
    if list(X.columns) != list(X0.columns):
        raise CheckFailed(f"`ols_inference` changed the X it was given: its columns are now "
                          f"{list(X.columns)}. Insert the column of 1s into a copy.")
    assert_unchanged(X0, X, "ols_inference")
    assert_unchanged(y0, y, "ols_inference")


# ----------------------------------------------------------------- registry ---

SECTIONS = {
    1: ("Returns", [
        ("simple_returns", "hand example: two columns, four dates", s1_hand_example),
        ("simple_returns", "works on a single Series too", s1_series_input),
        ("simple_returns", "leaves its input unchanged", s1_input_unchanged),
        ("simple_returns", "real data: 1,257 days of IWM and SPY", s1_real_data),
    ]),
    2: ("Building the portfolio", [
        ("buy_and_hold_value", "hand example: 60/40, $100", s2_bh_hand),
        ("buy_and_hold_value", "weights listed in a different order from the columns",
         s2_bh_order),
        ("buy_and_hold_value", "starting capital of $1,000", s2_bh_capital),
        ("buy_and_hold_value", "leaves its inputs unchanged", s2_bh_unchanged),
        ("buy_and_hold_value", "real data: matches the CSV's 60/40 check balances",
         s2_bh_real),
        ("buy_and_hold_value", "real data: matches the CSV's 100% SPY check balances",
         s2_bh_benchmark),
        ("rebalanced_value", "hand example: 60/40, $100", s2_reb_hand),
        ("rebalanced_value", "one asset: equals buy and hold", s2_reb_one_asset),
        ("rebalanced_value", "leaves its inputs unchanged", s2_reb_unchanged),
        ("rebalanced_value", "real data: 60/40 IWM/SPY, 1,258 days", s2_reb_real),
    ]),
    3: ("Drawdowns", [
        ("drawdown_series", "hand example: 100, 120, 90, 108", s3_dd_hand),
        ("drawdown_series", "compares with the peak so far, not the overall peak",
         s3_dd_running_peak),
        ("drawdown_series", "leaves its input unchanged", s3_dd_unchanged),
        ("drawdown_series", "real data: portfolio, 1,258 days", s3_dd_real),
        ("max_drawdown", "never recovers: recovery is None", s3_mdd_unrecovered),
        ("max_drawdown", "recovers, with a weekend in between", s3_mdd_recovered),
        ("max_drawdown", "getting back to exactly the old peak counts as recovered",
         s3_mdd_exact),
        ("max_drawdown", "the overall high comes after the trough", s3_mdd_late_high),
        ("max_drawdown", "leaves its input unchanged", s3_mdd_unchanged),
        ("max_drawdown", "real data: portfolio and SPY", s3_mdd_real),
    ]),
    4: ("Growth and volatility", [
        ("total_return", "hand examples: +25% then −20%, and +10% then −10%", s4_tr_hand),
        ("total_return", "real data: portfolio and SPY", s4_tr_real),
        ("total_return", "leaves its input unchanged", s4_tr_unchanged),
        ("cagr", "exactly 4 years, ignoring the values in between", s4_cagr_exact),
        ("cagr", "a falling value gives a negative CAGR", s4_cagr_negative),
        ("cagr", "real data: calendar years (days ÷ 365.25)", s4_cagr_real),
        ("cagr", "leaves its input unchanged", s4_cagr_unchanged),
        ("annualised_volatility", "hand example: four daily returns", s4_vol_hand),
        ("annualised_volatility", "real data: portfolio and SPY", s4_vol_real),
        ("annualised_volatility", "leaves its input unchanged", s4_vol_unchanged),
    ]),
    5: ("Return per unit of risk", [
        ("excess_returns", "Series: rf has an extra date", s5_ex_series),
        ("excess_returns", "DataFrame: subtract rf from every column by date", s5_ex_frame),
        ("excess_returns", "leaves its inputs unchanged", s5_ex_unchanged),
        ("excess_returns", "real data: portfolio returns minus rf", s5_ex_real),
        ("sharpe_ratio", "hand example", s5_sharpe_hand),
        ("sharpe_ratio", "zero volatility gives NaN, not infinity", s5_sharpe_flat),
        ("sharpe_ratio", "real data: portfolio and SPY", s5_sharpe_real),
        ("sharpe_ratio", "leaves its inputs unchanged", s5_sharpe_unchanged),
        ("sortino_ratio", "hand example", s5_sortino_hand),
        ("sortino_ratio", "no shortfalls gives NaN, not infinity", s5_sortino_no_losses),
        ("sortino_ratio", "real data: portfolio and SPY", s5_sortino_real),
        ("sortino_ratio", "leaves its inputs unchanged", s5_sortino_unchanged),
        ("rolling_sharpe", "hand example: window of 3", s5_rolling_hand),
        ("rolling_sharpe", "real data: 63-day and 21-day windows", s5_rolling_real),
        ("rolling_sharpe", "leaves its inputs unchanged", s5_rolling_unchanged),
    ]),
    6: ("Market exposure (CAPM)", [
        ("capm", "hand example: beta 1.2, alpha 0.001", s6_hand),
        ("capm", "uses only the dates both series share", s6_shared_dates),
        ("capm", "SPY against itself: beta 1, alpha 0, R² 1", s6_self),
        ("capm", "real data: portfolio against SPY", s6_real),
        ("capm", "leaves its inputs unchanged", s6_unchanged),
    ]),
    7: ("Factor models", [
        ("ols", "exact recipe: recovers alpha 0.002, a 1.5, b −0.5", s7_ols_exact),
        ("ols", "recipe plus noise: coefficients, fitted, residuals, R²", s7_ols_noisy),
        ("ols", "one predictor gives the same answer as your capm", s7_ols_matches_capm),
        ("ols", "leaves its inputs unchanged", s7_ols_unchanged),
        ("factor_regression", "real data: portfolio on FF3", s7_fr_ff3),
        ("factor_regression", "real data: portfolio on FF5", s7_fr_ff5),
        ("factor_regression", "uses only the factors named", s7_fr_names),
        ("factor_regression", "skips a day where a factor is missing", s7_fr_gap),
        ("factor_regression", "leaves its inputs unchanged", s7_fr_unchanged),
    ]),
    8: ("Exposures over time", [
        ("rolling_betas", "hand example: a's loading switches from 1 to 2 halfway", s8_hand),
        ("rolling_betas", "real data: FF3, 63-day and 21-day windows", s8_real),
        ("rolling_betas", "a missing factor day: clean first, then slide the window", s8_gap),
        ("rolling_betas", "leaves its inputs unchanged", s8_unchanged),
    ]),
    9: ("Is the alpha real?", [
        ("ols_inference", "hand example: eight days, one predictor", s9_hand),
        ("ols_inference", "no factors: alpha is the mean, standard error is std / √n",
         s9_mean_only),
        ("ols_inference", "real data: CAPM on SPY", s9_capm),
        ("ols_inference", "real data: FF3", s9_ff3),
        ("ols_inference", "real data: FF5", s9_ff5),
        ("ols_inference", "leaves its inputs unchanged", s9_unchanged),
    ]),
}


def run_checks(section: int, ns: dict) -> None:
    if section not in SECTIONS:
        print(f"No checks for Section {section} yet.")
        return
    title, tests = SECTIONS[section]
    print(f"Section {section}: {title}\n")
    passed = 0
    for fn_name, label, test in tests:
        try:
            test(ns)
        except NotImplementedError:
            print(f"  NOT WRITTEN YET  {fn_name}: {label}")
            continue
        except CheckFailed as exc:
            print(f"  FAIL  {fn_name}: {label}\n        {exc}")
            continue
        except Exception as exc:  # their code crashed
            print(f"  ERROR {fn_name}: {label}\n        Your code raised "
                  f"{type(exc).__name__}: {exc}")
            continue
        passed += 1
        print(f"  PASS  {fn_name}: {label}")
    print(f"\n{passed} of {len(tests)} passed.")
