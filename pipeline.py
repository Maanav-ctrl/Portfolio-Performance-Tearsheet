"""Runs your functions (from metrics.py) in order and collects the results.

Plumbing, not an exercise. A step whose function isn't written yet is skipped,
so the tearsheet always works and lights up section by section. Steps are
added here as each section is completed.
"""
from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass, field

import pandas as pd

from data import FF3_COLS, FF5_COLS, MarketData

SECTIONS = {
    1: ("Returns", ["simple_returns"]),
    2: ("Building the portfolio", ["buy_and_hold_value", "rebalanced_value"]),
    3: ("Drawdowns", ["drawdown_series", "max_drawdown"]),
    4: ("Growth and volatility", ["total_return", "cagr", "annualised_volatility"]),
    5: ("Return per unit of risk", ["excess_returns", "sharpe_ratio", "sortino_ratio",
                                    "rolling_sharpe"]),
    6: ("Market exposure (CAPM)", ["capm"]),
    7: ("Factor models", ["ols", "factor_regression"]),
    8: ("Exposures over time", ["rolling_betas"]),
    9: ("Is the alpha real?", ["ols_inference"]),
}


def load_metrics():
    """Import metrics.py fresh, so a new export shows up without restarting."""
    try:
        import metrics
        return importlib.reload(metrics)
    except ModuleNotFoundError:
        return None


def is_written(metrics, name: str) -> bool:
    fn = getattr(metrics, name, None) if metrics else None
    if fn is None:
        return False
    try:
        return "raise NotImplementedError" not in inspect.getsource(fn)
    except (OSError, TypeError):
        return True


def section_status(metrics) -> dict[int, bool]:
    return {n: all(is_written(metrics, f) for f in fns) for n, (_, fns) in SECTIONS.items()}


@dataclass
class Analysis:
    data: MarketData
    weights: pd.Series
    benchmark: str
    capital: float
    rebalance: str
    window: int
    built: dict[int, bool] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    # Section 1
    asset_returns: pd.DataFrame | None = None
    # Section 2
    buy_and_hold: pd.Series | None = None
    rebalanced: pd.Series | None = None
    portfolio_value: pd.Series | None = None
    benchmark_value: pd.Series | None = None
    # Section 3
    portfolio_drawdown: pd.Series | None = None
    benchmark_drawdown: pd.Series | None = None
    portfolio_max_dd: dict | None = None
    benchmark_max_dd: dict | None = None
    # Section 4 onwards: daily returns of the two value series, and a table of
    # performance figures, {"Portfolio": {"CAGR": 0.10, ...}, benchmark: {...}}
    portfolio_returns: pd.Series | None = None
    benchmark_returns: pd.Series | None = None
    performance: dict = field(default_factory=dict)
    # Section 5: rolling Sharpe, one column per series
    rolling_sharpe: pd.DataFrame | None = None
    # Section 6: CAPM regression of the portfolio on the benchmark, plus the
    # excess-return pairs behind it (for the scatter plot)
    capm: dict | None = None
    capm_points: pd.DataFrame | None = None
    # Section 7: Fama-French regressions of the portfolio
    ff3: dict | None = None
    ff5: dict | None = None
    # Section 8: FF3 loadings of the portfolio over a trailing window, one row per
    # window (labelled by its last date), one column per factor
    rolling_betas: pd.DataFrame | None = None
    # Section 9: coefficient / std_error / t_stat / p_value tables for "CAPM", "FF3"
    # and "FF5", and the number of days behind each
    inference: dict = field(default_factory=dict)
    inference_days: dict = field(default_factory=dict)


def _call(analysis: Analysis, metrics, name: str, *args):
    """Run one of your functions; record a readable problem if it fails."""
    if not is_written(metrics, name):
        return None
    try:
        return getattr(metrics, name)(*args)
    except NotImplementedError:
        return None
    except Exception as exc:
        analysis.problems.append(f"`{name}` raised {type(exc).__name__}: {exc}")
        return None


def run_analysis(data: MarketData, weights: pd.Series, benchmark: str,
                 capital: float, rebalance: str, window: int) -> Analysis:
    metrics = load_metrics()
    a = Analysis(data, weights, benchmark, capital, rebalance, window,
                 built=section_status(metrics))

    tickers = list(dict.fromkeys([*weights.index, benchmark]))
    prices = data.prices[tickers]

    # Section 1: daily returns of every ticker, portfolio holdings and benchmark
    a.asset_returns = _call(a, metrics, "simple_returns", prices)

    # Section 2: dollar value of the portfolio under both rules, and of the benchmark
    holdings = prices[list(weights.index)]
    a.buy_and_hold = _call(a, metrics, "buy_and_hold_value", holdings, weights, capital)
    a.rebalanced = _call(a, metrics, "rebalanced_value", holdings, weights, capital)
    a.portfolio_value = a.rebalanced if rebalance == "Rebalance daily" else a.buy_and_hold
    a.benchmark_value = _call(a, metrics, "buy_and_hold_value", prices[[benchmark]],
                              pd.Series({benchmark: 1.0}), capital)

    # Section 3: drawdowns of both value series
    if a.portfolio_value is not None and a.benchmark_value is not None:
        a.portfolio_drawdown = _call(a, metrics, "drawdown_series", a.portfolio_value)
        a.benchmark_drawdown = _call(a, metrics, "drawdown_series", a.benchmark_value)
        a.portfolio_max_dd = _call(a, metrics, "max_drawdown", a.portfolio_value)
        a.benchmark_max_dd = _call(a, metrics, "max_drawdown", a.benchmark_value)

        # Daily returns of the value series, used from Section 4 on
        a.portfolio_returns = _call(a, metrics, "simple_returns", a.portfolio_value)
        a.benchmark_returns = _call(a, metrics, "simple_returns", a.benchmark_value)

        # Section 4: growth and volatility
        for label, value, rets in (("Portfolio", a.portfolio_value, a.portfolio_returns),
                                   (benchmark, a.benchmark_value, a.benchmark_returns)):
            row = a.performance.setdefault(label, {})
            for title, fn, arg in (("Total return", "total_return", value),
                                   ("CAGR", "cagr", value),
                                   ("Annualised volatility", "annualised_volatility", rets)):
                result = _call(a, metrics, fn, arg) if arg is not None else None
                if result is not None:
                    row[title] = float(result)

        # Section 5: risk-adjusted ratios and the rolling Sharpe ratio
        rolling = {}
        for label, rets in (("Portfolio", a.portfolio_returns), (benchmark, a.benchmark_returns)):
            if rets is None:
                continue
            row = a.performance.setdefault(label, {})
            for title, fn in (("Sharpe ratio", "sharpe_ratio"), ("Sortino ratio", "sortino_ratio")):
                result = _call(a, metrics, fn, rets, data.rf)
                if result is not None:
                    row[title] = float(result)
            series = _call(a, metrics, "rolling_sharpe", rets, data.rf, window)
            if series is not None:
                rolling[label] = series
        if rolling:
            a.rolling_sharpe = pd.DataFrame(rolling)

        # Section 6: market exposure of the portfolio
        if a.portfolio_returns is not None and a.benchmark_returns is not None:
            a.capm = _call(a, metrics, "capm", a.portfolio_returns, a.benchmark_returns, data.rf)
            if a.capm is not None:
                y = _call(a, metrics, "excess_returns", a.portfolio_returns, data.rf)
                x = _call(a, metrics, "excess_returns", a.benchmark_returns, data.rf)
                if x is not None and y is not None:
                    a.capm_points = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()

        # Section 7: factor models of the portfolio
        if a.portfolio_returns is not None:
            a.ff3 = _call(a, metrics, "factor_regression", a.portfolio_returns,
                          data.factors3, data.rf, FF3_COLS)
            a.ff5 = _call(a, metrics, "factor_regression", a.portfolio_returns,
                          data.factors5, data.rf, FF5_COLS)

            # Section 8: how those exposures moved over time (needs at least one full
            # window; the tearsheet explains when the sample is too short)
            if len(a.portfolio_returns) >= window:
                a.rolling_betas = _call(a, metrics, "rolling_betas", a.portfolio_returns,
                                        data.factors3, data.rf, FF3_COLS, window)

        # Section 9: standard errors, t-stats and p-values for the three regressions.
        # The lining-up is plumbing; ols_inference takes y and X already aligned.
        if a.portfolio_returns is not None and is_written(metrics, "ols_inference"):
            designs = {}
            if a.capm_points is not None:
                designs["CAPM"] = (a.capm_points["y"],
                                   a.capm_points[["x"]].rename(columns={"x": benchmark}))
            y = _call(a, metrics, "excess_returns", a.portfolio_returns, data.rf)
            if y is not None:
                for model, table, cols in (("FF3", data.factors3, FF3_COLS),
                                           ("FF5", data.factors5, FF5_COLS)):
                    both = pd.concat([y.rename("y"), table[cols]], axis=1).dropna()
                    designs[model] = (both["y"], both[cols])
            for model, (y_m, X_m) in designs.items():
                result = _call(a, metrics, "ols_inference", y_m, X_m)
                if result is not None:
                    a.inference[model] = result
                    a.inference_days[model] = len(y_m)

    return a
