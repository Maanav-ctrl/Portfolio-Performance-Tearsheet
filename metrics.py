"""GENERATED FILE - do not edit by hand.

Made by export.py from the `# export` cells in workbook.ipynb.
Edit the notebook, then run `python export.py` again.
"""
import math

import numpy as np
import pandas as pd


def simple_returns(prices):
    """Daily simple returns from a table (or Series) of prices.

    prices: DataFrame or Series of prices, dates as the index, oldest first.
    Returns: the same type and columns, in decimals, with the first date removed.
    """
    return prices.pct_change().dropna()


def buy_and_hold_value(prices, weights, capital):
    """Value of a portfolio invested once on the first date and never traded.

    prices: DataFrame of prices, one column per ticker in weights.
    weights: Series, ticker -> fraction of capital, totalling 1.
    capital: starting amount in dollars.
    Returns: Series of values in dollars on every date; the first value equals capital.
    """
    return ((prices / prices.iloc[0])*weights).sum(axis=1)*capital
    


def rebalanced_value(prices, weights, capital):
    """Value of a portfolio traded back to its target weights at every close.

    Same inputs as buy_and_hold_value.
    Returns: Series of values in dollars on every date; the first value equals capital.
    """
    returns = simple_returns(prices)
    vals = ((returns*weights).sum(axis=1) + 1).cumprod()*capital
    start = pd.Series([capital], index=prices.index[:1])
    return pd.concat([start, vals])


def drawdown_series(value):
    """How far below its highest value so far the Series is, on every date.

    value: Series of positive values, dates as the index, oldest first.
    Returns: Series on the same dates, decimals, all <= 0 (0 at a new high).
    """
    return value / value.cummax() - 1


def max_drawdown(value):
    """The worst fall from a high, and when it started, bottomed and recovered.

    value: Series of positive values, dates as the index, oldest first.
    Returns: dict with keys depth, peak_date, trough_date, recovery_date,
             days_peak_to_trough, days_trough_to_recovery
             (recovery_date and days_trough_to_recovery are None if it never recovered).
    """
    dd = drawdown_series(value)
    trough_date = dd.idxmin()
    depth = dd.loc[trough_date]
    before = value.loc[:trough_date]
    peak_date = before.idxmax()
    peak_value = value.loc[peak_date]
    after = value.loc[trough_date:]

    recovered = after[after >= peak_value]

    if recovered.empty:
        recovery_date = None
        days_trough_to_recovery = None
    else:
        recovery_date = recovered.index[0]
        days_trough_to_recovery = (recovery_date - trough_date).days
    
    days_peak_to_trough = (trough_date - peak_date).days
    result = {
    "depth": depth,
    "peak_date": peak_date,
    "trough_date": trough_date,
    "recovery_date": recovery_date,
    "days_peak_to_trough": days_peak_to_trough,
    "days_trough_to_recovery": days_trough_to_recovery,
}
    return result


def total_return(value):
    """Total gain or loss from the first value to the last, as a decimal.

    value: Series of values, dates as the index, oldest first.
    Returns: a single number.
    """
    return value.iloc[-1] / value.iloc[0] - 1


def cagr(value):
    """Compound annual growth rate, counting years as calendar days / 365.25.

    value: Series of values, dates as the index, oldest first.
    Returns: a single number, in decimals per year.
    """
    calendar_days = (value.index[-1] - value.index[0]).days
    years = calendar_days/365.25
    res = (value.iloc[-1]/value.iloc[0])**(1/years) - 1
    return res


def annualised_volatility(returns):
    """Sample standard deviation of daily returns, scaled to a year with sqrt(252).

    returns: Series of daily returns, in decimals.
    Returns: a single number, in decimals per year.
    """
    return returns.std() * np.sqrt(252)
    


def excess_returns(returns, rf):
    """Returns minus the risk-free return on the same date.

    returns: Series or DataFrame of daily returns (decimals), dates as the index.
    rf: Series of daily risk-free returns (decimals); may contain extra dates.
    Returns: same type and columns as returns, on exactly the dates of returns.
    """
    return returns.sub(rf.reindex(returns.index), axis=0)


def sharpe_ratio(returns, rf):
    """Annualised Sharpe ratio: mean excess return / its sample std x sqrt(252).

    Returns: a single number, or NaN if the standard deviation is zero.
    """
    excess = excess_returns(returns, rf)
    sd = excess.std()
    if sd == 0:
        return float('nan')
    sharpe = excess.mean() / sd * np.sqrt(252)
    return sharpe


def sortino_ratio(returns, rf):
    """Annualised Sortino ratio: mean excess return / downside deviation x sqrt(252).

    Downside deviation = sqrt(mean over all days of min(excess, 0) squared).
    Returns: a single number, or NaN if the downside deviation is zero.
    """
    excess = excess_returns(returns, rf)
    downside_deviation = np.sqrt((excess.clip(upper=0)**2).mean())
    if downside_deviation == 0:
        return float('nan')
    sortino = excess.mean() / downside_deviation * np.sqrt(252)
    return sortino
    


def rolling_sharpe(returns, rf, window):
    """Sharpe ratio over the last `window` days, for every date.

    Returns: Series on the dates of returns; the first window - 1 values are NaN.
    """
    excess = excess_returns(returns, rf)
    roll = excess.rolling(window)
    rsharpe = roll.mean() / roll.std() * np.sqrt(252)
    return rsharpe


def capm(asset_returns, benchmark_returns, rf):
    """Regress the asset's excess returns on the benchmark's.

    Returns: dict with keys alpha (daily), alpha_annual, beta, r2,
             fitted (Series), residuals (Series), on the dates both series share.
    """
    y = excess_returns(asset_returns, rf)
    x = excess_returns(benchmark_returns, rf)
    data = pd.concat([x,y], axis=1, keys=['x','y']).dropna()
    x, y = data['x'], data['y']
    beta = x.cov(y) / x.var()
    alpha = y.mean() - beta * x.mean()
    fitted = beta * x + alpha
    residuals = y - fitted
    r2 = 1 - (residuals**2).sum() / ((y - y.mean())**2).sum()

    res = {
        'alpha':alpha,
        'alpha_annual':alpha * 252,
        'beta':beta,
        'r2': r2,
        'fitted': fitted,
        'residuals': residuals
    }
    return res


def ols(y, X):
    """Least-squares fit of y on the columns of X plus an intercept named "alpha".

    y: Series. X: DataFrame of predictors on the same dates, in the same order.
    Returns: dict with keys coefficients (Series: alpha, then X's columns),
             fitted (Series), residuals (Series), r2, n.
    """
    x = X.copy()
    x.insert(0, 'alpha', 1.0)
    loads = np.linalg.lstsq(x, y, rcond=None)
    coefficients = pd.Series(loads[0], index = x.columns)
    fitted = x @ coefficients
    residuals = y - fitted
    ssr = ((residuals)**2).sum()
    sst = ((y - y.mean())**2).sum()
    r2 = 1 - ssr/sst

    res = {
        'coefficients': coefficients,
        'fitted': fitted,
        'residuals': residuals,
        'r2': r2,
        'n': len(y)    
    }
    
    return res


def factor_regression(asset_returns, factors, rf, names):
    """Regress the asset's excess returns on the named factor columns.

    Returns: the dictionary from ols.
    """
    excess = excess_returns(asset_returns, rf)
    data = pd.concat([excess.rename('y'), factors[names]], axis = 1).dropna()

    return ols(data['y'],data[names])


def rolling_betas(asset_returns, factors, rf, names, window):
    """Factor loadings from ols on each trailing window of `window` days.

    Returns: DataFrame with one row per full window, labelled by the window's LAST
             date, and one column per name in `names` (no alpha).
    """
    excess = excess_returns(asset_returns, rf)
    data = pd.concat([excess.rename('y'), factors[names]], axis=1).dropna()
    rows = []
    for i in range(window, len(data) + 1):
        roll = data.iloc[i - window: i]
        regr = ols(roll['y'], roll[names])
        row = regr['coefficients'][names].to_dict()
        row['date'] = roll.index[-1]
        rows.append(row)

    res = pd.DataFrame(rows).set_index('date')
    return res


from scipy.stats import norm


def ols_inference(y, X):
    """ols plus a standard error, t-stat and two-sided p-value for every coefficient.

    y: Series. X: DataFrame of predictors on the same dates (may have no columns).
    Returns: DataFrame, rows "alpha" then X's columns, columns
             ["coefficient", "std_error", "t_stat", "p_value"].
    """
    res = ols(y,X)
    coef = res['coefficients']
    resid = res['residuals']
    x = X.copy()
    x.insert(0, 'alpha', 1.0)
    n, k = x.shape
    s2 = (resid ** 2).sum() / (n - k)

    xtx = x.T @ x
    inv = np.linalg.inv(xtx)
    cov = s2 * inv
    se = pd.Series(np.sqrt(np.diag(cov)), index = x.columns)
    t = coef / se
    p = pd.Series(2 * norm.sf(t.abs()), index=x.columns)
    return pd.DataFrame({'coefficient': coef, 'std_error': se, 't_stat': t, "p_value": p})
