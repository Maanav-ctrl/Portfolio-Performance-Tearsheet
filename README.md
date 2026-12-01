# Portfolio Performance Tearsheet

An interactive performance tearsheet, built with Streamlit. It builds a portfolio from any tickers and weights and shows four things:

- how it performed
- how risky it was
- what its returns were really exposed to
- whether any outperformance or underperformance is statistically real

Every calculation is written from scratch in pandas and numpy. No finance or statistics library computes the results. Each function is tested against hand-worked examples and reference values.

It's based on the beginner "Quant Trader: Intro – Trading Dashboard" project from Roman Paolucci's Quant Guild series. This version builds the portfolio from prices rather than an uploaded returns file, and adds rolling factor exposures and significance tests.

![Tearsheet overview](docs/overview.png)

## What it shows

| Section                    | What it measures                                                                     | Key method                                                                                  |
| -------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| 1. Returns                 | daily simple returns per ticker                                                      | `pct_change`                                                                              |
| 2. Building the portfolio  | growth of the starting capital, buy-and-hold vs daily rebalancing                    | weights × growth factors, `cumprod`                                                      |
| 3. Drawdowns               | distance below the running peak; worst drawdown with peak, trough and recovery dates | `cummax`                                                                                  |
| 4. Growth and volatility   | total return, CAGR, annualised volatility                                            | CAGR over calendar days / 365.25; volatility = sample std × √252                          |
| 5. Return per unit of risk | Sharpe and Sortino ratios, rolling Sharpe                                            | excess returns over the daily risk-free rate; Sortino uses downside deviation over all days |
| 6. Market exposure (CAPM)  | beta, alpha and R² against the benchmark                                            | β = cov / var on shared dates                                                              |
| 7. Factor models           | Fama–French 3- and 5-factor loadings                                                | least squares, b = (XᵀX)⁻¹Xᵀy, solved with `np.linalg.lstsq`                          |
| 8. Exposures over time     | factor loadings on a trailing window                                                 | one regression per window, labelled by the window's last day                                |
| 9. Is the alpha real?      | standard errors, t-stats, p-values, 95% intervals                                    | SE = √diag(s²(XᵀX)⁻¹), two-sided normal p-values                                       |

![Rolling factor exposures](docs/exposures.png)

![Alpha with confidence intervals](docs/alpha.png)

## How it's built

I wrote every calculation in `workbook.ipynb`, tested by `check.py`. The data loading and Streamlit interface were built with AI assistance.

```
workbook.ipynb   every calculation, one function per cell, each marked "# export"
export.py        copies the "# export" cells into metrics.py
metrics.py       generated: the functions the app calls
check.py         73 tests across the 9 sections: hand-worked examples, real-data
                 reference values, and checks that no function changes its inputs
data.py          offline sample data, or live prices (yfinance) plus Fama–French
                 factors downloaded from Kenneth French's Data Library
pipeline.py      calls the functions in order and collects the results
app.py           the Streamlit front end
```

Run the tests for any section from the notebook with `run_checks(N, globals())`.

## Running it

```
pip install -r requirements.txt
streamlit run app.py
```

- **Offline sample.** IWM/SPY from 2020-01-02 to 2024-12-31, from `portfolio_inputs.csv`. It works without an internet connection.
- **Live download.** Any tickers and dates. Fama–French data is published about two months behind, so a live analysis ends on the latest factor date, and the page says so.

## Conventions

- **Returns:** simple returns, from adjusted closes.
- **Annualising:** 252 trading days a year, with volatility scaled by √252. CAGR uses calendar days / 365.25.
- **Risk-free rate:** the daily RF series from Kenneth French's data. The factor returns are already excess or long–short, so rf isn't subtracted from them.
- **Sortino:** downside deviation is the root-mean-square of min(excess return, 0) over all days.
- **p-values:** from the normal distribution. With over 1,000 observations this matches the t-distribution to about three decimal places.

## Findings

These results use the offline sample: a 60% IWM / 40% SPY portfolio, held with buy and hold from 2 January 2020 to 31 December 2024, benchmarked against SPY.

**Performance.** $100 in the portfolio grew to $163.13 (+63.1%), compared with $194.58 (+94.6%) for SPY. SPY was better on every return and risk measure:

| Measure               | Portfolio | SPY    |
| --------------------- | --------- | ------ |
| CAGR                  | 10.29%    | 14.25% |
| Annualised volatility | 23.8%     | 21.0%  |
| Sharpe ratio          | 0.43      | 0.63   |
| Sortino ratio         | 0.60      | 0.87   |

Buy and hold finished marginally ahead of daily rebalancing, at $163.13 against $163.07. Because SPY outperformed IWM, the buy-and-hold weights drifted towards SPY, from 40% to 48% of the portfolio.

**Drawdowns.** The portfolio and SPY fell from the same peak (19 February 2020) to the same trough (23 March 2020). The portfolio's drawdown was deeper, at −37.9% against −33.7%, and it took 200 days to recover against SPY's 140. The return per unit of risk was also uneven over time. The 63-day rolling Sharpe ratio ranged from −5.0 to +6.1, and it was below zero in 31% of windows, meaning the portfolio earned less than cash over those three-month periods.

**What explains the returns.** Against SPY alone (CAPM), the portfolio has a beta of 1.07 and an R² of 0.89. The size factor (SMB) explains most of what is left:

| Factors in the regression | R²   |
| ------------------------- | ----- |
| Market only               | 0.924 |
| Market + SMB              | 0.991 |
| Market + HML              | 0.942 |

This fits a portfolio that is 60% small-cap equities, which shows up as an SMB loading of 0.44. Moving from three to five factors adds little. R² rises only from 0.9911 to 0.9925, and the RMW and CMA loadings are statistically significant but small (−0.03 and +0.03). Adjusted R² gives the same ranking, because with 1,257 observations the penalty for two extra variables is negligible.

The exposures weren't constant either. On 63-day windows, the SMB loading ranged from 0.28 (April 2020) to 0.55 (September 2021). Part of that movement came from weight drift, not trading: IWM fell from 60% to 52% of the buy-and-hold portfolio.

**Alpha.** The CAPM alpha of −3.85% a year isn't significant at the 5% level (t = −1.10, p = 0.27). Once the Fama–French factors are included, the alpha is smaller but significant:

| Model | Alpha per year | t      | p     |
| ----- | -------------- | ------ | ----- |
| CAPM  | −3.85%        | −1.10 | 0.27  |
| FF3   | −2.39%        | −2.37 | 0.018 |
| FF5   | −2.00%        | −2.16 | 0.031 |

The factors cut the unexplained volatility from 7.8% to 2.25% a year, which shrinks the standard error of alpha by a factor of about 3.5. So the portfolio earned about 2.4% a year less than a portfolio with the same factor exposures would have, and that shortfall is statistically significant.

**Limitation.** The sample covers only five years, and much of it is shaped by a single event, the 2020 crash and recovery. The betas, drawdowns and alpha estimates describe this period and may not hold in different market conditions. Five years is also short for judging alpha: at the size and noise level of the CAPM alpha, about 16 years of data would be needed for it to reach significance.

## Data sources

- Prices: Yahoo Finance, via `yfinance`
- Factors and risk-free rate: [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
