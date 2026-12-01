"""Portfolio performance tearsheet (Streamlit).

Run from this folder with:

    streamlit run app.py

Front end only. Every number comes from your functions in metrics.py, which
export.py copies out of workbook.ipynb.
"""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import pipeline
from data import DataError, load_live, load_offline, make_weights

OFFLINE_TICKERS = {"IWM", "SPY"}
FF5_ORDER = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
OFFLINE_START, OFFLINE_END = date(2020, 1, 2), date(2024, 12, 31)

st.set_page_config(page_title="Portfolio Performance", layout="wide")


@st.cache_data(show_spinner="Loading market data...", ttl=3600)
def get_data(source: str, tickers: tuple, start: date, end: date):
    if source == "offline":
        return load_offline(start, end)
    return load_live(list(tickers), start, end)


METRICS_FILE = Path(__file__).with_name("metrics.py")


@st.cache_data(show_spinner="Running the analysis...", max_entries=20)
def get_analysis(source: str, tickers: tuple, start: date, end: date, weight_items: tuple,
                 benchmark: str, capital: float, rebalance: str, window: int,
                 metrics_version: float):
    """Cached, so clicking around the page doesn't redo every calculation.
    metrics_version (metrics.py's modified time) starts a fresh entry after an export."""
    data = get_data(source, tickers, start, end)
    weights = pd.Series(dict(weight_items), name="weight")
    return pipeline.run_analysis(data, weights, benchmark, capital, rebalance, window)


# Fixed series colours, in order, so every chart is consistent and the lines are
# easy to tell apart. The portfolio is always blue and the benchmark orange.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
PORTFOLIO_COLOUR, BENCHMARK_COLOUR = PALETTE[0], PALETTE[1]


def style(fig: go.Figure, title: str, y_title: str, y_format: str = "") -> go.Figure:
    fig.update_layout(title=title, height=400, margin=dict(l=10, r=10, t=50, b=40),
                      yaxis_title=y_title, yaxis_tickformat=y_format, hovermode="x unified",
                      legend=dict(orientation="h", x=0, xanchor="left", y=-0.12, yanchor="top"))
    return fig


def line_chart(df: pd.DataFrame, title: str, y_title: str, y_format: str = "",
               colours: list[str] | None = None) -> go.Figure:
    colours = colours or PALETTE
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=str(col), mode="lines",
                                 line=dict(color=colours[i % len(colours)], width=1.6)))
    return style(fig, title, y_title, y_format)


def not_built(section: int) -> None:
    title, fns = pipeline.SECTIONS[section]
    st.info(f"**Section {section}: {title}** isn't built yet. It appears here once "
            f"{', '.join(f'`{f}`' for f in fns)} pass their checks and are exported.")


# ---------------------------------------------------------------- sidebar ---

with st.sidebar:
    st.header("Portfolio")
    source_label = st.radio("Data source", ["Offline sample (IWM/SPY, 2020-2024)",
                                            "Live download"])
    source = "offline" if source_label.startswith("Offline") else "live"

    holdings = st.data_editor(
        pd.DataFrame({"Ticker": ["IWM", "SPY"], "Weight %": [60.0, 40.0]}),
        num_rows="dynamic", hide_index=True, use_container_width=True, key="holdings",
    )
    benchmark = st.text_input("Benchmark", "SPY").strip().upper()

    if source == "offline":
        lo, hi = OFFLINE_START, OFFLINE_END
    else:
        lo, hi = date(1995, 1, 1), date.today()
    c1, c2 = st.columns(2)
    start = c1.date_input("Start", OFFLINE_START, min_value=lo, max_value=hi)
    end = c2.date_input("End", OFFLINE_END, min_value=lo, max_value=hi)

    capital = st.number_input("Starting capital ($)", min_value=1.0, value=100.0, step=100.0)
    rebalance = st.selectbox("Rebalancing", ["Buy and hold", "Rebalance daily"])
    window = st.select_slider("Rolling window (trading days)", [21, 63, 126, 252], value=63)

# ------------------------------------------------------------------- inputs ---

try:
    weights = make_weights(holdings["Ticker"], holdings["Weight %"])
    if not benchmark:
        raise DataError("Enter a benchmark ticker.")
    if start >= end:
        raise DataError("The start date must be before the end date.")
    tickers = tuple(dict.fromkeys([*weights.index, benchmark]))
    if source == "offline":
        extra = sorted(set(tickers) - OFFLINE_TICKERS)
        if extra:
            raise DataError(f"The offline sample only has IWM and SPY ({', '.join(extra)} "
                            f"isn't in it). Switch to Live download for other tickers.")
    data = get_data(source, tickers, start, end)
except DataError as exc:
    st.error(str(exc))
    st.stop()

version = METRICS_FILE.stat().st_mtime if METRICS_FILE.exists() else 0.0
analysis = get_analysis(source, tickers, start, end, tuple(weights.items()), benchmark,
                        float(capital), rebalance, int(window), version)

# ------------------------------------------------------------------- header ---

holding_text = ", ".join(f"{t} {w:.0%}" for t, w in weights.items())
st.title("Portfolio performance")
st.caption(f"{holding_text} vs {benchmark} · {rebalance.lower()} · "
           f"{data.prices.index[0]:%d %b %Y} to {data.prices.index[-1]:%d %b %Y} · "
           f"{len(data.prices):,} trading days · "
           f"{'offline sample' if source == 'offline' else 'live data'}")
if data.note:
    st.warning(data.note)
for problem in dict.fromkeys(analysis.problems):      # same error from both series shown once
    st.error(problem)

built = analysis.built
st.markdown(" ".join(
    f"{'✅' if built[n] else '⬜'} {n}. {title}" + ("&emsp;" if n < len(built) else "")
    for n, (title, _) in pipeline.SECTIONS.items()
))

# --------------------------------------------------------------- Section 0 ---

st.subheader("Prices")
st.plotly_chart(line_chart(data.prices[list(tickers)], "Adjusted closing prices", "Price ($)"),
                use_container_width=True)
with st.expander("Raw data"):
    st.write("Adjusted closing prices")
    st.dataframe(data.prices[list(tickers)], use_container_width=True)
    st.write("Fama-French factors and risk-free rate (decimals per day)")
    st.dataframe(data.factors5.join(data.rf), use_container_width=True)

# --------------------------------------------------------------- Section 1 ---

st.subheader("Daily returns")
if analysis.asset_returns is None:
    not_built(1)
else:
    rets = analysis.asset_returns
    pick = st.selectbox("Ticker", list(rets.columns), key="returns_ticker")
    left, right = st.columns([3, 2])
    pick_colour = PALETTE[list(rets.columns).index(pick) % len(PALETTE)]
    left.plotly_chart(line_chart(rets[[pick]], f"{pick} daily returns", "Return",
                                 y_format=".1%", colours=[pick_colour]),
                      use_container_width=True)
    hist = go.Figure(go.Histogram(x=rets[pick], nbinsx=80, name=pick,
                                  marker_color=PALETTE[list(rets.columns).index(pick) % len(PALETTE)]))
    hist.update_layout(title=f"How often each daily return happened ({pick})", height=380,
                       margin=dict(l=10, r=10, t=50, b=10), xaxis_tickformat=".1%",
                       xaxis_title="Daily return", yaxis_title="Number of days")
    right.plotly_chart(hist, use_container_width=True)
    summary = pd.DataFrame({
        "Best day": rets.max(), "Worst day": rets.min(),
        "Days up": (rets > 0).mean(), "Days down": (rets < 0).mean(),
    }).T
    st.dataframe(summary.style.format("{:.2%}"), use_container_width=True)

# --------------------------------------------------------------- Section 2 ---

st.subheader(f"Growth of ${capital:,.0f}")
pv, bv = analysis.portfolio_value, analysis.benchmark_value
if pv is None or bv is None:
    not_built(2)
else:
    pct = lambda v: f"{v / capital - 1:+.1%}"
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio final value", f"${pv.iloc[-1]:,.2f}", pct(pv.iloc[-1]))
    c2.metric(f"{benchmark} final value", f"${bv.iloc[-1]:,.2f}", pct(bv.iloc[-1]))
    diff = pv.iloc[-1] - bv.iloc[-1]
    c3.metric("Portfolio minus benchmark", f"{'-' if diff < 0 else '+'}${abs(diff):,.2f}")
    growth = pd.DataFrame({"Portfolio": pv, benchmark: bv})
    st.plotly_chart(line_chart(growth, f"Growth of ${capital:,.0f}", "Value ($)",
                               y_format="$,.0f",
                               colours=[PORTFOLIO_COLOUR, BENCHMARK_COLOUR]),
                    use_container_width=True)
    if analysis.buy_and_hold is not None and analysis.rebalanced is not None:
        bh, rb = analysis.buy_and_hold, analysis.rebalanced
        st.dataframe(pd.DataFrame({
            "Final value": [bh.iloc[-1], rb.iloc[-1]],
            "Total gain": [bh.iloc[-1] / capital - 1, rb.iloc[-1] / capital - 1],
        }, index=["Buy and hold", "Rebalance daily"]).style.format(
            {"Final value": "${:,.2f}", "Total gain": "{:+.2%}"}), use_container_width=True)

# --------------------------------------------------------------- Section 3 ---

st.subheader("Drawdowns")
pdd, bdd = analysis.portfolio_drawdown, analysis.benchmark_drawdown
pmd, bmd = analysis.portfolio_max_dd, analysis.benchmark_max_dd
if pdd is None or bdd is None:
    not_built(3)
else:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pdd.index, y=pdd, name="Portfolio", mode="lines",
                             fill="tozeroy", fillcolor="rgba(42, 120, 214, 0.25)",
                             line=dict(color=PORTFOLIO_COLOUR, width=1.6)))
    fig.add_trace(go.Scatter(x=bdd.index, y=bdd, name=benchmark, mode="lines",
                             line=dict(color=BENCHMARK_COLOUR, width=1.6)))
    st.plotly_chart(style(fig, "Distance below the previous peak", "Drawdown", ".0%"),
                    use_container_width=True)
    st.caption(f"On the last date the portfolio is {abs(pdd.iloc[-1]):.1%} below its "
               f"previous peak; {benchmark} is {abs(bdd.iloc[-1]):.1%} below.")

    if pmd is not None and bmd is not None:
        def row(m: dict) -> dict:
            day = lambda d: "Not recovered" if d is None else f"{pd.Timestamp(d):%d %b %Y}"
            days = lambda n: "-" if n is None else f"{n:,}"
            return {"Worst drawdown": f"{m['depth']:.2%}", "Peak": day(m["peak_date"]),
                    "Trough": day(m["trough_date"]), "Recovered": day(m["recovery_date"]),
                    "Days peak to trough": days(m["days_peak_to_trough"]),
                    "Days trough to recovery": days(m["days_trough_to_recovery"])}
        st.dataframe(pd.DataFrame({"Portfolio": row(pmd), benchmark: row(bmd)}),
                     use_container_width=True)

# --------------------------------------------------------------- Section 4 ---

st.subheader("Growth and volatility")
perf = analysis.performance
SECTION4 = ["Total return", "CAGR", "Annualised volatility"]
have4 = [k for k in SECTION4 if k in perf.get("Portfolio", {}) and k in perf.get(benchmark, {})]
if not have4:
    not_built(4)
else:
    cols = st.columns(len(have4))
    for col, key in zip(cols, have4):
        port, bench = perf["Portfolio"][key], perf[benchmark][key]
        col.metric(f"Portfolio {key.lower() if key != 'CAGR' else 'CAGR'}", f"{port:.2%}",
                   f"{(port - bench) * 100:+.2f} pts vs {benchmark}",
                   delta_color="inverse" if key == "Annualised volatility" else "normal")
    table = pd.DataFrame({"Portfolio": {k: perf["Portfolio"][k] for k in have4},
                          benchmark: {k: perf[benchmark][k] for k in have4}})
    st.dataframe(table.style.format("{:.2%}"), use_container_width=True)
    if "Annualised volatility" in have4:
        st.caption("For volatility the arrow colours are reversed: more volatility than the "
                   "benchmark shows in red.")

# --------------------------------------------------------------- Section 5 ---

st.subheader("Return per unit of risk")
SECTION5 = ["Sharpe ratio", "Sortino ratio"]
have5 = [k for k in SECTION5 if k in perf.get("Portfolio", {}) and k in perf.get(benchmark, {})]
if not have5 and analysis.rolling_sharpe is None:
    not_built(5)
else:
    if have5:
        cols = st.columns(len(have5))
        for col, key in zip(cols, have5):
            port, bench = perf["Portfolio"][key], perf[benchmark][key]
            col.metric(f"Portfolio {key}", f"{port:.2f}", f"{port - bench:+.2f} vs {benchmark}")
        table = pd.DataFrame({"Portfolio": {k: perf["Portfolio"][k] for k in have5},
                              benchmark: {k: perf[benchmark][k] for k in have5}})
        st.dataframe(table.style.format("{:.2f}"), use_container_width=True)
    rs = analysis.rolling_sharpe
    if rs is not None and not rs["Portfolio"].notna().any():
        st.info(f"The rolling Sharpe ratio needs {window} trading days of returns, and this "
                f"sample has {len(rs)}. Pick a shorter rolling window in the sidebar, or a "
                f"longer date range.")
    elif rs is not None:
        fig = line_chart(rs, f"Sharpe ratio over the last {window} trading days", "Sharpe ratio",
                         colours=[PORTFOLIO_COLOUR, BENCHMARK_COLOUR])
        fig.add_hline(y=0, line_width=1, line_color="#898781")
        st.plotly_chart(fig, use_container_width=True)
        share = (rs["Portfolio"] < 0).sum() / rs["Portfolio"].notna().sum()
        st.caption(f"The portfolio's {window}-day Sharpe ratio was below zero in {share:.0%} of "
                   f"windows. Change the window in the sidebar.")

# --------------------------------------------------------------- Section 6 ---

st.subheader("Market exposure (CAPM)")
cm, pts = analysis.capm, analysis.capm_points
if cm is None:
    not_built(6)
else:
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Beta to {benchmark}", f"{cm['beta']:.2f}")
    c2.metric("Alpha, annualised", f"{cm['alpha_annual']:+.2%}")
    c3.metric("R²", f"{cm['r2']:.2f}")

    if pts is not None and len(pts):
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=pts["x"], y=pts["y"], mode="markers", name="One trading day",
                                   marker=dict(size=4, color=PORTFOLIO_COLOUR, opacity=0.45)))
        xs = pd.Series([pts["x"].min(), pts["x"].max()])
        fig.add_trace(go.Scatter(x=xs, y=cm["alpha"] + cm["beta"] * xs, mode="lines",
                                 name=f"Fitted line: slope {cm['beta']:.2f}",
                                 line=dict(color=BENCHMARK_COLOUR, width=2)))
        fig.update_layout(title=f"Daily excess returns: portfolio against {benchmark}",
                          height=460, margin=dict(l=10, r=10, t=50, b=40),
                          xaxis_title=f"{benchmark} excess return", yaxis_title="Portfolio excess return",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                          legend=dict(orientation="h", x=0, xanchor="left", y=-0.15, yanchor="top"))
        st.plotly_chart(fig, use_container_width=True)
        corr = pts["x"].corr(pts["y"])
    else:
        corr = float("nan")

    resid = cm["residuals"]
    st.dataframe(pd.DataFrame({"Value": [
        f"{cm['beta']:.3f}", f"{cm['alpha']:+.4%}", f"{cm['alpha_annual']:+.2%}",
        f"{cm['r2']:.3f}", f"{corr:.3f}", f"{resid.std() * (252 ** 0.5):.2%}"]},
        index=["Beta", "Alpha (daily)", "Alpha (annualised, × 252)", "R²",
               "Correlation", "Volatility not explained by the market (annualised)"]),
        use_container_width=True)
    move = -0.02
    st.caption(f"On a day {benchmark}'s excess return is {move:.0%}, the fitted line predicts the "
               f"portfolio's at {cm['alpha'] + cm['beta'] * move:.2%}. An R² of {cm['r2']:.2f} "
               f"means {cm['r2']:.0%} of the portfolio's daily variation lines up with "
               f"{benchmark}; the other {1 - cm['r2']:.0%} is specific to the portfolio.")

# --------------------------------------------------------------- Section 7 ---

FACTOR_MEANING = {
    "Mkt-RF": "The whole US stock market's return above the risk-free rate.",
    "SMB": "Small minus big: small companies' return minus large companies'.",
    "HML": "High minus low: value (cheap relative to book value) minus growth companies.",
    "RMW": "Robust minus weak: highly profitable companies minus weakly profitable ones.",
    "CMA": "Conservative minus aggressive: companies that invest little minus those that "
           "grow their assets fast.",
}

st.subheader("Factor models (Fama–French)")
models = {name: res for name, res in (("FF3", analysis.ff3), ("FF5", analysis.ff5))
          if res is not None}
if not models:
    not_built(7)
else:
    rows = ["Alpha (daily)", "Alpha (annualised, × 252)", *FF5_ORDER, "R²", "Days"]
    table = {}
    for name, res in models.items():
        coef = res["coefficients"]
        col = {"Alpha (daily)": f"{coef['alpha']:+.4%}",
               "Alpha (annualised, × 252)": f"{coef['alpha'] * 252:+.2%}",
               "R²": f"{res['r2']:.3f}", "Days": f"{res['n']:,}"}
        for f in FF5_ORDER:
            col[f] = f"{coef[f]:.3f}" if f in coef.index else ""
        table[name] = col
    st.dataframe(pd.DataFrame(table).reindex(rows), use_container_width=True)

    if analysis.capm is not None:
        steps = [f"CAPM vs {benchmark} {analysis.capm['alpha_annual']:+.2%}"]
        steps += [f"{n} {m['coefficients']['alpha'] * 252:+.2%}" for n, m in models.items()]
        st.caption("Annualised alpha as more factors are added: " + " → ".join(steps) +
                   ". Part of what looked like alpha was really exposure to the factors.")

    shown = "FF5" if "FF5" in models else "FF3"
    loadings = models[shown]["coefficients"].drop("alpha")
    # Once Section 9 is built, fade the loadings that aren't significant at 5%
    inf_shown = analysis.inference.get(shown)
    if inf_shown is not None:
        sig = (inf_shown.loc[loadings.index, "p_value"] < 0.05).tolist()
    else:
        sig = [True] * len(loadings)
    fig = go.Figure(go.Bar(x=loadings.values, y=loadings.index, orientation="h",
                           marker=dict(color=PORTFOLIO_COLOUR,
                                       opacity=[1.0 if s else 0.3 for s in sig]),
                           text=[f"{v:.2f}" + ("" if s else " (not significant)")
                                 for v, s in zip(loadings.values, sig)],
                           textposition="outside"))
    fig.add_vline(x=0, line_width=1, line_color="#898781")
    fig.update_layout(title=f"Factor loadings ({shown})",
                      height=320, margin=dict(l=10, r=40, t=50, b=10),
                      xaxis_title="Loading", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)
    if inf_shown is not None:
        st.caption("Faded bars would mark loadings that aren't significant at the 5% level "
                   "(Section 9)." if all(sig) else
                   "Faded bars: loadings that aren't significant at the 5% level (Section 9).")

    with st.expander("What the factors mean"):
        for f, text in FACTOR_MEANING.items():
            st.markdown(f"**{f}**: {text}")
        st.markdown("A **loading** is the slope on that factor while holding the others "
                    "fixed. A loading of 0.44 on SMB means a +1% day for small-minus-big adds "
                    "about +0.44% to the portfolio's excess return, if the other factors "
                    "don't move.")

# --------------------------------------------------------------- Section 8 ---

# One colour per factor, kept apart from the portfolio blue and benchmark orange
FACTOR_COLOURS = {"Mkt-RF": PALETTE[6], "SMB": PALETTE[2], "HML": PALETTE[3]}

st.subheader("Exposures over time")
rb = analysis.rolling_betas
n_returns = len(analysis.portfolio_returns) if analysis.portfolio_returns is not None else 0
if not built[8]:
    not_built(8)
elif (rb is None or rb.empty) and n_returns < window:
    st.info(f"Each rolling regression needs {window} trading days, and this sample has "
            f"{n_returns} days of returns. Pick a shorter rolling window in the sidebar, or a "
            f"longer date range.")
elif rb is None or rb.empty:
    st.info("The rolling exposures couldn't be calculated; see the message at the top.")
else:
    fig = go.Figure()
    full = analysis.ff3["coefficients"] if analysis.ff3 is not None else None
    for f in rb.columns:
        colour = FACTOR_COLOURS.get(f, PALETTE[len(fig.data) % len(PALETTE)])
        fig.add_trace(go.Scatter(x=rb.index, y=rb[f], name=f, mode="lines",
                                 line=dict(color=colour, width=1.6)))
        if full is not None and f in full.index:
            fig.add_hline(y=full[f], line_width=1, line_dash="dash", line_color=colour)
    fig.add_hline(y=0, line_width=1, line_color="#898781")
    style(fig, f"FF3 loadings, each from the last {window} trading days", "Loading", ".2f")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Solid lines: each point is a regression on the trailing window ending that day. "
               "Dashed lines: the same loading estimated once on the whole period "
               "(Section 7)." if full is not None else
               "Each point is a regression on the trailing window ending that day.")

    def when(d) -> str:
        return f"{d:%d %b %Y}"

    summary = {}
    for f in rb.columns:
        s = rb[f]
        summary[f] = {"Whole period": f"{full[f]:.2f}" if full is not None else "",
                      "Lowest": f"{s.min():.2f} ({when(s.idxmin())})",
                      "Highest": f"{s.max():.2f} ({when(s.idxmax())})",
                      "Latest": f"{s.iloc[-1]:.2f}"}
    st.dataframe(pd.DataFrame(summary).T, use_container_width=True)

    # Why the lines move even with no trading: buy-and-hold weights drift with prices.
    # Front-end arithmetic only: each holding's share of the portfolio on the last day.
    if rebalance == "Buy and hold" and len(weights) > 1:
        held = data.prices[list(weights.index)]
        grown = weights * held.iloc[-1] / held.iloc[0]
        end_weights = grown / grown.sum()
        drift = ", ".join(f"{t} {weights[t]:.0%} → {end_weights[t]:.0%}" for t in weights.index)
        st.caption(f"With buy and hold, the weights drifted with prices ({drift}) without a "
                   f"single trade, so the exposures moved too. A changing exposure isn't "
                   f"evidence that anyone traded. Switch the sidebar to *Rebalance daily* "
                   f"to hold the weights fixed and compare.")
    st.caption(f"Each window holds only {window} days, so these estimates are noisier than the "
               f"whole-period ones. Change the window in the sidebar: longer is smoother but "
               f"slower to show a change.")

# --------------------------------------------------------------- Section 9 ---

st.subheader("Is the alpha real?")
inf = analysis.inference
label = {"CAPM": f"CAPM (vs {benchmark})", "FF3": "FF3", "FF5": "FF5"}
# A perfect fit (e.g. the portfolio IS the benchmark) leaves residuals of pure rounding
# error, so its t-stats are noise divided by noise. Leave those models out.
fit = {"CAPM": analysis.capm, "FF3": analysis.ff3, "FF5": analysis.ff5}
perfect = [m for m in inf if fit[m] is not None and fit[m]["r2"] > 1 - 1e-9]
order = [m for m in ("CAPM", "FF3", "FF5") if m in inf and m not in perfect]
perfect_note = (f"{', '.join(label[m] for m in perfect)} left out: the fit is perfect (R² = 1), "
                f"so there's no leftover noise to test the alpha against." if perfect else "")
if not inf:
    not_built(9)
elif not order:
    st.info(perfect_note)
else:
    if perfect_note:
        st.caption(perfect_note)
    Z = 1.96

    # Annualised alpha with its 95% interval, one row per model
    fig = go.Figure()
    for m in order:
        row = inf[m].loc["alpha"]
        a_yr, half = row["coefficient"] * 252, Z * row["std_error"] * 252
        colour = PORTFOLIO_COLOUR if row["p_value"] < 0.05 else "#9a9893"
        fig.add_trace(go.Scatter(
            x=[a_yr], y=[label[m]], mode="markers", showlegend=False,
            marker=dict(size=11, color=colour),
            error_x=dict(type="data", array=[half], color=colour, thickness=2, width=8),
            hovertemplate=f"{label[m]}: {a_yr:+.2%} ± {half:.2%}<extra></extra>"))
    fig.add_vline(x=0, line_width=1, line_color="#898781")
    fig.update_layout(title="Annualised alpha with its 95% confidence interval",
                      height=110 + 60 * len(order), margin=dict(l=10, r=10, t=50, b=40),
                      xaxis_tickformat=".1%", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Blue: the interval doesn't include zero, so the alpha is significant at 5%. "
               "Grey: it does, so the data can't rule out an alpha of zero.")

    # Summary, measures as rows
    summary = {}
    for m in order:
        row = inf[m].loc["alpha"]
        a_yr, se_yr, t, p = (row["coefficient"] * 252, row["std_error"] * 252,
                             row["t_stat"], row["p_value"])
        years = analysis.inference_days[m] / 252
        need = years * (Z / abs(t)) ** 2 if t != 0 else float("inf")
        summary[label[m]] = {
            "Alpha (annualised)": f"{a_yr:+.2%}",
            "Standard error (annualised)": f"{se_yr:.2%}",
            "95% interval": f"{a_yr - Z * se_yr:+.2%} to {a_yr + Z * se_yr:+.2%}",
            "t-stat": f"{t:.2f}",
            "p-value": f"{p:.3f}",
            "Significant at 5%": "Yes" if p < 0.05 else "No",
            "Years of data for |t| = 1.96": f"{need:.1f}" if p >= 0.05 else "already there",
        }
    st.dataframe(pd.DataFrame(summary), use_container_width=True)
    st.caption("Years of data for |t| = 1.96: how long the sample would need to be for an alpha "
               "this size, with noise this size, to reach significance. The standard error "
               "shrinks with √(years).")

    def fmt_p(p: float) -> str:
        return "< 0.001" if p < 0.001 else f"{p:.3f}"

    tabs = st.tabs([label[m] for m in order])
    for tab, m in zip(tabs, order):
        t_df = inf[m]
        tab.dataframe(pd.DataFrame({
            "Coefficient": [f"{v:.4g}" for v in t_df["coefficient"]],
            "Std error": [f"{v:.3g}" for v in t_df["std_error"]],
            "t-stat": [f"{v:.2f}" for v in t_df["t_stat"]],
            "p-value": [fmt_p(v) for v in t_df["p_value"]],
            "Significant": ["Yes" if v < 0.05 else "No" for v in t_df["p_value"]],
        }, index=t_df.index), use_container_width=True)
        tab.caption(f"{analysis.inference_days[m]:,} days. Alpha is daily here; "
                    f"× 252 for annual.")

    n_tests = sum(len(inf[m]) for m in order)
    with st.expander("How to read a p-value, and what it can't tell you"):
        st.markdown(
            "- **The p-value** is how often noise alone would produce a t-stat at least this "
            "far from zero, if the true coefficient were zero. It is **not** the probability "
            "that the coefficient is zero.\n"
            "- **Not significant doesn't mean zero.** It means this sample can't tell the "
            "difference.\n"
            "- **Significant doesn't mean large.** With this much data, a tiny loading can have "
            "a huge t-stat.\n"
            f"- **Many tests.** This page shows {n_tests} p-values. If nothing were real, about "
            f"1 in 20 would still come out below 0.05 by chance.\n"
            "- **Assumptions.** These standard errors assume each day's residual is independent "
            "of the others and equally noisy. Daily returns break that (calm and wild stretches "
            "cluster together).\n"
            "- **Significant isn't skill.** The factors are paper portfolios with no costs. A "
            "significant alpha says the factors don't fully describe this portfolio, not that "
            "anyone made good or bad decisions.")
