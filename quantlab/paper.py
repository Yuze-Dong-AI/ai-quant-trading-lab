"""Forward paper trading, kept honestly inside the repository.

Every weekly run writes the coming week's portfolio to paper/portfolio_history.csv
BEFORE the outcome is known; git history timestamps each entry, so results can't
be edited after the fact. Later runs value those portfolios with real prices and
compare them with simply holding the S&P 500. No broker account or keys needed.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import backtest, config, metrics

DIR = "paper"
HISTORY = os.path.join(DIR, "portfolio_history.csv")


def record(asof, ranking, top_n=None, buffer=None, sector=None, cap=None, spy_weight=0.0):
    """Append the portfolio chosen at `asof` (a ranked list of tickers, best first).
    Same selection rules as the backtest (holding buffer, optional sector cap)."""
    top_n = top_n or config.TOP_N
    buffer = max(buffer or config.HOLD_BUFFER, top_n)
    os.makedirs(DIR, exist_ok=True)
    hist = pd.read_csv(HISTORY, parse_dates=["date"]) if os.path.exists(HISTORY) else \
        pd.DataFrame(columns=["date", "ticker", "weight"])
    asof = pd.Timestamp(asof)
    week_end = asof.to_period("W-FRI").end_time.date()
    if pd.Timestamp.now(tz="America/New_York").date() < week_end:
        print(f"Week ending {week_end} is not over; paper portfolio not recorded in this mid-week run.")
        return hist
    if len(hist) and hist["date"].max() >= asof:
        print(f"Paper portfolio for {asof.date()} already recorded; not changed.")
        return hist
    held = list(hist.loc[hist["date"] == hist["date"].max(), "ticker"]) if len(hist) else []
    held = [t for t in held if t != config.BENCHMARK]
    new = backtest.select(list(ranking), held, top_n, buffer, sector, cap)
    keep = [t for t in new if t in held]
    rows = pd.DataFrame({"date": asof, "ticker": new, "weight": (1.0 - spy_weight) / len(new)})
    if spy_weight > 0:                               # momentum-crash guard is on
        rows = pd.concat([rows, pd.DataFrame({"date": [asof], "ticker": [config.BENCHMARK],
                                              "weight": [spy_weight]})], ignore_index=True)
    hist = pd.concat([hist, rows], ignore_index=True)
    hist.to_csv(HISTORY, index=False, date_format="%Y-%m-%d")
    print(f"Recorded paper portfolio for the week after {asof.date()}: "
          f"{len(keep)} kept, {len(new) - len(keep)} new.")
    return hist


def performance(close, bench):
    """Daily returns of the recorded portfolios (from the next trading day), costs included."""
    if not os.path.exists(HISTORY):
        return None
    hist = pd.read_csv(HISTORY, parse_dates=["date"])
    w = hist.pivot_table(index="date", columns="ticker", values="weight", aggfunc="sum").fillna(0.0)
    w = w.reindex(columns=[c for c in w.columns if c in close.columns])
    days = close.index[close.index >= w.index.min()]
    if len(days) < 2:
        return None
    wd = w.reindex(days).ffill()
    held = wd.shift(1)
    rets = close[w.columns].reindex(days).pct_change(fill_method=None).fillna(0.0)
    turnover = wd.diff().abs().sum(axis=1)
    turnover.iloc[0] = wd.iloc[0].abs().sum()                     # initial purchase
    port = (held * rets).sum(axis=1) - turnover.shift(1).fillna(0) * config.COST_BPS / 1e4
    spy = bench.reindex(days).fillna(0.0)   # column stays "spy": the website data reads it
    return pd.DataFrame({"portfolio": port, "spy": spy}).iloc[1:]


def report(close, bench):
    perf = performance(close, bench)
    os.makedirs(DIR, exist_ok=True)
    if perf is None or perf.empty:
        print("Paper trading: no completed trading days yet. Results appear after the next week.")
        return
    eq = (1 + perf).cumprod()
    eq.to_csv(os.path.join(DIR, "equity.csv"), date_format="%Y-%m-%d")
    p, s = metrics.summarize(perf["portfolio"]), metrics.summarize(perf["spy"])
    total_p, total_s = eq["portfolio"].iloc[-1] - 1, eq["spy"].iloc[-1] - 1
    print(f"Paper trading since {perf.index[0].date()} ({len(perf)} trading days): "
          f"portfolio {total_p:+.1%} vs S&P 500 {total_s:+.1%}")
    with open(os.path.join(DIR, "summary.md"), "w") as f:
        f.write(f"# Paper trading (forward test)\n\nStarted {perf.index[0].date()}, "
                f"last update {perf.index[-1].date()}, {len(perf)} trading days.\n\n"
                f"| | Total return | Max drawdown |\n|---|---|---|\n"
                f"| Model portfolio | {total_p:+.1%} | {p.get('MaxDD', 0):.1%} |\n"
                f"| {bench.name} | {total_s:+.1%} | {s.get('MaxDD', 0):.1%} |\n\n"
                "Each portfolio was committed to this repo before the week it covers. "
                "Research only, not investment advice.\n")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(eq["portfolio"], color="#0066cc", lw=2, label="Model portfolio (paper)")
    ax.plot(eq["spy"], color="#1d1d1f", lw=2, label=bench.name)
    ax.set_title("Forward paper trading: growth of $1 since the first recorded portfolio", fontsize=10)
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(DIR, "equity.png"), dpi=130)
