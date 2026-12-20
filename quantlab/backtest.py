"""Simple, honest long-only backtest and signal tests.

On each rebalance day (Friday close) we rank eligible stocks by score and hold
the top N in equal weight; a stock already held is kept while it stays within
the top HOLD_BUFFER (fewer trades). Positions start
earning returns the NEXT trading day, so a score can never use the return it
predicts. Costs are charged on every change in weights. Only stocks that were
in the universe on that date (point-in-time membership) can be bought.
"""
import numpy as np
import pandas as pd

from . import config


def _eligible(score, member):
    if member is None:
        return score
    return score.where(member.reindex(index=score.index, columns=score.columns).fillna(False).astype(bool))


def target_weights(score, top_n, rebalance, buffer=None):
    """Equal-weight top-N portfolio, rebalanced on the last trading day of each period.

    Holding buffer: a stock already held is kept as long as it still ranks within
    the top `buffer`, so the portfolio only trades when a holding has clearly
    fallen behind. This cuts turnover (and costs) without changing the signal.
    """
    buffer = max(buffer or top_n, top_n)
    days = score.resample(rebalance).last().index
    days = score.index[score.index.searchsorted(days, side="right") - 1]
    days = pd.Index(days[days >= score.first_valid_index()]).unique()
    w = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    held = []
    for d in days:
        s = score.loc[d].dropna()
        if len(s) < top_n:
            continue
        order = list(s.sort_values(ascending=False).index)
        rank = {t: i + 1 for i, t in enumerate(order)}
        keep = sorted([t for t in held if rank.get(t, 1e9) <= buffer], key=rank.get)[:top_n]
        held = keep + [t for t in order if t not in keep][:top_n - len(keep)]
        row = pd.Series(0.0, index=score.columns)
        row[held] = 1.0 / top_n
        w.loc[d] = row
    return w.ffill().fillna(0.0)


def run(d, score, top_n=None, rebalance=None, cost_bps=None):
    """Returns (daily net returns, daily turnover)."""
    top_n = top_n or config.TOP_N
    rebalance = rebalance or config.REBALANCE
    cost_bps = config.COST_BPS if cost_bps is None else cost_bps

    px = d["close"]
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    rets = px[stocks].pct_change(fill_method=None).fillna(0.0)
    s = _eligible(score.reindex(columns=stocks), d.get("member"))
    w = target_weights(s, top_n, rebalance, config.HOLD_BUFFER)
    held = w.shift(1).fillna(0.0)                    # trade at close, earn from next day
    gross = (held * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover.shift(1).fillna(0.0) * cost_bps / 1e4
    start = held.sum(axis=1).gt(0).idxmax()          # first day with positions
    return net.loc[start:], turnover.loc[start:]


def ic_series(d, score, horizon=5):
    """Rank correlation between each day's score and the next `horizon`-day return,
    across eligible stocks, sampled every `horizon` days (no overlap)."""
    px = d["close"]
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    fwd = px[stocks].shift(-horizon) / px[stocks] - 1
    s = _eligible(score.reindex(columns=stocks), d.get("member"))
    ok = s.notna() & fwd.notna()
    s, fwd = s.where(ok), fwd.where(ok)
    enough = ok.sum(axis=1) >= 10
    ic = s[enough].rank(axis=1).corrwith(fwd[enough].rank(axis=1), axis=1).dropna()
    return ic.iloc[::horizon]


def ic_stats(ic):
    """Mean IC, t-stat, and share of calendar years with positive mean IC."""
    if len(ic) < 3:
        return np.nan, np.nan, np.nan
    t = ic.mean() / ic.std() * np.sqrt(len(ic))
    yearly = ic.groupby(ic.index.year).mean()
    return ic.mean(), t, (yearly > 0).mean()
