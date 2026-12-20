"""Simple, honest long-only backtest.

On each rebalance day (Friday close) we rank stocks by score, buy the top N
in equal weight, and hold until the next rebalance. Positions start earning
returns the NEXT trading day, so a score can never use the return it predicts.
Costs are charged on every change in weights.
"""
import numpy as np
import pandas as pd

from . import config


def target_weights(score, top_n, rebalance):
    days = score.resample(rebalance).last().index
    days = score.index[score.index.searchsorted(days, side="right") - 1]
    days = days[days >= score.first_valid_index()]
    w = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for d in pd.Index(days).unique():
        s = score.loc[d].dropna()
        if len(s) < top_n:
            continue
        top = s.nlargest(top_n).index
        row = pd.Series(0.0, index=score.columns)
        row[top] = 1.0 / top_n
        w.loc[d] = row
    return w.ffill().fillna(0.0)


def run(px, score, top_n=None, rebalance=None, cost_bps=None):
    top_n = top_n or config.TOP_N
    rebalance = rebalance or config.REBALANCE
    cost_bps = config.COST_BPS if cost_bps is None else cost_bps

    stocks = [c for c in px.columns if c != config.BENCHMARK]
    rets = px[stocks].pct_change()
    w = target_weights(score[stocks], top_n, rebalance)
    held = w.shift(1).fillna(0.0)                    # trade at close, earn from next day
    gross = (held * rets.fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover.shift(1).fillna(0.0) * cost_bps / 1e4
    start = held.sum(axis=1).gt(0).idxmax()          # first day with positions
    return net.loc[start:], turnover.loc[start:]


def information_coefficient(px, score, horizon=5):
    """Daily rank correlation between today's score and the next `horizon`-day return.
    Positive and stable = the signal has predictive power on its own."""
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    fwd = px[stocks].shift(-horizon) / px[stocks] - 1
    s = score[stocks].rank(axis=1)
    f = fwd.rank(axis=1)
    ic = s.corrwith(f, axis=1).dropna()
    ic = ic.iloc[::horizon]                          # non-overlapping periods
    tstat = ic.mean() / ic.std() * np.sqrt(len(ic)) if len(ic) > 2 else np.nan
    return ic.mean(), tstat
