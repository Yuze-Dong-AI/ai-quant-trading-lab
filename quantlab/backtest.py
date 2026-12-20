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


def select(order, held, top_n, buffer, sector=None, cap=None):
    """Pick top_n names from `order` (best first). Current holdings stay while they
    rank within `buffer`. With a sector map and cap (e.g. 0.25), no sector may hold
    more than cap * top_n names; stocks without a known sector are not capped."""
    rank = {t: i + 1 for i, t in enumerate(order)}
    limit = max(1, int(cap * top_n)) if (sector and cap) else None
    count, out = {}, []

    def ok(t):
        if limit is None:
            return True
        s = sector.get(t)
        return s is None or count.get(s, 0) < limit

    def add(t):
        out.append(t)
        if limit is not None and sector.get(t) is not None:
            count[sector[t]] = count.get(sector[t], 0) + 1

    for t in sorted([t for t in held if rank.get(t, 1e9) <= buffer], key=rank.get):
        if len(out) < top_n and ok(t):
            add(t)
    for t in order:
        if len(out) >= top_n:
            break
        if t not in out and ok(t):
            add(t)
    return out


def target_weights(score, top_n, rebalance, buffer=None, sector=None, cap=None):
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
        held = select(list(s.sort_values(ascending=False).index), held, top_n, buffer, sector, cap)
        row = pd.Series(0.0, index=score.columns)
        row[held] = 1.0 / len(held)
        w.loc[d] = row
    return w.ffill().fillna(0.0)


def panic_weight(d, mix=None):
    """Share of the portfolio to hold in the S&P 500, decided at each close from past prices:
    `mix` when the S&P 500 is below its level PANIC_LOOKBACK days ago, else 0."""
    mix = config.PANIC_MIX if mix is None else mix
    spy = d["close"][config.BENCHMARK]
    return ((spy / spy.shift(config.PANIC_LOOKBACK) - 1) < 0).astype(float) * mix


def run(d, score, top_n=None, rebalance=None, cost_bps=None, sector_cap=None, vol_target=None,
        panic_guard=False):
    """Returns (daily net returns, daily turnover).

    sector_cap: max share of names per sector (needs d["sector"]).
    vol_target: scale exposure down (never up, so no leverage) when the portfolio's
    trailing volatility exceeds this annual level; the rest sits in cash, earning
    d["rf"] (the T-bill rate) when available.
    Uses only past returns, so it never peeks at the future."""
    top_n = top_n or config.TOP_N
    rebalance = rebalance or config.REBALANCE
    cost_bps = config.COST_BPS if cost_bps is None else cost_bps

    px = d["close"]
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    rets = px[stocks].pct_change(fill_method=None).fillna(0.0)
    s = _eligible(score.reindex(columns=stocks), d.get("member"))
    w = target_weights(s, top_n, rebalance, config.HOLD_BUFFER, d.get("sector"), sector_cap)
    if vol_target:
        raw = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
        vol = raw.rolling(config.VOL_WINDOW, min_periods=20).std() * np.sqrt(252)
        scale = (vol_target / vol).clip(upper=1.0).fillna(1.0)
        w = w.mul(scale, axis=0)                     # decided at today's close from past returns
    spy_w = panic_weight(d).reindex(w.index).fillna(0.0) if panic_guard else pd.Series(0.0, index=w.index)
    w = w.mul(1 - spy_w, axis=0)                     # in a panic state, part of the book moves to SPY
    held = w.shift(1).fillna(0.0)                    # trade at close, earn from next day
    held_spy = spy_w.shift(1).fillna(0.0)
    spy_ret = px[config.BENCHMARK].pct_change(fill_method=None).fillna(0.0)
    gross = (held * rets).sum(axis=1) + held_spy * spy_ret
    rf = d.get("rf")
    if rf is not None:                               # uninvested cash earns the 13-week T-bill rate
        cash = (1 - held.sum(axis=1) - held_spy).clip(lower=0)
        gross = gross + cash * rf.reindex(gross.index).fillna(0.0)
    turnover = w.diff().abs().sum(axis=1).fillna(0.0) + spy_w.diff().abs().fillna(0.0)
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
