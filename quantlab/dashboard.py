"""Writes results/dashboard.json: one small file with everything the website's
interactive page needs (equity curves, metrics, signal tests, picks, paper trading).
The page reads it straight from GitHub, so the site updates itself every week."""
import json
import os

import pandas as pd

from . import config, metrics

BENCH_KEY = "S&P 500 (SPY)"   # fixed id the website looks up; the fund actually used is in "benchmark"


def _curve(r):
    """Daily returns -> weekly growth of $1, as [date, value] pairs."""
    eq = (1 + r.fillna(0)).cumprod()
    wk = eq.resample("W-FRI").last().dropna()
    end = eq.index[-1]           # a week still in progress is dated by its last trading day
    return [[min(d, end).strftime("%Y-%m-%d"), round(float(v), 4)] for d, v in wk.items()]


def _m(r):
    m = metrics.summarize(r)
    return {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in m.items()}


def write(curves, picks, last, ic_stats, start, split, close, risk=None, path="results/dashboard.json"):
    risk = risk or {"kept": [], "settings": {}, "tests": []}
    n_hold = risk["settings"].get("top_n", config.TOP_N)
    periods = {"all": (pd.Timestamp(start), None),
               "early": (pd.Timestamp(start), pd.Timestamp(split)),
               "recent": (pd.Timestamp(split), None)}
    strategies = []
    benchmark = None
    for name, r in curves.items():
        if name.startswith("S&P 500 ("):
            benchmark, name = name, BENCH_KEY
        r = r.dropna()
        per = {}
        for key, (lo, hi) in periods.items():
            sel = r[(r.index >= lo) & ((r.index < hi) if hi is not None else True)]
            per[key] = _m(sel)
        strategies.append({"name": name, "curve": _curve(r), "metrics": per})

    sig = {}
    if os.path.exists("results/signals_summary.json"):
        with open("results/signals_summary.json") as f:
            sig = json.load(f)

    paper = {"started": None, "holdings": [], "curve": []}
    hist_path = os.path.join("paper", "portfolio_history.csv")
    if os.path.exists(hist_path):
        h = pd.read_csv(hist_path, parse_dates=["date"])
        if len(h):
            paper["started"] = h["date"].min().strftime("%Y-%m-%d")
            paper["asof"] = h["date"].max().strftime("%Y-%m-%d")
            paper["weeks"] = int(h["date"].nunique())
            paper["holdings"] = list(h.loc[h["date"] == h["date"].max(), "ticker"])
    eq_path = os.path.join("paper", "equity.csv")
    if os.path.exists(eq_path):
        e = pd.read_csv(eq_path, index_col=0, parse_dates=True)
        paper["curve"] = [[d.strftime("%Y-%m-%d"), round(float(a), 4), round(float(b), 4)]
                          for d, (a, b) in e[["portfolio", "spy"]].iterrows()]

    out = {
        "updated": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d"),
        "start": str(pd.Timestamp(start).date()), "split": str(pd.Timestamp(split).date()),
        "top_n": config.TOP_N, "hold_buffer": config.HOLD_BUFFER, "cost_bps": config.COST_BPS,
        "risk": {"kept": risk["kept"], "tests": risk["tests"], "base": risk.get("base"),
                 "top_n": n_hold, "sector_cap": risk["settings"].get("sector_cap"),
                 "vol_target": risk["settings"].get("vol_target"),
                 "max_sharpe_loss": config.CONTROL_MAX_SHARPE_LOSS,
                 "honesty": risk.get("honesty")},
        "benchmark": benchmark,
        "strategies": strategies,
        "combined_ic": ic_stats,
        "signals": sig.get("signals", []), "min_t": sig.get("min_t", config.MIN_T),
        "picks": {"asof": pd.Timestamp(last).strftime("%Y-%m-%d"),
                  "tickers": list(picks.index[:n_hold])},
        "paper": paper,
    }
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Saved {path} ({os.path.getsize(path) // 1024} KB) for the website")
