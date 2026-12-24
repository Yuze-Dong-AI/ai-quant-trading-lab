"""Point-in-time S&P 500 membership, so backtests only use stocks that were
actually in the index on each date.

Source: github.com/fja05680/sp500 (MIT license, free). Each row is a date and
the comma-separated list of index members from that date on.
"""
import os
import io
import urllib.parse
import urllib.request

import pandas as pd

from . import config

# Up to date and maintained by the source (until 2026-12-24 the lab read an older file that ended in January 2019).
FILES = ["S&P 500 Historical Components.csv"]
BRANCHES = ["master", "main"]
MAX_AGE_DAYS = 200   # the index changes at least quarterly, so an older list means the source has stopped updating

# Old members whose ticker now belongs to a different company on Yahoo, so its prices are wrong here.
REUSED_TICKERS = {"CPWR"}


def _download():
    for branch in BRANCHES:
        for name in FILES:
            url = (f"https://raw.githubusercontent.com/fja05680/sp500/{branch}/"
                   + urllib.parse.quote(name))
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    return r.read().decode("utf-8")
            except Exception:
                continue
    raise RuntimeError("Could not download S&P 500 membership history. "
                       "Set UNIVERSE_MODE = 'fixed' in quantlab/config.py to continue.")


def _clean(t):
    return t.strip().upper().replace(".", "-")   # Yahoo uses BRK-B, not BRK.B


def membership_history(refresh=False):
    """DataFrame: one row per change date, column 'tickers' = set of members."""
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    path = os.path.join(config.CACHE_DIR, "sp500_membership.csv")
    if refresh or not os.path.exists(path):
        with open(path, "w") as f:
            f.write(_download())
    raw = pd.read_csv(path)
    date_col, tick_col = raw.columns[0], raw.columns[1]
    df = pd.DataFrame({
        "date": pd.to_datetime(raw[date_col]),
        "tickers": raw[tick_col].astype(str).map(lambda s: {_clean(t) for t in s.split(",") if t.strip()}),
    })
    df = df.sort_values("date").reset_index(drop=True)
    age = (pd.Timestamp.now() - df["date"].iloc[-1]).days
    if age > MAX_AGE_DAYS:
        raise RuntimeError(f"S&P 500 membership list is {age} days old (last change {df['date'].iloc[-1].date()}).")
    return df


def all_tickers(start=None):
    """Every ticker that was in the index at any time since `start`."""
    hist = membership_history()
    start = pd.Timestamp(start or config.START)
    # include the snapshot in force at `start`
    first = hist[hist.date <= start].tail(1)
    later = hist[hist.date > start]
    out = set()
    for s in pd.concat([first, later]).tickers:
        out |= s
    return sorted(out - REUSED_TICKERS)


def membership_mask(index, columns):
    """Boolean DataFrame (dates x tickers): True if the ticker was a member that day."""
    hist = membership_history()
    snap = pd.Series(list(hist.tickers), index=hist.date)
    snap = snap[~snap.index.duplicated(keep="last")]
    daily = snap.reindex(snap.index.union(index)).ffill().reindex(index)
    cols = list(columns)
    rows = [[(c in s) if isinstance(s, set) else False for c in cols] for s in daily]
    return pd.DataFrame(rows, index=index, columns=cols)


def sectors(renames=None, refresh=False):
    """Ticker -> GICS sector for current S&P 500 members (free, from Wikipedia).
    Stocks no longer in the index get no sector and are not capped."""
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    path = os.path.join(config.CACHE_DIR, "sectors.csv")
    if refresh or not os.path.exists(path):
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        req = urllib.request.Request(url, headers={"User-Agent": "AI Quant Trading Lab (research)"})
        with urllib.request.urlopen(req, timeout=30) as r:
            html = r.read().decode("utf-8")
        t = pd.read_html(io.StringIO(html))[0]
        out = pd.DataFrame({"ticker": t["Symbol"].map(_clean), "sector": t["GICS Sector"]})
        out.to_csv(path, index=False)
    s = pd.read_csv(path).set_index("ticker")["sector"].to_dict()
    for old, new in (renames or {}).items():
        if new in s and old not in s:
            s[old] = s[new]
    return s
