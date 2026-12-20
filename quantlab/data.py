"""Free daily data from Yahoo Finance (via yfinance), cached to CSV.

Returns a dict:
    close   - adjusted close prices (dates x tickers), benchmark included
    volume  - daily share volume
    member  - True where a ticker was eligible on that date
"""
import os

import numpy as np
import pandas as pd

from . import config


# Tickers that changed symbol but are the same company (same price history on Yahoo).
# Old symbol -> current Yahoo symbol. Prices are downloaded under the new symbol and
# copied to the old one, so point-in-time membership still matches.
RENAMES = {
    "ANTM": "ELV", "WLTW": "WTW", "JEC": "J", "FBHS": "FBIN", "RE": "EG", "CTL": "LUMN",
    "COG": "CTRA", "HRS": "LHX", "TMK": "GL", "ABC": "COR", "PKI": "RVTY", "DISCA": "WBD",
    "SYMC": "GEN", "NLOK": "GEN", "BHGE": "BKR", "ARNC": "HWM", "DWDP": "DD", "ADS": "BFH",
    "GPS": "GAP", "FLT": "CPAY", "FB": "META", "UTX": "RTX", "HCP": "DOC", "PEAK": "DOC",
}


def _bulk(tickers, start):
    import logging
    import yfinance as yf  # free, no API key
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # delisted tickers are expected; counted below
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False,
                      group_by="column", threads=True)
    if raw.empty:
        return pd.DataFrame(), pd.DataFrame()
    close, volume = raw["Close"], raw["Volume"]
    if isinstance(close, pd.Series):          # a single ticker comes back as a Series
        close, volume = close.to_frame(tickers[0]), volume.to_frame(tickers[0])
    return close, volume


def _download(tickers, start):
    """Download in one go, then retry anything that failed in small batches
    (Yahoo sometimes rate-limits large requests)."""
    import time
    yahoo = {t: RENAMES.get(t, t) for t in tickers}
    symbols = sorted(set(yahoo.values()))
    close, volume = _bulk(symbols, start)
    for attempt in range(2):
        missing = [t for t in symbols if t not in close.columns or close[t].isna().all()]
        if not missing:
            break
        print(f"Retrying {len(missing)} tickers (attempt {attempt + 1})...")
        time.sleep(10)
        for i in range(0, len(missing), 40):
            c, v = _bulk(missing[i:i + 40], start)
            for t in c.columns:
                if c[t].notna().any():
                    close[t], volume[t] = c[t], v[t]
            time.sleep(2)
    close = close.dropna(how="all").sort_index()
    volume = volume.reindex(close.index)
    # copy renamed symbols back to the names used in the membership history
    pairs = [(old, new) for old, new in yahoo.items() if old != new and new in close.columns]
    if pairs:
        close = pd.concat([close, pd.DataFrame({o: close[n] for o, n in pairs})], axis=1)
        volume = pd.concat([volume, pd.DataFrame({o: volume[n] for o, n in pairs})], axis=1)
    return close, volume


def load(refresh=False):
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    mode = config.UNIVERSE_MODE
    p_close = os.path.join(config.CACHE_DIR, f"close_{mode}_{config.START}.csv")
    p_vol = os.path.join(config.CACHE_DIR, f"volume_{mode}_{config.START}.csv")

    if mode == "sp500_history":
        from . import universe
        tickers = universe.all_tickers(config.START)
    else:
        tickers = list(config.FIXED_UNIVERSE)
    tickers = sorted(set(tickers) | {config.BENCHMARK})

    if os.path.exists(p_close) and not refresh:
        close = pd.read_csv(p_close, index_col=0, parse_dates=True)
        volume = pd.read_csv(p_vol, index_col=0, parse_dates=True)
    else:
        print(f"Downloading {len(tickers)} tickers from Yahoo Finance (free, one time)...")
        close, volume = _download(tickers, config.START)
        close.to_csv(p_close)
        volume.to_csv(p_vol)

    close = close.dropna(axis=1, how="all")
    volume = volume.reindex(columns=close.columns)
    stocks = [c for c in close.columns if c != config.BENCHMARK]
    missing = sorted(set(tickers) - set(close.columns))
    if missing:
        print(f"No Yahoo data for {len(missing)} of {len(tickers)} tickers (delisted companies "
              "Yahoo no longer carries). Some survivorship bias remains from these.")
        with open(os.path.join(config.CACHE_DIR, "missing_tickers.txt"), "w") as f:
            f.write("\n".join(missing) + "\n")

    if mode == "sp500_history":
        member = universe.membership_mask(close.index, stocks)
    else:
        member = pd.DataFrame(True, index=close.index, columns=stocks)
    return {"close": close, "volume": volume, "member": member}


def demo(n_stocks=60, years=12, seed=7):
    """Synthetic data for testing the code offline. Not real data."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=252 * years)
    n = len(idx)
    market = rng.normal(0.0004, 0.011, n)
    close, volume = {}, {}
    for i in range(n_stocks):
        beta = rng.uniform(0.6, 1.5)
        drift = rng.normal(0.0002, 0.0003)
        e = rng.normal(0, 0.015, n)
        eps = np.zeros(n)
        for t in range(1, n):
            eps[t] = 0.03 * eps[t - 1] + e[t]     # mild persistence
        r = drift + beta * market + eps
        name = f"S{i:02d}"
        close[name] = 50 * np.exp(np.cumsum(r))
        volume[name] = rng.lognormal(14, 0.4, n)
    close[config.BENCHMARK] = 100 * np.exp(np.cumsum(market))
    volume[config.BENCHMARK] = rng.lognormal(17, 0.3, n)
    close = pd.DataFrame(close, index=idx)
    volume = pd.DataFrame(volume, index=idx)
    stocks = [c for c in close.columns if c != config.BENCHMARK]
    member = pd.DataFrame(True, index=idx, columns=stocks)
    # some stocks join late or leave early, like real index changes
    for j, c in enumerate(stocks[:12]):
        cut = idx[int(n * (0.2 + 0.05 * j))]
        if j % 2:
            member.loc[:cut, c] = False
        else:
            member.loc[cut:, c] = False
    return {"close": close, "volume": volume, "member": member}
