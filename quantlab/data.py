"""Free daily price data from Yahoo Finance (via yfinance), cached to CSV."""
import os
import numpy as np
import pandas as pd

from . import config


def load_prices(tickers=None, start=None, refresh=False):
    """Adjusted close prices, one column per ticker, including the benchmark."""
    tickers = list(tickers or config.UNIVERSE)
    if config.BENCHMARK not in tickers:
        tickers.append(config.BENCHMARK)
    start = start or config.START
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    path = os.path.join(config.CACHE_DIR, f"prices_{start}.csv")

    if os.path.exists(path) and not refresh:
        px = pd.read_csv(path, index_col=0, parse_dates=True)
        if set(tickers) <= set(px.columns):
            return px[tickers]

    import yfinance as yf  # free, no API key
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    px = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    px = px.dropna(how="all").sort_index()
    px.to_csv(path)
    return px[tickers]


def demo_prices(n_stocks=40, years=12, seed=7):
    """Synthetic prices for testing the code offline. Not real data."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=252 * years)
    market = rng.normal(0.0004, 0.011, len(idx))
    cols = {}
    for i in range(n_stocks):
        beta = rng.uniform(0.7, 1.4)
        drift = rng.normal(0.0002, 0.0003)
        # a little persistence so momentum-type signals have something to find
        eps = np.zeros(len(idx))
        e = rng.normal(0, 0.015, len(idx))
        for t in range(1, len(idx)):
            eps[t] = 0.03 * eps[t - 1] + e[t]
        r = drift + beta * market + eps
        cols[f"S{i:02d}"] = 50 * np.exp(np.cumsum(r))
    cols[config.BENCHMARK] = 100 * np.exp(np.cumsum(market))
    return pd.DataFrame(cols, index=idx)
