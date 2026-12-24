"""Free daily data from Yahoo Finance (via yfinance), cached to CSV.

Returns a dict:
    close   - total-return adjusted close prices (dates x tickers), benchmark included
    price   - actual traded price that day (no split or dividend adjustment), for market cap
    volume  - daily share volume
    member  - True where a ticker was eligible on that date
    fund    - SEC EDGAR fundamentals (see quantlab/fundamentals.py), if enabled
    bench   - daily total return of the reporting benchmark (config.REPORT_BENCHMARK)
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
    raw = yf.download(tickers, start=start, auto_adjust=False, actions=True, progress=False,
                      group_by="column", threads=True)
    if raw.empty:
        return {}
    out = {}
    for key, field in [("close", "Adj Close"), ("raw", "Close"), ("splits", "Stock Splits"), ("volume", "Volume")]:
        x = raw[field] if field in raw.columns.get_level_values(0) else pd.DataFrame(index=raw.index)
        if isinstance(x, pd.Series):          # a single ticker comes back as a Series
            x = x.to_frame(tickers[0])
        out[key] = x
    return out


def _download(tickers, start):
    """Download in one go, then retry anything that failed in small batches
    (Yahoo sometimes rate-limits large requests)."""
    import time
    yahoo = {t: RENAMES.get(t, t) for t in tickers}
    symbols = sorted(set(yahoo.values()))
    f = _bulk(symbols, start)
    for attempt in range(2):
        missing = [t for t in symbols if t not in f["close"].columns or f["close"][t].isna().all()]
        if not missing:
            break
        print(f"Retrying {len(missing)} tickers (attempt {attempt + 1})...")
        time.sleep(10)
        for i in range(0, len(missing), 40):
            g = _bulk(missing[i:i + 40], start)
            if not g:
                continue
            for t in g["close"].columns:
                if g["close"][t].notna().any():
                    for k in f:
                        f[k] = pd.concat([f[k].drop(columns=[t], errors="ignore"), g[k][[t]]], axis=1)
            time.sleep(2)
    idx = f["close"].dropna(how="all").index.sort_values()
    f = {k: v.reindex(idx) for k, v in f.items()}
    # Yahoo's Close is split-adjusted; undo later splits to get the price actually traded that day
    ratio = f["splits"].reindex(columns=f["raw"].columns).fillna(0).replace(0, 1.0)
    after = ratio[::-1].cumprod()[::-1] / ratio          # product of splits strictly after each day
    f["price"] = f["raw"] * after
    del f["raw"], f["splits"]
    # copy renamed symbols back to the names used in the membership history
    pairs = [(old, new) for old, new in yahoo.items() if old != new and new in f["close"].columns]
    if pairs:
        for k in f:
            f[k] = pd.concat([f[k], pd.DataFrame({o: f[k][n] for o, n in pairs if n in f[k]})], axis=1)
    return f["close"], f["price"], f["volume"]


def _tbill(index, refresh=False):
    """Daily return on cash: Yahoo's ^IRX (13-week US Treasury bill yield, in percent), free."""
    path = os.path.join(config.CACHE_DIR, f"tbill_{config.START}.csv")
    if os.path.exists(path) and not refresh:
        y = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        import yfinance as yf
        y = yf.download("^IRX", start=config.START, auto_adjust=False, progress=False)["Close"]
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        y = y.dropna()
        if y.empty:
            raise ValueError("no data")
        y.to_frame("irx").to_csv(path)
    return (y.reindex(index).ffill().fillna(0.0) / 100 / 252).rename("rf")


def bench_returns(close, refresh=False):
    """Daily total return (dividends reinvested) of the fund that results are compared with.

    Kept out of `close` so it is never treated as a stock. Days the fund has no price are filled
    with config.BENCHMARK's return: before May 2011, and on the latest day when the run starts
    before the fund's evening NAV is out (the next run replaces it with the real value)."""
    spy = close[config.BENCHMARK].pct_change(fill_method=None)
    ticker = config.REPORT_BENCHMARK
    if ticker == config.BENCHMARK:
        return spy.rename(f"S&P 500 ({ticker})")
    path = os.path.join(config.CACHE_DIR, f"bench_{ticker}_{config.START}.csv")
    try:
        if os.path.exists(path) and not refresh:
            px = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            import yfinance as yf
            px = yf.download(ticker, start=config.START, auto_adjust=False, progress=False)["Adj Close"]
            if isinstance(px, pd.DataFrame):
                px = px.iloc[:, 0]
            px = px.dropna()
            if px.empty:
                raise ValueError("no data")
            px.to_frame(ticker).to_csv(path)
    except Exception as e:
        print(f"{ticker} unavailable ({e}); results are compared with {config.BENCHMARK} instead.")
        return spy.rename(f"S&P 500 ({config.BENCHMARK})")
    r = px.reindex(close.index).pct_change(fill_method=None)
    recent = int(r[r.index > px.index[0]].isna().sum())
    print(f"Results are compared with {ticker} (from {px.index[0].date()}); "
          f"{recent} later days without a fund price use {config.BENCHMARK}.")
    return r.fillna(spy).rename(f"S&P 500 ({ticker})")


def load(refresh=False):
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    mode = config.UNIVERSE_MODE
    p_close = os.path.join(config.CACHE_DIR, f"close_{mode}_{config.START}.csv")
    p_vol = os.path.join(config.CACHE_DIR, f"volume_{mode}_{config.START}.csv")
    p_px = os.path.join(config.CACHE_DIR, f"price_{mode}_{config.START}.csv")

    if mode == "sp500_history":
        from . import universe
        tickers = universe.all_tickers(config.START)
    else:
        tickers = list(config.FIXED_UNIVERSE)
    tickers = sorted(set(tickers) | {config.BENCHMARK})

    if os.path.exists(p_close) and os.path.exists(p_px) and not refresh:
        close = pd.read_csv(p_close, index_col=0, parse_dates=True)
        price = pd.read_csv(p_px, index_col=0, parse_dates=True)
        volume = pd.read_csv(p_vol, index_col=0, parse_dates=True)
    else:
        print(f"Downloading {len(tickers)} tickers from Yahoo Finance (free, one time)...")
        close, price, volume = _download(tickers, config.START)
        close.to_csv(p_close)
        price.to_csv(p_px)
        volume.to_csv(p_vol)

    close = close.dropna(axis=1, how="all")
    volume = volume.reindex(columns=close.columns)
    price = price.reindex(columns=close.columns)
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
    d = {"close": close, "price": price, "volume": volume, "member": member,
         "bench": bench_returns(close, refresh)}
    try:
        from . import universe as _u
        d["sector"] = _u.sectors(RENAMES)
        print(f"Sectors: {sum(t in d['sector'] for t in stocks)} of {len(stocks)} stocks matched")
    except Exception as e:  # sector cap is optional
        print(f"Sector data unavailable ({e}); sector cap is skipped.")
    try:
        d["rf"] = _tbill(close.index, refresh)
        print(f"Cash earns the 13-week T-bill rate (latest {d['rf'].iloc[-1] * 252:.2%}/yr)")
    except Exception as e:  # without it, cash earns 0%
        print(f"T-bill rate unavailable ({e}); cash earns 0%.")
    if config.USE_FUNDAMENTALS:
        try:
            from . import fundamentals
            d["fund"] = fundamentals.load(close.index, stocks, RENAMES)
        except Exception as e:  # fundamentals are optional; price signals still run
            print(f"SEC EDGAR fundamentals unavailable ({e}); continuing with price signals only.")
    return d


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
    price = close.copy()
    # some stocks join late or leave early, like real index changes
    for j, c in enumerate(stocks[:12]):
        cut = idx[int(n * (0.2 + 0.05 * j))]
        if j % 2:
            member.loc[:cut, c] = False
        else:
            member.loc[cut:, c] = False
    # synthetic fundamentals, published quarterly with a lag, so the fundamental signals run too
    q = pd.date_range(idx[0], idx[-1], freq="QE")
    shares = pd.Series(rng.uniform(2e8, 2e9, n_stocks), index=stocks)
    def quarterly(base, noise):
        v = pd.DataFrame(base.values * np.exp(np.cumsum(rng.normal(0.01, noise, (len(q), n_stocks)), axis=0)),
                         index=q + pd.Timedelta(days=90), columns=stocks)
        return v.reindex(v.index.union(idx)).ffill().reindex(idx)
    assets = quarterly(shares * rng.uniform(20, 80, n_stocks), 0.03)
    fund = {"shares": pd.DataFrame(np.tile(shares.values, (n, 1)), index=idx, columns=stocks),
            "assets": assets,
            "equity": assets * rng.uniform(0.2, 0.6, n_stocks),
            "net_income": assets * pd.DataFrame(rng.normal(0.05, 0.03, (n, n_stocks)), index=idx, columns=stocks).rolling(250, min_periods=1).mean(),
            "asset_growth": assets / assets.shift(252) - 1}
    rf = pd.Series(0.02 / 252, index=idx, name="rf")
    sector = {t: ["Tech", "Health", "Finance", "Energy", "Consumer", "Industrial"][i % 6] for i, t in enumerate(stocks)}
    return {"close": close, "price": price, "volume": volume, "member": member, "fund": fund, "sector": sector, "rf": rf,
            "bench": close[config.BENCHMARK].pct_change(fill_method=None).rename("S&P 500 (synthetic)")}
