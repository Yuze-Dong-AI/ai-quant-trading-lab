"""Free company fundamentals from SEC EDGAR (XBRL "frames" API, no key needed).

One request returns a single number for every US-listed company for one
concept and one period, e.g. total assets at the end of 2019 Q1. About 250
requests cover 2009 to today for the four concepts used here.

No peeking at the future: a value counts only from 90 days after its period
ended (companies have 40-90 days to file), so a backtest never uses a number
before it could have been read. Caveat: the API returns each company's latest
filing for a period, so later restatements can leak in a little.

SEC asks automated users to identify themselves with a name and contact email.
Set the SEC_USER_AGENT environment variable (or a GitHub Actions secret of the
same name) to your name and contact address. If SEC refuses, the lab carries on with
price signals only.
"""
import gzip
import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

from . import config

USER_AGENT = os.environ.get("SEC_USER_AGENT") or "AI Quant Trading Lab research (open-source project)"
LAST_ERROR = None
LAG_DAYS = 90

# (name, taxonomy, concept, unit, kind) - kind "annual" = full-year flow, "instant" = quarter-end balance
CONCEPTS = [
    ("net_income", "us-gaap", "NetIncomeLoss", "USD", "annual"),
    ("equity", "us-gaap", "StockholdersEquity", "USD", "instant"),
    ("assets", "us-gaap", "Assets", "USD", "instant"),
    ("shares", "us-gaap", "CommonStockSharesOutstanding", "shares", "instant"),
]


def _get(url, tries=3):
    global LAST_ERROR
    for i in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                time.sleep(0.15)             # SEC fair access: stay well under 10 requests/second
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            LAST_ERROR = f"HTTP {e.code}"
            if e.code in (403, 404):          # 404: no data for that period; 403: access refused, retrying won't help
                return None
            time.sleep(2 * (i + 1))
        except Exception as e:
            LAST_ERROR = repr(e)
            time.sleep(2 * (i + 1))
    return None


def cik_map():
    """Current ticker -> CIK from SEC (tickers use Yahoo-style dashes, e.g. BRK-B)."""
    js = _get("https://www.sec.gov/files/company_tickers.json")
    if not js:
        raise RuntimeError(f"SEC ticker list not available ({LAST_ERROR})")
    out = {}
    for row in js.values():
        out.setdefault(row["ticker"].upper().replace(".", "-"), int(row["cik_str"]))
    return out


def _periods(start_year, end_year, kind):
    if kind == "annual":
        return [(f"CY{y}", pd.Timestamp(f"{y}-12-31")) for y in range(start_year, end_year + 1)]
    out = []
    for y in range(start_year, end_year + 1):
        for q in range(1, 5):
            out.append((f"CY{y}Q{q}I", pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0)))
    return out


def download(start_year=None, refresh=False):
    """Long table: concept, cik, period, end, value. Cached to CSV."""
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    path = os.path.join(config.CACHE_DIR, "sec_fundamentals.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, parse_dates=["end", "period_end"])
    start_year = start_year or pd.Timestamp(config.START).year - 1
    end_year = pd.Timestamp.today().year
    rows = []
    for name, tax, concept, unit, kind in CONCEPTS:
        n = 0
        for label, period_end in _periods(start_year, end_year, kind):
            if period_end > pd.Timestamp.today():
                continue
            js = _get(f"https://data.sec.gov/api/xbrl/frames/{tax}/{concept}/{unit}/{label}.json")
            if js is None and n == 0 and LAST_ERROR and LAST_ERROR.startswith("HTTP 403"):
                raise RuntimeError(f"SEC refused the request ({LAST_ERROR})")
            for e in (js or {}).get("data", []):
                rows.append((name, int(e["cik"]), label, e.get("end"), period_end, float(e["val"])))
                n += 1
        print(f"  SEC EDGAR {concept}: {n:,} company-periods")
    df = pd.DataFrame(rows, columns=["concept", "cik", "period", "end", "period_end", "value"])
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df.to_csv(path, index=False)
    return df


def to_daily(long, concept, tickers, ciks, index, transform=None):
    """Dates x tickers: the latest value that was public on each day."""
    df = long[long["concept"] == concept].copy()
    if df.empty:
        return pd.DataFrame(index=index, columns=tickers, dtype=float)
    end = df["end"].fillna(df["period_end"])
    df["avail"] = pd.concat([end, df["period_end"]], axis=1).max(axis=1) + pd.Timedelta(days=LAG_DAYS)
    wide = df.pivot_table(index="period_end", columns="cik", values="value", aggfunc="last").sort_index()
    avail = df.pivot_table(index="period_end", columns="cik", values="avail", aggfunc="last").sort_index()
    if transform is not None:
        wide = transform(wide)
    out = {}
    for t in tickers:
        c = ciks.get(t)
        if c is None or c not in wide.columns:
            continue
        s = pd.Series(wide[c].values, index=pd.to_datetime(avail[c].values)).dropna()
        s = s[~s.index.isna()].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if len(s):
            out[t] = s
    daily = pd.DataFrame(out)
    daily = daily.reindex(daily.index.union(index)).ffill(limit=400).reindex(index)
    return daily.reindex(columns=tickers)


def load(index, tickers, renames=None):
    """Daily fundamentals for the given tickers: dict of DataFrames."""
    renames = renames or {}
    ciks = cik_map()
    ciks = {t: ciks.get(renames.get(t, t)) for t in tickers}
    found = sum(v is not None for v in ciks.values())
    print(f"SEC EDGAR: matched {found} of {len(tickers)} tickers to a company")
    long = download()
    out = {name: to_daily(long, name, tickers, ciks, index) for name, *_ in CONCEPTS}
    # asset growth over the past year, from quarter-end balances (4 quarters back)
    out["asset_growth"] = to_daily(long, "assets", tickers, ciks, index,
                                   transform=lambda w: w / w.shift(4) - 1)
    return out
