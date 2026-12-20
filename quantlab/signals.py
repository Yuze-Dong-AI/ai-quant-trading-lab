"""Signal library. Each signal maps data -> a score per stock per day.

Rules:
  * A score on day t may only use data up to and including day t.
  * Higher score = more attractive. The sign of each signal is fixed in advance
    from published research, never flipped after looking at results.
  * Signals are compared across stocks on each day, so only the ranking matters.

`d` is the dict from quantlab.data: d["close"], d["price"], d["volume"] (benchmark
included) and d["fund"] (SEC EDGAR fundamentals, optional).
"""
import numpy as np
import pandas as pd

from . import config


def _px(d):
    return d["close"].drop(columns=[config.BENCHMARK], errors="ignore")


def _ret(d):
    return _px(d).pct_change(fill_method=None)


# ---------- Momentum: winners keep winning (Jegadeesh & Titman 1993) ----------

def momentum_12_1(d):
    """12-month return, skipping the most recent month."""
    px = _px(d)
    return px.shift(21) / px.shift(252) - 1


def momentum_6_1(d):
    """6-month return, skipping the most recent month."""
    px = _px(d)
    return px.shift(21) / px.shift(126) - 1


def momentum_3_1(d):
    """3-month return, skipping the most recent month."""
    px = _px(d)
    return px.shift(21) / px.shift(63) - 1


def momentum_risk_adj(d):
    """12-1 momentum divided by volatility: steadier winners score higher."""
    vol = _ret(d).rolling(252, min_periods=200).std()
    return momentum_12_1(d) / vol


def seasonality(d):
    """Same calendar month's average return over the past 10 years (Heston & Sadka 2008)."""
    px = _px(d)
    m = px.resample("ME").last().pct_change(fill_method=None)
    # value at month-end t predicts month t+1, so use lags 11, 23, ... (same month, past years)
    lags = [m.shift(12 * k - 1) for k in range(1, 11)]
    seas = pd.concat(lags).groupby(level=0).mean()
    seas = seas.where(pd.concat(lags).groupby(level=0).count() >= 3)
    return seas.reindex(seas.index.union(px.index)).ffill().reindex(px.index)


# ---------- Reversal: short-term overreaction fades ----------

def reversal_1w(d):
    """Last week's losers tend to bounce."""
    px = _px(d)
    return -(px / px.shift(5) - 1)


def reversal_1m(d):
    """Last month's losers tend to bounce (Jegadeesh 1990)."""
    px = _px(d)
    return -(px / px.shift(21) - 1)


# ---------- Risk: calmer stocks have had better risk-adjusted returns ----------

def low_volatility(d):
    """Low 3-month volatility (Ang et al. 2006; Baker et al. 2011)."""
    return -_ret(d).rolling(63, min_periods=50).std()


def low_beta(d):
    """Low beta to the S&P 500, estimated as in Frazzini & Pedersen (2014, betting against beta):
    volatilities from 1 year of daily log returns, correlation from 5 years of overlapping
    3-day log returns (handles stocks that trade out of sync), shrunk toward 1 with weight 0.6."""
    lr = np.log(_px(d)).diff()
    m = np.log(d["close"][config.BENCHMARK]).diff()
    sd_i = lr.rolling(252, min_periods=120).std()
    sd_m = m.rolling(252, min_periods=120).std()
    corr = lr.rolling(3).sum().rolling(1260, min_periods=750).corr(m.rolling(3).sum())
    beta = corr * sd_i.div(sd_m, axis=0)
    return -(0.6 * beta + 0.4)


def idio_volatility(d):
    """Low idiosyncratic volatility: stock risk not explained by the market (Ang et al. 2006)."""
    r = _ret(d)
    m = d["close"][config.BENCHMARK].pct_change(fill_method=None)
    beta = r.rolling(252, min_periods=200).cov(m).div(m.rolling(252, min_periods=200).var(), axis=0)
    resid = r - beta.mul(m, axis=0)
    return -resid.rolling(63, min_periods=50).std()


def lottery_max(d):
    """Avoid 'lottery' stocks: low maximum daily return in the past month (Bali et al. 2011)."""
    return -_ret(d).rolling(21, min_periods=15).max()


def low_skew(d):
    """Avoid positively skewed returns over 6 months (investors overpay for lottery-like payoffs)."""
    return -_ret(d).rolling(126, min_periods=100).skew()


# ---------- Trend and price level ----------

def near_52w_high(d):
    """Price close to its 52-week high (George & Hwang 2004)."""
    px = _px(d)
    return px / px.rolling(252, min_periods=200).max()


def trend_50_200(d):
    """50-day vs 200-day moving average."""
    px = _px(d)
    return px.rolling(50).mean() / px.rolling(200).mean() - 1


def trend_vol_scaled(d):
    """Trend scaled by typical price moves (Lemperiere, Bouchaud et al. 2014, CFM): distance of the
    price from its 5-month exponential average, divided by the average absolute daily move."""
    px = _px(d)
    n = 105
    return (px - px.ewm(span=n, min_periods=n).mean()) / px.diff().abs().ewm(span=n, min_periods=n).mean()


def low_volatility_3y(d):
    """Low 3-year volatility of weekly returns (Blitz & van Vliet 2007, Robeco): a slower,
    lower-turnover version of the low-volatility effect."""
    return -_px(d).pct_change(5, fill_method=None).rolling(756, min_periods=504).std()


# ---------- Liquidity ----------

def illiquidity(d):
    """Amihud (2002) illiquidity: price impact per dollar traded. Less liquid stocks
    have earned a premium (weak among large caps)."""
    px = _px(d)
    vol = d["volume"].reindex(columns=px.columns)
    dollar = (px * vol).replace(0, np.nan)
    return (_ret(d).abs() / dollar).rolling(63, min_periods=50).mean() * 1e9


# ---------- Fundamentals (free SEC EDGAR data, public 90 days after each period) ----------

def _fund(d, key):
    f = d.get("fund") or {}
    x = f.get(key)
    if x is None:
        return None
    return x.reindex(index=d["close"].index, columns=_px(d).columns)


def _market_cap(d):
    shares = _fund(d, "shares")
    if shares is None or "price" not in d:
        return None
    cap = d["price"].reindex(columns=shares.columns) * shares
    return cap.where(cap > 0)


def earnings_yield(d):
    """Value: last full-year net income divided by market value (Basu 1977)."""
    ni, cap = _fund(d, "net_income"), _market_cap(d)
    return None if ni is None or cap is None else ni / cap


def book_to_market(d):
    """Value: shareholders' equity divided by market value (Fama & French 1992)."""
    eq, cap = _fund(d, "equity"), _market_cap(d)
    return None if eq is None or cap is None else (eq / cap).where(eq > 0)


def profitability(d):
    """Quality: net income over total assets (return on assets; Novy-Marx 2013 uses gross profit)."""
    ni, a = _fund(d, "net_income"), _fund(d, "assets")
    return None if ni is None or a is None else ni / a.where(a > 0)


def low_asset_growth(d):
    """Investment: firms that grow their assets slowly have earned more (Cooper et al. 2008)."""
    g = _fund(d, "asset_growth")
    return None if g is None else -g


SIGNALS = {
    "momentum_12_1": momentum_12_1,
    "momentum_6_1": momentum_6_1,
    "momentum_3_1": momentum_3_1,
    "momentum_risk_adj": momentum_risk_adj,
    "seasonality": seasonality,
    "reversal_1w": reversal_1w,
    "reversal_1m": reversal_1m,
    "low_volatility": low_volatility,
    "low_beta": low_beta,
    "idio_volatility": idio_volatility,
    "lottery_max": lottery_max,
    "low_skew": low_skew,
    "near_52w_high": near_52w_high,
    "trend_50_200": trend_50_200,
    "trend_vol_scaled": trend_vol_scaled,
    "low_volatility_3y": low_volatility_3y,
    "illiquidity": illiquidity,
    "earnings_yield": earnings_yield,
    "book_to_market": book_to_market,
    "profitability": profitability,
    "low_asset_growth": low_asset_growth,
}


FAMILY = {
    "momentum_12_1": "Momentum", "momentum_6_1": "Momentum", "momentum_3_1": "Momentum",
    "momentum_risk_adj": "Momentum", "seasonality": "Momentum",
    "reversal_1w": "Reversal", "reversal_1m": "Reversal",
    "low_volatility": "Risk", "low_beta": "Risk", "idio_volatility": "Risk",
    "lottery_max": "Risk", "low_skew": "Risk",
    "near_52w_high": "Trend", "trend_50_200": "Trend", "trend_vol_scaled": "Trend",
    "low_volatility_3y": "Risk", "illiquidity": "Liquidity",
    "earnings_yield": "Value", "book_to_market": "Value",
    "profitability": "Quality", "low_asset_growth": "Investment",
}


def compute_all(d, names=None):
    """Dict of signal name -> DataFrame of scores (dates x stocks)."""
    names = names or list(SIGNALS)
    out = {n: SIGNALS[n](d) for n in names}
    # skip signals with no data (e.g. fundamentals when SEC EDGAR is unreachable)
    return {n: s for n, s in out.items() if s is not None and s.notna().to_numpy().any()}
