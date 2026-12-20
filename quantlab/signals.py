"""Signal library. Each signal maps prices -> a score per stock per day.

Rule: a score on day t may only use prices up to and including day t.
Higher score = more attractive. Signals are compared across stocks
(cross-sectionally), so only the ranking on each day matters.
"""
import numpy as np
import pandas as pd


def momentum_12_1(px):
    """12-month return, skipping the most recent month (classic momentum)."""
    return px.shift(21) / px.shift(252) - 1


def momentum_6_1(px):
    """6-month return, skipping the most recent month."""
    return px.shift(21) / px.shift(126) - 1


def reversal_1w(px):
    """Short-term mean reversion: last week's losers tend to bounce."""
    return -(px / px.shift(5) - 1)


def reversal_1m(px):
    """One-month mean reversion."""
    return -(px / px.shift(21) - 1)


def low_volatility(px):
    """Low-volatility anomaly: calmer stocks have had better risk-adjusted returns."""
    return -np.log(px).diff().rolling(63).std()


def near_52w_high(px):
    """How close the price is to its 52-week high."""
    return px / px.rolling(252).max()


def trend_50_200(px):
    """Distance between the 50-day and 200-day moving averages."""
    return px.rolling(50).mean() / px.rolling(200).mean() - 1


SIGNALS = {
    "momentum_12_1": momentum_12_1,
    "momentum_6_1": momentum_6_1,
    "reversal_1w": reversal_1w,
    "reversal_1m": reversal_1m,
    "low_volatility": low_volatility,
    "near_52w_high": near_52w_high,
    "trend_50_200": trend_50_200,
}


def compute_all(px):
    """Dict of signal name -> DataFrame of scores (dates x stocks)."""
    return {name: f(px) for name, f in SIGNALS.items()}
