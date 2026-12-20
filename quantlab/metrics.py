"""Performance metrics on a daily return series."""
import numpy as np
import pandas as pd


def summarize(r, turnover=None):
    r = r.dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    years = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    out = {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": dd}
    if turnover is not None:
        out["Turnover/yr"] = turnover.sum() / years
    return out


def table(rows):
    df = pd.DataFrame(rows).T
    fmt = {"CAGR": "{:.1%}", "Vol": "{:.1%}", "MaxDD": "{:.1%}",
           "Sharpe": "{:.2f}", "Turnover/yr": "{:.1f}x", "IC": "{:.3f}", "IC t-stat": "{:.1f}", "Years IC>0": "{:.0%}"}
    show = df.copy().astype(object)
    for c in show.columns:
        if c in fmt:
            show[c] = pd.to_numeric(df[c], errors="coerce").map(lambda v, f=fmt[c]: "" if pd.isna(v) else f.format(v))
    return show.fillna("")
