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


def deflated_sharpe(excess, trial_sharpes, n_trials):
    """Bailey & Lopez de Prado (2014). Probability that the true Sharpe ratio of `excess`
    (daily returns over the benchmark) is above zero, after allowing for `n_trials` versions tried.
    trial_sharpes: daily Sharpe ratios of the versions we have, to estimate their spread."""
    from scipy.stats import norm
    r = excess.dropna()
    t = len(r)
    sr = r.mean() / r.std()
    g3, g4 = r.skew(), r.kurt() + 3
    v = np.var(trial_sharpes, ddof=1) if len(trial_sharpes) > 1 else 0.0
    emc = 0.5772156649
    n = max(int(n_trials), 2)
    sr0 = np.sqrt(v) * ((1 - emc) * norm.ppf(1 - 1 / n) + emc * norm.ppf(1 - 1 / (n * np.e)))
    z = (sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return {"dsr": float(norm.cdf(z)), "psr": float(norm.cdf(sr * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))),
            "sharpe_ann": float(sr * np.sqrt(252)), "hurdle_ann": float(sr0 * np.sqrt(252)), "trials": n}


def table(rows):
    df = pd.DataFrame(rows).T
    fmt = {"CAGR": "{:.1%}", "Vol": "{:.1%}", "MaxDD": "{:.1%}",
           "Sharpe": "{:.2f}", "Turnover/yr": "{:.1f}x", "IC": "{:.3f}", "IC t-stat": "{:.1f}", "Years IC>0": "{:.0%}"}
    show = df.copy().astype(object)
    for c in show.columns:
        if c in fmt:
            show[c] = pd.to_numeric(df[c], errors="coerce").map(lambda v, f=fmt[c]: "" if pd.isna(v) else f.format(v))
    return show.fillna("")
