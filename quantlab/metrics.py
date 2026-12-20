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


def implied_trials(returns, m):
    """Bailey & Lopez de Prado (2014), Appendix A.3: similar versions are not independent tries.
    Implied number of independent trials from the average pairwise correlation of the versions'
    returns: N = rho + (1 - rho) * M."""
    df = pd.concat(returns, axis=1).dropna()
    c = df.corr().values
    k = c.shape[0]
    rho = (c.sum() - k) / (k * (k - 1)) if k > 1 else 0.0
    return max(rho + (1 - rho) * m, 2.0), float(rho)


def spa_test(diffs, n_boot=1000, block=20, seed=0):
    """Hansen (2005) test for superior predictive ability. `diffs`: list of daily return
    differences (strategy minus benchmark), one per version tried. Null: no version beats the
    benchmark. Studentized statistic, consistent sample-dependent null, stationary bootstrap
    (Politis & Romano) with mean block length `block` days. Returns the p-value."""
    x = pd.concat(diffs, axis=1).dropna().values
    n, k = x.shape
    rng = np.random.default_rng(seed)
    dbar = x.mean(axis=0)
    idx = rng.integers(0, n, size=n_boot)
    means = np.zeros((n_boot, k))
    sums = x[idx].copy()
    for t in range(1, n):
        new = rng.random(n_boot) < 1.0 / block
        idx = np.where(new, rng.integers(0, n, size=n_boot), (idx + 1) % n)
        sums += x[idx]
    means = sums / n
    omega = np.sqrt(n) * (means - dbar).std(axis=0)
    omega[omega == 0] = np.nan
    stat = max(np.nanmax(np.sqrt(n) * dbar / omega), 0.0)
    clearly_worse = np.sqrt(n) * dbar / omega <= -np.sqrt(2 * np.log(np.log(n)))
    mu_c = np.where(clearly_worse, dbar, 0.0)          # Hansen's consistent null
    boot = np.maximum(np.nanmax(np.sqrt(n) * (means - dbar + mu_c) / omega, axis=1), 0.0)
    return float((boot >= stat).mean())


def table(rows):
    df = pd.DataFrame(rows).T
    fmt = {"CAGR": "{:.1%}", "Vol": "{:.1%}", "MaxDD": "{:.1%}",
           "Sharpe": "{:.2f}", "Turnover/yr": "{:.1f}x", "IC": "{:.3f}", "IC t-stat": "{:.1f}", "Years IC>0": "{:.0%}"}
    show = df.copy().astype(object)
    for c in show.columns:
        if c in fmt:
            show[c] = pd.to_numeric(df[c], errors="coerce").map(lambda v, f=fmt[c]: "" if pd.isna(v) else f.format(v))
    return show.fillna("")
