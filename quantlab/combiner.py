"""Layer 3: combine many weak signals into one score.

Each week, every eligible stock gets a feature row: its percentile rank on each
signal (0 = worst, 1 = best that week). The target is the stock's percentile
rank on next week's return. Two combiners are compared:

  * Simple average: the mean of the signal ranks. No fitting, hard to overfit.
  * Gradient boosting: a tree model (scikit-learn) that can learn which signals
    matter, and in which combinations.

Walk-forward: at the start of each year the model is trained only on weeks whose
outcome was already known, then scores that whole year. Every prediction is
therefore out-of-sample. Hyperparameters are fixed in advance, not tuned.
"""
import numpy as np
import pandas as pd

from . import config

MODEL_PARAMS = dict(max_iter=200, learning_rate=0.05, max_depth=3,
                    min_samples_leaf=200, l2_regularization=1.0, random_state=0)


def rebalance_days(index, rule=None):
    """Last trading day of each rebalance period (e.g. each Friday or the day before a holiday)."""
    rule = rule or config.REBALANCE
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.resample(rule).last().dropna().values)


def build_panel(d, scores, horizon_days=None):
    """Long table: one row per (rebalance day, eligible stock), with ranked features
    and the ranked next-period return as the target."""
    px = d["close"]
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    days = rebalance_days(px.index)
    member = d["member"].reindex(index=px.index, columns=stocks).fillna(False).astype(bool)

    # next-period return: from this rebalance close to the next rebalance close
    p = px[stocks].reindex(days)
    fwd = p.shift(-1) / p - 1
    if horizon_days:
        fwd = (px[stocks].shift(-horizon_days) / px[stocks] - 1).reindex(days)

    elig = member.reindex(days)
    feats = {}
    for name, s in scores.items():
        s = s.reindex(columns=stocks).reindex(days).where(elig)
        feats[name] = s.rank(axis=1, pct=True)
    target = fwd.where(elig).rank(axis=1, pct=True)

    long = {n: f.stack(future_stack=True) for n, f in feats.items()}
    panel = pd.DataFrame(long)
    panel["target"] = target.stack(future_stack=True)
    panel["fwd_ret"] = fwd.where(elig).stack(future_stack=True)
    panel.index.names = ["date", "ticker"]
    # keep rows where the stock was eligible and at least half the signals exist
    panel = panel[elig.stack(future_stack=True).reindex(panel.index).fillna(False).values]
    names = list(scores)
    panel = panel[panel[names].notna().sum(axis=1) >= len(names) / 2]
    return panel, days


def walk_forward(panel, names, start, retrain="YS"):
    """Out-of-sample predictions from yearly retraining. Returns (gbm, average) Series
    indexed like the panel rows from `start` on."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    dates = panel.index.get_level_values("date")
    avg = panel[names].mean(axis=1)
    gbm = pd.Series(np.nan, index=panel.index)
    cutoffs = pd.date_range(pd.Timestamp(start), dates.max() + pd.offsets.YearBegin(1), freq=retrain)
    for lo, hi in zip(cutoffs[:-1], cutoffs[1:]):
        test = (dates >= lo) & (dates < hi)
        if not test.any():
            continue
        # train only on weeks whose next-week outcome was known before `lo`
        last_known = dates[dates < lo].unique().sort_values()
        if len(last_known) < 2:
            continue
        train = (dates < last_known[-1]) & panel["target"].notna().values
        if train.sum() < 5000:
            continue
        # use only signals that already had history in the training window
        cols = [n for n in names if panel.loc[train, n].notna().mean() > 0.2]
        model = HistGradientBoostingRegressor(**MODEL_PARAMS)
        model.fit(panel.loc[train, cols], panel.loc[train, "target"])
        gbm[test] = model.predict(panel.loc[test, cols])
        print(f"  trained on {train.sum():>7,} rows up to {last_known[-1].date()} "
              f"({len(cols)} signals), scored {lo.year}")
    keep = dates >= pd.Timestamp(start)
    return gbm[keep], avg[keep]


def fit_latest(panel, names):
    """Train on every week with a known outcome and score the most recent week:
    the picks for the coming week."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    known = panel["target"].notna()
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(panel.loc[known, names], panel.loc[known, "target"])
    last = panel.index.get_level_values("date").max()
    rows = panel.xs(last, level="date")
    out = pd.DataFrame({"score": model.predict(rows[names]), "simple_average": rows[names].mean(axis=1)},
                       index=rows.index)
    return last, out.sort_values("score", ascending=False)


def to_wide(pred, index):
    """Long predictions -> dates x tickers, forward-filled within the week for the backtester."""
    wide = pred.unstack("ticker")
    return wide.reindex(index).ffill(limit=6)
