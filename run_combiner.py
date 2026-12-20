"""Layer 3: combine all signals and test the result walk-forward.

Usage:
    python run_combiner.py          # real data (free)
    python run_combiner.py --demo   # synthetic data, works offline

Every prediction is out-of-sample: the model is retrained at the start of each
year on past data only, then scores that year.

Output (in results/):
    combiner_report.csv    performance of each combiner vs the S&P 500, by period
    combiner_equity.png    growth of $1: gradient boosting, simple average, SPY
    latest_picks.csv       this week's ranking from a model trained on all known data

and (real data only) the forward paper-trading record in paper/.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from quantlab import backtest, combiner, config, dashboard, data, metrics, paper, signals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data (offline test)")
    ap.add_argument("--refresh", action="store_true", help="re-download data")
    args = ap.parse_args()

    d = data.demo() if args.demo else data.load(refresh=args.refresh)
    px = d["close"]
    start = pd.Timestamp(config.COMBINER_START)
    split = pd.Timestamp(config.SPLIT)
    print(f"{px.shape[1] - 1} tickers, {px.index[0].date()} to {px.index[-1].date()}"
          + ("  [SYNTHETIC DEMO DATA]" if args.demo else ""))

    scores = signals.compute_all(d)
    names = list(scores)
    panel, _ = combiner.build_panel(d, scores)
    print(f"Panel: {len(panel):,} stock-weeks, {len(names)} signals\n")
    print(f"Walk-forward from {start.date()} (retrained every January):")
    gbm, avg = combiner.walk_forward(panel, names, start)

    curves, rows, ic_info = {}, {}, {}
    periods = [("walk-forward, all", start, None),
               (f"{start.year}-{split.year - 1}", start, split),
               (f"{split.year} on", split, None)]

    def add(name, r, turn=None):
        curves[name] = r
        for label, lo, hi in periods:
            sel = (r.index >= lo) & ((r.index < hi) if hi is not None else True)
            t = turn[(turn.index >= lo) & ((turn.index < hi) if hi is not None else True)] if turn is not None else None
            rows[(name, label)] = metrics.summarize(r[sel], t)

    for name, pred in [("Gradient boosting", gbm), ("Simple average", avg)]:
        wide = combiner.to_wide(pred.dropna(), px.index)
        net, turn = backtest.run(d, wide)
        add(name, net[net.index >= start], turn[turn.index >= start])
        sub = panel.loc[pred.dropna().index]
        ic = sub[["target"]].assign(p=pred.dropna()).groupby(level="date").apply(
            lambda g: g["p"].corr(g["target"], method="spearman")).dropna()
        m, t, pos = backtest.ic_stats(ic)
        rows[(name, "walk-forward, all")].update({"IC": m, "IC t-stat": t, "Years IC>0": pos})
        ic_info[name] = {"ic": round(float(m), 4), "t": round(float(t), 2), "years_pos": round(float(pos), 2)}
        print(f"  {name:<18} weekly IC {m:.3f} (t={t:.1f}), positive in {pos:.0%} of years")
        if name == "Gradient boosting":
            # same predictions, with the risk controls: more holdings, sector cap, volatility target
            net_r, turn_r = backtest.run(d, wide, top_n=config.RISK_TOP_N,
                                         sector_cap=config.SECTOR_CAP, vol_target=config.VOL_TARGET)
            add("Risk-controlled", net_r[net_r.index >= start], turn_r[turn_r.index >= start])

    stocks = [c for c in px.columns if c != config.BENCHMARK]
    add("S&P 500 (SPY)", px[config.BENCHMARK].pct_change(fill_method=None)[start:].dropna())
    add("Equal weight, eligible stocks",
        px[stocks].pct_change(fill_method=None).where(d["member"]).mean(axis=1)[start:].dropna())

    report = metrics.table(rows)
    report.index = pd.MultiIndex.from_tuples(report.index, names=["strategy", "period"])
    pd.set_option("display.width", 200)
    print(f"\nTop {config.TOP_N} stocks, rebalanced {config.REBALANCE}, costs {config.COST_BPS} bps. "
          "All numbers are out-of-sample.")
    for label, _, _ in periods:
        print(f"\n{label.upper()}\n")
        print(report.xs(label, level="period").replace("", pd.NA).dropna(axis=1, how="all").fillna("").to_string())

    last, picks = combiner.fit_latest(panel, names)
    os.makedirs("results", exist_ok=True)
    picks.round(4).to_csv("results/latest_picks.csv")
    print(f"\nTop {config.RISK_TOP_N} for the week after {last.date()} (research only, not advice):")
    print(", ".join(picks.index[:config.RISK_TOP_N]))
    if not args.demo:
        # forward test: record this week's portfolio before its outcome is known, then score past weeks
        paper.record(last, list(picks.index), top_n=config.RISK_TOP_N,
                     sector=d.get("sector"), cap=config.SECTOR_CAP)
        paper.report(px)

    pd.DataFrame(rows).T.to_csv("results/combiner_report.csv")
    dashboard.write(curves, picks, last, ic_info, start, split, px)
    fig, ax = plt.subplots(figsize=(12, 6))
    style = {"Risk-controlled": dict(color="#0066cc", lw=2.4),
             "Gradient boosting": dict(color="#6ea8e0", lw=1.6),
             "Simple average": dict(color="#86868b", lw=1.6),
             "S&P 500 (SPY)": dict(color="#1d1d1f", lw=2.4),
             "Equal weight, eligible stocks": dict(color="#c7c7cc", lw=1.2, ls="--")}
    for name, r in curves.items():
        ax.plot((1 + r.fillna(0)).cumprod(), label=name, **style.get(name, {}))
    ax.axvline(split, color="#86868b", ls=":", lw=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Combined signals, walk-forward out-of-sample vs the S&P 500 (growth of $1, log scale)"
                 + ("  [SYNTHETIC DEMO DATA]" if args.demo else ""), fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig("results/combiner_equity.png", dpi=130)
    print("Saved results/ (combiner_report.csv, combiner_equity.png, latest_picks.csv)")


if __name__ == "__main__":
    main()
