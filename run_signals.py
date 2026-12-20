"""Layer 1: test every classic signal on its own.

Usage:
    python run_signals.py          # real data from Yahoo Finance (free)
    python run_signals.py --demo   # synthetic data, works offline

Output:
    results/signals_report.csv     # the table printed below
    results/equity_curves.png      # each signal vs the S&P 500
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from quantlab import backtest, config, data, metrics, signals

SPLIT = "2019-01-01"   # before = in-sample, after = out-of-sample (never used to choose anything)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data (offline test)")
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    args = ap.parse_args()

    px = data.demo_prices() if args.demo else data.load_prices(refresh=args.refresh)
    px = px.dropna(axis=1, how="all")
    print(f"{px.shape[1] - 1} stocks, {px.index[0].date()} to {px.index[-1].date()}"
          + ("  [SYNTHETIC DEMO DATA]" if args.demo else ""))

    bench = px[config.BENCHMARK].pct_change().dropna()
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    equal_w = px[stocks].pct_change().mean(axis=1).dropna()

    rows, curves = {}, {}
    for name, score in signals.compute_all(px).items():
        net, turn = backtest.run(px, score)
        ic, t = backtest.information_coefficient(px, score)
        for label, r, tt in [("all", net, turn),
                             ("in-sample", net[:SPLIT], turn[:SPLIT]),
                             ("out-of-sample", net[SPLIT:], turn[SPLIT:])]:
            row = metrics.summarize(r, tt)
            if label == "all":
                row.update({"IC": ic, "IC t-stat": t})
            rows[(name, label)] = row
        curves[name] = net

    start = min(c.index[0] for c in curves.values())
    for name, r in [("S&P 500 (SPY)", bench), ("Equal weight, all stocks", equal_w)]:
        r = r[start:]
        for label, rr in [("all", r), ("in-sample", r[:SPLIT]), ("out-of-sample", r[SPLIT:])]:
            rows[(name, label)] = metrics.summarize(rr)
        curves[name] = r

    report = metrics.table(rows)
    report.index = pd.MultiIndex.from_tuples(report.index, names=["strategy", "period"])
    pd.set_option("display.width", 160)
    print(f"\nTop {config.TOP_N} stocks, rebalanced {config.REBALANCE}, costs {config.COST_BPS} bps\n")
    print(report.xs("all", level="period").to_string())
    print(f"\nOut-of-sample only (from {SPLIT}):\n")
    print(report.xs("out-of-sample", level="period").drop(columns=["IC", "IC t-stat"], errors="ignore").to_string())

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).T.to_csv("results/signals_report.csv")

    fig, ax = plt.subplots(figsize=(11, 6))
    for name, r in curves.items():
        r = r[start:]
        is_bench = name.startswith("S&P")
        ax.plot((1 + r).cumprod(), lw=2.4 if is_bench else 1.2,
                color="#1d1d1f" if is_bench else None, label=name)
    ax.axvline(pd.Timestamp(SPLIT), color="#86868b", ls="--", lw=1)
    ax.text(pd.Timestamp(SPLIT), ax.get_ylim()[1], " out-of-sample", va="top", color="#6e6e73")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Each signal on its own vs the S&P 500 (growth of $1, log scale)"
                 + ("  [SYNTHETIC DEMO DATA]" if args.demo else ""))
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig("results/equity_curves.png", dpi=130)
    print("\nSaved results/signals_report.csv and results/equity_curves.png")


if __name__ == "__main__":
    main()
