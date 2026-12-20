"""Test every signal on its own, then decide which ones pass.

Usage:
    python run_signals.py           # real data (free): S&P 500 members over time
    python run_signals.py --demo    # synthetic data, works offline
    python run_signals.py --refresh # re-download data

A signal PASSES if, on the in-sample period only, its IC t-stat >= MIN_T and its
IC is positive in at least MIN_POSITIVE_YEARS of years (see quantlab/config.py).
Out-of-sample numbers are shown so you can see whether passing signals held up,
but they are never used to choose.

Output (in results/):
    signals_report.csv   every metric, per signal and period
    ic_by_year.csv       yearly mean IC per signal (stability)
    passed_signals.txt   the signals that passed on their own (the combiner uses all of them anyway)
    equity_curves.png    each signal on its own vs the S&P 500
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from quantlab import backtest, config, data, metrics, signals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data (offline test)")
    ap.add_argument("--refresh", action="store_true", help="re-download data")
    args = ap.parse_args()

    d = data.demo() if args.demo else data.load(refresh=args.refresh)
    px = d["close"]
    split = pd.Timestamp(config.SPLIT)
    n_avg = int(d["member"].sum(axis=1).mean())
    print(f"{px.shape[1] - 1} tickers (about {n_avg} eligible per day), "
          f"{px.index[0].date()} to {px.index[-1].date()}"
          + ("  [SYNTHETIC DEMO DATA]" if args.demo else ""))
    print(f"In-sample: before {split.date()}   Out-of-sample: from {split.date()}\n")

    rows, curves, yearly, passed, summary = {}, {}, {}, [], []
    for name, score in signals.compute_all(d).items():
        net, turn = backtest.run(d, score)
        ic = backtest.ic_series(d, score)
        ic_in, ic_out = ic[ic.index < split], ic[ic.index >= split]
        m_in, t_in, pos_in = backtest.ic_stats(ic_in)
        m_out, t_out, _ = backtest.ic_stats(ic_out)
        ok = (t_in >= config.MIN_T) and (pos_in >= config.MIN_POSITIVE_YEARS)
        if ok:
            passed.append(name)
        yearly[name] = ic.groupby(ic.index.year).mean()
        for label, r, tt in [("in-sample", net[net.index < split], turn[turn.index < split]),
                             ("out-of-sample", net[net.index >= split], turn[turn.index >= split])]:
            row = metrics.summarize(r, tt)
            if label == "in-sample":
                row.update({"IC": m_in, "IC t-stat": t_in, "Years IC>0": pos_in, "Pass": "yes" if ok else ""})
            else:
                row.update({"IC": m_out, "IC t-stat": t_out})
            rows[(name, label)] = row
        curves[name] = net
        r_in = metrics.summarize(net[net.index < split])
        r_out = metrics.summarize(net[net.index >= split])
        summary.append({"name": name, "family": signals.FAMILY.get(name, "Other"),
                        "doc": (signals.SIGNALS[name].__doc__ or "").strip().split("\n")[0],
                        "ic_t_in": round(float(t_in), 2), "ic_t_out": round(float(t_out), 2),
                        "years_pos": round(float(pos_in), 2), "passed": bool(ok),
                        "sharpe_in": round(float(r_in.get("Sharpe", 0)), 2),
                        "sharpe_out": round(float(r_out.get("Sharpe", 0)), 2)})
        print(f"  {name:<18} in-sample IC t={t_in:5.1f}  {'PASS' if ok else ''}")

    start = min(c.index[0] for c in curves.values())
    stocks = [c for c in px.columns if c != config.BENCHMARK]
    rets = px[stocks].pct_change(fill_method=None).where(d["member"])
    baselines = {"S&P 500 (SPY)": px[config.BENCHMARK].pct_change(fill_method=None),
                 "Equal weight, eligible stocks": rets.mean(axis=1)}
    for name, r in baselines.items():
        r = r[start:].dropna()
        rows[(name, "in-sample")] = metrics.summarize(r[r.index < split])
        rows[(name, "out-of-sample")] = metrics.summarize(r[r.index >= split])
        curves[name] = r

    report = metrics.table(rows)
    report.index = pd.MultiIndex.from_tuples(report.index, names=["strategy", "period"])
    pd.set_option("display.width", 200)
    print(f"\nTop {config.TOP_N} stocks, rebalanced {config.REBALANCE}, costs {config.COST_BPS} bps")
    for label in ["in-sample", "out-of-sample"]:
        print(f"\n{label.upper()}\n")
        print(report.xs(label, level="period").dropna(axis=1, how="all").to_string())

    print(f"\nPassed ({len(passed)} of {len(rows) // 2 - 2}): {', '.join(passed) or 'none'}")

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).T.to_csv("results/signals_report.csv")
    pd.DataFrame(yearly).round(4).to_csv("results/ic_by_year.csv")
    with open("results/passed_signals.txt", "w") as f:
        f.write("# Signals that passed alone (in-sample IC t >= %s, positive in >= %d%% of years)\n"
                % (config.MIN_T, round(config.MIN_POSITIVE_YEARS * 100)))
        f.write("\n".join(passed) + "\n" if passed else "none\n")
    with open("results/signals_summary.json", "w") as f:
        json.dump({"min_t": config.MIN_T, "split": config.SPLIT, "signals": summary}, f, indent=1)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for name, r in curves.items():
        r = r[start:]
        is_bench = name.startswith("S&P")
        ax.plot((1 + r.fillna(0)).cumprod(), lw=2.6 if is_bench else 1.1,
                color="#1d1d1f" if is_bench else None,
                ls="-" if (is_bench or name in passed or name.startswith("Equal")) else ":",
                label=name + (" (pass)" if name in passed else ""))
    ax.axvline(split, color="#86868b", ls="--", lw=1)
    ax.text(split, ax.get_ylim()[1], " out-of-sample", va="top", color="#6e6e73")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Each signal on its own vs the S&P 500 (growth of $1, log scale; dotted = did not pass)"
                 + ("  [SYNTHETIC DEMO DATA]" if args.demo else ""), fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=3)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig("results/equity_curves.png", dpi=130)
    print("Saved results/ (signals_report.csv, ic_by_year.csv, passed_signals.txt, equity_curves.png)")


if __name__ == "__main__":
    main()
