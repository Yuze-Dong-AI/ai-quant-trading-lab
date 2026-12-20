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


CONTROLS = {
    "30 holdings": dict(top_n=config.RISK_TOP_N),
    "Sector cap 25%": dict(sector_cap=config.SECTOR_CAP),
    "Volatility target 15%": dict(vol_target=config.VOL_TARGET),
    "Momentum-crash guard": dict(panic_guard=True),
}


def choose_controls(d, wide, start, split):
    """Test each risk control on its own, decide on start..split only (rule in config), then
    combine the ones kept. Prints the test so every choice is visible in the log."""
    full = {}

    def early(**kw):
        net, _ = backtest.run(d, wide, **kw)
        full[len(full)] = net[net.index >= start]
        return metrics.summarize(net[(net.index >= start) & (net.index < split)])
    base = early()
    print(f"\nRisk controls, each tested alone on {start.year}-{split.year - 1} only "
          f"(kept if it lowers risk and costs at most {config.CONTROL_MAX_SHARPE_LOSS:.2f} Sharpe):")
    print(f"  {'Plain model':<24} Sharpe {base['Sharpe']:.2f}  vol {base['Vol']:.1%}  worst drop {base['MaxDD']:.1%}")
    kept, settings, tests = [], {}, []
    for label, kw in CONTROLS.items():
        m = early(**kw)
        if label == "Momentum-crash guard":
            p = backtest.panic_weight(d)
            days = int((p[(p.index >= start) & (p.index < split)] > 0).sum())
            print(f"  ({label}: {days} panic days in {start.year}-{split.year - 1})")
        safer = m["Vol"] < base["Vol"] or m["MaxDD"] > base["MaxDD"]
        ok = safer and m["Sharpe"] >= base["Sharpe"] - config.CONTROL_MAX_SHARPE_LOSS
        print(f"  {label:<24} Sharpe {m['Sharpe']:.2f}  vol {m['Vol']:.1%}  worst drop {m['MaxDD']:.1%}  "
              f"-> {'KEEP' if ok else 'drop'}")
        tests.append({"control": label, "sharpe": round(float(m["Sharpe"]), 3), "vol": round(float(m["Vol"]), 4),
                      "maxdd": round(float(m["MaxDD"]), 4), "kept": bool(ok)})
        if ok:
            kept.append(label)
            settings.update(kw)
    print(f"  Kept: {', '.join(kept) if kept else 'none (risk-controlled = plain model)'}\n")
    return {"kept": kept, "settings": settings, "tests": tests, "trial_returns": list(full.values()),
            "base": {"sharpe": round(float(base["Sharpe"]), 3), "vol": round(float(base["Vol"]), 4),
                     "maxdd": round(float(base["MaxDD"]), 4)}}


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
    risk = {"kept": [], "settings": {}, "tests": []}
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
            risk = choose_controls(d, wide, start, split)
            net_r, turn_r = backtest.run(d, wide, **risk["settings"])
            add("Risk-controlled", net_r[net_r.index >= start], turn_r[turn_r.index >= start])

    stocks = [c for c in px.columns if c != config.BENCHMARK]
    add("S&P 500 (SPY)", px[config.BENCHMARK].pct_change(fill_method=None)[start:].dropna())
    add("Equal weight, eligible stocks",
        px[stocks].pct_change(fill_method=None).where(d["member"]).mean(axis=1)[start:].dropna())

    # honesty check: deflated Sharpe ratio of the risk-controlled model's return over the S&P 500
    spy_r = curves["S&P 500 (SPY)"]
    def ex(r):
        return (r - spy_r.reindex(r.index)).dropna()
    trials = [ex(r) for r in risk.get("trial_returns", [])] + [ex(curves[k]) for k in ("Simple average", "Risk-controlled")]
    srs = [t.mean() / t.std() for t in trials if len(t) > 50]
    m_all = len(srs) + config.TRIALS_BEFORE
    honesty = metrics.deflated_sharpe(ex(curves["Risk-controlled"]), srs, m_all)
    print(f"\nHonesty check (deflated Sharpe ratio, {honesty['trials']} versions counted): return over the S&P 500 "
          f"has Sharpe {honesty['sharpe_ann']:.2f}/yr; luck alone could explain up to {honesty['hurdle_ann']:.2f}. "
          f"Chance the edge is real: {honesty['dsr']:.0%} (before counting versions: {honesty['psr']:.0%}).")
    # same test, counting near-identical versions as one (Bailey & Lopez de Prado 2014, Appendix A.3)
    n_ind, rho = metrics.implied_trials([t for t in trials if len(t) > 50], m_all)
    ind = metrics.deflated_sharpe(ex(curves["Risk-controlled"]), srs, n_ind)
    honesty.update({"dsr_indep": ind["dsr"], "trials_indep": round(n_ind, 1), "avg_corr": round(rho, 2)})
    print(f"  Versions are similar (average correlation {rho:.2f}), worth about {n_ind:.1f} independent tries: "
          f"chance the edge is real {ind['dsr']:.0%}.")
    # Hansen (2005) SPA test: does any version beat the S&P 500 after data snooping?
    honesty["spa_p"] = metrics.spa_test([t for t in trials if len(t) > 50])
    print(f"  Hansen SPA test, null 'no version beats the S&P 500': p-value {honesty['spa_p']:.2f} "
          f"({'rejected' if honesty['spa_p'] < 0.05 else 'not rejected'} at 5%).")
    risk["honesty"] = honesty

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
    n_hold = risk["settings"].get("top_n", config.TOP_N)
    print(f"\nTop {n_hold} for the week after {last.date()} (research only, not advice):")
    print(", ".join(picks.index[:n_hold]))
    if not args.demo:
        # forward test: record this week's portfolio before its outcome is known, then score past weeks
        st = risk["settings"]
        spy_w = float(backtest.panic_weight(d).iloc[-1]) if st.get("panic_guard") else 0.0
        paper.record(last, list(picks.index), top_n=st.get("top_n", config.TOP_N),
                     sector=d.get("sector"), cap=st.get("sector_cap"), spy_weight=spy_w)
        paper.report(px)

    pd.DataFrame(rows).T.to_csv("results/combiner_report.csv")
    dashboard.write(curves, picks, last, ic_info, start, split, px, risk)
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
