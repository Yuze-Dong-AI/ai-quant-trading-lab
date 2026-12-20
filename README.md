# AI Quant Trading Lab

A small, open take on the systematic approach Jim Simons made famous at Renaissance Technologies: trust data over stories, combine many small edges, and prove every one before it counts. Everything runs on free data and in a simulated market, and is measured against the S&P 500.

Project page: [yuzedong.com/projects/ai-quant-trading-lab](https://www.yuzedong.com/projects/ai-quant-trading-lab)

> Learning and research project. Not investment advice. No affiliation with Renaissance Technologies.

## The system

| Layer | What it does | Status |
|---|---|---|
| 1. Data | Free daily prices and volume from Yahoo Finance, point-in-time S&P 500 membership | Done |
| 2. Signals | 15 classic quant signals, each tested on its own with pass/fail rules | Done |
| 3. Combiner | Gradient boosting model that blends passing signals, AI forecasts (Chronos-2 / TimesFM) and news sentiment (FinBERT) | Next |
| 4. Backtest | Weekly rebalance, trading costs, in-sample vs out-of-sample, benchmark vs SPY | Done |
| 5. Paper trading | Daily runs in a free simulated brokerage account | Planned |

## Universe without (most) survivorship bias

A backtest on today's biggest companies quietly picks winners in advance. Instead, the lab uses
point-in-time S&P 500 membership (free history from [fja05680/sp500](https://github.com/fja05680/sp500), MIT license):
on each date, only stocks that were in the index that day can be bought. Some bias remains because
Yahoo Finance has no data for many delisted tickers; the run prints how many are missing.

## Signals (`quantlab/signals.py`)

The sign of every signal is fixed in advance from published research and never flipped after seeing results.

| Family | Signal | Idea |
|---|---|---|
| Momentum | `momentum_12_1`, `momentum_6_1`, `momentum_3_1` | Past winners keep winning, skipping the latest month |
| Momentum | `momentum_risk_adj` | 12-1 momentum divided by volatility |
| Momentum | `seasonality` | Same calendar month's average return over the past 10 years |
| Reversal | `reversal_1w`, `reversal_1m` | Short-term losers tend to bounce |
| Risk | `low_volatility`, `low_beta`, `idio_volatility` | Calmer, lower-beta stocks have had better risk-adjusted returns |
| Risk | `lottery_max`, `low_skew` | Investors overpay for lottery-like stocks |
| Trend | `near_52w_high`, `trend_50_200` | Price near its 52-week high; 50-day vs 200-day average |
| Liquidity | `illiquidity` | Amihud price impact: less liquid stocks earn a premium |

## How a signal passes

Signals are judged on the in-sample period (before 2019) only:

- **IC t-statistic of at least 2.** IC is the rank correlation between the signal and the next 5-day return across eligible stocks.
- **Positive IC in at least 60% of years**, so one lucky year can't carry it.

Out-of-sample results (2019 onward) are reported next to them but never used to choose. Passing signals are written to
`results/passed_signals.txt` for the combiner.

**Backtest rules** (`quantlab/backtest.py`): every Friday close, hold the top 20 eligible stocks in equal weight;
positions earn returns from the next trading day; every change in weights costs 0.10%.

## Latest results

The full pipeline runs in the cloud on GitHub Actions every Friday after the US close (free for public repos),
and commits its output to [`results/`](results/):

- [`run_log.txt`](results/run_log.txt): the printed report, including which signals passed
- [`signals_report.csv`](results/signals_report.csv), [`ic_by_year.csv`](results/ic_by_year.csv), [`passed_signals.txt`](results/passed_signals.txt)

![Each signal on its own vs the S&P 500](results/equity_curves.png)

To run it now: **Actions > Signal research > Run workflow**.

## Run it locally (optional)

Requires Python 3.10+. Everything is free: no API keys, no paid data.

```bash
pip install -r requirements.txt
python run_signals.py --demo   # synthetic data, runs offline, checks the code works
python run_signals.py          # real data, 2010 to today
```

The first real run downloads about 15 years of data for every stock that was in the S&P 500 (a few minutes, one time).
Results are saved to `results/`:

- `signals_report.csv`: return, volatility, Sharpe ratio, max drawdown, turnover and IC per signal and period
- `ic_by_year.csv`: yearly IC per signal, to check stability
- `passed_signals.txt`: signals that passed
- `equity_curves.png`: each signal on its own vs the S&P 500

Settings (universe mode, dates, pass rules, number of holdings, rebalance frequency, costs) live in `quantlab/config.py`.

## Ground rules

- **Success is defined before testing.** The benchmark and pass criteria are written down first.
- **No peeking at the future.** Every signal uses only data available on that day.
- **Costs are real.** Small edges often disappear after costs.
- **Real money comes last.** Only after a full paper-trading period, and then starting small.

## Known limitations

- Delisted stocks without Yahoo data are missing, so a little survivorship bias remains.
- Ticker renames can break membership matching for a few stocks.
- Price and volume signals only so far; fundamentals (value, quality) come from free SEC EDGAR data in a later step.
- Long-only, equal weight, no leverage.

## Roadmap

1. ~~Backtesting engine~~
2. ~~Classic signals and point-in-time universe~~
3. Fundamental signals from SEC EDGAR (value, quality, earnings surprise)
4. AI signals: Chronos-2 / TimesFM forecasts and FinBERT news sentiment as features
5. Combiner: walk-forward gradient boosting over all signals
6. Paper trading and published results

Built with Python, pandas and Claude.
