# AI Quant Trading Lab

A small, open take on the systematic approach Jim Simons made famous at Renaissance Technologies: trust data over stories, combine many small edges, and prove every one before it counts. Everything runs on free data and in a simulated market, and is measured against the S&P 500.

Project page: [yuzedong.com/projects/ai-quant-trading-lab](https://www.yuzedong.com/projects/ai-quant-trading-lab)

> Learning and research project. Not investment advice. No affiliation with Renaissance Technologies.

## The system

| Layer | What it does | Status |
|---|---|---|
| 1. Data | Free daily prices from Yahoo Finance, cached locally | Done |
| 2. Signals | Classic quant signals, each scored per stock per day | Done (7 signals) |
| 3. Combiner | Gradient boosting model that blends signals, AI forecasts (Chronos-2 / TimesFM) and news sentiment (FinBERT) | Next |
| 4. Backtest | Weekly rebalance, trading costs, in-sample vs out-of-sample, benchmark vs SPY | Done |
| 5. Paper trading | Daily runs in a free simulated brokerage account | Planned |

## What is in layer 1

**Signals** (`quantlab/signals.py`)

| Signal | Idea |
|---|---|
| `momentum_12_1` | 12-month return, skipping the latest month |
| `momentum_6_1` | 6-month return, skipping the latest month |
| `reversal_1w` | Last week's losers tend to bounce |
| `reversal_1m` | One-month mean reversion |
| `low_volatility` | Calmer stocks have had better risk-adjusted returns |
| `near_52w_high` | Price relative to its 52-week high |
| `trend_50_200` | 50-day vs 200-day moving average |

**Backtest rules** (`quantlab/backtest.py`)

- Every Friday close, rank about 70 large US stocks by the signal and hold the top 10 in equal weight.
- Positions earn returns from the next trading day, so a score can never use the return it predicts.
- Every change in weights costs 0.10% (commission plus slippage).
- 2010–2018 is in-sample, 2019 onward is out-of-sample and never used to choose anything.
- Information coefficient (IC): rank correlation between each signal and the next 5-day return, with a t-statistic, to check whether a signal works on its own.

## Run it

Requires Python 3.10+. Everything is free: no API keys, no paid data.

```bash
pip install -r requirements.txt
python run_signals.py --demo   # synthetic data, runs offline, checks the code works
python run_signals.py          # real data, 2010 to today
```

Results are saved to `results/`:

- `signals_report.csv`: return, volatility, Sharpe ratio, max drawdown, turnover and IC per signal
- `equity_curves.png`: each signal on its own vs the S&P 500

Settings (stock list, start date, number of holdings, rebalance frequency, costs) live in `quantlab/config.py`.

## Ground rules

- **Success is defined before testing.** The benchmark and pass criteria are written down first.
- **No peeking at the future.** Every signal uses only data available on that day.
- **Costs are real.** Small edges often disappear after costs.
- **Real money comes last.** Only after a full paper-trading period, and then starting small.

## Known limitations

- The stock list is today's large caps, so it has survivorship bias (companies that failed are missing). Backtest results are an upper bound.
- Long-only, equal weight, no leverage.

## Roadmap

1. ~~Backtesting engine~~
2. ~~Classic signals~~
3. AI signals: Chronos-2 / TimesFM forecasts and FinBERT news sentiment as features
4. Combiner: walk-forward gradient boosting over all signals
5. Paper trading and published results

Built with Python, pandas and Claude.
