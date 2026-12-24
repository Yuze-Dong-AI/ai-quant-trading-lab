# AI Quant Trading Lab

A small, open take on the systematic approach Jim Simons made famous at Renaissance Technologies: trust data over stories, combine many small edges, and prove every one before it counts. Everything runs on free data and in a simulated market, and is measured against the S&P 500.

Project page: [yuzedong.com/projects/ai-quant-trading-lab](https://www.yuzedong.com/projects/ai-quant-trading-lab)

> Learning and research project. Not investment advice. No affiliation with Renaissance Technologies.

## The system

| Layer | What it does | Status |
|---|---|---|
| 1. Data | Free daily prices and volume from Yahoo Finance, point-in-time S&P 500 membership, SEC EDGAR fundamentals | Done |
| 2. Signals | 21 classic quant signals (price, value, quality, investment), each tested on its own with pass/fail rules | Done |
| 3. Combiner | Gradient boosting that blends all signals, retrained every year walk-forward | Done |
| 4. Backtest | Weekly rebalance with a holding buffer, trading costs, risk controls, in-sample vs out-of-sample, benchmark vs FXAIX (S&P 500) | Done |
| 5. Honesty check | Deflated Sharpe ratio: how likely the edge over the S&P 500 is real after counting every version tried | Done |
| 6. Paper trading | Forward test: each week's portfolio is committed before the week starts and tracked vs FXAIX (S&P 500) | Running |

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
| Trend | `trend_vol_scaled` | Distance from a 5-month average, scaled by typical moves (Lempérière, Bouchaud et al. 2014) |
| Risk | `low_volatility_3y` | Low 3-year volatility of weekly returns (Blitz & van Vliet 2007) |
| Liquidity | `illiquidity` | Amihud price impact: less liquid stocks earn a premium |
| Value | `earnings_yield`, `book_to_market` | Cheap stocks relative to earnings or book value |
| Quality | `profitability` | Net income over total assets |
| Investment | `low_asset_growth` | Firms that grow assets slowly have earned more |

## Fundamentals (`quantlab/fundamentals.py`)

Company financials come free from the SEC EDGAR XBRL "frames" API (no key): net income, shareholders' equity,
total assets and shares outstanding for every US-listed company, 2009 to today, in about 250 requests.
A number counts only from 90 days after its period ended, so the backtest never reads a report before it was filed.
Market value uses the price actually traded that day (Yahoo prices with later splits undone) times reported shares.

SEC asks every automated client to identify itself, so the workflow reads a repository secret,
`SEC_USER_AGENT` (a name and contact email; Settings > Secrets and variables > Actions). Without it,
SEC returns HTTP 403 and the lab runs on price signals only.

## How a signal passes

Signals are judged on the in-sample period (before 2019) only:

- **IC t-statistic of at least 2.** IC is the rank correlation between the signal and the next 5-day return across eligible stocks.
- **Positive IC in at least 60% of years**, so one lucky year can't carry it.

Out-of-sample results (2019 onward) are reported next to them but never used to choose. Passing signals are written to
`results/passed_signals.txt`.

**Backtest rules** (`quantlab/backtest.py`): every Friday close, hold the top 20 eligible stocks in equal weight;
a stock already held stays while it still ranks in the top 50 (a holding buffer that cuts trading);
positions earn returns from the next trading day; every change in weights costs 0.10%.

## Combining weak signals (`quantlab/combiner.py`)

In large US stocks, no single classic signal is strong enough to pass on its own. That is the Simons idea:
many small, unreliable edges can add up when they are combined carefully.

- **Features:** each week, every eligible stock's percentile rank on each signal.
- **Target:** the stock's percentile rank on next week's return.
- **Models:** a simple average of the ranks (no fitting) and gradient boosting (scikit-learn, fixed settings, not tuned).
- **Walk-forward:** every January the model is retrained only on weeks whose outcome was already known, then scores
  that year. Every result from 2015 on is out-of-sample.
- **Same backtest rules:** top 20 eligible stocks each Friday with the holding buffer, 0.10% cost per trade, compared with FXAIX (Fidelity 500 Index Fund, dividends reinvested). SPY is still used inside the model, because FXAIX prices only start in May 2011.

## Risk controls

The lab stays long-only with no leverage. Four risk controls are tested, each on its own:

- **30 holdings** instead of 20, so no single stock matters much.
- **Sector cap:** no GICS sector above 25% of the names (free sector list from Wikipedia).
- **Volatility target:** when the portfolio's last 3 months of volatility run above 15% a year, exposure is cut
  and the rest sits in cash, earning the 13-week Treasury bill rate (Yahoo `^IRX`). It only scales down, never up.
- **Momentum-crash guard** (Daniel & Moskowitz 2016): when the S&P 500 is below where it was 2 years ago,
  half the portfolio moves into the S&P 500 itself.

Which controls to keep is decided on 2015-2018 only, by a rule fixed in advance: a control stays if it lowers
volatility or the worst drop and costs at most 0.05 Sharpe versus the plain model. The kept controls form the
**risk-controlled** model; its results from 2019 on were never used to choose. The test is printed in
`results/combiner_log.txt`, and the paper portfolio follows the risk-controlled rules.

## Honesty check (`quantlab/metrics.py`)

Every model version tried raises the chance that the best one looks good by luck. The deflated Sharpe ratio
(Bailey & López de Prado 2014) asks how likely the risk-controlled model's return over the S&P 500 is real after
counting all versions tried (`TRIALS_BEFORE` in `quantlab/config.py` plus the variants in each run).
The result is printed in `results/combiner_log.txt` and shown on the project page.

## Paper trading (`quantlab/paper.py`)

A backtest can always be tuned after the fact; a forward test can't. Every Friday the latest model picks next week's
stocks (risk-controlled rules) and the portfolio is committed to [`paper/portfolio_history.csv`](paper/portfolio_history.csv) **before**
the week begins, with git's timestamp as proof. Later runs value those portfolios with real prices (0.10% costs) and
compare them with the S&P 500: [`paper/summary.md`](paper/summary.md), [`paper/equity.png`](paper/equity.png).
No broker account or API keys are needed.

## Latest results

The full pipeline runs in the cloud on GitHub Actions every Friday after the US close (free for public repos),
and commits its output to [`results/`](results/):

**Combined signals, walk-forward out-of-sample**: [`combiner_log.txt`](results/combiner_log.txt),
[`combiner_report.csv`](results/combiner_report.csv), [`latest_picks.csv`](results/latest_picks.csv)

![Combined signals vs the S&P 500](results/combiner_equity.png)

**Each signal on its own**: [`run_log.txt`](results/run_log.txt), [`signals_report.csv`](results/signals_report.csv),
[`ic_by_year.csv`](results/ic_by_year.csv), [`passed_signals.txt`](results/passed_signals.txt)

![Each signal on its own vs the S&P 500](results/equity_curves.png)

To run it now: **Actions > Signal research > Run workflow**.

## Project layout

```
.github/workflows/research.yml   weekly cloud run (Fridays after the US close) and manual runs
quantlab/                        the library
  config.py                      every setting in one place
  universe.py                    point-in-time S&P 500 membership and GICS sectors
  data.py                        prices, volume, T-bill rate (Yahoo); loads fundamentals
  fundamentals.py                SEC EDGAR financials, with filing lags
  signals.py                     the 21 signals
  combiner.py                    walk-forward gradient boosting
  backtest.py                    portfolio rules, costs, risk controls
  metrics.py                     performance and the deflated Sharpe ratio
  paper.py                       forward paper trading
  dashboard.py                   results/dashboard.json for the website
run_signals.py                   layer 2: test each signal alone
run_combiner.py                  layers 3 to 6: combine, backtest, honesty check, paper trade
results/                         latest outputs (written by the workflow)
paper/                           paper-trading record (written by the workflow)
```

The project page also keeps a research library: the papers behind these choices, by field, with reading status.

## Run it locally (optional)

Requires Python 3.10+. Everything is free: no API keys, no paid data.

```bash
pip install -r requirements.txt
python run_signals.py --demo   # synthetic data, runs offline, checks the code works
python run_signals.py          # real data, 2010 to today
python run_combiner.py         # combine all signals, walk-forward
```

The first real run downloads about 15 years of data for every stock that was in the S&P 500 (a few minutes, one time).
Results are saved to `results/`:

- `signals_report.csv`: return, volatility, Sharpe ratio, max drawdown, turnover and IC per signal and period
- `ic_by_year.csv`: yearly IC per signal, to check stability
- `passed_signals.txt`: signals that passed
- `equity_curves.png`: each signal on its own vs the S&P 500
- `combiner_report.csv`, `combiner_equity.png`, `latest_picks.csv`: the combined model

Settings (universe mode, dates, pass rules, number of holdings, rebalance frequency, costs) live in `quantlab/config.py`.

## Ground rules

- **Success is defined before testing.** The benchmark and pass criteria are written down first.
- **No peeking at the future.** Every signal uses only data available on that day.
- **Costs are real.** Small edges often disappear after costs.
- **Real money comes last.** Only after a full paper-trading period, and then starting small.

## Known limitations

- Delisted stocks without Yahoo data are missing, so a little survivorship bias remains. Renamed tickers are mapped in `quantlab/data.py`.
- SEC EDGAR returns each company's latest filing for a period, so later restatements can leak in slightly. Market value uses
  shares from filings, so it is briefly off around stock splits.
- Long-only, no leverage. Sector data covers today's S&P 500 members; former members are not capped.
- Risk controls are chosen on 2015-2018 only, a short window, so the kept set can change between runs as Yahoo data shifts.

## Roadmap

1. ~~Backtesting engine~~
2. ~~Classic signals and point-in-time universe~~
3. ~~Combiner: walk-forward gradient boosting over all signals~~
4. ~~Fundamental signals from SEC EDGAR (value, quality, investment)~~
5. ~~Forward paper trading, recorded in this repo~~
6. ~~Risk controls, crash guard and honesty check, from the research library~~
7. Quality composite (profitability, growth, safety; Asness, Frazzini & Pedersen 2019) from SEC data
8. Stronger data-snooping tests: probability of backtest overfitting, Romano-Wolf stepwise test
9. News sentiment (FinBERT). Time-series foundation models are deprioritized: recent tests find they predict returns poorly
10. Optional: mirror the paper portfolio in a free Alpaca paper-trading account

Built with Python, pandas, scikit-learn and Claude.

© 2027 Yuze Dong. All Rights Reserved.
