"""Settings for the lab. Everything here is free to run."""

# Universe
# "sp500_history": stocks that were in the S&P 500 on each date (free membership
#                  history from github.com/fja05680/sp500, MIT license). This removes
#                  most survivorship bias: a stock only counts while it was in the index.
# "fixed":         the small FIXED_UNIVERSE list below (fast, but biased to today's winners).
UNIVERSE_MODE = "sp500_history"

FIXED_UNIVERSE = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "BRK-B", "JPM", "V",
    "JNJ", "UNH", "XOM", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "AVGO", "COST", "LLY", "WMT", "BAC", "MCD", "CSCO", "TMO", "ACN",
    "ABT", "DIS", "ADBE", "CRM", "NKE", "TXN", "NEE", "VZ", "CMCSA", "PFE",
    "ORCL", "INTC", "AMD", "QCOM", "HON", "UNP", "LOW", "IBM", "AMGN", "SBUX",
    "CAT", "GS", "MS", "BA", "GE", "MMM", "LMT", "DE", "BLK", "AXP",
    "T", "MDT", "BMY", "GILD", "CVS", "MO", "PM", "SPGI", "ISRG", "BKNG",
]
BENCHMARK = "SPY"          # S&P 500 ETF, used inside the model (beta signals, crash guard)
REPORT_BENCHMARK = "FXAIX" # what results are compared with: Fidelity 500 Index Fund (data from May 2011)
START = "2010-01-01"
CACHE_DIR = "data_cache"   # downloaded data is saved here
USE_FUNDAMENTALS = True    # add value and quality signals from free SEC EDGAR data

# Research split: signals are judged ONLY on the in-sample period.
# The out-of-sample period is reported but never used to choose anything.
SPLIT = "2019-01-01"

# The combiner is scored walk-forward from this date (it needs a few years of history to learn from).
COMBINER_START = "2015-01-01"

# A signal passes if, in-sample, its IC t-stat >= MIN_T and its IC is
# positive in at least MIN_POSITIVE_YEARS of the years.
MIN_T = 2.0
MIN_POSITIVE_YEARS = 0.6

# Portfolio rules
TOP_N = 20                 # hold the 20 highest-scoring stocks
HOLD_BUFFER = 50           # keep a holding while it still ranks in the top 50 (cuts turnover)
REBALANCE = "W-FRI"        # rebalance every Friday close
COST_BPS = 10              # 0.10% cost per unit of turnover (commission + slippage)

# Risk-controlled version (long only, no leverage), compared side by side with the plain model
RISK_TOP_N = 30            # more holdings = less single-stock risk
SECTOR_CAP = 0.25          # no sector above 25% of the portfolio
VOL_TARGET = 0.15          # cut exposure when the portfolio's recent volatility is above 15%/yr
VOL_WINDOW = 63            # look-back for that volatility, in trading days (about 3 months)

# Which risk controls to keep is decided on 2015-2018 only (before SPLIT), with this rule set in advance:
# a control is kept if it lowers volatility or the worst drop AND costs at most this much Sharpe
# versus the plain model. Results from SPLIT on are never used to choose.
CONTROL_MAX_SHARPE_LOSS = 0.05

# Momentum-crash guard (Daniel & Moskowitz 2016): in a "panic" state, when the S&P 500 is below
# where it was 2 years ago, move this share of the portfolio into the S&P 500 itself.
PANIC_LOOKBACK = 504       # trading days (about 2 years)
PANIC_MIX = 0.5

# Honesty check (Bailey & Lopez de Prado 2014): model versions tried before the current one
# (no buffer, buffer, first risk-control set, ...). They count as trials in the deflated Sharpe ratio.
TRIALS_BEFORE = 10         # +3: new trend/low-vol signals, crash guard, new beta estimate; +1: current membership list
