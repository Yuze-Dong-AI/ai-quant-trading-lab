"""Settings for the lab. Everything here is free to run."""

# Universe: large, liquid US stocks. A fixed list of today's large caps has
# survivorship bias (companies that failed are missing), so backtest results
# will look somewhat better than reality. Treat them as an upper bound.
UNIVERSE = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "BRK-B", "JPM", "V",
    "JNJ", "UNH", "XOM", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP",
    "KO", "AVGO", "COST", "LLY", "WMT", "BAC", "MCD", "CSCO", "TMO", "ACN",
    "ABT", "DIS", "ADBE", "CRM", "NKE", "TXN", "NEE", "VZ", "CMCSA", "PFE",
    "ORCL", "INTC", "AMD", "QCOM", "HON", "UNP", "LOW", "IBM", "AMGN", "SBUX",
    "CAT", "GS", "MS", "BA", "GE", "MMM", "LMT", "DE", "BLK", "AXP",
    "T", "MDT", "BMY", "GILD", "CVS", "MO", "PM", "SPGI", "ISRG", "BKNG",
]
BENCHMARK = "SPY"          # S&P 500 ETF
START = "2010-01-01"       # 15 years of daily data
CACHE_DIR = "data_cache"   # downloaded prices are saved here

# Portfolio rules
TOP_N = 10                 # hold the 10 highest-scoring stocks
REBALANCE = "W-FRI"        # rebalance every Friday close
COST_BPS = 10              # 0.10% cost per unit of turnover (commission + slippage)
