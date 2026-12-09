# stage1_data.py
import pandas as pd
import yfinance as yf

TICKERS = ["KO", "PEP"]
START = "2015-01-01"
END = "2024-12-31"      # yfinance treats the end date as exclusive
MAX_FFILL_DAYS = 3      # never carry a stale price forward more than this
JUMP_THRESHOLD = 0.25   # flag daily moves bigger than 25%


def fetch_prices(tickers, start, end):
    """Download split- and dividend-adjusted daily closing prices."""
    raw = yf.download(tickers, start=start, end=end,
                      auto_adjust=True, progress=False)
    prices = raw["Close"].copy()
    return prices[tickers]  # enforce a consistent column order


def clean_prices(prices, max_ffill_days=MAX_FFILL_DAYS):
    """Clean WITHOUT using any future information."""
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index)

    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="first")]

    # Forward-fill ONLY: yesterday's price carried forward is something
    # you really would have known. Limit it so stale prices don't linger.
    prices = prices.ffill(limit=max_ffill_days)

    # Remove any remaining NaNs (leading rows before a stock existed,
    # or gaps longer than the ffill limit). Dropping the whole row keeps
    # both stocks aligned on identical dates.
    prices = prices.dropna(how="any")
    return prices


def sanity_checks(prices):
    """Raise on hard errors; print warnings for things worth a look."""
    assert not prices.isna().any().any(), "NaNs remain"
    assert (prices > 0).all().all(), "Non-positive prices found"
    assert prices.index.is_monotonic_increasing, "Dates not sorted"
    assert prices.index.is_unique, "Duplicate dates"

    daily_ret = prices.pct_change().dropna()
    jumps = daily_ret[(daily_ret.abs() > JUMP_THRESHOLD).any(axis=1)]
    if len(jumps):
        print(f"WARNING: {len(jumps)} day(s) with a move > {JUMP_THRESHOLD:.0%}:")
        print(jumps)
    else:
        print("No suspicious daily jumps.")


if __name__ == "__main__":
    raw = fetch_prices(TICKERS, START, END)
    print("Raw shape:", raw.shape)
    print("Missing values per column before cleaning:\n", raw.isna().sum(), "\n")

    prices = clean_prices(raw)
    sanity_checks(prices)

    print("\nClean shape:", prices.shape)
    print("Date range:", prices.index.min().date(), "to", prices.index.max().date())
    print(prices.head())
    print(prices.tail())

    prices.to_csv("prices_clean.csv")
    print("\nSaved prices_clean.csv")