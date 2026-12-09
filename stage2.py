# stage2_features.py
import numpy as np
import pandas as pd

BETA_WINDOW = 120   # trading days used to estimate the hedge ratio
Z_WINDOW = 60       # trading days used for the z-score mean/std
CORR_WINDOW = 60    # trading days for rolling correlation


def compute_features(prices, beta_window=BETA_WINDOW,
                     z_window=Z_WINDOW, corr_window=CORR_WINDOW):
    """
    prices: DataFrame with two columns, [A, B]
    Every output at date t uses only rows <= t.
    """
    a_name, b_name = prices.columns
    log_a = np.log(prices[a_name])
    log_b = np.log(prices[b_name])

    out = pd.DataFrame(index=prices.index)

    # Rolling correlation of daily returns (informational)
    rets = prices.pct_change()
    out["corr"] = rets[a_name].rolling(corr_window).corr(rets[b_name])

    # Rolling hedge ratio: OLS slope = cov(logA, logB) / var(logB)
    cov = log_a.rolling(beta_window).cov(log_b)
    var = log_b.rolling(beta_window).var()
    out["beta"] = cov / var

    # Spread uses each day's beta (estimated from past data only)
    out["spread"] = log_a - out["beta"] * log_b

    # Z-score from the trailing window of the spread
    roll_mean = out["spread"].rolling(z_window).mean()
    roll_std = out["spread"].rolling(z_window).std()
    out["z"] = (out["spread"] - roll_mean) / roll_std

    return out


def causality_test(prices, cut=1500):
    """
    Look-ahead test: features for the first `cut` days must be IDENTICAL
    whether or not the future data exists.
    """
    full = compute_features(prices)
    truncated = compute_features(prices.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], truncated)
    print(f"Causality test passed: first {cut} rows unchanged when the future is removed.")


if __name__ == "__main__":
    prices = pd.read_csv("prices_clean.csv", index_col=0, parse_dates=True)
    feats = compute_features(prices)

    print(feats.describe().round(3))
    print("\nNaN rows at start (warm-up):", feats["z"].isna().sum())
    print(feats.dropna().head())

    causality_test(prices)

    feats.to_csv("features.csv")
    print("\nSaved features.csv")