# stage4_backtest.py
import numpy as np
import pandas as pd

FEE_BPS = 5               # commission per side, in basis points (1 bp = 0.01%)
SLIPPAGE_BPS = 5          # assumed price impact per side
RISK_FREE_ANNUAL = 0.0    # set e.g. 0.03 to subtract a cash return
TRADING_DAYS = 252
EXTRA_LAG = 0             # 0 = fill at signal close (Stage 3 convention); 1 = one more day late


def build_weights(position, beta, extra_lag=0):
    """
    Dollar weights per leg, gross exposure = 1 when in a trade.
    Uses beta from the PREVIOUS close (the one known when the position was set).
    """
    pos = position.shift(extra_lag).fillna(0) if extra_lag else position
    beta_known = beta.shift(1 + extra_lag)
    denom = 1 + beta_known.abs()
    w_a = pos / denom
    w_b = -pos * beta_known / denom
    return pd.DataFrame({"w_a": w_a, "w_b": w_b}).fillna(0.0)


def run_backtest(prices, weights, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS):
    """Daily gross return, turnover, cost, and net return."""
    rets = prices.pct_change().fillna(0.0)
    rets.columns = ["a", "b"]
    weights = weights.reindex(prices.index).fillna(0.0)

    gross = weights["w_a"] * rets["a"] + weights["w_b"] * rets["b"]

    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    cost = turnover * (fee_bps + slippage_bps) / 10_000

    return pd.DataFrame({"gross": gross, "turnover": turnover,
                         "cost": cost, "net": gross - cost,
                         "w_a": weights["w_a"]})


def sharpe_ratio(r, rf_annual=RISK_FREE_ANNUAL, periods=TRADING_DAYS):
    excess = r - rf_annual / periods
    sd = excess.std()
    if np.isnan(sd) or sd == 0:
        return np.nan
    return excess.mean() / sd * np.sqrt(periods)


def max_drawdown(r):
    equity = (1 + r).cumprod()
    return (equity / equity.cummax() - 1).min()


def summarize(r, label, periods=TRADING_DAYS):
    equity = (1 + r).cumprod()
    return {
        "label": label,
        "total_return": equity.iloc[-1] - 1,
        "cagr": equity.iloc[-1] ** (periods / len(r)) - 1,
        "ann_vol": r.std() * np.sqrt(periods),
        "sharpe": sharpe_ratio(r),
        "max_drawdown": max_drawdown(r),
    }


def run_pipeline(prices, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS, extra_lag=EXTRA_LAG):
    """Stages 2 -> 3 -> 4 end to end, recomputed from prices only."""
    from stage2 import compute_features
    from stage3 import generate_signals, to_positions

    feats = compute_features(prices)
    signal = generate_signals(feats["z"])
    position = to_positions(signal)
    weights = build_weights(position, feats["beta"], extra_lag)
    result = run_backtest(prices, weights, fee_bps, slippage_bps)
    result["z"] = feats["z"]
    return result


def causality_test(prices, cut=1500):
    """Net returns for the first `cut` days must not change if the future is removed."""
    full = run_pipeline(prices)
    trunc = run_pipeline(prices.iloc[:cut])
    pd.testing.assert_series_equal(full["net"].iloc[:cut], trunc["net"])
    print(f"Causality test passed: first {cut} net returns unchanged without the future.")


def print_table(rows):
    df = pd.DataFrame(rows).set_index("label")
    fmt = df.copy()
    for c in ["total_return", "cagr", "ann_vol", "max_drawdown"]:
        fmt[c] = df[c].map("{:.1%}".format)
    fmt["sharpe"] = df["sharpe"].map("{:.2f}".format)
    print(fmt.to_string())


if __name__ == "__main__":
    prices = pd.read_csv("prices_clean.csv", index_col=0, parse_dates=True)

    res = run_pipeline(prices)
    start = res["z"].first_valid_index()          # skip warm-up zeros
    ev = res.loc[start:]

    n_trades = int(((ev["w_a"] != 0) & (ev["w_a"].shift(1).fillna(0) == 0)).sum())
    print(f"Evaluation period: {ev.index[0].date()} to {ev.index[-1].date()} ({len(ev)} days)")
    print(f"Trades: {n_trades}")
    print(f"Total turnover: {ev['turnover'].sum():.1f}x capital")
    print(f"Total cost paid: {ev['cost'].sum():.2%} of capital\n")

    rows = [summarize(ev["gross"], "Gross (no fees)"),
            summarize(ev["net"], "Net (after fees)")]

    lagged = run_pipeline(prices, extra_lag=1).loc[start:]
    rows.append(summarize(lagged["net"], "Net, 1 extra day lag"))
    print_table(rows)

    # --- DEMONSTRATION ONLY: what look-ahead bias does. Never use this. ---
    from stage2 import compute_features
    from stage3 import generate_signals
    feats = compute_features(prices)
    leaky_sig = generate_signals(feats["z"])       # NOT shifted
    leaky_w = build_weights(leaky_sig, feats["beta"].shift(-1))  # also peeks at beta
    leaky = run_backtest(prices, leaky_w).loc[start:]
    print(f"\n[LEAKY demo] Sharpe if you skip the shift: {sharpe_ratio(leaky['net']):.2f}"
          "  <- fantasy number")

    causality_test(prices)

    res.to_csv("backtest.csv")
    print("\nSaved backtest.csv")