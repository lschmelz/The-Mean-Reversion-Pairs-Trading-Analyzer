# stage3_signals.py
import numpy as np
import pandas as pd

ENTRY_Z = 2.0   # open a trade when |z| exceeds this
EXIT_Z = 0.5    # close when z comes back within this
STOP_Z = 4.0    # bail out if |z| exceeds this (relationship may be broken)


def generate_signals(z, entry_z=ENTRY_Z, exit_z=EXIT_Z, stop_z=STOP_Z):
    """
    z: Series of z-scores.
    Returns Series of target positions decided at each day's close:
        +1 = long spread, -1 = short spread, 0 = flat.
    Each step uses only today's z and the current state -> no look-ahead.
    """
    assert 0 <= exit_z < entry_z < stop_z, "need exit < entry < stop"

    signal = pd.Series(0, index=z.index, dtype=int)
    state = 0

    for i, zt in enumerate(z.to_numpy()):
        if np.isnan(zt):
            state = 0                              # no data -> stay flat
        elif state == 0:
            # Entry zone is entry < |z| < stop, so we never enter a
            # trade that is already past the stop-loss level.
            if entry_z < zt < stop_z:
                state = -1                         # spread high -> short it
            elif -stop_z < zt < -entry_z:
                state = 1                          # spread low  -> long it
        elif state == 1:                           # long spread
            if zt >= -exit_z or zt <= -stop_z:     # reverted OR stopped out
                state = 0
        elif state == -1:                          # short spread
            if zt <= exit_z or zt >= stop_z:       # reverted OR stopped out
                state = 0
        signal.iloc[i] = state

    return signal


def to_positions(signal):
    """Delay by one day: a signal at today's close is traded tomorrow."""
    return signal.shift(1).fillna(0).astype(int)


def build_trade_log(signal, z):
    """One row per completed (or still-open) trade, based on signal changes."""
    trades = []
    current = None
    prev = 0
    for date, s in signal.items():
        if s != prev:
            if prev != 0:                          # close existing trade
                current["exit_signal_date"] = date
                current["exit_z"] = z.loc[date]
                trades.append(current)
                current = None
            if s != 0:                             # open new trade
                current = {"direction": int(s),
                           "entry_signal_date": date,
                           "entry_z": z.loc[date]}
        prev = s
    if current is not None:                        # still open at end of data
        current["exit_signal_date"] = pd.NaT
        current["exit_z"] = np.nan
        trades.append(current)

    log = pd.DataFrame(trades)
    if len(log):
        log["days_held"] = (log["exit_signal_date"] - log["entry_signal_date"]).dt.days
    return log


def causality_test(prices, cut=1500):
    """Signals for the first `cut` days must not change if the future is removed."""
    from stage2 import compute_features
    full = generate_signals(compute_features(prices)["z"])
    trunc = generate_signals(compute_features(prices.iloc[:cut])["z"])
    pd.testing.assert_series_equal(full.iloc[:cut], trunc)
    print(f"Causality test passed: first {cut} signals unchanged when the future is removed.")


if __name__ == "__main__":
    prices = pd.read_csv("prices_clean.csv", index_col=0, parse_dates=True)
    feats = pd.read_csv("features.csv", index_col=0, parse_dates=True)

    signal = generate_signals(feats["z"])
    position = to_positions(signal)
    trades = build_trade_log(signal, feats["z"])

    print("Signal counts:\n", signal.value_counts().sort_index(), "\n")
    print(f"Trades: {len(trades)}")
    print(f"Time in market: {(position != 0).mean():.1%}")
    if len(trades):
        print(f"Average days held: {trades['days_held'].mean():.1f}")
        print(trades.head(10))

    causality_test(prices)

    out = feats[["z"]].copy()
    out["signal"] = signal
    out["position"] = position
    out.to_csv("signals.csv")
    trades.to_csv("trades.csv", index=False)
    print("\nSaved signals.csv and trades.csv")