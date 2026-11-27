"""
Mean-Reversion Live Monitor (RSI + Bollinger Band agreement)
=================================================================
Different strategy family from the MA-crossover scripts: instead of
following trends, this bets that STRETCHED moves snap back. A signal
only fires when BOTH conditions agree:

  BUY  : RSI14 < 30 (oversold)  AND  price touches/below lower Bollinger Band
  SELL : RSI14 > 70 (overbought) AND price touches/above upper Bollinger Band

No ML model, no training step - pure rule-based, so this starts
monitoring almost immediately (no multi-minute training wait like the
XGBoost scripts). Signals only fire on the bar where the market FIRST
enters the oversold/overbought zone (not every bar while still in it),
so you don't get spammed with repeated alerts for the same stretch.

THIS IS NOT FINANCIAL ADVICE. Mean-reversion tends to work better in
choppy/range-bound conditions and worse during strong sustained trends
(an "oversold" market can keep falling). Treat this as a second,
independent experiment to compare against the trend-following scripts,
not a proven system.

SETUP
-----
pip install yfinance pandas matplotlib

USAGE
-----
python mean_reversion_live.py
Leave running during market hours (9:15 AM - 3:30 PM IST, Mon-Fri).
Ctrl+C to stop.
"""

import sys
import csv
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # file-only backend: these scripts just save PNGs. The default Tk window backend
                        # can crash a long-running script (Tcl_AsyncDelete error) when garbage collection
                        # runs in a download thread.
import matplotlib.pyplot as plt

try:
    import yfinance as yf
except ImportError:
    sys.exit("Please install: pip install yfinance pandas matplotlib")


# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
SYMBOL = "NIFTY50"
YF_TICKER = "^NSEI"

INTERVAL = "15m"                # finer granularity suits mean-reversion's shorter-lived setups
PERIOD = "10d"                  # just needs enough bars for RSI14/BB20 warmup, no training needed

RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

BB_PERIOD = 20
BB_STD = 2

REFRESH_MINUTES = 15
LOG_PATH = "mean_reversion_signal_log.csv"
CHART_PATH = f"{SYMBOL}_mean_reversion_signal.png"

# Shadow logging: alternative rules are evaluated on the same data and recorded
# (never alerted on), so they can be compared against the live rule afterwards.
SHADOW_LOG_PATH = "mean_reversion_shadow_log.csv"
SHADOW_COLUMNS = ["timestamp", "rule", "signal", "price", "rsi", "source",
                  "price_plus4", "price_plus12", "chg4_pct", "chg12_pct"]
HORIZON_SHORT = 4     # outcome checked 4 bars later  (~1 hour of trading time)
HORIZON_LONG = 12     # outcome checked 12 bars later (~3 hours of trading time)

ONLY_DURING_MARKET_HOURS = True
MARKET_OPEN = (9, 15)
MARKET_CLOSE = (15, 30)


# --------------------------------------------------------------------------
# HELPERS
# --------------------------------------------------------------------------
def fetch_history(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False, timeout=30)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.rename(columns={"Close": "close", "Open": "open", "High": "high", "Low": "low", "Volume": "volume"}, inplace=True)
    return df


def compute_rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def build_signals(df):
    df["rsi"] = compute_rsi(df["close"], RSI_PERIOD)
    df["bb_mid"] = df["close"].rolling(BB_PERIOD).mean()
    bb_std = df["close"].rolling(BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + BB_STD * bb_std
    df["bb_lower"] = df["bb_mid"] - BB_STD * bb_std

    df["oversold_zone"] = (df["rsi"] < RSI_OVERSOLD) & (df["close"] <= df["bb_lower"])
    df["overbought_zone"] = (df["rsi"] > RSI_OVERBOUGHT) & (df["close"] >= df["bb_upper"])

    # edge-trigger: only flag the bar where the market FIRST enters the zone,
    # not every bar while it's still sitting in the zone (avoids alert spam)
    df["signal"] = None
    entering_oversold = df["oversold_zone"] & ~df["oversold_zone"].shift(1).fillna(False)
    entering_overbought = df["overbought_zone"] & ~df["overbought_zone"].shift(1).fillna(False)
    df.loc[entering_oversold, "signal"] = "BUY"
    df.loc[entering_overbought, "signal"] = "SELL"
    return df


def log_signal(ts, signal, price, rsi):
    file_exists = os.path.isfile(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "signal", "price", "rsi"])
        writer.writerow([ts, signal, f"{price:.2f}", f"{rsi:.1f}"])
    print(f"Logged to {LOG_PATH}")


def _edge_signals(buy_zone, sell_zone):
    """BUY/SELL only on the bar where a zone is first entered (same idea as the live rule)."""
    out = pd.Series([None] * len(buy_zone), index=buy_zone.index, dtype=object)
    out[buy_zone & ~buy_zone.shift(1, fill_value=False)] = "BUY"
    out[sell_zone & ~sell_zone.shift(1, fill_value=False)] = "SELL"
    return out


def compute_shadow_rules(df):
    """Returns {rule_name: Series of BUY/SELL/None}. The live rule is included so
    every rule is judged the same way, on the same completed bars."""
    rsi = df["rsi"]
    rules = {}
    rules["live_rsi_and_band"] = df["signal"]
    rules["rsi_only"] = _edge_signals(rsi < RSI_OVERSOLD, rsi > RSI_OVERBOUGHT)

    # waits for the bounce: RSI was oversold on the previous bar and has now crossed back up
    recovery = pd.Series([None] * len(df), index=df.index, dtype=object)
    recovery[(rsi.shift(1) < RSI_OVERSOLD) & (rsi >= RSI_OVERSOLD)] = "BUY"
    recovery[(rsi.shift(1) > RSI_OVERBOUGHT) & (rsi <= RSI_OVERBOUGHT)] = "SELL"
    rules["rsi_recovery"] = recovery

    rules["rsi_or_band"] = _edge_signals(
        (rsi < RSI_OVERSOLD) | (df["close"] <= df["bb_lower"]),
        (rsi > RSI_OVERBOUGHT) | (df["close"] >= df["bb_upper"]),
    )
    return rules


def load_shadow_log():
    if os.path.isfile(SHADOW_LOG_PATH):
        return pd.read_csv(SHADOW_LOG_PATH, dtype={"timestamp": str, "rule": str, "signal": str, "source": str})
    return pd.DataFrame(columns=SHADOW_COLUMNS)


def shadow_step(df):
    """Logs new shadow signals and fills in outcomes for older ones.
    Only COMPLETED bars are used (the last row from yfinance is still forming, so its
    RSI/close can change before the bar closes)."""
    done = df.iloc[:-1]
    if len(done) < 2:
        return

    first_run = not os.path.isfile(SHADOW_LOG_PATH)
    log = load_shadow_log()
    known = set(zip(log["timestamp"], log["rule"]))
    changed = False

    # 1) record new signals (on the very first run this backfills the fetched window,
    #    tagged source="backfill" so it is never confused with live observations)
    new_rows = []
    for rule, series in compute_shadow_rules(df).items():
        s = series.iloc[:-1]
        for ts, sig in s[s.notna()].items():
            if (str(ts), rule) in known:
                continue
            new_rows.append({
                "timestamp": str(ts), "rule": rule, "signal": sig,
                "price": round(float(df.loc[ts, "close"]), 2),
                "rsi": round(float(df.loc[ts, "rsi"]), 1),
                "source": "backfill" if first_run else "live",
            })
    if new_rows:
        log = pd.concat([log, pd.DataFrame(new_rows)], ignore_index=True)
        changed = True

    for col in ["price", "rsi", "price_plus4", "price_plus12", "chg4_pct", "chg12_pct"]:
        if col not in log.columns:
            log[col] = np.nan
        log[col] = pd.to_numeric(log[col], errors="coerce")

    # 2) fill outcomes (in bars, so overnight gaps don't matter)
    idx = done.index
    for i, row in log.iterrows():
        ts = pd.Timestamp(row["timestamp"])
        ts = ts.tz_convert(idx.tz) if idx.tz is not None else ts.tz_localize(None)
        pos = idx.get_indexer([ts])[0]
        if pos < 0:
            continue
        entry = float(row["price"])
        for horizon, pcol, ccol in ((HORIZON_SHORT, "price_plus4", "chg4_pct"),
                                    (HORIZON_LONG, "price_plus12", "chg12_pct")):
            if pd.isna(row[pcol]) and pos + horizon < len(done):
                later = float(done["close"].iloc[pos + horizon])
                log.at[i, pcol] = round(later, 2)
                log.at[i, ccol] = round((later - entry) / entry * 100, 3)
                changed = True

    if changed:
        log.to_csv(SHADOW_LOG_PATH, index=False)
    if new_rows:
        tag = "backfilled" if first_run else "new"
        print(f"[shadow] {len(new_rows)} {tag} shadow row(s) written to {SHADOW_LOG_PATH}")


def is_market_open_now():
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    open_t = now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0)
    close_t = now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0, microsecond=0)
    return open_t <= now <= close_t


def plot_chart(df, save_path):
    n = len(df)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(x, df["close"].values, label=f"{SYMBOL} Close", color="black", linewidth=1.0)
    ax.plot(x, df["bb_upper"].values, label="Upper Band", color="red", linewidth=0.8, linestyle="--")
    ax.plot(x, df["bb_mid"].values, label="Middle (MA20)", color="gray", linewidth=0.8)
    ax.plot(x, df["bb_lower"].values, label="Lower Band", color="green", linewidth=0.8, linestyle="--")

    buy_idx = np.flatnonzero((df["signal"] == "BUY").values)
    sell_idx = np.flatnonzero((df["signal"] == "SELL").values)
    ax.scatter(buy_idx, df["close"].values[buy_idx], marker="^", color="green", s=140, label="BUY (oversold)", zorder=5)
    ax.scatter(sell_idx, df["close"].values[sell_idx], marker="v", color="red", s=140, label="SELL (overbought)", zorder=5)

    tick_count = min(10, n)
    tick_positions = np.linspace(0, n - 1, tick_count, dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([df.index[i].strftime("%d-%b %H:%M") for i in tick_positions], rotation=45, ha="right")

    ax.set_title(f"{SYMBOL} — Mean Reversion (RSI{RSI_PERIOD}+BB{BB_PERIOD}) — updated {datetime.now().strftime('%H:%M:%S')}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# MAIN LOOP
# --------------------------------------------------------------------------
def run():
    print(f"Mean-reversion monitor for {SYMBOL} ({YF_TICKER}) - RSI{RSI_PERIOD} + Bollinger({BB_PERIOD},{BB_STD})")
    print(f"Refreshing every {REFRESH_MINUTES} min. No training needed - monitoring starts now.\n")

    last_alerted_ts = None

    while True:
        if ONLY_DURING_MARKET_HOURS and not is_market_open_now():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Market closed. Waiting...")
            time.sleep(60 * REFRESH_MINUTES)
            continue

        try:
            df = fetch_history(YF_TICKER, PERIOD, INTERVAL)
            df = build_signals(df)

            last_row = df.iloc[-1]
            last_ts = df.index[-1]

            if last_row["signal"] in ("BUY", "SELL") and last_ts != last_alerted_ts:
                print(f"\n*** NEW SIGNAL *** {last_row['signal']} at {last_ts} "
                      f"| Nifty: {last_row['close']:.2f} | RSI: {last_row['rsi']:.1f}\n")
                log_signal(last_ts, last_row["signal"], last_row["close"], last_row["rsi"])
                last_alerted_ts = last_ts
            else:
                zone = "OVERSOLD" if last_row["oversold_zone"] else "OVERBOUGHT" if last_row["overbought_zone"] else "neutral"
                print(f"[{datetime.now().strftime('%H:%M:%S')}] No new signal. "
                      f"Zone: {zone} | RSI: {last_row['rsi']:.1f} | Nifty: {last_row['close']:.2f}")

            try:
                shadow_step(df)
            except Exception as shadow_err:  # never let shadow logging break the live monitor
                print(f"[shadow] skipped this cycle: {shadow_err}")

            plot_chart(df, CHART_PATH)

        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")

        time.sleep(60 * REFRESH_MINUTES)


CRASH_LOG_PATH = "mean_reversion_crash_log.txt"


def log_crash(exc):
    import traceback
    with open(CRASH_LOG_PATH, "a") as f:
        f.write(f"\n--- Crash at {datetime.now()} ---\n")
        f.write(traceback.format_exc())
    print(f"\n!!! CRASHED: {exc}")
    print(f"Details saved to {CRASH_LOG_PATH}. Auto-restarting in 60 seconds...\n")


if __name__ == "__main__":
    while True:
        try:
            run()
            break
        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as e:
            log_crash(e)
            time.sleep(60)
            print("Restarting...\n")
