"""
next_ver PAPER Trader (local simulator - no real orders, no broker connection)
===============================================================================
Same idea as mean_reversion_paper_trader.py (one virtual account per rule, completed
15-min candles only, next-bar-open fills, stop / middle-band target / 15:00 square-off /
time stop, never overnight), but built on next_ver_engine.py - the exact code the
backtester uses - and it applies whatever next_ver_backtest.py decided:

  * next_ver_config.json with "adopt": true  -> trades that config (stop %, minimum
    target distance, trend-day filter, stop-out cap)
  * no config, or "adopt": false             -> trades the BASELINE rules, so it still
    runs as a clean control

It keeps its OWN files, so it never mixes with the old paper trader's results:
  next_ver_state.json   open positions + running totals (restart-safe)
  next_ver_trades.csv   every closed trade

Run it next to the old trader if you want a live side-by-side on identical bars.

LIMITS: Nifty INDEX prices, not futures; Rs 500 cost per round trip and 1 pt slippage per
side are placeholders (set the real numbers in next_ver_engine.py); paper results are
optimistic by nature. Nothing here is financial advice.

USAGE (keep next_ver_engine.py and mean_reversion_live.py in the same folder)
    python next_ver_paper_trader.py            # run during market hours
    python next_ver_paper_trader.py --report   # results so far
"""

import sys
import os
import json
import csv
import time
from datetime import datetime

import pandas as pd

try:
    from mean_reversion_live import (
        fetch_history, build_signals, compute_shadow_rules, is_market_open_now,
        YF_TICKER, INTERVAL, PERIOD,
    )
except ImportError as e:
    sys.exit(f"Could not import from mean_reversion_live.py ({e}). "
             "Put all files in the same folder and install: pip install yfinance pandas matplotlib")

import next_ver_engine as eng

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
RULES_TO_TRADE = ["live_rsi_and_band", "rsi_only", "rsi_recovery", "rsi_or_band"]
POLL_DELAY_SECONDS = 20          # poll this long after each 15-min boundary so the bar has closed
ONLY_DURING_MARKET_HOURS = True

STATE_PATH = "next_ver_state.json"
TRADES_PATH = "next_ver_trades.csv"
CONFIG_PATH = "next_ver_config.json"
CRASH_LOG_PATH = "next_ver_crash_log.txt"

SHORT_NAMES = {"live_rsi_and_band": "live", "rsi_only": "rsi_only",
               "rsi_recovery": "recovery", "rsi_or_band": "rsi_or_band"}


# --------------------------------------------------------------------------
# PARAMS + STATE
# --------------------------------------------------------------------------
def load_params():
    if not os.path.isfile(CONFIG_PATH):
        return eng.Params(), "no next_ver_config.json found -> trading the BASELINE rules"
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    if cfg.get("adopt"):
        p = eng.params_from_dict(cfg["params"])
        return p, f"ADOPTED config '{cfg.get('name')}' ({p.describe()}), created {cfg.get('created')}"
    return eng.Params(), (f"config '{cfg.get('name')}' was NOT adopted by the backtest -> "
                          "trading the BASELINE rules")


def load_state():
    if os.path.isfile(STATE_PATH):
        with open(STATE_PATH) as f:
            state = json.load(f)
    else:
        state = {"last_processed_ts": None, "accounts": {}, "params": None}
    for rule in RULES_TO_TRADE:
        state["accounts"].setdefault(rule, eng.new_account())
    return state


def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


def append_trade(row):
    exists = os.path.isfile(TRADES_PATH)
    with open(TRADES_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=eng.TRADE_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------
# BAR-BY-BAR (delegates every decision to the shared engine)
# --------------------------------------------------------------------------
def process_new_bars(df, state, params):
    """Processes every completed bar not yet handled. The last row from yfinance is the
    forming bar: never used for signals, only its OPEN is used as the next fill."""
    idx = df.index
    done_n = len(df) - 1                 # bars 0..done_n-1 are completed
    if done_n < 2:
        return

    if state["last_processed_ts"] is None:
        state["last_processed_ts"] = str(idx[done_n - 1])
        print(f"Paper trading starts from bar {idx[done_n - 1]} (history is not traded).")
        return

    last = pd.Timestamp(state["last_processed_ts"])
    last = last.tz_convert(idx.tz) if idx.tz is not None else last.tz_localize(None)
    if last < idx[0]:
        state["last_processed_ts"] = str(idx[done_n - 1])
        print("WARNING: last processed bar is older than the data window; skipping the gap "
              "(no trades are simulated for bars that were missed).")
        return

    start_pos = int(idx.searchsorted(last, side="right"))
    if start_pos >= done_n:
        return

    if "trend_score" not in df.columns:
        df = eng.add_all_features(df)
    rules = compute_shadow_rules(df)
    A = eng.BarData(df, rules)
    for pos in range(start_pos, done_n):
        for rule in RULES_TO_TRADE:
            eng.process_bar(state["accounts"][rule], rule, A, pos, params, append_trade, log=print)

    state["last_processed_ts"] = str(idx[done_n - 1])


def status_line(df, state):
    last_px = float(df["close"].iloc[-1])
    parts = []
    for rule in RULES_TO_TRADE:
        p = state["accounts"][rule]["position"]
        name = SHORT_NAMES.get(rule, rule)
        if p:
            pts = (last_px - p["entry_price"]) if p["side"] == "BUY" else (p["entry_price"] - last_px)
            parts.append(f"{name}: {p['side']} @{p['entry_price']:.0f} ({pts:+.0f}pts)")
        else:
            parts.append(f"{name}: flat")
    total = sum(a["realized_net_rs"] for a in state["accounts"].values())
    n_trades = sum(a["trades"] for a in state["accounts"].values())
    reg = ""
    if "trend_score" in df.columns and len(df) >= 2:
        r = df.iloc[-2]                      # last COMPLETED bar
        sc = r["trend_score"]
        reg = (f" | regime {r['regime']} ({sc:.0f}/100)" if pd.notna(sc)
               else f" | regime {r['regime']} (warming up)")
    return (f"Nifty {last_px:.2f}{reg} | " + " | ".join(parts)
            + f" | closed: {n_trades} trades, net Rs {total:+,.0f}")


# --------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------
def print_report():
    if not os.path.isfile(TRADES_PATH):
        print(f"No closed trades yet ({TRADES_PATH} not found).")
    else:
        t = pd.read_csv(TRADES_PATH)
        print(f"Closed trades: {len(t)}\n")
        header = f"{'rule':<20}{'trades':>7}{'win %':>7}{'avg net Rs':>12}{'total net Rs':>14}{'avg win':>10}{'avg loss':>10}"
        print(header)
        print("-" * len(header))
        for rule, g in t.groupby("rule"):
            wins = g[g["net_rs"] > 0]["net_rs"]
            losses = g[g["net_rs"] <= 0]["net_rs"]
            print(f"{rule:<20}{len(g):>7}{(len(wins) / len(g)):>7.0%}{g['net_rs'].mean():>12,.0f}"
                  f"{g['net_rs'].sum():>14,.0f}"
                  f"{(wins.mean() if len(wins) else 0):>10,.0f}{(losses.mean() if len(losses) else 0):>10,.0f}")
            print(f"{'':<20}exits: {g['exit_reason'].value_counts().to_dict()}")
        print(f"\nTotal net Rs {t['net_rs'].sum():+,.0f} across {len(t)} rule-trades "
              "(several rules often take the same entry, so this overstates independent trades).")
    if os.path.isfile(STATE_PATH):
        with open(STATE_PATH) as f:
            st = json.load(f)
        skipped = {r: a.get("skips") for r, a in st.get("accounts", {}).items() if a.get("skips")}
        if any(sum(v.values()) for v in skipped.values()):
            print("\nEntries skipped by next_ver filters:", skipped)
        if st.get("params"):
            print("Params in use at last run:", st["params"])
    print(f"\nResults include {eng.SLIPPAGE_POINTS} pt slippage per side and Rs "
          f"{eng.COST_PER_ROUND_TRIP_RS:,.0f} per round trip (placeholder).")


# --------------------------------------------------------------------------
# MAIN LOOP
# --------------------------------------------------------------------------
def seconds_to_next_poll():
    """Sleep until just after the next 15-minute boundary, so each poll sees a freshly closed bar."""
    now = datetime.now()
    secs = (15 - now.minute % 15) * 60 - now.second + POLL_DELAY_SECONDS
    if secs > 15 * 60:
        secs -= 15 * 60
    return max(secs, 5)


def run():
    valid = {"live_rsi_and_band", "rsi_only", "rsi_recovery", "rsi_or_band"}
    unknown = [r for r in RULES_TO_TRADE if r not in valid]
    if unknown:
        sys.exit(f"Unknown rule(s) in RULES_TO_TRADE: {unknown}. Valid: {sorted(valid)}")

    params, why = load_params()
    state = load_state()
    if state.get("params") not in (None, params.to_dict()):
        print("NOTE: params differ from the previous run. Open positions keep their original stops; "
              "new entries use the new params.")
    state["params"] = params.to_dict()

    print("next_ver PAPER trader (simulation only - no real orders)")
    print(f"Config: {why}")
    print(f"Active params: {params.describe()}")
    print(f"Rules: {', '.join(RULES_TO_TRADE)} | {eng.LOTS} lot x {eng.LOT_SIZE} | "
          f"slippage {eng.SLIPPAGE_POINTS} pt/side | cost Rs {eng.COST_PER_ROUND_TRIP_RS:,.0f}/round trip\n")

    while True:
        if ONLY_DURING_MARKET_HOURS and not is_market_open_now():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Market closed. Waiting...")
        else:
            try:
                df = fetch_history(YF_TICKER, PERIOD, INTERVAL)
                df = build_signals(df)
                df = eng.add_all_features(df)
                process_new_bars(df, state, params)
                save_state(state)
                print(f"[{datetime.now().strftime('%H:%M:%S')}] {status_line(df, state)}")
            except Exception as e:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        time.sleep(seconds_to_next_poll())


def log_crash(exc):
    import traceback
    with open(CRASH_LOG_PATH, "a") as f:
        f.write(f"\n--- Crash at {datetime.now()} ---\n")
        f.write(traceback.format_exc())
    print(f"\n!!! CRASHED: {exc}")
    print(f"Details saved to {CRASH_LOG_PATH}. Auto-restarting in 60 seconds...\n")


if __name__ == "__main__":
    if "--report" in sys.argv:
        print_report()
        sys.exit(0)
    while True:
        try:
            run()
            break
        except KeyboardInterrupt:
            print("\nStopped by user. Open positions (if any) are saved in next_ver_state.json.")
            break
        except SystemExit:
            raise
        except Exception as e:
            log_crash(e)
            time.sleep(60)
            print("Restarting...\n")
