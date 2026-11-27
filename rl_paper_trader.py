"""
RL PAPER Trader (local simulator - no real orders, no broker connection)
=========================================================================
Runs the learned EMA mean-reversion agent (rl_core.py) on live 15-min Nifty bars, next to a
fixed EMA-rule control on the identical bars, so you always see "learned vs not learned".

  rl_agent      enters / holds / exits using the trained ensemble (rl_model.npz). If the model
                finds no confident edge it simply stays flat - that is a valid result.
  ema_control   the old-style fixed rule (RSI/bands, EMA20 target), same costs, same exits.

HOW IT LEARNS WHILE RUNNING
  * every closed agent trade is logged with what the model EXPECTED vs what happened
  * every losing trade is written to rl_mistakes.csv with a plain-English lesson
  * after each RETRAIN_EVERY_DAYS completed trading days the model is retrained on the whole
    growing cache (nsei_15m_cache.csv), and the losing trades above are replayed with extra
    weight. Retraining only happens when the market is closed. Run `python rl_backtest.py`
    now and then: it re-scores the whole pipeline walk-forward and writes rl_status.json.
  * all bars teach it, not only traded ones: the training set replays every stretched bar, so
    a flat agent still learns from the day.

Files: rl_live_chart.png / .html (regime-aware live chart), rl_state.json, rl_trades.csv, rl_control_trades.csv, rl_mistakes.csv, rl_model.npz
LIMITS: Nifty INDEX prices, not futures; Rs 500/round trip and 1 pt slippage are placeholders
(set real numbers in next_ver_engine.py); paper results are optimistic. Not financial advice.

USAGE (same folder as rl_core.py, next_ver_engine.py, mean_reversion_live.py)
    python rl_paper_trader.py            # run during market hours
    python rl_paper_trader.py --report   # results so far
"""
import sys
import os
import json
import csv
import time
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd

import next_ver_engine as eng
import rl_core as rl
import rl_chart

try:
    from mean_reversion_live import fetch_history, is_market_open_now, YF_TICKER, INTERVAL, PERIOD
except ImportError as e:
    sys.exit(f"Could not import from mean_reversion_live.py ({e}). Keep all files in one folder.")

RETRAIN_EVERY_DAYS = 5
MIN_TRAIN_DAYS = 35
POLL_DELAY_SECONDS = 20
CHART_EVERY_MINUTES = 15         # chart + poll cadence. 5 = preview mode (see note below)
# NOTE: the agent still decides only on COMPLETED 15-min bars, so at 5 the chart simply refreshes
# 3x per bar using the still-forming bar. A true 5-minute agent needs 5-minute data and a retrain
# (every lookback and MAX_HOLD_BARS in the code is counted in 15-minute bars).
CHART_PATH = "rl_live_chart.png"
CHART_HTML_PATH = "rl_live_chart.html"
ONLY_DURING_MARKET_HOURS = True

STATE_PATH = "rl_state.json"
TRADES_PATH = "rl_trades.csv"
CONTROL_PATH = "rl_control_trades.csv"
MISTAKES_PATH = "rl_mistakes.csv"
MODEL_PATH = "rl_model.npz"
STATUS_PATH = "rl_status.json"
CACHE_PATH = "nsei_15m_cache.csv"
CRASH_LOG_PATH = "rl_crash_log.txt"
MISTAKE_COLUMNS = ["exit_time", "side", "net_rs", "pred_net_rs", "exit_reason", "z_entry",
                   "rsi_entry", "trend_entry", "signal_ts", "lesson"]
AGENT, CONTROL = "rl_agent", "ema_control"


# --------------------------------------------------------------------------
# FILES
# --------------------------------------------------------------------------
def _append(path, columns, row):
    exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)


def lesson_for(row):
    bits = []
    why = row.get("exit_reason")
    if why == "stop":
        bits.append("hit the hard stop")
    elif why == "agent_exit":
        bits.append("agent cut it early and it was still a loss")
    elif why in ("time_stop", "square_off"):
        bits.append("never reverted to the EMA mean before the time limit")
    tr = row.get("trend_entry")
    if tr is not None and not pd.isna(tr) and float(tr) < -1.0:
        bits.append(f"faded a strong EMA trend ({float(tr):+.1f} ATR against it)")
    pred = row.get("pred_net_rs")
    if pred is not None and not pd.isna(pred) and float(pred) > 0:
        bits.append(f"model expected Rs {float(pred):+,.0f}, got Rs {float(row['net_rs']):+,.0f}")
    return "; ".join(bits) or "loss within normal variation"


def on_agent_trade(row):
    _append(TRADES_PATH, rl.RL_TRADE_COLUMNS, row)
    if row["net_rs"] < 0:
        _append(MISTAKES_PATH, MISTAKE_COLUMNS, {**row, "lesson": lesson_for(row)})


def on_control_trade(row):
    _append(CONTROL_PATH, eng.TRADE_COLUMNS, row)


def load_state():
    st = json.load(open(STATE_PATH)) if os.path.isfile(STATE_PATH) else \
        {"last_processed_ts": None, "accounts": {}, "trained_through": None}
    st["accounts"].setdefault(AGENT, rl.rl_new_account())
    st["accounts"].setdefault(CONTROL, eng.new_account())
    return st


def save_state(state):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_PATH)


def load_model():
    return rl.EnsembleQ.load(MODEL_PATH) if os.path.isfile(MODEL_PATH) else None


# --------------------------------------------------------------------------
# BAR-BY-BAR (agent and control both use the shared step functions)
# --------------------------------------------------------------------------
def process_new_bars(df, state, model, P, log=print, agent_cb=None, control_cb=None):
    """df = feature frame whose LAST row is the still-forming bar (never used for decisions,
    only its open is the next fill)."""
    agent_cb = agent_cb or on_agent_trade
    control_cb = control_cb or on_control_trade
    idx = df.index
    done_n = len(df) - 1
    if done_n < 2:
        return
    if state["last_processed_ts"] is None:
        state["last_processed_ts"] = str(idx[done_n - 1])
        log(f"Paper trading starts from bar {idx[done_n - 1]} (history is not traded).")
        return
    last = pd.Timestamp(state["last_processed_ts"])
    last = last.tz_convert(idx.tz) if idx.tz is not None else last.tz_localize(None)
    if last < idx[0]:
        state["last_processed_ts"] = str(idx[done_n - 1])
        log("WARNING: last processed bar is older than the data window; skipping the gap.")
        return
    start_pos = int(idx.searchsorted(last, side="right"))
    if start_pos >= done_n:
        return
    A = rl.RLBars(df)
    A2 = rl.engine_bars_for(df, {CONTROL: rl.ema_rule_signals(df)})
    ctl_params = eng.Params()
    for pos in range(start_pos, done_n):
        rl.rl_process_bar(state["accounts"][AGENT], AGENT, A, pos, model, P, agent_cb, log=log)
        eng.process_bar(state["accounts"][CONTROL], CONTROL, A2, pos, ctl_params, control_cb, log=log)
    state["last_processed_ts"] = str(idx[done_n - 1])


def status_line(df, state):
    last_px = float(df["close"].iloc[-1])
    parts = []
    for name, short in ((AGENT, "agent"), (CONTROL, "control")):
        p = state["accounts"][name]["position"]
        if p:
            pts = (last_px - p["entry_price"]) if p["side"] == "BUY" else (p["entry_price"] - last_px)
            parts.append(f"{short}: {p['side']} @{p['entry_price']:.0f} ({pts:+.0f}pts)")
        else:
            parts.append(f"{short}: flat")
    a, c = state["accounts"][AGENT], state["accounts"][CONTROL]
    z = df["z_mid"].iloc[-2] if len(df) >= 2 else float("nan")
    zs = f" | stretch {z:+.1f} ATR from EMA20" if pd.notna(z) else ""
    return (f"Nifty {last_px:.2f}{zs} | " + " | ".join(parts)
            + f" | agent: {a['trades']} trades Rs {a['realized_net_rs']:+,.0f}"
            + f" | control: {c['trades']} trades Rs {c['realized_net_rs']:+,.0f}")


# --------------------------------------------------------------------------
# LEARNING FROM EXPERIENCE (runs only when the market is closed)
# --------------------------------------------------------------------------
def completed_days(A):
    """Days whose final 15:15 bar is in the data AND that have usable (post-warm-up) bars."""
    full = {A.dates[i] for i in range(len(A.idx)) if A.times[i] >= dtime(15, 15)}
    usable = {A.dates[i] for i in range(len(A.idx)) if A.valid[i]}
    return sorted(full & usable)


def real_mistake_signals():
    if not os.path.isfile(TRADES_PATH):
        return set()
    t = pd.read_csv(TRADES_PATH)
    if "signal_ts" not in t.columns:
        return set()
    return set(t.loc[t["net_rs"] < 0, "signal_ts"].dropna().astype(str))


def maybe_retrain(df, state, model, P, log=print):
    A = rl.RLBars(df)
    days = completed_days(A)
    if len(days) < MIN_TRAIN_DAYS:
        log(f"Only {len(days)} completed days in the cache (need {MIN_TRAIN_DAYS} to train).")
        return model
    done = state.get("trained_through") or (model.meta.get("trained_through") if model else None)
    new_days = [d for d in days if done is None or str(d) > done]
    if model is not None and len(new_days) < RETRAIN_EVERY_DAYS:
        return model
    mistakes = real_mistake_signals()
    log(f"Retraining on {len(days)} completed days ({len(new_days)} new); replaying "
        f"{len(mistakes)} real losing trade(s) with extra weight ...")
    new_model = rl.train_model(A, days, P, extra_mistakes=mistakes, log=log)
    if new_model is None:
        log("Not enough stretched-bar data to train; keeping the previous model.")
        return model
    new_model.save(MODEL_PATH)
    state["trained_through"] = str(days[-1])
    log(f"Model saved (trained through {days[-1]}).")
    return new_model


def status_banner():
    if os.path.isfile(STATUS_PATH):
        st = json.load(open(STATUS_PATH))
        if st.get("adopt"):
            return (f"rl_status.json ({st.get('created')}): backtest PASSED all gates. "
                    "That still only means 'worth this forward paper test'.")
        failed = [k for k, v in st.get("gates", {}).items() if not v]
        return (f"rl_status.json ({st.get('created')}): backtest did NOT pass ({'; '.join(failed)}). "
                "Paper-only data collection - nothing here justifies real trading.")
    return "No rl_status.json yet: run python rl_backtest.py to score the pipeline."


# --------------------------------------------------------------------------
# REPORT
# --------------------------------------------------------------------------
def print_report():
    for label, path, extra in (("RL agent", TRADES_PATH, True), ("EMA control", CONTROL_PATH, False)):
        if not os.path.isfile(path):
            print(f"{label}: no closed trades yet.")
            continue
        t = pd.read_csv(path)
        w, l = t[t["net_rs"] > 0]["net_rs"], t[t["net_rs"] <= 0]["net_rs"]
        print(f"{label}: {len(t)} trades | win {len(w) / len(t):.0%} | avg net Rs {t['net_rs'].mean():,.0f} | "
              f"total Rs {t['net_rs'].sum():+,.0f} | avg win {w.mean() if len(w) else 0:,.0f} | "
              f"avg loss {l.mean() if len(l) else 0:,.0f}")
        print(f"   exits: {t['exit_reason'].value_counts().to_dict()}")
        if extra and "pred_net_rs" in t.columns and t["pred_net_rs"].notna().any():
            print(f"   model expected avg Rs {t['pred_net_rs'].mean():,.0f} per trade vs realised Rs {t['net_rs'].mean():,.0f}")
    if os.path.isfile(MISTAKES_PATH):
        m = pd.read_csv(MISTAKES_PATH)
        print(f"\nLosing agent trades logged in {MISTAKES_PATH}: {len(m)}. Most common lessons:")
        print(m["lesson"].value_counts().head(5).to_string())
    print("\n" + status_banner())
    print(f"Costs: {eng.SLIPPAGE_POINTS} pt slippage per side, Rs {eng.COST_PER_ROUND_TRIP_RS:,.0f} per round trip (placeholders).")


# --------------------------------------------------------------------------
# MAIN LOOP
# --------------------------------------------------------------------------
def seconds_to_next_poll():
    m = CHART_EVERY_MINUTES
    now = datetime.now()
    secs = (m - now.minute % m) * 60 - now.second + POLL_DELAY_SECONDS
    if secs > m * 60:
        secs -= m * 60
    return max(secs, 5)


def draw_chart(df, state):
    try:
        kind = rl_chart.make_chart(df, state, CHART_PATH, interval_label=f"{CHART_EVERY_MINUTES} min",
                                   trades_path=TRADES_PATH, control_path=CONTROL_PATH)
        rl_chart.write_viewer_html(CHART_PATH, CHART_HTML_PATH, refresh_seconds=max(30, CHART_EVERY_MINUTES * 60 // 3))
        return kind
    except Exception as e:      # a chart problem must never stop the trader
        print(f"[chart] skipped: {e}")
        return None


def run():
    P = rl.RLParams()
    state = load_state()
    model = load_model()
    print("RL PAPER trader (simulation only - no real orders)")
    print(f"Model: {'loaded, trained through ' + str(model.meta.get('trained_through')) if model else 'none yet'}")
    print(status_banner())
    print(f"Costs: {eng.SLIPPAGE_POINTS} pt/side, Rs {eng.COST_PER_ROUND_TRIP_RS:,.0f}/round trip | "
          f"{eng.LOTS} lot x {eng.LOT_SIZE} | stop {P.stop_pct}%")
    print(f"Live chart: open {CHART_HTML_PATH} in a browser (auto-refreshes); redrawn every {CHART_EVERY_MINUTES} min\n")
    while True:
        market_open = is_market_open_now()
        if ONLY_DURING_MARKET_HOURS and not market_open:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Market closed. Checking for learning to do...")
            try:
                raw = fetch_history(YF_TICKER, PERIOD, INTERVAL)
                full = rl.merge_cache(raw, CACHE_PATH, save_upto=0)
                model = maybe_retrain(rl.add_rl_features(full), state, model, P)
                save_state(state)
            except Exception as e:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        else:
            try:
                raw = fetch_history(YF_TICKER, PERIOD, INTERVAL)
                full = rl.merge_cache(raw, CACHE_PATH, save_upto=1)
                df = rl.add_rl_features(full)
                process_new_bars(df, state, model, P)
                save_state(state)
                kind = draw_chart(df, state)
                print(f"[{datetime.now().strftime('%H:%M:%S')}] {status_line(df, state)}"
                      + (f" | chart: {kind}" if kind else ""))
            except Exception as e:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        time.sleep(seconds_to_next_poll())


def log_crash(exc):
    import traceback
    with open(CRASH_LOG_PATH, "a") as f:
        f.write(f"\n--- Crash at {datetime.now()} ---\n")
        f.write(traceback.format_exc())
    print(f"\n!!! CRASHED: {exc}\nDetails saved to {CRASH_LOG_PATH}. Auto-restarting in 60 seconds...\n")


if __name__ == "__main__":
    if "--report" in sys.argv:
        print_report()
        sys.exit(0)
    while True:
        try:
            run()
            break
        except KeyboardInterrupt:
            print("\nStopped by user. Open positions (if any) are saved in rl_state.json.")
            break
        except SystemExit:
            raise
        except Exception as e:
            log_crash(e)
            time.sleep(60)
            print("Restarting...\n")
