"""
rl_backtest - honest walk-forward test of the RL agent (EMA mean-reversion, learned entries/exits)
================================================================================================
Protocol (fixed before looking at results; do not tune on the OOS numbers):
  * Days are split in time order. The agent is trained ONLY on days before each block, then
    traded FROZEN on the next BLOCK_DAYS days it has never seen. Blocks roll forward, so every
    OOS day is scored by a model that could not have seen it. (Each block also replays the
    agent's own losing trades with extra weight = learning from mistakes.)
  * Compared on the same OOS days against:
      - the OLD four rules (SMA bands, fixed rules)        - next_ver baseline
      - a fixed EMA rule (same EMA features, no learning)  - isolates "learned vs fixed"
      - RANDOM entries, same trade count, same rule exits  - the no-skill baseline
  * adopt = true needs ALL: >= MIN_OOS_TRADES trades, OOS net > 0 after costs, still > 0 without
    the single best trade, avg >= MIN_AVG_NET_RS per trade, beats the fixed EMA rule, beats at
    least RANDOM_PCT percent of random-entry runs. Even then it only means "worth a forward paper
    test", never "profitable".

USAGE (same folder as rl_core.py, next_ver_engine.py, mean_reversion_live.py, next_ver_backtest.py)
    python rl_backtest.py             # fetches fresh Yahoo data, grows nsei_15m_cache.csv
    python rl_backtest.py --offline   # uses nsei_15m_cache.csv as is (no internet)
Outputs: rl_backtest_report.txt, rl_backtest_trades.csv, rl_status.json, rl_model.npz
"""
import os
import sys
import json
from datetime import datetime

import numpy as np
import pandas as pd

import next_ver_engine as eng
import rl_core as rl

MIN_TRAIN_DAYS = 35
BLOCK_DAYS = 5
MIN_OOS_TRADES = 15
MIN_AVG_NET_RS = 250
RANDOM_PCT = 90

CACHE_PATH = "nsei_15m_cache.csv"
REPORT_PATH = "rl_backtest_report.txt"
TRADES_PATH = "rl_backtest_trades.csv"
STATUS_PATH = "rl_status.json"
MODEL_PATH = "rl_model.npz"
OLD_RULES = ["live_rsi_and_band", "rsi_only", "rsi_recovery", "rsi_or_band"]

_lines = []


def out(text=""):
    print(text)
    _lines.append(text)


HEADER = f"{'config':<34}{'trades':>7}{'win%':>6}{'avg net Rs':>12}{'total net Rs':>14}{'payoff':>8}{'max DD Rs':>11}"


def row(label, s):
    return (f"{label:<34}{s['trades']:>7}{s['win_pct']:>5.0f}%{s['avg_net']:>12,.0f}"
            f"{s['total_net']:>14,.0f}{s['payoff']:>8.2f}{s['max_dd']:>11,.0f}")


def load_data(offline):
    if offline:
        return rl.read_cache(CACHE_PATH)
    from mean_reversion_live import fetch_history, is_market_open_now, YF_TICKER
    fresh = fetch_history(YF_TICKER, "60d", "15m")
    if is_market_open_now():
        fresh = fresh.iloc[:-1]
    return rl.merge_cache(fresh, CACHE_PATH)


def walk_forward(A, days, P, log=out, min_train=None, block=None):
    min_train, block = min_train or MIN_TRAIN_DAYS, block or BLOCK_DAYS
    trades, blocks = [], []
    start = min_train
    while start < len(days):
        blk = days[start:start + block]
        if len(blk) < 2 and blocks:
            blk = days[start:]
        model = rl.train_model(A, days[:start], P)
        if model is None:
            log(f"  block {blk[0]} -> {blk[-1]}: not enough training data, skipped")
        else:
            t = rl.run_policy(A, model, P, blk)
            trades.append(t)
            blocks.append((blk[0], blk[-1], len(t), float(t["net_rs"].sum()) if len(t) else 0.0))
            log(f"  block {blk[0]} -> {blk[-1]} (trained on {start} days): {len(t)} trades, "
                f"net Rs {blocks[-1][3]:+,.0f}")
        start += block
    all_t = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=rl.RL_TRADE_COLUMNS)
    return all_t, blocks


def old_rules_oos(raw, oos_days):
    from mean_reversion_live import build_signals, compute_shadow_rules
    d = build_signals(raw.copy())
    rules = compute_shadow_rules(d)
    d = eng.add_all_features(d)
    tr, _ = eng.simulate(eng.BarData(d, rules), OLD_RULES, eng.Params(), oos_days)
    return tr


def main():
    offline = "--offline" in sys.argv
    out("RL backtest - Nifty 15-min EMA mean reversion, learned entries/exits (walk-forward)")
    out(f"Run at {datetime.now().strftime('%Y-%m-%d %H:%M')}{'  [offline: cache only]' if offline else ''}\n")
    raw = load_data(offline)
    df = rl.add_rl_features(raw)
    A = rl.RLBars(df)
    P = rl.RLParams()
    days = sorted(set(A.dates[i] for i in range(len(A.idx)) if A.valid[i]))
    if len(days) < MIN_TRAIN_DAYS + 2 * BLOCK_DAYS:
        sys.exit(f"Only {len(days)} usable days; need {MIN_TRAIN_DAYS + 2 * BLOCK_DAYS}. Run without --offline to grow the cache.")

    out("=== DATA ===")
    out(f"bars: {len(df)} | usable days: {len(days)} ({days[0]} -> {days[-1]})")
    out(f"first {MIN_TRAIN_DAYS} days = initial training; then {BLOCK_DAYS}-day blocks, each scored by a model trained only on earlier days")
    out(f"params: {json.dumps(P.to_dict())}\n")

    out("=== WALK-FORWARD (out-of-sample blocks) ===")
    t, blocks = walk_forward(A, days, P)
    oos_days = days[MIN_TRAIN_DAYS:]
    out(f"OOS days: {len(oos_days)} ({oos_days[0]} -> {oos_days[-1]})\n")

    s_rl = eng.summarize(t)
    ctl_sig = rl.ema_rule_signals(df)
    ctl, _ = eng.simulate(rl.engine_bars_for(df, {"ema_rule": ctl_sig}), ["ema_rule"], eng.Params(), oos_days)
    s_ctl = eng.summarize(ctl)
    old = old_rules_oos(raw, oos_days)
    s_old = eng.summarize(old)
    outcomes = rl.forced_only_outcomes(A, P, oos_days)
    rnd, rnd_taken = rl.random_control(outcomes, len(t), 500, 0)

    out("=== OUT-OF-SAMPLE RESULTS (net of slippage and costs) ===")
    out(HEADER)
    out("-" * len(HEADER))
    out(row("RL agent (learned)", s_rl))
    out(row("fixed EMA rule (no learning)", s_ctl))
    out(row("old 4 rules, SMA (pooled)", s_old))
    out(f"{'random entries, same count':<34}{rnd_taken:>7.0f}{'':>6}{rnd.mean() / max(rnd_taken, 1):>12,.0f}"
        f"{rnd.mean():>14,.0f}   (median Rs {np.median(rnd):,.0f}, 90% range {np.percentile(rnd, 5):,.0f} to {np.percentile(rnd, 95):,.0f})")
    if len(t):
        out("\nRL exits: " + str(t["exit_reason"].value_counts().to_dict()))
        out("RL by side: " + str(t.groupby("side")["net_rs"].agg(["count", "sum"]).round(0).to_dict("index")))
        corr = np.corrcoef(t["pred_net_rs"].astype(float), t["net_rs"])[0, 1] if len(t) > 3 else float("nan")
        out(f"model's expected Rs per trade vs realised: mean expected {t['pred_net_rs'].astype(float).mean():,.0f}, "
            f"mean realised {t['net_rs'].mean():,.0f}, correlation {corr:.2f}")
        lo, hi = eng.bootstrap_ci(t["net_rs"].to_numpy(float))
        out(f"90% bootstrap interval for RL avg net per trade: Rs {lo:,.0f} to Rs {hi:,.0f}"
            + ("  -> includes zero: cannot be told apart from luck" if lo <= 0 <= hi else ""))
    # a model that never trades has nothing to compare: beating a losing control by abstaining
    # is "lost least by trading less", so the comparison gates only count once it actually trades
    traded = s_rl["trades"] >= MIN_OOS_TRADES
    pct = float((rnd <= s_rl["total_net"]).mean() * 100) if (len(rnd) and traded) else 0.0
    out(f"RL total beats {pct:.0f}% of random-entry runs with the same trade count"
        + ("" if traded else "  (not scored: too few trades)"))

    ex_best = s_rl["total_net"] - (t["net_rs"].max() if len(t) else 0.0)
    gates = {
        f"at least {MIN_OOS_TRADES} OOS trades": s_rl["trades"] >= MIN_OOS_TRADES,
        "OOS net > 0 after costs": s_rl["total_net"] > 0,
        "still > 0 without its single best trade": ex_best > 0,
        f"avg net >= Rs {MIN_AVG_NET_RS}/trade": s_rl["avg_net"] >= MIN_AVG_NET_RS,
        "beats the fixed EMA rule (total and per trade)": (traded and s_rl["total_net"] > s_ctl["total_net"]
                                                           and s_rl["avg_net"] > s_ctl["avg_net"]),
        f"beats >= {RANDOM_PCT}% of random-entry runs": pct >= RANDOM_PCT,
    }
    adopt = all(gates.values())
    out("\n=== VERDICT ===")
    for k, v in gates.items():
        out(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if adopt:
        out("ADOPT for a forward paper test: it passed every gate on days it never trained on.")
        out("That is a reason to test it forward on fresh days, not proof it works.")
    else:
        out("DO NOT ADOPT: " + "; ".join(k for k, v in gates.items() if not v) + ".")
        out("The agent can still run on paper to collect data, but nothing here justifies trading it.")

    out("\nTraining the final model on ALL usable days for the paper trader ...")
    final = rl.train_model(A, days, P, log=out)
    if final is not None:
        final.save(MODEL_PATH)
    status = {"created": datetime.now().isoformat(timespec="seconds"), "adopt": bool(adopt),
              "gates": {k: bool(v) for k, v in gates.items()}, "oos": s_rl, "control": s_ctl,
              "random_pct_beaten": pct, "trained_through": str(days[-1]), "n_days": len(days),
              "params": P.to_dict()}
    with open(STATUS_PATH, "w") as f:
        json.dump(status, f, indent=2, default=float)
    keep = t.copy()
    keep.insert(0, "config", "rl_agent_oos")
    keep.to_csv(TRADES_PATH, index=False)
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(_lines) + "\n")
    out(f"\nSaved: {MODEL_PATH}, {STATUS_PATH}, {TRADES_PATH}, {REPORT_PATH}")
    out("Next: python rl_paper_trader.py")


if __name__ == "__main__":
    main()
