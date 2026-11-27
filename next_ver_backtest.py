"""
next_ver backtest - offline walk-forward test of the mean-reversion paper trader
=================================================================================
What it does
------------
1. Fetches the last ~60 days of 15-min Nifty bars (Yahoo's maximum) and merges them into
   nsei_15m_cache.csv. Each time you run it, the cache grows, so your history gets longer
   than 60 days over time.
2. Splits the trading DAYS in order: the first 2/3 are TRAIN, the last 1/3 is TEST.
3. Runs a small, fixed list of candidate configurations (CANDIDATES below) through the
   same engine the live paper trader uses, on TRAIN only, and picks the best by net P&L
   after slippage and costs (needs MIN_TRAIN_TRADES trades to be eligible).
4. Evaluates the chosen configuration and the baseline ONCE on the TEST days, which were
   never used for choosing. That test result is the honest one.
5. Writes next_ver_config.json. "adopt": true needs ALL of: (a) the chosen config made money
   on TRAIN, (b) on TEST it beat the baseline and averaged at least MIN_TEST_AVG_NET_RS per
   trade, (c) at least MIN_TEST_TRADES test trades. Even then it only means "worth a FORWARD
   paper test", not "profitable". If every config loses on TRAIN, the answer is: nothing to adopt.

Why the list is short
---------------------
Every extra configuration you try raises the chance that one looks good by luck. Keep
CANDIDATES small and decide it BEFORE looking at results. Do not add configs after seeing
the TEST numbers, or the test stops being honest.

Honest limits
-------------
* ~40 trading days is a small sample. Read the bootstrap interval, not just the average.
* The rules overlap heavily (several often take the identical entry), so pooled trade
  counts overstate how many independent setups there were.
* Costs (Rs 500 per round trip) and slippage (1 pt/side) are placeholders; set the real
  numbers in next_ver_engine.py.
* It simulates the Nifty INDEX, not the futures contract.
* Nothing here is financial advice.

USAGE
-----
Keep this file, next_ver_engine.py and mean_reversion_live.py in the same folder.
    python next_ver_backtest.py
"""

import os
import sys
import json
from datetime import datetime

import numpy as np
import pandas as pd

try:
    from mean_reversion_live import (fetch_history, build_signals, compute_shadow_rules,
                                     is_market_open_now, YF_TICKER)
except ImportError as e:
    sys.exit(f"Could not import from mean_reversion_live.py ({e}). Keep it in this folder.")

import next_ver_engine as eng
from next_ver_engine import Params

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
RULES = ["live_rsi_and_band", "rsi_only", "rsi_recovery", "rsi_or_band"]

TRAIN_FRACTION = 2 / 3
MIN_TRAIN_TRADES = 20          # pooled trades a config needs on TRAIN to be eligible
MIN_TEST_TRADES = 8            # pooled trades needed on TEST before "adopt" can be true
MIN_TEST_AVG_NET_RS = 250      # avg net per trade on TEST must clear this (~4 index points per lot);
                               # anything smaller is indistinguishable from zero given placeholder costs

CACHE_PATH = "nsei_15m_cache.csv"
CONFIG_PATH = "next_ver_config.json"
TRADES_OUT_PATH = "next_ver_backtest_trades.csv"
REPORT_PATH = "next_ver_backtest_report.txt"

# regime_* = only trade while the trend score (0-100, see add_regime_features) is below the number.
# Fixed BEFORE looking at results. Order = simplicity (ties go to the earlier one).
CANDIDATES = [
    ("baseline",                      Params()),
    ("stop_0.35",                     Params(stop_pct=0.35)),
    ("stop_0.25",                     Params(stop_pct=0.25)),
    ("min_target_25",                 Params(min_target_pts=25)),
    ("trend_max_0.5",                 Params(day_trend_max=0.5)),
    ("trend_max_0.35",                Params(day_trend_max=0.35)),
    ("stop_cap_1",                    Params(max_stops_per_day=1)),
    ("stop_0.35+min_target_25",       Params(stop_pct=0.35, min_target_pts=25)),
    ("min_target_25+trend_0.5",       Params(min_target_pts=25, day_trend_max=0.5)),
    ("stop_0.35+min_t25+trend_0.5",   Params(stop_pct=0.35, min_target_pts=25, day_trend_max=0.5)),
    ("regime_30",                    Params(range_below=30)),
    ("regime_40",                    Params(range_below=40)),
    ("regime_40+stop_0.35+min_t25",  Params(stop_pct=0.35, min_target_pts=25, range_below=40)),
    ("all_four",                      Params(stop_pct=0.35, min_target_pts=25,
                                             day_trend_max=0.5, max_stops_per_day=1)),
]

_lines = []


def out(text=""):
    print(text)
    _lines.append(text)


# --------------------------------------------------------------------------
# DATA
# --------------------------------------------------------------------------
def load_data():
    fresh = fetch_history(YF_TICKER, "60d", "15m")
    if is_market_open_now():
        fresh = fresh.iloc[:-1]          # the last bar is still forming
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in fresh.columns]
    fresh = fresh[cols]
    if os.path.isfile(CACHE_PATH):
        old = pd.read_csv(CACHE_PATH, index_col=0)
        old.index = pd.to_datetime(old.index, utc=True).tz_convert(fresh.index.tz)
        df = pd.concat([old, fresh])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = fresh
    df.to_csv(CACHE_PATH)
    return df


def prepare(df):
    df = build_signals(df.copy())
    rules = compute_shadow_rules(df)
    df = eng.add_all_features(df)
    return df, rules


# --------------------------------------------------------------------------
# REPORTING HELPERS
# --------------------------------------------------------------------------
HEADER = f"{'config':<30}{'trades':>7}{'win%':>6}{'avg net Rs':>12}{'total net Rs':>14}{'payoff':>8}{'max DD Rs':>11}"


def row(label, s):
    return (f"{label:<30}{s['trades']:>7}{s['win_pct']:>5.0f}%{s['avg_net']:>12,.0f}"
            f"{s['total_net']:>14,.0f}{s['payoff']:>8.2f}{s['max_dd']:>11,.0f}")


def main():
    out("next_ver backtest - Nifty 15-min mean reversion (walk-forward, held-out test)")
    out(f"Run at {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    raw = load_data()
    df, rules = prepare(raw)
    A = eng.BarData(df, rules)
    days = sorted(set(A.dates))
    bars_per_day = pd.Series(A.dates).value_counts()
    short_days = int((bars_per_day < 20).sum())

    if len(days) < 15:
        sys.exit(f"Only {len(days)} trading days of data - too few to split into train/test.")

    n_train = int(round(len(days) * TRAIN_FRACTION))
    train_days, test_days = days[:n_train], days[n_train:]

    out("=== DATA ===")
    out(f"bars: {len(df)} | trading days: {len(days)} ({days[0]} -> {days[-1]})"
        + (f" | days with <20 bars: {short_days}" if short_days else ""))
    out(f"TRAIN: {len(train_days)} days ({train_days[0]} -> {train_days[-1]})")
    out(f"TEST : {len(test_days)} days ({test_days[0]} -> {test_days[-1]})  <- never used to choose\n")

    # ---- TRAIN: every candidate ----
    results = []
    for order, (name, params) in enumerate(CANDIDATES):
        tr, sk = eng.simulate(A, RULES, params, train_days)
        results.append({"order": order, "name": name, "params": params,
                        "summary": eng.summarize(tr), "skips": sk})

    out("=== TRAIN: all candidates (4 rules pooled, net of slippage and costs) ===")
    out(HEADER)
    out("-" * len(HEADER))
    for r in sorted(results, key=lambda r: -r["summary"]["total_net"]):
        out(row(r["name"], r["summary"]))

    eligible = [r for r in results if r["summary"]["trades"] >= MIN_TRAIN_TRADES]
    best = max(eligible, key=lambda r: (r["summary"]["total_net"], -r["order"])) if eligible else None
    baseline = results[0]

    if best is None:
        out(f"\nNo candidate reached {MIN_TRAIN_TRADES} trades on TRAIN. Not enough activity to choose.")
        best = baseline
    out(f"\nChosen on TRAIN: {best['name']}  ({best['params'].describe()})")

    # ---- TEST: baseline vs chosen, evaluated once ----
    test_base, sk_base = eng.simulate(A, RULES, baseline["params"], test_days)
    if best["name"] == "baseline":
        test_best, sk_best = test_base, sk_base
    else:
        test_best, sk_best = eng.simulate(A, RULES, best["params"], test_days)
    s_base, s_best = eng.summarize(test_base), eng.summarize(test_best)

    out("\n=== TEST (held-out days, evaluated once) ===")
    out(HEADER)
    out("-" * len(HEADER))
    out(row("baseline (pooled)", s_base))
    if best["name"] != "baseline":
        out(row(f"{best['name']} (pooled)", s_best))
    out("per rule:")
    for rule in RULES:
        out(row(f"  {rule} [baseline]", eng.summarize(test_base[test_base.rule == rule])))
        if best["name"] != "baseline":
            out(row(f"  {rule} [chosen]", eng.summarize(test_best[test_best.rule == rule])))
    if best["name"] != "baseline":
        out(f"entries skipped by the chosen config on TEST: {sk_best}")

    lo, hi = eng.bootstrap_ci(test_best["net_rs"].to_numpy(float) if len(test_best) else [])
    if not np.isnan(lo):
        out(f"\n90% bootstrap interval for the chosen config's average net per trade on TEST: "
            f"Rs {lo:,.0f} to Rs {hi:,.0f}")
        if lo <= 0 <= hi:
            out("  -> the interval includes zero: this cannot be told apart from luck.")
    out("(Pooled counts include the same entry taken by several rules, so they overstate "
        "independent setups.)")

    # ---- verdict ----
    chosen_is_baseline = best["name"] == "baseline"
    adopt = (not chosen_is_baseline
             and best["summary"]["total_net"] > 0
             and s_best["trades"] >= MIN_TEST_TRADES
             and s_best["total_net"] > s_base["total_net"]
             and s_best["avg_net"] >= MIN_TEST_AVG_NET_RS)

    out("\n=== VERDICT ===")
    if chosen_is_baseline:
        out("No candidate beat the baseline on TRAIN. Nothing to adopt; keep the baseline.")
    elif adopt:
        out(f"ADOPT '{best['name']}' for a forward paper test: on the held-out days it made "
            f"Rs {s_best['avg_net']:,.0f}/trade vs baseline Rs {s_base['avg_net']:,.0f}/trade.")
        out("That is a reason to test it forward on fresh days, not proof it works.")
    else:
        why = []
        if best["summary"]["total_net"] <= 0:
            why.append(f"it lost money on TRAIN too (Rs {best['summary']['total_net']:,.0f}); 'best' only "
                       "meant 'lost least', which trading less can do on its own")
        if s_best["trades"] < MIN_TEST_TRADES:
            why.append(f"only {s_best['trades']} test trades (need {MIN_TEST_TRADES})")
        if s_best["total_net"] <= s_base["total_net"]:
            why.append("it did not beat the baseline on the test days")
        if s_best["avg_net"] < MIN_TEST_AVG_NET_RS:
            why.append(f"its average net per trade on the test days (Rs {s_best['avg_net']:,.0f}) is "
                       f"below the Rs {MIN_TEST_AVG_NET_RS} minimum worth forward-testing")
        out(f"DO NOT ADOPT '{best['name']}': " + "; ".join(why) + ".")
        out("Nothing here justifies trading it; the baseline stays the control.")

    # ---- save ----
    cfg = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "adopt": bool(adopt),
        "name": best["name"],
        "params": best["params"].to_dict(),
        "train_days": [str(train_days[0]), str(train_days[-1])],
        "test_days": [str(test_days[0]), str(test_days[-1])],
        "test_baseline": s_base,
        "test_chosen": s_best,
        "gates": {"train_net_positive": True, "min_test_trades": MIN_TEST_TRADES,
                  "min_test_avg_net_rs": MIN_TEST_AVG_NET_RS, "must_beat_baseline_on_test": True},
        "note": "adopt=true means it passed all gates on held-out days; forward-test before trusting.",
    }
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)

    keep = []
    for label, (tr_df, period) in {
        "baseline": (test_base, "test"),
        best["name"]: (test_best, "test"),
    }.items():
        t = tr_df.copy()
        t.insert(0, "period", period)
        t.insert(0, "config", label)
        keep.append(t)
    pd.concat(keep).drop_duplicates().to_csv(TRADES_OUT_PATH, index=False)

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(_lines) + "\n")

    out(f"\nSaved: {CONFIG_PATH}, {TRADES_OUT_PATH}, {REPORT_PATH}, {CACHE_PATH}")
    out("Next: python next_ver_paper_trader.py  (uses the config only if adopt is true; "
        "otherwise it trades the baseline)")


if __name__ == "__main__":
    main()
