"""
next_ver self-test: proves the engine, backtester and live paper trader are wired correctly
using SYNTHETIC data only (no internet, no Yahoo). Run from this scripts/ folder:

    python selftest.py

It checks:  day-trend math + no look-ahead, every filter really filters, the stop-out cap
actually fires, no overnight holds, P&L arithmetic, live incremental processing == one-shot
backtest, restart safety, and that the adopt gate refuses a config that only 'lost least'.
It says nothing about whether the strategy makes money on real Nifty data.
"""
import io, os, sys, json, tempfile, contextlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mean_reversion_live as m
import next_ver_engine as eng

RULES = ["live_rsi_and_band", "rsi_only", "rsi_recovery", "rsi_or_band"]


def make_df(seed, n_days=41):
    """Synthetic 15-min bars: a mix of trend days and mean-reverting range days."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-08-03", periods=n_days, tz="Asia/Kolkata")
    idx, close, px = [], [], 22500.0
    for d in days:
        kind = rng.choice(["trend_up", "trend_dn", "range", "range"])
        px += rng.normal(0, 40); anchor = px
        for i in range(25):
            if kind == "trend_up":   px += rng.normal(5, 9)
            elif kind == "trend_dn": px += rng.normal(-5, 9)
            else:                    px += 0.25 * (anchor - px) + rng.normal(0, 11)
            idx.append(d + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(minutes=15 * i)); close.append(px)
    idx = pd.DatetimeIndex(idx); close = np.array(close)
    opn = np.r_[close[0], close[:-1]] + rng.normal(0, 2, len(close))
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close) + rng.uniform(0, 7, len(close)),
                         "low": np.minimum(opn, close) - rng.uniform(0, 7, len(close)), "close": close, "volume": 0}, index=idx)


def prep(df):
    df = m.build_signals(df.copy())
    rules = m.compute_shadow_rules(df)
    df = eng.add_all_features(df)
    return df, rules, eng.BarData(df, rules)


def local_dates(series):
    return pd.to_datetime(series, utc=True).dt.tz_convert("Asia/Kolkata")


def test_day_trend_ratio():
    idx = pd.date_range("2026-10-12 09:15", periods=25, freq="15min", tz="Asia/Kolkata")
    line = pd.DataFrame({"open": 100 + np.arange(25) * 1.0, "close": 101 + np.arange(25) * 1.0}, index=idx)
    line["high"] = line[["open", "close"]].max(axis=1); line["low"] = line[["open", "close"]].min(axis=1)
    zig = line.copy(); zig["close"] = 100 + (np.arange(25) % 2) * 1.0; zig["open"] = 100 + ((np.arange(25) + 1) % 2) * 1.0
    zig["high"] = zig[["open", "close"]].max(axis=1); zig["low"] = zig[["open", "close"]].min(axis=1)
    assert eng.add_day_trend_ratio(line.copy())["day_trend_ratio"].iloc[20] > 0.95
    assert eng.add_day_trend_ratio(zig.copy())["day_trend_ratio"].iloc[20] < 0.1
    assert (eng.add_day_trend_ratio(line.copy())["day_trend_ratio"].iloc[:5] == 0).all()
    full = make_df(11)
    a = eng.add_day_trend_ratio(m.build_signals(full.copy()))["day_trend_ratio"].iloc[:400].to_numpy()
    b = eng.add_day_trend_ratio(m.build_signals(full.iloc[:400].copy()))["day_trend_ratio"].to_numpy()
    assert np.allclose(a, b), "look-ahead: ratio changed when later bars were removed"
    print("ok  day trend ratio: straight line ~1, zigzag ~0, no look-ahead")


def test_filters_and_invariants():
    for seed in (21, 22):
        df, rules, A = prep(make_df(seed))
        base, _ = eng.simulate(A, RULES, eng.Params())
        off, sk = eng.simulate(A, RULES, eng.Params(day_trend_max=1.01))
        assert len(off) == len(base) and sk["day_trend"] == 0
        tf, sk_tf = eng.simulate(A, RULES, eng.Params(day_trend_max=0.35))
        assert len(tf) < len(base) and sk_tf["day_trend"] > 0
        mt, sk_mt = eng.simulate(A, RULES, eng.Params(min_target_pts=25))
        assert len(mt) < len(base) and sk_mt["small_target"] > 0
        tight = eng.Params(stop_pct=0.05)
        t_tight, _ = eng.simulate(A, RULES, tight)
        capped, sk_cap = eng.simulate(A, RULES, eng.Params(stop_pct=0.05, max_stops_per_day=1))
        assert sk_cap["stop_cap"] > 0 and len(capped) < len(t_tight), "stop-out cap never fired"
        st = capped[capped.exit_reason == "stop"].copy(); st["day"] = local_dates(st["exit_time"]).dt.date
        assert (st.groupby(["rule", "day"]).size() <= 1).all()
        for t in (base, tf, mt, capped):
            e, x = local_dates(t["entry_time"]), local_dates(t["exit_time"])
            assert (e.dt.date == x.dt.date).all(), "overnight hold"
            assert (e.dt.time <= eng.NO_NEW_ENTRIES_AFTER).all()
            assert np.allclose(t["gross_rs"] - t["costs_rs"], t["net_rs"], atol=0.01)
    print("ok  filters reduce trades, stop-out cap fires, no overnight holds, P&L arithmetic")


def test_regime():
    def day(kind, seed=0):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2026-10-12 09:15", periods=25, freq="15min", tz="Asia/Kolkata")
        px, c = 22500.0, []
        for i in range(25):
            px += rng.normal(7, 6) if kind == "trend" else 0.4 * (22500 - px) + rng.normal(0, 8)
            c.append(px)
        c = np.array(c); o = np.r_[22500.0, c[:-1]]
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 3, "low": np.minimum(o, c) - 3,
                             "close": c, "volume": 0}, index=idx)
    # warm up on 4 earlier days so ADX/ATR exist, then look at day 5
    def five(kind):
        parts = []
        for k in range(5):
            d = day("range" if k < 4 else kind, seed=k)
            d.index = d.index + pd.Timedelta(days=k)
            parts.append(d)
        return eng.add_regime_features(pd.concat(parts))
    tr, rg = five("trend"), five("range")
    t_late, r_late = tr["trend_score"].iloc[-6:], rg["trend_score"].iloc[-6:]
    assert t_late.min() > 65 and (tr["regime"].iloc[-6:] == "TREND").all(), t_late.tolist()
    assert r_late.max() < 65, r_late.tolist()
    assert r_late.mean() + 25 < t_late.mean(), "score does not separate trend from range"
    first_day = tr.iloc[:25]
    assert first_day["trend_score"].iloc[:2].isna().all() and (first_day["regime"].iloc[:2] == "UNCERTAIN").all()
    assert set(tr["regime"]) <= {"RANGE", "TREND", "UNCERTAIN"}
    assert tr[["pts_adx", "pts_slope", "pts_er", "pts_ret", "pts_disp"]].max().max() <= 20.0001
    full = make_df(12)
    a = eng.add_regime_features(m.build_signals(full.copy()))["trend_score"].iloc[:400].to_numpy()
    b = eng.add_regime_features(m.build_signals(full.iloc[:400].copy()))["trend_score"].to_numpy()
    assert np.allclose(a, b, equal_nan=True), "look-ahead: regime score changed when later bars were removed"
    for seed in (31, 32):
        df, rules, A = prep(make_df(seed))
        base, _ = eng.simulate(A, RULES, eng.Params())
        off, sk0 = eng.simulate(A, RULES, eng.Params(range_below=101))
        assert len(off) <= len(base)
        # range_below=101 only blocks the warm-up bars (score NaN); everything else must pass
        assert sk0["regime_trend"] == 0
        f, sk = eng.simulate(A, RULES, eng.Params(range_below=35))
        assert len(f) < len(base) and sk["regime_trend"] + sk["regime_uncertain"] > 0
        # every entry must have been made when the SIGNAL bar's score was below the threshold
        pos_of = {str(t): i for i, t in enumerate(A.idx)}
        for ts in f["entry_time"]:
            sc = A.rscore[pos_of[ts] - 1]
            assert (not np.isnan(sc)) and sc < 35, f"entry taken at score {sc}"
    print("ok  regime score separates trend from range, warm-up is UNCERTAIN, no look-ahead, "
          "filter only lets RANGE entries through")


def test_live_equals_backtest():
    import next_ver_paper_trader as nv
    params = eng.Params(stop_pct=0.35, min_target_pts=25, day_trend_max=0.5, range_below=60)
    full = make_df(3)
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd(); os.chdir(tmp)
        try:
            state = nv.load_state(); state["last_processed_ts"] = str(full.index[0])
            with contextlib.redirect_stdout(io.StringIO()):
                for end in list(range(30, len(full) + 1, 9)) + [len(full)]:
                    d = eng.add_all_features(m.build_signals(full.iloc[:end].copy()))
                    nv.process_new_bars(d, state, params); nv.save_state(state)
            live = pd.read_csv(nv.TRADES_PATH)
            st2 = nv.load_state(); n = len(live)
            with contextlib.redirect_stdout(io.StringIO()):
                nv.process_new_bars(d, st2, params)
            assert len(pd.read_csv(nv.TRADES_PATH)) == n, "restart re-processed bars"
        finally:
            os.chdir(cwd)
    A = eng.BarData(d, m.compute_shadow_rules(d))
    bt, _ = eng.simulate(A, nv.RULES_TO_TRADE, params)
    bt = bt[bt.exit_reason != "end_of_data"]
    key = ["rule", "entry_time", "exit_time"]
    a, b = live.sort_values(key).reset_index(drop=True), bt.sort_values(key).reset_index(drop=True)
    assert a.shape == b.shape and len(a) > 10
    for c in a.columns:
        ok = np.allclose(a[c], b[c]) if pd.api.types.is_numeric_dtype(a[c]) else (a[c].astype(str) == b[c].astype(str)).all()
        assert ok, f"live and backtest differ in column {c}"
    print(f"ok  live incremental == one-shot backtest ({len(a)} trades), restart adds nothing")


def test_gate_refuses_lost_least():
    import next_ver_backtest as bt
    bt.is_market_open_now = lambda: False
    bt.fetch_history = lambda *a, **k: make_df(5)       # data on which every config loses
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd(); os.chdir(tmp)
        try:
            bt._lines.clear()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                bt.main()
            cfg = json.load(open(bt.CONFIG_PATH))
        finally:
            os.chdir(cwd)
    assert cfg["adopt"] is False and "DO NOT ADOPT" in buf.getvalue()
    print("ok  adopt gate refuses a config that only 'lost least' on the training days")


if __name__ == "__main__":
    test_day_trend_ratio()
    test_filters_and_invariants()
    test_regime()
    test_live_equals_backtest()
    test_gate_refuses_lost_least()
    print("\nALL SELF-TESTS PASSED (synthetic data only - says nothing about real profitability)")
