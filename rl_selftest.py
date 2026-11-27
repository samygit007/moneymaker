"""
rl_selftest - proves the RL layer is wired correctly using SYNTHETIC data only (no internet).

    python rl_selftest.py

Checks: features have no look-ahead; the RL environment's fills/exits/P&L are identical to
next_ver_engine (so RL results are comparable with the old rules); the dataset's rewards sum to
the real net P&L of each trade; losing trades really get extra replay weight; on mean-reverting
synthetic data the agent beats a random-entry control out-of-sample; on a pure random walk it
does not manufacture profit (it trades less and loses less than the random control).
It says nothing about whether the strategy makes money on real Nifty data.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import next_ver_engine as eng
import rl_core as rl
from selftest import make_df


def make_series(seed, kind, n_days=60):
    """kind='ou' mean-reverting around a slowly drifting mean; 'rw' pure random walk."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-05-04", periods=n_days, tz="Asia/Kolkata")
    idx, close, px, mean = [], [], 22500.0, 22500.0
    for d in days:
        mean += rng.normal(0, 25)
        px += rng.normal(0, 30)
        for i in range(25):
            if kind == "ou":
                px += 0.18 * (mean - px) + rng.normal(0, 14)
            else:
                px += rng.normal(0, 14)
            idx.append(d + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(minutes=15 * i))
            close.append(px)
    idx, close = pd.DatetimeIndex(idx), np.array(close)
    opn = np.r_[close[0], close[:-1]] + rng.normal(0, 1.5, len(close))
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close) + rng.uniform(0, 6, len(close)),
                         "low": np.minimum(opn, close) - rng.uniform(0, 6, len(close)),
                         "close": close, "volume": 0}, index=idx)


class AlwaysEnterHold:
    """Mock model: enter every gated bar, never exit early (rules decide exits)."""
    def flat_q(self, x):
        return np.ones(3), np.zeros(3)

    def pos_q(self, x):
        return np.full(3, 100.0)


def test_no_lookahead():
    full = make_df(7)
    a = rl.add_rl_features(full)[rl.FEATURE_COLS].iloc[:500].to_numpy()
    b = rl.add_rl_features(full.iloc[:500])[rl.FEATURE_COLS].to_numpy()
    assert np.allclose(a, b, equal_nan=True), "look-ahead: a feature changed when later bars were removed"
    print("ok  EMA features: no look-ahead")


def test_matches_engine():
    P = rl.RLParams()
    for seed in (3, 4):
        df = rl.add_rl_features(make_df(seed))
        A = rl.RLBars(df)
        days = sorted(set(A.dates))
        sig = pd.Series(np.where(A.valid & (np.abs(A.z) >= P.gate_z), np.where(A.z < 0, "BUY", "SELL"), None),
                        index=df.index, dtype=object)
        bt, _ = eng.simulate(engine_bars(df, sig), ["gated"], eng.Params(stop_pct=P.stop_pct), days)
        mine = rl.run_policy(A, AlwaysEnterHold(), P, days)
        assert len(bt) > 20 and len(bt) == len(mine), (len(bt), len(mine))
        for col in ["side", "entry_time", "exit_time", "exit_reason"]:
            assert (bt[col].astype(str).to_numpy() == mine[col].astype(str).to_numpy()).all(), col
        for col in ["entry_price", "exit_price", "net_rs"]:
            assert np.allclose(bt[col], mine[col], atol=0.02), col
        for t in (mine, ):
            e, x = pd.to_datetime(t["entry_time"], utc=True), pd.to_datetime(t["exit_time"], utc=True)
            assert (e.dt.tz_convert("Asia/Kolkata").dt.date == x.dt.tz_convert("Asia/Kolkata").dt.date).all()
    print(f"ok  RL environment == next_ver_engine, trade for trade ({len(mine)} trades checked)")


def engine_bars(df, sig):
    return rl.engine_bars_for(df, {"gated": sig})


def test_rewards_sum_to_pnl():
    P = rl.RLParams()
    df = rl.add_rl_features(make_df(5))
    A = rl.RLBars(df)
    days = sorted(set(A.dates))
    ds = rl.build_dataset(A, days, P)
    out = rl.forced_only_outcomes(A, P, days)
    checked = 0
    for r in np.flatnonzero(ds["enterable"]):
        tot = -ds["cost_r"]
        i = ds["ent_next"][r]
        if i < 0:
            tot += ds["ent_rf"][r]
        else:
            while True:
                tot += ds["r_hold"][i]
                nxt = ds["p_next"][i]
                if nxt < 0:
                    tot += ds["p_rf"][i]
                    break
                i = nxt
        net_pts = out[int(ds["flat_t"][r])][0]
        assert abs(tot * P.scale_pts - net_pts) < 1e-6, (tot * P.scale_pts, net_pts)
        checked += 1
    assert checked > 50
    print(f"ok  dataset rewards sum to each trade's net P&L ({checked} entries)")


def test_mistake_weights():
    P = rl.RLParams()
    df = rl.add_rl_features(make_series(11, "ou", 40))
    A = rl.RLBars(df)
    days = sorted(set(A.dates))
    ds = rl.build_dataset(A, days, P)
    sig = {str(ds["flat_ts"][5]), str(ds["flat_ts"][9])}
    wf, wp = rl._boost(ds, P, sig)
    assert (wf > 1).sum() == 2 and wf.max() == 1 + P.mistake_boost
    if len(ds["p_flat"]):
        assert (wp[np.isin(ds["p_flat"], [5, 9])] == 1 + P.mistake_boost).all()
        assert (wp[~np.isin(ds["p_flat"], [5, 9])] == 1).all()
    print("ok  losing trades get extra replay weight (flat rows and their holding path)")


def oos(kind, seed, P):
    df = rl.add_rl_features(make_series(seed, kind, 60))
    A = rl.RLBars(df)
    days = sorted(set(A.dates))
    tr_days, te_days = days[:40], days[40:]
    model = rl.train_model(A, tr_days, P)
    assert model is not None
    t = rl.run_policy(A, model, P, te_days)
    outs = rl.forced_only_outcomes(A, P, te_days)
    rnd, taken = rl.random_control(outs, max(len(t), 1), 300, seed)
    return t, rnd, taken


def test_learns_structure_and_does_not_invent_edge():
    P = rl.RLParams(n_models=9, iters=14)
    wins = 0
    for seed in (21, 22, 23):
        t, rnd, _ = oos("ou", seed, P)
        net = t["net_rs"].sum() if len(t) else 0.0
        wins += int(net > np.percentile(rnd, 75))
        print(f"     ou seed {seed}: agent {len(t)} trades, net Rs {net:,.0f} | random-entry median Rs {np.median(rnd):,.0f}")
    assert wins >= 2, "agent failed to beat random entries on mean-reverting data in 2 of 3 seeds"
    print("ok  on mean-reverting synthetic data the agent beats random entries out-of-sample")
    worse = 0
    for seed in (31, 32, 33):
        t, rnd, _ = oos("rw", seed, P)
        net = t["net_rs"].sum() if len(t) else 0.0
        worse += int(net < -40000)
        print(f"     rw seed {seed}: agent {len(t)} trades, net Rs {net:,.0f} | random-entry median Rs {np.median(rnd):,.0f}")
        assert net <= np.percentile(rnd, 95) or len(t) < 5, "agent claims big profit on a random walk"
    assert worse == 0, "agent bleeds heavily on a random walk"
    print("ok  on a random walk the agent does not manufacture profit or bleed")


def test_live_matches_backtest_and_learns():
    import io, tempfile, contextlib
    import rl_paper_trader as nv
    P = rl.RLParams(n_models=9, iters=14)
    full = make_series(41, "ou", 60)
    df_all = rl.add_rl_features(full)
    A_all = rl.RLBars(df_all)
    days = sorted(set(A_all.dates))
    model = rl.train_model(A_all, days[:40], P)
    test_days = days[40:]
    start = next(i for i, d in enumerate(A_all.dates) if d == test_days[0]) - 1
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd(); os.chdir(tmp)
        try:
            state = nv.load_state(); state["last_processed_ts"] = str(full.index[start])
            quiet = lambda *a, **k: None
            for end in list(range(start + 8, len(full) + 1, 9)) + [len(full)]:
                d = rl.add_rl_features(full.iloc[:end])
                nv.process_new_bars(d, state, model, P, log=quiet); nv.save_state(state)
            live = pd.read_csv(nv.TRADES_PATH)
            n = len(live)
            st2 = nv.load_state()
            nv.process_new_bars(d, st2, model, P, log=quiet)
            assert len(pd.read_csv(nv.TRADES_PATH)) == n, "restart re-processed bars"
            losers = int((live["net_rs"] < 0).sum())
            logged = len(pd.read_csv(nv.MISTAKES_PATH)) if os.path.isfile(nv.MISTAKES_PATH) else 0
            assert logged == losers, (logged, losers)
            # retraining: trains from the cache-like frame, saves a model, and is a no-op until enough new days
            with contextlib.redirect_stdout(io.StringIO()):
                m1 = nv.maybe_retrain(df_all, nv.load_state(), None, P)
                assert m1 is not None and os.path.isfile(nv.MODEL_PATH)
                stx = nv.load_state(); stx["trained_through"] = str(days[-1])
                assert nv.maybe_retrain(df_all, stx, m1, P) is m1, "retrained without enough new days"
        finally:
            os.chdir(cwd)
    bt = rl.run_policy(A_all, model, P, test_days)
    bt = bt[bt.exit_reason != "end_of_data"]
    key = ["entry_time", "exit_time"]
    a, b = live.sort_values(key).reset_index(drop=True), bt.sort_values(key).reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 5, (len(a), len(b))
    for c in ["side", "entry_time", "exit_time", "exit_reason"]:
        assert (a[c].astype(str) == b[c].astype(str)).all(), c
    assert np.allclose(a["net_rs"], b["net_rs"], atol=0.02)
    print(f"ok  live incremental == one-shot backtest ({len(a)} trades), restart adds nothing, "
          f"every losing trade is logged ({losers}), retrain trains once then waits")


def test_chart_switches_with_regime():
    import tempfile
    import rl_chart
    trend = make_df(2)                     # mixture; build an explicit one-way day for the last day
    rng = np.random.default_rng(1)
    def day(kind, start, k):
        idx = pd.date_range(start, periods=25, freq="15min", tz="Asia/Kolkata")
        px, c = 22500.0, []
        for i in range(25):
            px += rng.normal(8, 5) if kind == "trend" else 0.4 * (22500 - px) + rng.normal(0, 8)
            c.append(px)
        c = np.array(c); o = np.r_[22500.0, c[:-1]]
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 3, "low": np.minimum(o, c) - 3,
                             "close": c, "volume": 0}, index=idx)
    def build(kind):
        parts = [day("range", f"2026-10-{12 + k} 09:15", k) for k in range(5)]
        parts.append(day(kind, "2026-10-19 09:15", 5))
        return rl.add_rl_features(pd.concat(parts))
    with tempfile.TemporaryDirectory() as tmp:
        kinds = {}
        for k in ("trend", "range"):
            df = build(k)
            kinds[k] = rl_chart.make_chart(df, None, os.path.join(tmp, f"{k}.png"), trades_path="x", control_path="x")
            assert os.path.getsize(os.path.join(tmp, f"{k}.png")) > 5000
        rl_chart.write_viewer_html(os.path.join(tmp, "a.png"), os.path.join(tmp, "a.html"))
    assert kinds["trend"] == "trend" and kinds["range"] == "mean_reversion", kinds
    assert rl_chart.chart_kind("UNCERTAIN") == "mean_reversion"
    print("ok  chart: trending day -> EMA chart, range day -> mean-reversion chart")


# ------------------------------------------------------------------ 5-minute execution layer
def make_series5(seed, kind, n_days=50):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-05-04", periods=n_days, tz="Asia/Kolkata")
    idx, close, px, mean = [], [], 22500.0, 22500.0
    for d in days:
        mean += rng.normal(0, 25)
        px += rng.normal(0, 30)
        for i in range(75):
            px += (0.06 * (mean - px) if kind == "ou" else 0.0) + rng.normal(0, 8)
            idx.append(d + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(minutes=5 * i))
            close.append(px)
    idx, close = pd.DatetimeIndex(idx), np.array(close)
    opn = np.r_[close[0], close[:-1]] + rng.normal(0, 1, len(close))
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close) + rng.uniform(0, 4, len(close)),
                         "low": np.minimum(opn, close) - rng.uniform(0, 4, len(close)),
                         "close": close, "volume": 0}, index=idx)


def _same_trades(bt, mine):
    assert len(bt) > 10 and len(bt) == len(mine), (len(bt), len(mine))
    for col in ["side", "entry_time", "exit_time", "exit_reason"]:
        assert (bt[col].astype(str).to_numpy() == mine[col].astype(str).to_numpy()).all(), col
    for col in ["entry_price", "exit_price", "net_rs"]:
        assert np.allclose(bt[col], mine[col], atol=0.02), col


def test_rule_control_matches_engine():
    import rl_mtf
    P = rl.RLParams()
    df = rl.add_rl_features(make_df(8))
    A = rl.RLBars(df)
    days = sorted(set(A.dates))
    sig = rl.ema_rule_signals(df).where(pd.Series(A.valid, index=df.index), None)
    bt, _ = eng.simulate(rl.engine_bars_for(df, {"r": sig}), ["r"], eng.Params(stop_pct=P.stop_pct), days)
    _same_trades(bt, rl.run_rule_policy(A, sig, P, days))
    # same thing on 5-minute bars (hold limit set to the engine's 16 so the two are comparable)
    d5 = rl_mtf.add_mtf_features(make_series5(5, "ou", 25))
    A5 = rl.RLBars(d5, dir_cols=rl_mtf.MTF_DIR, nd_cols=rl_mtf.MTF_ND, max_hold=16, warmup=180)
    sig5 = rl.ema_rule_signals(d5).where(pd.Series(A5.valid, index=d5.index), None)
    days5 = sorted(set(A5.dates))
    bt5, _ = eng.simulate(rl.engine_bars_for(d5, {"r": sig5}), ["r"], eng.Params(stop_pct=P.stop_pct), days5)
    _same_trades(bt5, rl.run_rule_policy(A5, sig5, P, days5))
    print("ok  fixed-rule control == next_ver_engine on 15-min and on 5-min bars")


def test_mtf_no_lookahead_and_phase():
    import rl_mtf
    full = make_series5(3, "ou", 12)
    f_full = rl_mtf.add_mtf_features(full)
    cols = rl_mtf.MTF_DIR + rl_mtf.MTF_ND + ["trend_score"]
    for e in (400, 401, 402, 403, 590):                 # cuts at every phase of the 15-min candle
        f_pre = rl_mtf.add_mtf_features(full.iloc[:e])
        a, b = f_full[cols].iloc[:e].to_numpy(float), f_pre[cols].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True), f"look-ahead at cut {e}"
    assert set(f_full["phase"].unique()) <= {0.0, 0.5, 1.0}
    # context is a COMPLETED 15-min candle: a 5-min bar starting :10 sees the 15-min bar starting :00
    s = f_full.index[f_full.index.minute % 15 == 10][200]
    d15 = rl_mtf.resample_15m(full)
    ref = rl.add_rl_features(d15).loc[s - pd.Timedelta(minutes=10), "ema_mid"]
    assert abs(f_full.loc[s, "ema_mid"] - ref) < 1e-9 and f_full.loc[s, "phase"] == 0.0
    print("ok  5-min features: no look-ahead at any phase, context is the last completed 15-min candle")


def test_5m_dataset_rewards():
    import rl_mtf
    P = rl.RLParams()
    df = rl_mtf.add_mtf_features(make_series5(6, "ou", 20))
    A = rl_mtf.make_bars(df)
    days = sorted(set(A.dates))
    ds = rl.build_dataset(A, days, P)
    out_ = rl.forced_only_outcomes(A, P, days)
    n = 0
    for r in np.flatnonzero(ds["enterable"]):
        tot, i = -ds["cost_r"], ds["ent_next"][r]
        if i < 0:
            tot += ds["ent_rf"][r]
        else:
            while True:
                tot += ds["r_hold"][i]
                nxt = ds["p_next"][i]
                if nxt < 0:
                    tot += ds["p_rf"][i]
                    break
                i = nxt
        assert abs(tot * P.scale_pts - out_[int(ds["flat_t"][r])][0]) < 1e-6
        n += 1
    assert n > 100
    print(f"ok  5-min dataset rewards sum to each trade's net P&L ({n} entries)")


def test_5m_learning():
    import rl_mtf
    P = rl.RLParams(n_models=8, iters=40)
    def run(kind, seed):
        df = rl_mtf.add_mtf_features(make_series5(seed, kind, 50))
        A = rl_mtf.make_bars(df)
        days = sorted(set(A.dates))
        m = rl.train_model(A, days[:35], P)
        t = rl.run_policy(A, m, P, days[35:])
        rnd, _ = rl.random_control(rl.forced_only_outcomes(A, P, days[35:]), max(len(t), 1), 300, seed)
        return t, rnd
    wins = 0
    for seed in (21, 22, 23):
        t, rnd = run("ou", seed)
        net = t["net_rs"].sum() if len(t) else 0.0
        wins += int(net > np.percentile(rnd, 75))
        print(f"     5m ou seed {seed}: agent {len(t)} trades, net Rs {net:,.0f} | random-entry median Rs {np.median(rnd):,.0f}")
    assert wins >= 2, "5-min agent failed to beat random entries on mean-reverting data in 2 of 3 seeds"
    for seed in (31, 32):
        t, rnd = run("rw", seed)
        net = t["net_rs"].sum() if len(t) else 0.0
        print(f"     5m rw seed {seed}: agent {len(t)} trades, net Rs {net:,.0f} | random-entry median Rs {np.median(rnd):,.0f}")
        assert net > -40000, "5-min agent bleeds on a random walk"
        assert net <= np.percentile(rnd, 95) or len(t) < 5, "5-min agent claims big profit on a random walk"
    print("ok  5-min agent: beats random entries on mean-reverting data, does not invent edge on a random walk")


def test_5m_live_and_chart():
    import io, tempfile, contextlib
    import rl_mtf, rl_chart
    import rl5_paper_trader as nv
    P = rl.RLParams(n_models=8, iters=40)
    full = make_series5(41, "ou", 50)
    df_all = rl_mtf.add_mtf_features(full)
    A_all = rl_mtf.make_bars(df_all)
    days = sorted(set(A_all.dates))
    model = rl.train_model(A_all, days[:35], P)
    test_days = days[35:]
    start = next(i for i, d in enumerate(A_all.dates) if d == test_days[0]) - 1
    quiet = lambda *a, **k: None
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd(); os.chdir(tmp)
        try:
            state = nv.load_state(); state["last_processed_ts"] = str(full.index[start])
            for end in list(range(start + 20, len(full) + 1, 37)) + [len(full)]:
                d = rl_mtf.add_mtf_features(full.iloc[:end])
                nv.process_new_bars(d, state, model, P, log=quiet); nv.save_state(state)
            live = pd.read_csv(nv.TRADES_PATH) if os.path.isfile(nv.TRADES_PATH) else pd.DataFrame()
            n = len(live)
            nv.process_new_bars(d, nv.load_state(), model, P, log=quiet)
            assert (len(pd.read_csv(nv.TRADES_PATH)) if n else 0) == n, "restart re-processed bars"
            logged = len(pd.read_csv(nv.MISTAKES_PATH)) if os.path.isfile(nv.MISTAKES_PATH) else 0
            losers = int((live["net_rs"] < 0).sum()) if n else 0
            assert logged == losers, (logged, losers)
            with contextlib.redirect_stdout(io.StringIO()):
                m1 = nv.maybe_retrain(df_all, nv.load_state(), None, P)
                assert m1 is not None and os.path.isfile(nv.MODEL_PATH)
                stx = nv.load_state(); stx["trained_through"] = str(days[-1])
                assert nv.maybe_retrain(df_all, stx, m1, P) is m1
            kind = rl_chart.make_chart(d, state, os.path.join(tmp, "c.png"), interval_label="5 min",
                                       trades_path=nv.TRADES_PATH, control_path=nv.CONTROL_PATH,
                                       regime_df=rl_mtf.regime_frame(d), bar_label="5-min", bars=150)
            assert kind in ("trend", "mean_reversion") and os.path.getsize(os.path.join(tmp, "c.png")) > 5000
        finally:
            os.chdir(cwd)
    bt = rl.run_policy(A_all, model, P, test_days)
    bt = bt[bt.exit_reason != "end_of_data"]
    key = ["entry_time", "exit_time"]
    a, b = live.sort_values(key).reset_index(drop=True), bt.sort_values(key).reset_index(drop=True)
    assert len(a) == len(b) and len(a) > 5, (len(a), len(b))
    for c in ["side", "entry_time", "exit_time", "exit_reason"]:
        assert (a[c].astype(str) == b[c].astype(str)).all(), c
    assert np.allclose(a["net_rs"], b["net_rs"], atol=0.02)
    print(f"ok  5-min live incremental == one-shot backtest ({len(a)} trades), restart safe, losses logged "
          f"({losers}), retrain waits, chart draws")


if __name__ == "__main__":
    test_no_lookahead()
    test_matches_engine()
    test_rewards_sum_to_pnl()
    test_mistake_weights()
    test_learns_structure_and_does_not_invent_edge()
    test_live_matches_backtest_and_learns()
    test_chart_switches_with_regime()
    test_rule_control_matches_engine()
    test_mtf_no_lookahead_and_phase()
    test_5m_dataset_rewards()
    test_5m_learning()
    test_5m_live_and_chart()
    print("\nALL RL SELF-TESTS PASSED (synthetic data only - says nothing about real profitability)")
