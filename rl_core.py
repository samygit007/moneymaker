"""
rl_core - reinforcement-learning layer for the Nifty 15-min mean-reversion paper trader
=======================================================================================
Same concept as before (fade stretched moves back toward the mean) with two changes:
  * every moving average is now an EMA: the Bollinger middle band / target is EMA20, trend
    is EMA9 vs EMA50, RSI uses Wilder (EMA) smoothing.
  * the fixed RSI/Bollinger trigger is replaced by a LEARNED policy. It is control, not
    forecasting: the agent is never asked "where will price go", only "is entering / holding
    worth it after slippage and costs", and its reward is the net P&L itself.

THE MDP (one episode = one trading day, decisions on COMPLETED 15-min bars only)
  flat      actions WAIT / ENTER.  Side is fixed by the mean-reversion prior: BUY only when
            close is below the EMA20 mean, SELL only above it, and only when the stretch is
            at least gate_z ATRs (the agent can never chase a trend, only fade).
  in trade  actions HOLD / EXIT.  Hard rules stay exactly as in next_ver_engine: stop
            (stop_pct), target (completed bar closes back at the EMA20 mean), 15:00 square-off,
            time stop, no overnight. The agent can only leave EARLIER than those rules.
  fills     entry at next bar open +/- slippage, exit at next bar open -/+ slippage, stop at
            the stop price (or the open if it gaps through). Identical arithmetic to the engine.
  reward    change in mark-to-market points each bar, minus the round-trip cost at entry.
            The rewards of a trade sum to exactly its net P&L (checked in rl_selftest.py).

HOW IT LEARNS (batch RL, numpy only)
  * Because one lot has no market impact, every possible entry bar and every bar of the
    holding path can be replayed exactly. build_dataset() enumerates them all, so the agent
    sees the outcome of entering at every stretched bar, not just the ones a rule picked.
  * Fitted Q iteration with ridge-regularised linear Q on side-mirrored features (a BUY
    setup and a SELL setup look identical to the model, which doubles the effective data).
  * An ensemble of models trained on bootstrapped days. It acts only when the ensemble is
    confident: mean advantage minus kappa * std must clear zero. Disagreement -> stay out.
  * LEARNING FROM MISTAKES: after each training round the agent's own losing trades are
    replayed with extra weight (mistake_boost), and live, the real paper losses are fed into
    the next retrain the same way.
"""

import os
import json
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

import next_ver_engine as eng

# ---- fixed assumptions shared with the engine (edit costs/lot in next_ver_engine.py) ----
LOT_PTS = eng.LOT_SIZE * eng.LOTS
COST_PTS = eng.COST_PER_ROUND_TRIP_RS / LOT_PTS
SLIP = eng.SLIPPAGE_POINTS
MAX_HOLD = eng.MAX_HOLD_BARS
SQUARE_OFF = eng.SQUARE_OFF_BAR_TIME
NO_ENTRY_AFTER = eng.NO_NEW_ENTRIES_AFTER
WARMUP_BARS = 60                      # EMA50 / ATR need history before features are trusted
EMA_FAST, EMA_MID, EMA_SLOW = 9, 20, 50

RL_TRADE_COLUMNS = eng.TRADE_COLUMNS + ["pred_net_rs", "pred_adv_lcb", "signal_ts",
                                        "z_entry", "rsi_entry", "trend_entry"]

DIR_COLS = ["z_mid", "pctb", "rsi_c", "d_rsi", "trend", "slope_s", "slope_m",
            "ret4", "disp", "body", "gap"]          # flip sign when the side flips
ND_COLS = ["dtr", "width", "rng", "tod"]            # side-independent
FEATURE_COLS = DIR_COLS + ND_COLS


@dataclass
class RLParams:
    stop_pct: float = 0.5
    gate_z: float = 0.5            # fade only when close is >= 0.5 ATR from the EMA20 mean
    kappa_enter: float = 1.0       # confidence demanded to ENTER (std penalty)
    kappa_hold: float = 0.5        # confidence demanded to keep HOLDING
    min_adv: float = 0.0
    scale_pts: float = 50.0        # reward unit = 50 index points
    ridge_pos: float = 0.1
    ridge_flat: float = 1.0
    iters: int = 16
    n_models: int = 15
    mistake_boost: float = 2.0     # losing trades are replayed with weight 1 + boost
    mistake_rounds: int = 2
    seed: int = 0

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# FEATURES (every value uses only bars up to and including that bar)
# --------------------------------------------------------------------------
def add_rl_features(df):
    df = eng.add_day_trend_ratio(df.copy())
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    ema_f = c.ewm(span=EMA_FAST, adjust=False).mean()
    ema_m = c.ewm(span=EMA_MID, adjust=False).mean()
    ema_s = c.ewm(span=EMA_SLOW, adjust=False).mean()
    std = c.rolling(20).std()
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d = c.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    rsi = rsi.where(~((al == 0) & (ag > 0)), 100.0)

    day = pd.Series(df.index.date, index=df.index)
    first = day.ne(day.shift())
    day_open = o.where(first).ffill()
    prev_day_close = pc.where(first).ffill()
    mins = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index) - (9 * 60 + 15)

    df["ema_fast"], df["ema_mid"], df["ema_slow"] = ema_f, ema_m, ema_s
    df["bb_up"], df["bb_lo"] = ema_m + 2 * std, ema_m - 2 * std
    df["atr"], df["rsi_w"] = atr, rsi
    clip = lambda s, k=6.0: s.clip(-k, k)
    df["z_mid"] = clip((c - ema_m) / atr)
    df["pctb"] = ((c - df["bb_lo"]) / (df["bb_up"] - df["bb_lo"]) - 0.5).clip(-1.5, 1.5)
    df["rsi_c"] = (rsi - 50) / 50
    df["d_rsi"] = (rsi - rsi.shift(2)) / 50
    df["trend"] = clip((ema_f - ema_s) / atr)
    df["slope_s"] = clip((ema_s - ema_s.shift(5)) / atr)
    df["slope_m"] = clip((ema_m - ema_m.shift(3)) / atr)
    df["ret4"] = clip((c - c.shift(4)) / atr)
    df["disp"] = clip((c - day_open) / atr, 8.0)
    df["body"] = clip((c - o) / atr)
    df["gap"] = clip((day_open - prev_day_close) / atr).fillna(0.0)
    df["dtr"] = df["day_trend_ratio"]
    df["width"] = (std / atr).clip(0, 10)
    df["rng"] = ((h - l) / atr).clip(0, 10)
    df["tod"] = (mins / 375.0).clip(0, 1)
    return df


class RLBars:
    """Plain numpy views of a feature dataframe (same role as eng.BarData)."""

    def __init__(self, df, dir_cols=None, nd_cols=None, max_hold=None, warmup=None):
        n = len(df)
        dir_cols = dir_cols or DIR_COLS
        nd_cols = nd_cols or ND_COLS
        self.max_hold = max_hold or MAX_HOLD
        warmup = WARMUP_BARS if warmup is None else warmup
        self.idx = df.index
        self.times = [t.time() for t in df.index]
        self.dates = [t.date() for t in df.index]
        self.open = df["open"].to_numpy(float)
        self.high = df["high"].to_numpy(float)
        self.low = df["low"].to_numpy(float)
        self.close = df["close"].to_numpy(float)
        self.ema_mid = df["ema_mid"].to_numpy(float)
        self.atr = df["atr"].to_numpy(float)
        self.Fdir = df[dir_cols].to_numpy(float)
        self.Fnd = df[nd_cols].to_numpy(float)
        self.dim_f = len(dir_cols) + len(nd_cols) + 2          # + tod^2 and stretch^2
        self.dim_p = self.dim_f + 5                            # + five position features
        self.rsi = df["rsi_w"].to_numpy(float)
        self.z = df["z_mid"].to_numpy(float)
        ok = np.isfinite(self.Fdir).all(axis=1) & np.isfinite(self.Fnd).all(axis=1)
        ok &= np.isfinite(self.atr) & (self.atr > 0) & np.isfinite(self.ema_mid)
        ok &= np.arange(n) >= warmup
        self.valid = ok


def base_vec(A, k, s):
    f = A.Fdir[k] * s
    nd = A.Fnd[k]
    return np.concatenate([f, nd, [nd[3] * nd[3], f[0] * f[0]]])


def pos_vec(A, k, s, fill, stop, held):
    atr = A.atr[k]
    upnl = s * (A.close[k] - fill) / atr
    to_mid = s * (A.ema_mid[k] - A.close[k]) / atr
    room = s * (A.close[k] - stop) / atr
    h = held / A.max_hold
    extra = np.array([np.clip(upnl, -6, 6), np.clip(to_mid, -6, 6), np.clip(room, -10, 10), h, h * h])
    return np.concatenate([base_vec(A, k, s), extra])


def side_for(z):
    return 1 if z < 0 else -1


# --------------------------------------------------------------------------
# EXITS THAT ARE RULES (identical to next_ver_engine.process_bar's exit order)
# --------------------------------------------------------------------------
def forced_exit(A, k, s, stop, held):
    """Returns None, or (reason, exit_fill_price, bar_index_of_exit_time) for the rule-based
    exits on completed bar k. Order: stop > target > square-off > time stop."""
    n = len(A.idx)
    nxt_ok = (k + 1 < n) and A.dates[k + 1] == A.dates[k]
    nxt_open = A.open[k + 1] if nxt_ok else A.close[k]
    nxt_i = k + 1 if nxt_ok else k
    if s == 1 and A.low[k] <= stop:
        return "stop", min(stop, A.open[k]) - SLIP, k
    if s == -1 and A.high[k] >= stop:
        return "stop", max(stop, A.open[k]) + SLIP, k
    mid = A.ema_mid[k]
    if (not np.isnan(mid)) and ((s == 1 and A.close[k] >= mid) or (s == -1 and A.close[k] <= mid)):
        return "target", nxt_open - s * SLIP, nxt_i
    if A.times[k] >= SQUARE_OFF:
        return "square_off", nxt_open - s * SLIP, nxt_i
    if held >= A.max_hold:
        return "time_stop", nxt_open - s * SLIP, nxt_i
    if not nxt_ok:
        return "end_of_day", A.close[k] - s * SLIP, k
    return None


# --------------------------------------------------------------------------
# COUNTERFACTUAL DATASET (every entry bar and every holding bar, replayed exactly)
# --------------------------------------------------------------------------
def build_dataset(A, days, P):
    dayset = set(days)
    day_code = {d: i for i, d in enumerate(sorted(dayset))}
    n = len(A.idx)
    flat_t = [t for t in range(n - 1)
              if A.dates[t] in dayset and A.valid[t] and A.dates[t + 1] == A.dates[t]]
    if len(flat_t) < 50:
        return None
    frow = {t: r for r, t in enumerate(flat_t)}
    nF = len(flat_t)
    sc = P.scale_pts
    Xf = np.zeros((nF, A.dim_f))
    enterable = np.zeros(nF, bool)
    wait_next = np.full(nF, -1)
    ent_next = np.full(nF, -1)
    ent_rf = np.zeros(nF)
    Xp, r_hold, r_exit, p_next, p_rf, p_flat = [], [], [], [], [], []

    for r, t in enumerate(flat_t):
        z = A.z[t]
        s = side_for(z)
        Xf[r] = base_vec(A, t, s)
        if A.times[t] < NO_ENTRY_AFTER:
            wait_next[r] = frow.get(t + 1, -1)
        if not (A.times[t] < NO_ENTRY_AFTER and abs(z) >= P.gate_z):
            continue
        enterable[r] = True
        fill = A.open[t + 1] + s * SLIP
        stop = fill * (1 - s * P.stop_pct / 100)
        mark, k, prev = fill, t + 1, -1
        while True:
            fx = forced_exit(A, k, s, stop, k - t) if A.valid[k] else \
                ("end_of_day", A.close[k] - s * SLIP, k)
            if fx is not None:
                rf = s * (fx[1] - mark) / sc
                if prev >= 0:
                    p_next[prev], p_rf[prev] = -1, rf
                else:
                    ent_next[r], ent_rf[r] = -1, rf
                break
            nxt = A.open[k + 1]
            Xp.append(pos_vec(A, k, s, fill, stop, k - t))
            r_hold.append(s * (nxt - mark) / sc)
            r_exit.append(s * ((nxt - s * SLIP) - mark) / sc)
            p_next.append(-1)
            p_rf.append(0.0)
            p_flat.append(r)
            cur = len(Xp) - 1
            if prev >= 0:
                p_next[prev] = cur
            else:
                ent_next[r] = cur
            prev, mark, k = cur, nxt, k + 1

    flat_day = np.array([day_code[A.dates[t]] for t in flat_t])
    p_flat = np.array(p_flat, int)
    return {
        "Xf": Xf, "Xp": np.array(Xp).reshape(-1, A.dim_p), "dim_p": A.dim_p, "enterable": enterable,
        "wait_next": wait_next, "ent_next": ent_next, "ent_rf": ent_rf,
        "r_hold": np.array(r_hold), "r_exit": np.array(r_exit),
        "p_next": np.array(p_next, int), "p_rf": np.array(p_rf), "p_flat": p_flat,
        "flat_t": np.array(flat_t), "flat_ts": np.array([str(A.idx[t]) for t in flat_t]),
        "flat_day": flat_day, "pos_day": flat_day[p_flat] if len(p_flat) else np.array([], int),
        "n_days": len(day_code), "cost_r": COST_PTS / sc,
    }


# --------------------------------------------------------------------------
# FITTED Q ITERATION, ENSEMBLE
# --------------------------------------------------------------------------
def _ridge(Zb, y, w, lam):
    sw = max(w.sum(), 1e-9)
    G = Zb.T @ (Zb * w[:, None]) / sw
    reg = lam * np.eye(Zb.shape[1])
    reg[-1, -1] = 0.0
    return np.linalg.solve(G + reg, Zb.T @ (w * y) / sw)


def _bias(Z):
    return np.c_[Z, np.ones(len(Z))]


class EnsembleQ:
    def __init__(self, mu_f, sd_f, mu_p, sd_p, We, Ww, Wh, meta=None):
        self.mu_f, self.sd_f, self.mu_p, self.sd_p = mu_f, sd_f, mu_p, sd_p
        self.We, self.Ww, self.Wh = We, Ww, Wh
        self.meta = meta or {}

    def flat_q(self, x):
        zb = np.append((x - self.mu_f) / self.sd_f, 1.0)
        return self.We @ zb, self.Ww @ zb

    def pos_q(self, x):
        zb = np.append((x - self.mu_p) / self.sd_p, 1.0)
        return self.Wh @ zb

    def save(self, path):
        np.savez(path, mu_f=self.mu_f, sd_f=self.sd_f, mu_p=self.mu_p, sd_p=self.sd_p,
                 We=self.We, Ww=self.Ww, Wh=self.Wh, meta=json.dumps(self.meta))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return EnsembleQ(z["mu_f"], z["sd_f"], z["mu_p"], z["sd_p"], z["We"], z["Ww"], z["Wh"],
                         json.loads(str(z["meta"])))


def fit_ensemble(ds, P, wf, wp):
    rng = np.random.default_rng(P.seed)
    Xf, Xp = ds["Xf"], ds["Xp"]
    mu_f, sd_f = Xf.mean(0), Xf.std(0) + 1e-6
    if len(Xp):
        mu_p, sd_p = Xp.mean(0), Xp.std(0) + 1e-6
    else:
        mu_p, sd_p = np.zeros(ds["dim_p"]), np.ones(ds["dim_p"])
    Zf, Zp = _bias((Xf - mu_f) / sd_f), _bias((Xp - mu_p) / sd_p)
    en = np.flatnonzero(ds["enterable"])
    nd = ds["n_days"]
    pn, pn_c = ds["p_next"], np.maximum(ds["p_next"], 0)
    en_next, en_next_c = ds["ent_next"][en], np.maximum(ds["ent_next"][en], 0)
    wn, wn_c = ds["wait_next"], np.maximum(ds["wait_next"], 0)
    We, Ww, Wh = [], [], []
    for _ in range(P.n_models):
        cnt = rng.multinomial(nd, np.ones(nd) / nd).astype(float)       # bootstrap over DAYS
        w_f, w_p = cnt[ds["flat_day"]] * wf, (cnt[ds["pos_day"]] * wp if len(Xp) else np.zeros(0))
        qh = np.zeros(len(Xp))
        we = np.zeros(Zf.shape[1])
        ww = np.zeros(Zf.shape[1])
        wh = np.zeros(Zp.shape[1])
        for _it in range(P.iters):
            if len(Xp):
                nxt = np.where(pn >= 0, np.maximum(qh[pn_c], ds["r_exit"][pn_c]), ds["p_rf"])
                wh = _ridge(Zp, ds["r_hold"] + nxt, w_p, P.ridge_pos)
                qh = Zp @ wh
            first = np.where(en_next >= 0, np.maximum(qh[en_next_c], ds["r_exit"][en_next_c]) if len(Xp) else 0.0,
                             ds["ent_rf"][en])
            we = _ridge(Zf[en], -ds["cost_r"] + first, w_f[en], P.ridge_flat)
            qe_all, qw_all = Zf @ we, Zf @ ww
            V = np.where(ds["enterable"], np.maximum(qw_all, qe_all), qw_all)
            ww = _ridge(Zf, np.where(wn >= 0, V[wn_c], 0.0), w_f, P.ridge_flat)
        We.append(we); Ww.append(ww); Wh.append(wh)
    return EnsembleQ(mu_f, sd_f, mu_p, sd_p, np.array(We), np.array(Ww), np.array(Wh))


# --------------------------------------------------------------------------
# THE BAR STEP (shared by backtest and live paper trader)
# --------------------------------------------------------------------------
def rl_new_account():
    return {"position": None, "realized_net_rs": 0.0, "trades": 0, "skips": {}}


def _close(acct, name, p, fill, exit_idx, A, reason, on_trade, log):
    s = 1 if p["side"] == "BUY" else -1
    pts = s * (fill - p["entry_price"])
    gross = pts * LOT_PTS
    net = gross - eng.COST_PER_ROUND_TRIP_RS
    on_trade({
        "rule": name, "side": p["side"], "entry_time": p["entry_time"], "entry_price": p["entry_price"],
        "exit_time": str(A.idx[exit_idx]), "exit_price": round(fill, 2), "exit_reason": reason,
        "bars_held": p["bars_held"], "gross_pts": round(pts, 2), "gross_rs": round(gross, 2),
        "costs_rs": eng.COST_PER_ROUND_TRIP_RS, "net_rs": round(net, 2),
        "pred_net_rs": p.get("pred_net_rs"), "pred_adv_lcb": p.get("pred_adv_lcb"),
        "signal_ts": p.get("signal_ts"), "z_entry": p.get("z_entry"),
        "rsi_entry": p.get("rsi_entry"), "trend_entry": p.get("trend_entry"),
    })
    acct["realized_net_rs"] = round(acct["realized_net_rs"] + net, 2)
    acct["trades"] += 1
    acct["position"] = None
    if log:
        log(f"[PAPER ORDER] {name}: closed {p['side']} @ {fill:.2f} ({reason}) | "
            f"{pts:+.1f} pts | net Rs {net:+,.0f}")


def rl_process_bar(acct, name, A, pos, model, P, on_trade, log=None, rule_signals=None):
    """Handle one COMPLETED bar (index pos). Needs bar pos+1 (its open is the fill).
    rule_signals=None  -> the learned agent decides.
    rule_signals=array -> fixed-rule control: enters on the BUY/SELL in rule_signals[pos], never
                          exits early (only the hard rules), same fills/costs/exits as the agent."""
    rule_mode = rule_signals is not None
    d = A.dates[pos]
    nxt_open = float(A.open[pos + 1])
    p = acct["position"]
    if p is not None:
        p["bars_held"] += 1
        s = 1 if p["side"] == "BUY" else -1
        fx = forced_exit(A, pos, s, p["stop_price"], p["bars_held"])
        if fx is not None:
            _close(acct, name, p, fx[1], fx[2], A, fx[0], on_trade, log)
            return
        if rule_mode:
            p["mark"] = nxt_open
            return
        if model is None or not A.valid[pos]:
            _close(acct, name, p, nxt_open - s * SLIP, pos + 1, A, "no_model", on_trade, log)
            return
        qh = model.pos_q(pos_vec(A, pos, s, p["entry_price"], p["stop_price"], p["bars_held"]))
        r_exit = s * ((nxt_open - s * SLIP) - p["mark"]) / P.scale_pts
        gap = qh - r_exit
        if gap.mean() - P.kappa_hold * gap.std() > 0:
            p["mark"] = nxt_open
        else:
            _close(acct, name, p, nxt_open - s * SLIP, pos + 1, A, "agent_exit", on_trade, log)
        return

    if rule_mode:
        sig = rule_signals[pos]
        if sig not in ("BUY", "SELL") or not A.valid[pos]:
            return
        if not (A.times[pos] < NO_ENTRY_AFTER and A.dates[pos + 1] == d):
            return
        s = 1 if sig == "BUY" else -1
        fill = nxt_open + s * SLIP
        stop = fill * (1 - s * P.stop_pct / 100)
        acct["position"] = {"side": sig, "entry_price": round(fill, 2), "entry_time": str(A.idx[pos + 1]),
                            "stop_price": round(stop, 2), "bars_held": 0, "mark": round(fill, 2),
                            "signal_ts": str(pos)}
        if log:
            log(f"[PAPER ORDER] {name}: {sig} {eng.LOTS} lot NIFTY @ {fill:.2f} (stop {stop:.2f}) "
                f"filled at bar {A.idx[pos + 1]}")
        return
    if model is None or not A.valid[pos]:
        return
    if not (A.times[pos] < NO_ENTRY_AFTER and A.dates[pos + 1] == d):
        return
    z = A.z[pos]
    if abs(z) < P.gate_z:
        return
    s = side_for(z)
    qe, qw = model.flat_q(base_vec(A, pos, s))
    adv = qe - np.maximum(qw, 0.0)
    lcb = adv.mean() - P.kappa_enter * adv.std()
    if lcb <= P.min_adv:
        acct.setdefault("skips", {})["agent_declined"] = acct.get("skips", {}).get("agent_declined", 0) + 1
        return
    fill = nxt_open + s * SLIP
    stop = fill * (1 - s * P.stop_pct / 100)
    side = "BUY" if s == 1 else "SELL"
    acct["position"] = {
        "side": side, "entry_price": round(fill, 2), "entry_time": str(A.idx[pos + 1]),
        "stop_price": round(stop, 2), "bars_held": 0, "mark": round(fill, 2),
        "pred_net_rs": round(float(qe.mean() * P.scale_pts * LOT_PTS), 0),
        "pred_adv_lcb": round(float(lcb), 3), "signal_ts": str(A.idx[pos]),
        "z_entry": round(float(z), 2), "rsi_entry": round(float(A.rsi[pos]), 1),
        "trend_entry": round(float(A.Fdir[pos][4] * s), 2),
    }
    if log:
        log(f"[PAPER ORDER] {name}: {side} {eng.LOTS} lot NIFTY @ {fill:.2f} (stop {stop:.2f}) "
            f"filled at bar {A.idx[pos + 1]} | model expects Rs {acct['position']['pred_net_rs']:+,.0f}")


def run_rule_policy(A, signals, P, days, name="rule_control"):
    """Fixed-rule control over the given days (signals = BUY/SELL/None array aligned to A)."""
    acct, trades, allowed, last = rl_new_account(), [], set(days), None
    sig = np.asarray(signals, dtype=object)
    for pos in range(len(A.idx) - 1):
        if A.dates[pos] not in allowed:
            continue
        last = pos
        rl_process_bar(acct, name, A, pos, None, P, trades.append, rule_signals=sig)
    if acct["position"] is not None and last is not None:
        p = acct["position"]
        s = 1 if p["side"] == "BUY" else -1
        _close(acct, name, p, float(A.close[last]) - s * SLIP, last, A, "end_of_data", trades.append, None)
    return pd.DataFrame(trades, columns=RL_TRADE_COLUMNS)


def run_policy(A, model, P, days, name="rl_agent"):
    acct, trades, allowed = rl_new_account(), [], set(days)
    last = None
    for pos in range(len(A.idx) - 1):
        if A.dates[pos] not in allowed:
            continue
        last = pos
        rl_process_bar(acct, name, A, pos, model, P, trades.append)
    if acct["position"] is not None and last is not None:
        p = acct["position"]
        s = 1 if p["side"] == "BUY" else -1
        _close(acct, name, p, float(A.close[last]) - s * SLIP, last, A, "end_of_data", trades.append, None)
    return pd.DataFrame(trades, columns=RL_TRADE_COLUMNS)


# --------------------------------------------------------------------------
# TRAINING WITH MISTAKE REPLAY
# --------------------------------------------------------------------------
def _boost(ds, P, sig_set):
    mask = np.isin(ds["flat_ts"], list(sig_set)) if sig_set else np.zeros(len(ds["flat_ts"]), bool)
    wf = 1.0 + P.mistake_boost * mask
    wp = 1.0 + P.mistake_boost * mask[ds["p_flat"]] if len(ds["p_flat"]) else np.zeros(0)
    return wf, wp


def train_model(A, days, P, extra_mistakes=None, log=None):
    """Fit the ensemble, replay its own trades on the training days, up-weight the losers
    (plus any real losing trades passed in), refit. Returns model or None if too little data."""
    ds = build_dataset(A, days, P)
    if ds is None or ds["enterable"].sum() < 30:
        return None
    extra = set(extra_mistakes or [])
    wf, wp = _boost(ds, P, extra)
    model = fit_ensemble(ds, P, wf, wp)
    for r in range(P.mistake_rounds):
        tr = run_policy(A, model, P, days)
        losers = set(tr.loc[tr["net_rs"] < 0, "signal_ts"]) | extra
        if log:
            log(f"    mistake round {r + 1}: {len(tr)} in-sample trades, {len(losers)} losers replayed")
        wf, wp = _boost(ds, P, losers)
        model = fit_ensemble(ds, P, wf, wp)
    model.meta = {"params": P.to_dict(), "n_days": ds["n_days"], "enterable_rows": int(ds["enterable"].sum()),
                  "trained_through": str(sorted(days)[-1])}
    return model


# --------------------------------------------------------------------------
# CONTROLS
# --------------------------------------------------------------------------
def ema_rule_signals(df):
    """Fixed (non-learned) control on the same EMA features: edge-triggered
    RSI<30 or close<=lower band -> BUY, RSI>70 or close>=upper band -> SELL."""
    buy = (df["rsi_w"] < 30) | (df["close"] <= df["bb_lo"])
    sell = (df["rsi_w"] > 70) | (df["close"] >= df["bb_up"])
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    out[buy & ~buy.shift(1, fill_value=False)] = "BUY"
    out[sell & ~sell.shift(1, fill_value=False)] = "SELL"
    return out


def engine_bars_for(df, signals):
    """eng.BarData whose target band is the EMA20, so the old engine can run a rule on EMA features."""
    d2 = df.copy()
    d2["bb_mid"] = d2["ema_mid"]
    return eng.BarData(d2, signals)


def forced_only_outcomes(A, P, days):
    """For every enterable bar: net points (after costs, in index points) and the processing bar at
    which the trade ends, if the trade were held to the rule-based exits. Used by the random control."""
    dayset = set(days)
    out = {}
    for t in range(len(A.idx) - 1):
        if not (A.dates[t] in dayset and A.valid[t] and A.dates[t + 1] == A.dates[t]):
            continue
        if not (A.times[t] < NO_ENTRY_AFTER and abs(A.z[t]) >= P.gate_z):
            continue
        s = side_for(A.z[t])
        fill = A.open[t + 1] + s * SLIP
        stop = fill * (1 - s * P.stop_pct / 100)
        k = t + 1
        while True:
            fx = forced_exit(A, k, s, stop, k - t)
            if fx is not None:
                out[t] = (s * (fx[1] - fill) - COST_PTS, k)
                break
            k += 1
    return out


def random_control(outcomes, n_trades, n_sims=500, seed=0):
    """No-skill baseline: pick n_trades random enterable bars, take them in time order, skip any that
    fall while a trade is open. Returns the array of total net Rs per simulation and mean trades taken."""
    ts = sorted(outcomes)
    rng = np.random.default_rng(seed)
    totals, taken = [], []
    if not ts or n_trades <= 0:
        return np.zeros(1), 0.0
    for _ in range(n_sims):
        pick = sorted(rng.choice(len(ts), size=min(n_trades, len(ts)), replace=False))
        free, tot, cnt = -1, 0.0, 0
        for i in pick:
            t = ts[i]
            if t > free:
                net, k = outcomes[t]
                tot += net * LOT_PTS
                free = k
                cnt += 1
        totals.append(tot)
        taken.append(cnt)
    return np.array(totals), float(np.mean(taken))


# --------------------------------------------------------------------------
# DATA CACHE (shared with next_ver_backtest.py: nsei_15m_cache.csv)
# --------------------------------------------------------------------------
def read_cache(path="nsei_15m_cache.csv"):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Kolkata")
    return df[[c for c in ("open", "high", "low", "close", "volume") if c in df.columns]].sort_index()


def merge_cache(fresh, path="nsei_15m_cache.csv", save_upto=None):
    """Merge fresh bars into the cache. `save_upto` = number of trailing rows of `fresh` NOT to
    persist (the still-forming bar). Returns the in-memory merged frame including all of `fresh`."""
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in fresh.columns]
    fresh = fresh[cols]
    old = read_cache(path) if os.path.isfile(path) else None
    full = fresh if old is None else pd.concat([old, fresh.tz_convert(old.index.tz)])
    full = full[~full.index.duplicated(keep="last")].sort_index()
    persist = full if not save_upto else full.iloc[:-save_upto]
    persist.to_csv(path)
    return full
