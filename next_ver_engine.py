"""
next_ver engine - the ONE bar-by-bar trading logic used by both the backtester
(next_ver_backtest.py) and the live paper trader (next_ver_paper_trader.py).
Because both call the same process_bar(), a backtest cannot drift from what the
paper trader actually does.

Baseline behaviour (Params() with defaults) is identical to mean_reversion_paper_trader.py.
The extra, optional controls added in next_ver:

  stop_pct          stop distance as % of entry (baseline 0.5; try tighter)
  min_target_pts    skip an entry if the Bollinger middle band (the target) is closer
                    than this many points to the fill price - such trades cannot pay
                    for their own costs
  day_trend_max     skip an entry on a one-way trend day, measured by the "day trend
                    ratio" = |net move since today's open| / total path travelled today
                    (near 1 = straight line, near 0 = choppy). Uses only bars up to the
                    signal bar, so no look-ahead.
  max_stops_per_day stop trading a rule for the day after this many stop-outs
  range_below       REGIME FILTER: only take entries while the trend score (0-100, see
                    add_regime_features) is below this number, i.e. the market is
                    classified RANGE. Score >= TREND_ABOVE is TREND, anything in between
                    (or the first bars of the day) is UNCERTAIN. Both TREND and UNCERTAIN
                    are skipped, so the bot only fades moves in range-bound conditions.

Trade rules (unchanged from the paper trader):
  entry  : signal on a COMPLETED bar -> fill at next bar's open +/- slippage
  exits  : stop (assumed hit before target inside one bar) -> target (a completed bar
           closes back at the Bollinger middle band) -> square-off at/after 15:00 bar
           -> time stop. One position per rule, never overnight.
"""

from dataclasses import dataclass, asdict
from datetime import time as dtime
from typing import Optional

import numpy as np
import pandas as pd

SKIP_KEYS = {"day_trend": 0, "stop_cap": 0, "small_target": 0,
             "regime_trend": 0, "regime_uncertain": 0,
             "counter_trend": 0, "loss_cap": 0}

# ---- fixed assumptions (same as the paper trader; edit here to change both tools) ----
LOTS = 1
LOT_SIZE = 65                    # Nifty lot size for current contracts - confirm with NSE
MAX_HOLD_BARS = 16               # ~4 hours of 15-min bars
SQUARE_OFF_BAR_TIME = dtime(15, 0)
NO_NEW_ENTRIES_AFTER = dtime(14, 30)   # applies to the SIGNAL bar's time
SLIPPAGE_POINTS = 1.0            # per side
COST_PER_ROUND_TRIP_RS = 500.0   # rough placeholder - use your broker's charges calculator
DAY_TREND_MIN_BARS = 6           # day trend ratio is only used once 6 bars (1.5h) exist today

# ---- regime classifier (fixed BEFORE testing; do not tune on the test days) ----
REGIME_MIN_BARS = 3              # no regime call until 3 completed bars exist today (45 min)
LABEL_RANGE_BELOW = 35           # label RANGE if trend score is below this
TREND_ABOVE = 60                 # label TREND if trend score is at/above this; between = UNCERTAIN

# ---- higher-timeframe trend (used only by trend_align; fixed BEFORE testing, do not tune) ----
HTF_EMA_SPAN = 50                # slow EMA of 15-min closes (~2 trading days)
HTF_LOOKBACK = 25                # compare the EMA with its value 25 bars (~1 trading day) ago
HTF_FLAT_PCT = 0.15              # EMA change within +/-0.15% over that span = no clear trend

TRADE_COLUMNS = ["rule", "side", "entry_time", "entry_price", "exit_time", "exit_price",
                 "exit_reason", "bars_held", "gross_pts", "gross_rs", "costs_rs", "net_rs"]


@dataclass
class Params:
    stop_pct: float = 0.5
    min_target_pts: float = 0.0
    day_trend_max: Optional[float] = None
    max_stops_per_day: Optional[int] = None
    range_below: Optional[float] = None
    trend_align: bool = False                    # only fade WITH the higher-timeframe trend
    daily_loss_cap_rs: Optional[float] = None    # stop new entries for a rule once its day P&L <= -cap

    def to_dict(self):
        return asdict(self)

    def describe(self):
        bits = [f"stop {self.stop_pct}%"]
        if self.min_target_pts > 0:
            bits.append(f"min target {self.min_target_pts:g} pts")
        if self.day_trend_max is not None:
            bits.append(f"skip if day trend ratio > {self.day_trend_max}")
        if self.max_stops_per_day is not None:
            bits.append(f"max {self.max_stops_per_day} stop-out(s)/day")
        if self.range_below is not None:
            bits.append(f"trade only if trend score < {self.range_below:g} (RANGE)")
        if self.trend_align:
            bits.append("trend-aligned only (no SELL in an up-trend, no BUY in a down-trend)")
        if self.daily_loss_cap_rs is not None:
            bits.append(f"daily loss cap Rs {self.daily_loss_cap_rs:,.0f} per rule")
        return ", ".join(bits)


def params_from_dict(d):
    keys = {"stop_pct", "min_target_pts", "day_trend_max", "max_stops_per_day", "range_below",
            "trend_align", "daily_loss_cap_rs"}
    return Params(**{k: v for k, v in d.items() if k in keys})


# --------------------------------------------------------------------------
# FEATURES
# --------------------------------------------------------------------------
def add_day_trend_ratio(df, min_bars=DAY_TREND_MIN_BARS):
    """|net move since today's open| / total path travelled today, using bars up to and
    including each bar (no look-ahead). 0 until min_bars bars exist today."""
    d = pd.Series(df.index.date, index=df.index)
    first = d.ne(d.shift())
    day_open = df["open"].where(first).ffill()
    step = df["close"].diff().abs()
    step = step.where(~first, (df["close"] - df["open"]).abs())
    path = step.groupby(d.values).cumsum()
    net = (df["close"] - day_open).abs()
    nbars = d.groupby(d.values).cumcount() + 1
    ratio = (net / path.where(path > 0)).where(nbars >= min_bars, 0.0).fillna(0.0)
    df["day_trend_ratio"] = ratio
    return df


def _wilder(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _ramp(x, lo, hi, pts):
    """0 points at/below lo, `pts` points at/above hi, straight line in between."""
    return ((x - lo) / (hi - lo)).clip(0, 1) * pts


def add_regime_features(df, min_bars=REGIME_MIN_BARS):
    """Adds the regime features and a 0-100 TREND SCORE (higher = more trending).
    Every number uses only bars up to and including that bar (no look-ahead).

    Five pieces, each worth 0-20 points (straight-line between the two cut-offs):
      pts_adx    ADX(14)                           0 pts at 15  ->  20 pts at 30
      pts_slope  |EMA20 slope| in ATR per bar      0 pts at 0.05 -> 20 pts at 0.25
      pts_er     Kaufman efficiency ratio (10)     0 pts at 0.25 -> 20 pts at 0.60
      pts_ret    |8-bar move| in ATR units         0 pts at 1.5  -> 20 pts at 4.0
      pts_disp   |close - today's open| in ATR     0 pts at 1.5  -> 20 pts at 4.0
    trend_score = sum of the five. Labels: < LABEL_RANGE_BELOW RANGE, >= TREND_ABOVE TREND,
    otherwise UNCERTAIN. Score is NaN (-> UNCERTAIN) until `min_bars` bars exist today.
    Also stored for logging (not in the score): bb_width_pct, ret4/ret8/ret16 (%)."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, 14)

    up, dn = h.diff(), -l.diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    plus_di = 100 * _wilder(plus_dm, 14) / atr
    minus_di = 100 * _wilder(minus_dm, 14) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = _wilder(dx, 14)

    ema20 = c.ewm(span=20, adjust=False).mean()
    df["ma_slope"] = (ema20 - ema20.shift(5)) / 5 / atr          # signed, in ATR per bar

    path = c.diff().abs().rolling(10).sum()
    df["er"] = ((c - c.shift(10)).abs() / path.where(path > 0)).fillna(0.0).where(path.notna())

    for n in (4, 8, 16):
        df[f"ret{n}"] = (c / c.shift(n) - 1) * 100

    width = 4 * c.rolling(20).std() / c.rolling(20).mean()
    df["bb_width_pct"] = width.rolling(100, min_periods=30).apply(
        lambda w: float((w <= w[-1]).mean()), raw=True)

    d = pd.Series(df.index.date, index=df.index)
    first = d.ne(d.shift())
    day_open = df["open"].where(first).ffill()
    nbars = d.groupby(d.values).cumcount() + 1
    disp = (c - day_open).abs() / atr
    move8 = (c - c.shift(8)).abs() / atr

    df["pts_adx"] = _ramp(df["adx"], 15, 30, 20)
    df["pts_slope"] = _ramp(df["ma_slope"].abs(), 0.05, 0.25, 20)
    df["pts_er"] = _ramp(df["er"], 0.25, 0.60, 20)
    df["pts_ret"] = _ramp(move8, 1.5, 4.0, 20)
    df["pts_disp"] = _ramp(disp, 1.5, 4.0, 20)
    score = df[["pts_adx", "pts_slope", "pts_er", "pts_ret", "pts_disp"]].sum(axis=1, skipna=False)
    df["trend_score"] = score.where(nbars >= min_bars)
    df["regime"] = np.where(df["trend_score"].isna(), "UNCERTAIN",
                   np.where(df["trend_score"] < LABEL_RANGE_BELOW, "RANGE",
                   np.where(df["trend_score"] >= TREND_ABOVE, "TREND", "UNCERTAIN")))
    return df


def add_htf_trend(df):
    """+1 up-trend, -1 down-trend, 0 no clear trend. Uses only bars up to and including
    each bar (EMA is causal), so there is no look-ahead."""
    ema = df["close"].ewm(span=HTF_EMA_SPAN, adjust=False).mean()
    prev = ema.shift(HTF_LOOKBACK)
    chg = (ema - prev) / prev * 100
    df["htf_trend"] = np.where(chg > HTF_FLAT_PCT, 1.0, np.where(chg < -HTF_FLAT_PCT, -1.0, 0.0))
    return df


def add_all_features(df):
    """Everything the engine needs beyond the signal columns."""
    return add_htf_trend(add_regime_features(add_day_trend_ratio(df)))


class BarData:
    """Plain numpy views of a prepared dataframe, so process_bar is fast and identical
    for a 60-day backtest and a live poll."""

    def __init__(self, df, rules):
        self.idx = df.index
        self.times = [t.time() for t in df.index]
        self.dates = [t.date() for t in df.index]
        self.open = df["open"].to_numpy(float)
        self.high = df["high"].to_numpy(float)
        self.low = df["low"].to_numpy(float)
        self.close = df["close"].to_numpy(float)
        self.bb_mid = df["bb_mid"].to_numpy(float)
        self.dtr = df["day_trend_ratio"].to_numpy(float)
        self.rscore = (df["trend_score"].to_numpy(float) if "trend_score" in df.columns
                       else np.full(len(df), np.nan))
        self.htf = (df["htf_trend"].to_numpy(float) if "htf_trend" in df.columns
                    else np.zeros(len(df)))
        self.sig = {name: s.to_numpy(object) for name, s in rules.items()}


# --------------------------------------------------------------------------
# SIMULATED ORDERS
# --------------------------------------------------------------------------
def new_account():
    return {"position": None, "realized_net_rs": 0.0, "trades": 0, "stops_by_date": {},
            "pnl_by_date": {}, "skips": dict(SKIP_KEYS)}


def _open_position(acct, rule, side, open_price, fill_ts, params, log):
    fill = open_price + SLIPPAGE_POINTS if side == "BUY" else open_price - SLIPPAGE_POINTS
    stop = fill * (1 - params.stop_pct / 100) if side == "BUY" else fill * (1 + params.stop_pct / 100)
    acct["position"] = {"side": side, "entry_price": round(fill, 2), "entry_time": str(fill_ts),
                        "stop_price": round(stop, 2), "bars_held": 0}
    if log:
        log(f"[PAPER ORDER] {rule}: {side} {LOTS} lot NIFTY @ {fill:.2f} "
            f"(stop {stop:.2f}) filled at bar {fill_ts}")


def _close_position(acct, rule, raw_price, exit_ts, reason, on_trade, log):
    p = acct["position"]
    side = p["side"]
    fill = raw_price - SLIPPAGE_POINTS if side == "BUY" else raw_price + SLIPPAGE_POINTS
    pts = (fill - p["entry_price"]) if side == "BUY" else (p["entry_price"] - fill)
    gross = pts * LOT_SIZE * LOTS
    net = gross - COST_PER_ROUND_TRIP_RS
    on_trade({
        "rule": rule, "side": side, "entry_time": p["entry_time"], "entry_price": p["entry_price"],
        "exit_time": str(exit_ts), "exit_price": round(fill, 2), "exit_reason": reason,
        "bars_held": p["bars_held"], "gross_pts": round(pts, 2), "gross_rs": round(gross, 2),
        "costs_rs": COST_PER_ROUND_TRIP_RS, "net_rs": round(net, 2),
    })
    acct["realized_net_rs"] = round(acct["realized_net_rs"] + net, 2)
    acct["trades"] += 1
    day_key = str(pd.Timestamp(exit_ts).date())
    pnl_map = acct.setdefault("pnl_by_date", {})
    pnl_map[day_key] = round(pnl_map.get(day_key, 0.0) + net, 2)
    if reason == "stop":
        key = str(pd.Timestamp(exit_ts).date())
        acct["stops_by_date"][key] = acct["stops_by_date"].get(key, 0) + 1
    acct["position"] = None
    if log:
        log(f"[PAPER ORDER] {rule}: closed {side} @ {fill:.2f} ({reason}) | "
            f"{pts:+.1f} pts | net Rs {net:+,.0f}")


# --------------------------------------------------------------------------
# THE BAR STEP (shared by backtest and live)
# --------------------------------------------------------------------------
def process_bar(acct, rule, A, pos, params, on_trade, log=None):
    """Handle one COMPLETED bar (index pos) for one rule's account. Needs bar pos+1 to exist
    (its open is the next fill price)."""
    acct.setdefault("stops_by_date", {})
    skips = acct.setdefault("skips", dict(SKIP_KEYS))
    for k in SKIP_KEYS:                      # state files from older runs lack the new keys
        skips.setdefault(k, 0)

    ts = A.idx[pos]
    t = A.times[pos]
    d = A.dates[pos]
    nxt_ts = A.idx[pos + 1]
    nxt_open = float(A.open[pos + 1])
    p = acct["position"]

    if p is not None:
        p["bars_held"] += 1
        is_long = p["side"] == "BUY"
        mid = A.bb_mid[pos]
        if is_long and A.low[pos] <= p["stop_price"]:
            _close_position(acct, rule, min(p["stop_price"], A.open[pos]), ts, "stop", on_trade, log)
        elif (not is_long) and A.high[pos] >= p["stop_price"]:
            _close_position(acct, rule, max(p["stop_price"], A.open[pos]), ts, "stop", on_trade, log)
        elif (not np.isnan(mid)) and ((is_long and A.close[pos] >= mid) or
                                      ((not is_long) and A.close[pos] <= mid)):
            _close_position(acct, rule, nxt_open, nxt_ts, "target", on_trade, log)
        elif t >= SQUARE_OFF_BAR_TIME:
            _close_position(acct, rule, nxt_open, nxt_ts, "square_off", on_trade, log)
        elif p["bars_held"] >= MAX_HOLD_BARS:
            _close_position(acct, rule, nxt_open, nxt_ts, "time_stop", on_trade, log)
        return  # no new entry on a bar where we were already in a position / just exited

    sig = A.sig[rule][pos]
    if sig not in ("BUY", "SELL"):
        return
    if not (t < NO_NEW_ENTRIES_AFTER and A.dates[pos + 1] == d):   # never carry overnight
        return

    if params.trend_align:
        h = A.htf[pos]
        if (sig == "BUY" and h < 0) or (sig == "SELL" and h > 0):
            skips["counter_trend"] += 1
            return
    if params.daily_loss_cap_rs is not None and \
            acct.setdefault("pnl_by_date", {}).get(str(d), 0.0) <= -params.daily_loss_cap_rs:
        skips["loss_cap"] += 1
        return
    if params.range_below is not None:
        sc = A.rscore[pos]
        if np.isnan(sc) or sc >= params.range_below:
            is_trend = (not np.isnan(sc)) and sc >= TREND_ABOVE
            skips["regime_trend" if is_trend else "regime_uncertain"] += 1
            return
    if params.day_trend_max is not None and A.dtr[pos] > params.day_trend_max:
        skips["day_trend"] += 1
        return
    if params.max_stops_per_day is not None and \
            acct["stops_by_date"].get(str(d), 0) >= params.max_stops_per_day:
        skips["stop_cap"] += 1
        return
    if params.min_target_pts > 0:
        mid = A.bb_mid[pos]
        dist = (mid - nxt_open) if sig == "BUY" else (nxt_open - mid)
        if np.isnan(mid) or dist < params.min_target_pts:
            skips["small_target"] += 1
            return

    _open_position(acct, rule, sig, nxt_open, nxt_ts, params, log)


def force_close(acct, rule, A, pos, on_trade, log=None):
    """Only used by the backtester if data ends while a position is open."""
    _close_position(acct, rule, float(A.close[pos]), A.idx[pos], "end_of_data", on_trade, log)


# --------------------------------------------------------------------------
# BACKTEST HELPERS
# --------------------------------------------------------------------------
def simulate(A, rule_names, params, dates=None):
    """Run every rule (each its own account) over the bars whose date is in `dates`
    (all bars if None). Returns (trades DataFrame, skip counts)."""
    trades = []
    skips = dict(SKIP_KEYS)
    allowed = None if dates is None else set(dates)
    n = len(A.idx)
    for rule in rule_names:
        acct = new_account()
        last_pos = None
        for pos in range(n - 1):
            if allowed is not None and A.dates[pos] not in allowed:
                continue
            last_pos = pos
            process_bar(acct, rule, A, pos, params, trades.append)
        if acct["position"] is not None and last_pos is not None:
            force_close(acct, rule, A, last_pos, trades.append)
        for k in skips:
            skips[k] += acct["skips"][k]
    return pd.DataFrame(trades, columns=TRADE_COLUMNS), skips


def summarize(trades):
    """Headline stats for a trades DataFrame (all numbers are net of slippage and costs)."""
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_pct": 0.0, "avg_net": 0.0, "total_net": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "payoff": 0.0, "max_dd": 0.0}
    net = trades["net_rs"].to_numpy(float)
    wins, losses = net[net > 0], net[net <= 0]
    cum = np.cumsum(net[np.argsort(pd.to_datetime(trades["exit_time"], utc=True).to_numpy(), kind="stable")])
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    return {
        "trades": n,
        "win_pct": float(len(wins) / n * 100),
        "avg_net": float(net.mean()),
        "total_net": float(net.sum()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "payoff": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else 0.0,
        "max_dd": float((cum - peak).min()),
    }


def bootstrap_ci(values, n_boot=2000, seed=0, lo=5, hi=95):
    """Bootstrap interval for the MEAN net P&L per trade. Wide interval straddling 0 =
    can't tell the edge from luck."""
    values = np.asarray(values, float)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return (float(np.percentile(means, lo)), float(np.percentile(means, hi)))
