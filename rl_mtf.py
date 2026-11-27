"""
rl_mtf - "15-minute candles give the context, 5-minute candles do the trading"
==============================================================================
The 5-minute bars are the ONLY data downloaded. 15-minute candles are built from them, so both
views always agree. Every 5-minute decision row looks like this:

  CONTEXT (from the last COMPLETED 15-minute candle - never a half-built one)
      EMA9 / EMA20 / EMA50, EMA20 +/- 2 std bands, ATR, RSI(14), EMA trend and slopes, day trend
      ratio, band width, overnight gap, and the regime trend score.
  LIVE (from the 5-minute candle that just closed)
      stretch = (5m close - 15m EMA20) / 15m ATR, position inside the 15m bands, distance from
      the day's open, 5m candle body and range, last-15-minutes move (3 bars), 5m RSI,
      time of day, and how old the 15m context is (0, 1 or 2 five-minute bars).

Timing: a 5-minute bar starting at s is complete at s+5. The newest 15-minute candle that is
complete by then starts at s-10, so the context is looked up at s-10 (backward fill). Features on
a prefix of the data equal features on the full data (tested in rl_selftest.py).

The decision loop, rewards, fills, stop / EMA20-target / 15:00 square-off exits and costs are the
SAME code as the 15-minute agent (rl_core); only the clock changes: the hold limit is 48 five-minute
bars (4 hours) instead of 16 fifteen-minute bars, and warm-up is 180 five-minute bars.
"""
import numpy as np
import pandas as pd

import next_ver_engine as eng
import rl_core as rl

MTF_DIR = rl.DIR_COLS + ["m_ret3", "m_rsi5"]
MTF_ND = rl.ND_COLS + ["phase"]
MAX_HOLD_5M = 48
WARMUP_5M = 180
CTX_COLS = ["ema_fast", "ema_mid", "ema_slow", "bb_up", "bb_lo", "atr", "rsi_w", "rsi_c", "d_rsi",
            "trend", "slope_s", "slope_m", "ret4", "gap", "dtr", "width", "trend_score"]


def resample_15m(df5):
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df5.columns:
        agg["volume"] = "sum"
    return df5.resample("15min").agg(agg).dropna(subset=["close"])


def add_mtf_features(df5):
    """Returns the 5-minute frame with context + live features (same column names the rest of
    the code expects), plus `regime` (from 15-minute bars) for the chart."""
    d15 = rl.add_rl_features(resample_15m(df5))
    reg = eng.add_regime_features(d15[["open", "high", "low", "close"]].copy())
    d15["trend_score"], d15["regime"] = reg["trend_score"], reg["regime"]
    keys = df5.index - pd.Timedelta(minutes=10)
    ctx = d15[CTX_COLS + ["regime"]].reindex(keys, method="ffill")
    ctx.index = df5.index

    df = df5.copy()
    for c in CTX_COLS + ["regime"]:
        df[c] = ctx[c]
    o, h, l, c5 = df["open"], df["high"], df["low"], df["close"]
    atr = df["atr"]
    clip = lambda s, k=6.0: s.clip(-k, k)
    day = pd.Series(df.index.date, index=df.index)
    day_open = o.where(day.ne(day.shift())).ffill()
    mins = pd.Series(df.index.hour * 60 + df.index.minute, index=df.index) - (9 * 60 + 15)
    d = c5.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi5 = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    rsi5 = rsi5.where(~((al == 0) & (ag > 0)), 100.0)

    df["z_mid"] = clip((c5 - df["ema_mid"]) / atr)
    df["pctb"] = ((c5 - df["bb_lo"]) / (df["bb_up"] - df["bb_lo"]) - 0.5).clip(-1.5, 1.5)
    df["disp"] = clip((c5 - day_open) / atr, 8.0)
    df["body"] = clip((c5 - o) / atr)
    df["rng"] = ((h - l) / atr).clip(0, 10)
    df["tod"] = (mins / 375.0).clip(0, 1)
    df["m_ret3"] = clip((c5 - c5.shift(3)) / atr)
    df["m_rsi5"] = (rsi5 - 50) / 50
    age = pd.Series(df.index.minute % 15, index=df.index).map({10: 0, 0: 1, 5: 2})
    df["phase"] = age.astype(float) / 2.0
    df["day_trend_ratio"] = df["dtr"]
    return df


def make_bars(df):
    return rl.RLBars(df, dir_cols=MTF_DIR, nd_cols=MTF_ND, max_hold=MAX_HOLD_5M, warmup=WARMUP_5M)


def regime_frame(df):
    return df[["trend_score", "regime"]].copy()


def completed_days(A, last_bar_time):
    """Days whose final bar (15:25 start for 5-minute data) is present and that have usable bars."""
    full = {A.dates[i] for i in range(len(A.idx)) if A.times[i] >= last_bar_time}
    usable = {A.dates[i] for i in range(len(A.idx)) if A.valid[i]}
    return sorted(full & usable)
