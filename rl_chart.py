"""
rl_chart - live chart that switches with the market regime
==========================================================
Regime = next_ver_engine's TREND SCORE (0-100) on the last COMPLETED bar:
    score >= 60  -> TREND      -> EMA chart   (close, EMA9 / EMA20 / EMA50, trend-score panel)
    score  < 35  -> RANGE      -> mean-reversion chart (close, EMA20 target, +/-2 std bands, RSI panel)
    35 .. 60     -> UNCERTAIN  -> mean-reversion chart, labelled UNCERTAIN
    (first 3 bars of the day have no score yet -> UNCERTAIN)
The regime only decides which picture you see. It does not change what the agent does.

Markers: filled triangles = RL agent entries, hollow = fixed EMA control, x = exits,
dashed lines = open positions (entry) and their stops. The last bar is drawn dotted when it is
still forming.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import next_ver_engine as eng

BARS_SHOWN = 80


def chart_kind(regime):
    return "trend" if regime == "TREND" else "mean_reversion"


def _trade_marks(path, index):
    if not os.path.isfile(path):
        return pd.DataFrame()
    t = pd.read_csv(path)
    if t.empty:
        return t
    for c in ("entry_time", "exit_time"):
        t[c + "_x"] = index.get_indexer(pd.to_datetime(t[c], utc=True).dt.tz_convert(index.tz))
    return t


def make_chart(df, state, save_path, interval_label="15 min", trades_path="rl_trades.csv",
               control_path="rl_control_trades.csv", forming_last=True, bars=BARS_SHOWN,
               regime_df=None, bar_label="15-min"):
    """df = RL feature frame (rl_core.add_rl_features or rl_mtf.add_mtf_features).
    regime_df = optional frame with trend_score / regime columns aligned to df (the 5-minute
    trader passes the regime computed on 15-minute bars). Returns the chart kind used."""
    reg = regime_df if regime_df is not None else \
        eng.add_regime_features(df[["open", "high", "low", "close"]].copy())
    ref = len(df) - 2 if (forming_last and len(df) >= 2) else len(df) - 1
    regime, score = str(reg["regime"].iloc[ref]), reg["trend_score"].iloc[ref]
    kind = chart_kind(regime)
    d = df.iloc[-bars:]
    sc = reg["trend_score"].iloc[-bars:]
    n = len(d)
    x = np.arange(n)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(x, d["close"].values, color="black", lw=1.1, label="Close")
    if kind == "trend":
        ax.plot(x, d["ema_fast"].values, color="tab:blue", lw=1.0, label="EMA9")
        ax.plot(x, d["ema_mid"].values, color="tab:orange", lw=1.0, label="EMA20")
        ax.plot(x, d["ema_slow"].values, color="tab:purple", lw=1.2, label="EMA50")
        up = (d["ema_fast"] > d["ema_slow"]).values
        ax.fill_between(x, d["ema_fast"].values, d["ema_slow"].values, where=up, color="green", alpha=0.12)
        ax.fill_between(x, d["ema_fast"].values, d["ema_slow"].values, where=~up, color="red", alpha=0.12)
        direction = "UP" if d["ema_fast"].iloc[ref - (len(df) - n)] > d["ema_slow"].iloc[ref - (len(df) - n)] else "DOWN"
        title = f"TREND ({direction}) - EMA chart"
        ax2.plot(x, sc.values, color="tab:red", lw=1.1)
        ax2.axhspan(eng.TREND_ABOVE, 100, color="red", alpha=0.08)
        ax2.axhspan(0, eng.LABEL_RANGE_BELOW, color="green", alpha=0.08)
        ax2.axhline(eng.TREND_ABOVE, color="red", ls="--", lw=0.7)
        ax2.axhline(eng.LABEL_RANGE_BELOW, color="green", ls="--", lw=0.7)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("trend score")
    else:
        ax.plot(x, d["ema_mid"].values, color="gray", lw=1.0, label="EMA20 (target)")
        ax.plot(x, d["bb_up"].values, color="red", lw=0.9, ls="--", label="Upper band")
        ax.plot(x, d["bb_lo"].values, color="green", lw=0.9, ls="--", label="Lower band")
        ax.fill_between(x, d["bb_lo"].values, d["bb_up"].values, color="gray", alpha=0.07)
        title = f"{regime} - mean-reversion chart"
        ax2.plot(x, d["rsi_w"].values, color="tab:purple", lw=1.1)
        ax2.axhline(70, color="red", ls="--", lw=0.7)
        ax2.axhline(30, color="green", ls="--", lw=0.7)
        ax2.axhspan(70, 100, color="red", alpha=0.07)
        ax2.axhspan(0, 30, color="green", alpha=0.07)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("RSI (Wilder)")

    # trade markers (agent filled, control hollow) + open positions
    for path, label, filled in ((trades_path, "agent", True), (control_path, "control", False)):
        t = _trade_marks(path, d.index)
        if t.empty:
            continue
        for _, r in t.iterrows():
            ex, xx = r["entry_time_x"], r["exit_time_x"]
            col = "green" if r["side"] == "BUY" else "red"
            if ex >= 0:
                ax.scatter(ex, r["entry_price"], marker="^" if r["side"] == "BUY" else "v", s=110,
                           facecolors=col if filled else "none", edgecolors=col, zorder=6)
            if xx >= 0:
                ax.scatter(xx, r["exit_price"], marker="x", s=60, color=col, zorder=6)
    lines = []
    if state:
        for name, short, ls_ in (("rl_agent", "agent", "-"), ("ema_control", "control", ":")):
            p = state["accounts"].get(name, {}).get("position")
            if p:
                ax.axhline(p["entry_price"], color="blue", ls=ls_, lw=0.9)
                ax.axhline(p["stop_price"], color="darkred", ls=ls_, lw=0.9)
                lines.append(f"{short}: {p['side']} @{p['entry_price']:.0f} stop {p['stop_price']:.0f}")
            else:
                lines.append(f"{short}: flat")

    z, rsi_v = d["z_mid"].iloc[ref - (len(df) - n)], d["rsi_w"].iloc[ref - (len(df) - n)]
    sc_txt = f"{score:.0f}/100" if pd.notna(score) else "warming up"
    info = (f"regime {regime} (trend score {sc_txt}) | stretch {z:+.1f} ATR from EMA20 | RSI {rsi_v:.0f}"
            + ("\n" + " | ".join(lines) if lines else ""))
    ax.text(0.01, 0.98, info, transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85))
    if forming_last:
        for a in (ax, ax2):
            a.axvline(n - 1, color="gray", ls=":", lw=0.8)
        ax.text(n - 1, ax.get_ylim()[0], " forming", fontsize=8, color="gray", va="bottom")

    ticks = np.linspace(0, n - 1, min(9, n), dtype=int)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([d.index[i].strftime("%d-%b %H:%M") for i in ticks], rotation=45, ha="right")
    ax.set_title(f"NIFTY {bar_label} - {title} - refreshed {pd.Timestamp.now().strftime('%H:%M:%S')} "
                 f"(every {interval_label})")
    ax.legend(loc="lower left", fontsize=8, ncol=4)
    ax.grid(alpha=0.3)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    return kind


def write_viewer_html(png_path, html_path, refresh_seconds=60):
    """A tiny page that reloads the PNG so you can leave it open in a browser tab."""
    name = os.path.basename(png_path)
    with open(html_path, "w") as f:
        f.write(f'<html><head><meta http-equiv="refresh" content="{refresh_seconds}"></head>'
                f'<body style="margin:0;background:#fff"><img src="{name}" style="width:100%"></body></html>')
