# next_ver RL layer

Files (put next to next_ver_engine.py, mean_reversion_live.py, next_ver_backtest.py):
rl_core.py, rl_backtest.py, rl_paper_trader.py, rl_selftest.py

Run order:
  python rl_selftest.py          # wiring check, synthetic data, no internet
  python rl_backtest.py          # walk-forward score + trains rl_model.npz (add --offline to use the cache only)
  python rl_paper_trader.py      # live paper run (agent vs fixed EMA control); --report for results

What changed vs next_ver
- All MAs are EMAs: target/mean = EMA20, bands = EMA20 +/- 2 std, trend = EMA9 vs EMA50, Wilder RSI.
- Fixed RSI/band trigger replaced by a learned policy: enter/wait when flat, hold/exit when in a trade.
  Side is always the mean-reversion side (BUY below EMA20, SELL above), never trend-chasing.
- Reward = net P&L after slippage and costs (sums exactly to the engine's net Rs per trade).
- Hard stop, EMA20 target, 15:00 square-off, time stop and no-overnight stay as rules; the agent can only exit earlier.
- Batch RL: every stretched bar and every holding bar is replayed exactly (no market impact for 1 lot), fitted-Q
  iteration with ridge, side-mirrored features, ensemble over bootstrapped days; acts only when the ensemble agrees.
- Learning from mistakes: its own losing trades are replayed with 3x weight each training round; live losses are
  logged to rl_mistakes.csv with a lesson and fed into the next retrain (every 5 completed days, market closed).
- Gates: held-out walk-forward, vs old rules, vs fixed EMA rule, vs random entries; a model that never trades cannot pass.

Live chart (rl_chart.py, drawn by rl_paper_trader.py)
- rl_live_chart.png is redrawn every CHART_EVERY_MINUTES (15). Open rl_live_chart.html in a browser tab; it reloads itself.
- Regime = trend score on the last completed bar. >= 60 TREND -> EMA9/20/50 chart. < 35 RANGE -> EMA20 + bands + RSI chart.
  35-60 UNCERTAIN -> mean-reversion chart, labelled. The regime picks the picture only; the agent does not use it.
- Set CHART_EVERY_MINUTES = 5 for faster redraws. The agent still decides on completed 15-min bars.

5-minute execution (15-min context, 5-min trading)
New files: rl_mtf.py, rl5_backtest.py, rl5_paper_trader.py. Changed: rl_core.py, rl_chart.py, rl_backtest.py, rl_selftest.py.
Run order:
  python rl_selftest.py       # includes the 5-min tests (synthetic)
  python rl5_backtest.py      # downloads ~60d of 5-min bars into nsei_5m_cache.csv, walk-forward score, trains rl5_model.npz
  python rl5_paper_trader.py  # live paper run, 5-min decisions; open rl5_live_chart.html
  python rl5_paper_trader.py --report
- Only 5-minute data is downloaded; 15-minute candles are built from it. Each 5-min decision sees the last COMPLETED 15-min candle
  (EMAs, bands, ATR, RSI, trend, regime score) plus the live 5-min candle (stretch from the 15m EMA20, 5-min momentum, timing).
- Stops, the EMA20 target and the agent's exit are checked on every 5-min bar. Hold limit = 48 five-minute bars (4h).
- Yahoo gives ~60 days of 5-min data, so history is shorter than the 15-min set; the cache grows the longer you run it.
- The old 15-minute scripts (rl_paper_trader.py etc.) are unchanged and can run side by side (separate files).
