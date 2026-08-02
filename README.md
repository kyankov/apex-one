# APEX One — infrastructure modules

A desktop research station for crypto perpetual futures: data ingestion, indicators,
a calibrated machine-learning ensemble, walk-forward backtesting, and live execution
against an exchange API. About **38,000 lines of Python across 24 modules**, running
24/7 on an Ubuntu server under cron and a watchdog.

**This repository is a selected sample — roughly 7,400 lines of the infrastructure
layer.** The signal engine, the ML ensemble and the execution path stay private.
What is here is the plumbing everything else stands on, and it is the part I am
happy to be judged by.

> The most valuable result of this project was not a profitable strategy. It was
> discovering that the edge I believed I had did not survive honest validation —
> see [What I learned](#what-i-learned).

---

## What is in this repository

| Module | Lines | What it does |
|---|---:|---|
| `apex_database.py` | 2228 | SQLite journal — schema, migrations, trade and prediction ledgers, integrity constraints |
| `apex_data.py` | 2026 | Market data ingestion over REST, Parquet caching with freshness guards, gap detection |
| `apex_indicators.py` | 1280 | Technical indicators — moving averages, oscillators, volatility, confluence scoring |
| `apex_backtest.py` | 810 | Walk-forward backtest engine with slippage and fee modelling |
| `apex_websocket.py` | 426 | Live feed with reconnect and heartbeat handling |
| `apex_storage.py` | 269 | State persistence that survives process death |
| `apex_cost_tracker.py` | 207 | API cost accounting |
| `apex_i18n.py` | 95 | Translation layer — the app ships in 4 languages |
| `apex_helpers.py` | 95 | Shared utilities |

Not included: the ensemble (XGBoost / LightGBM / CatBoost with Venn-ABERS and
Bayesian calibration), the hidden-Markov regime model, feature construction,
triple-barrier labelling, order execution and the GUI.

## The full system, for context

| Layer | What it does |
|---|---|
| Data | REST + WebSocket ingestion, Parquet cache, SQLite journal |
| Indicators | Technical indicators, support/resistance, CVD divergence, liquidity zones |
| Machine learning | Three-model gradient-boosting ensemble, probability calibration, regime gating, SHAP explanations |
| Execution | Order placement, position monitoring, trailing stops, orphan recovery |
| Validation | Walk-forward, purged cross-validation, deflated Sharpe ratio |
| Interface | CustomTkinter GUI in 4 languages, Telegram alerts |
| Production | cron, watchdog, log rotation, nightly backups, external dead-man's switch |

## What I learned

An honest list, because a portfolio that only shows successes teaches nothing.

1. **My first backtests were wrong, and they looked excellent.** Predictions logged
   every 5 minutes against a 15-minute horizon produced overlapping windows and
   inflated the sample count threefold. Building the validation framework is what
   revealed it.

2. **Costs decide more than models do.** A 15-minute move on this asset averages
   0.159%; a taker round-trip costs 0.12%. No model closes that gap. Switching
   execution from taker to maker was worth more than every modelling improvement
   of the previous four months, combined.

3. **Position geometry can kill a strategy independently of its signal.** A −5% ROI
   loss cap at 10× leverage equals a 0.5% price move — about 0.16 of a daily ATR,
   which is inside normal noise. Under that geometry even a random strategy loses
   money. The stop was tighter than the market's breathing.

4. **One asset with 26 events a year cannot reach significance in a human lifetime.**
   After correcting for 150+ configurations tried, the required sample was 376 trades
   — about 11 years. Replicating the same frozen rule across eight assets took a day
   and moved the deflated Sharpe ratio from 0.22 to 0.84.

5. **Paper trading must simulate the live world exactly.** Mine enforced a loss cap
   that the live trader did not have. Every paper result for a month was therefore
   measured against a world that would never exist.

6. **A screen without de-duplication can invert a result.** One signal looked like
   +1.59% expected value until clustered entries were collapsed; the same rule then
   measured −4.38%. Same data, opposite sign.

## Notes

- Trained models, the trade journal, live configuration and research data are
  deliberately excluded and were never committed.
- Nothing here is financial advice or a recommendation to trade.

## Licence

**Copyright © 2026 Kostadin Yankov. All rights reserved.**

This source is published for review as a work sample. It is not open source.
No permission is granted to use, copy, modify, distribute or create derivative
works from it. See [LICENCE](LICENCE).

---

Built while retraining from commercial driving into software development —
written between shifts, first in a truck cab, later at a desk in Plovdiv.
