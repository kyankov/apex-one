# TICKDECK (formerly APEX One) — infrastructure modules

> **Curated sample, not the full system.** TICKDECK trades live capital, so the signal engine,
> the models and the execution path stay private. This repository was published in one go as a
> snapshot of the infrastructure layer — that is why its commit history is short.

TICKDECK is a real-time market-data platform I have been building since mid-2025. It runs
24/7 on an Ubuntu server with real capital, tracking **46 assets** on Hyperliquid — crypto, gold, silver, oil, stock indices and equities —
through **20+ independent signal paths**, with risk controls, monitoring that reconciles the
server against the exchange, and a separate web console for invited users
([tickdeck.xyz](https://tickdeck.xyz)).

## How a decision is made

```mermaid
flowchart LR
    A["Market data<br/>REST + WebSocket<br/>candles, order book, funding"] --> B["Features<br/>+ causal forecasts"]
    B --> C{"20+ independent paths<br/>trend · volume · structure · liquidity"}
    C -->|signal| D["Second opinion<br/>LightGBM + local LLM<br/>can advise or block, never open"]
    D --> E{"Risk gate<br/>daily loss limit · cool-down<br/>trading hours"}
    E -->|pass| F["Exchange<br/>order + stop + target<br/>placed on the exchange"]
    E -->|block| X["Logged with the reason"]
    F --> G[("Journal<br/>reconciled with the exchange")]
    G --> H["Console + Telegram<br/>morning report"]
    W["Watchdog 1 min<br/>on-call check 5 min"] -. "alerts on any mismatch" .-> G
```

This repository is a frozen snapshot from August 2026, when the project was still called
APEX One and traded a single crypto asset.

**This repository is a selected sample of the infrastructure layer.** The signal engine, the ML ensemble and the execution path stay private.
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

## Where it went next (V4 → TICKDECK, Aug–Dec 2026)

| Area | What changed |
|---|---|
| Market | Moved to Hyperliquid; 10 crypto assets at launch, now 46 assets across crypto, commodities, indices and equities — with exchange trading hours and positions closed before the weekend for the traditional markets |
| Decisions | 20+ independent “paths” (trend, volume, market structure, liquidity), each with its own measured track record; a fine-tuned local LLM (Qwen 8B) acts as an independent second judge that can only advise or block |
| Truth | A new journal that reconciles every trade against the exchange as the single source of truth |
| Operations | systemd services, a one-minute watchdog and an independent five-minute “on-call” check that alerts on any mismatch; morning report, Telegram bot, mobile console |
| Product | An invited-user console: data leaves the server only through an allow-list of fields, Ed25519-signed, behind Cloudflare Access and a strict CSP; wallet login; Bulgarian and English |
| Process | Built in tandem with AI agents (Claude Code), with weekly code reviews by seven specialised review agents |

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

7. **Check what your database actually contains.** In May 2026 an audit showed that
   326 of the 328 recorded trades were backtest replays, not live trades — every
   statistic from the previous five sprints rested on two real data points. I rebuilt
   validation from scratch and adopted one rule: nothing goes live without being measured.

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
