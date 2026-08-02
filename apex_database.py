"""apex_database.py — SQLite слой за APEX One V3.0 (търговски дневник).

Този модул е thread-safe wrapper над SQLite, в който се записват:

1. **trades** — пълна история на затворени сделки (entry/exit, PnL, ROI,
   drawdown, режим, символ, partial close).
2. **predictions** — всяка ML прогноза (1H, 4H, 15M отделно tracked) с
   verification колонна за live accuracy анализ.
3. **signal_events** — всяко signal evaluation събитие (включително
   блокираните): какъв филтър ги е блокирал, ADX/vol_ratio в момента,
   Pure 15M conf / macro_trend / mpi_score.
4. **backtest_cache** — JSON snapshot на последно завършен бектест (за
   „skip if fresh" логиката в UI).
5. **clv_log** — Closing Line Value tracker (sports betting analog).
   Sub-50 сделки дават статистическа значимост за signal quality.
6. **pending_orders** — V3.0.28 Търговски Пулт (Stop/Limit/OCO trigger
   orders).

ВАЖНО за поддръжката:

- **Sacred** — всички SQL колонни имена. Преименуването изисква
  миграционен скрипт (виж `check_and_update_schema` за pattern-а).
- Schema migrations използват `try / except sqlite3.OperationalError`
  на test SELECT — добавя колоната ако SELECT-ът фейлне. Idempotent,
  безопасно за многократен startup.
- BG_TZ е `Europe/Sofia` — всички локални timestamps са в българско
  време; epoch timestamps (`_time.time()`) остават UTC.
- `_lock` пази целия I/O — `check_same_thread=False` позволява multi-thread
  достъп, но всички execute()-вания минават през lock-а.
- `_cur()` връща винаги нов cursor — НЕ споделяй cursor между нишки.

Зависимости:
    json, sqlite3, time, threading, datetime, zoneinfo (стандартни);
    apex_config (logger, ACTIVE_SYMBOL).
"""

import json
import sqlite3
import time as _time
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

# Базова времева зона за човешки-четими timestamps в БД (logs, UI).
# Epoch timestamps (REAL колонна) остават UTC.
BG_TZ = ZoneInfo("Europe/Sofia")

import apex_config as _cfg
from apex_config import logger


class DatabaseHandler:
    """Thread-safe wrapper над SQLite дневника на APEX One.

    Цялостен достъп е сериализиран през `self._lock` — позволяваме
    `check_same_thread=False` за multi-thread употреба, но никаква друга
    нишка не може да execute-не докато текущата държи lock-а.

    Schema е versioned чрез `check_and_update_schema()` — нови колони се
    добавят при стартиране, ако `SELECT col` фейлне. Идемпотентно.

    Attributes:
        conn: sqlite3.Connection (споделена между нишки).
        _lock: threading.Lock за сериализация на изпълнението.
    """

    def __init__(self, db_name="apex_one_trading_journal.db"):
        self._lock = threading.Lock()
        # check_same_thread=False — multi-thread достъп; защитата идва от _lock.
        self.conn = sqlite3.connect(db_name, check_same_thread=False)
        self._db_path = db_name
        # V3.0.35: Foreign keys активирани за CASCADE на trade_fills/trade_events.
        self.conn.execute("PRAGMA foreign_keys = ON;")
        # Стъпка 1 (2026-05-29): WAL позволява concurrent readers по време на
        # write (UI чете докато brain пише); busy_timeout дава 30s грация вместо
        # мигновен "database is locked"; synchronous=NORMAL е безопасен под WAL.
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA busy_timeout=30000;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.create_table()
        self.check_and_update_schema()
        # V3.0.35 (2026-05-23) — Auto-trigger на V1→V2 schema migration.
        # Idempotent: пропуска ако schema_version >= 2.
        self._run_v2_migration_if_needed()
        # CHG-001 (2026-05-29) — Mode-филтрирани view-та за дашборд/анализ.
        # Idempotent: CREATE VIEW IF NOT EXISTS. Безопасно за writes в trades_v2.
        self._create_views()

    def _cur(self):
        """Връща fresh SQLite cursor — никога не споделяй между нишки."""
        return self.conn.cursor()

    def create_table(self):
        """Създава всички таблици при стартиране (idempotent CREATE IF NOT EXISTS).

        ВАЖНО: имената на колоните тук са замразени. Промяна изисква
        миграция в `check_and_update_schema` + бекъп на съществуващи бази.

        CHG-001 (2026-05-29): Премахнат `CREATE TABLE trades` (V1 наследство).
        След V1→V2 миграцията `trades_v2` е истинският източник; старата
        празна `trades` таблица връщаше при всеки старт и създаваше шум.
        За изоставени бази (schema_version<2) `_run_v2_migration_if_needed`
        ще пресъздаде нужната V1 таблица временно.
        """
        with self._lock:
            cur = self._cur()
            # CHG-001: V1 `trades` table не се пресъздава тук — drop се прави
            # от мигратора `migrate_chg001_read_filter_2026-05-29.py`. На стари
            # бази (schema_version<2) `_run_v2_migration_if_needed` ще намери
            # `trades_v1_archive` или ще пропусне миграцията.
            cur.execute("""
                CREATE TABLE IF NOT EXISTS predictions
                (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp        REAL,
                    signal           TEXT,
                    price            REAL,
                    confidence       REAL,
                    p_up             REAL,
                    p_down           REAL,
                    predicted_move   REAL DEFAULT 0.0,
                    passed_filters   INTEGER DEFAULT 0,
                    symbol           TEXT,
                    verified         INTEGER DEFAULT 0,
                    outcome          TEXT,
                    direction_correct INTEGER,
                    actual_move_pct  REAL,
                    price_1h         REAL,
                    price_4h         REAL,
                    max_favorable    REAL,
                    max_adverse      REAL,
                    direction_correct_4h INTEGER,
                    actual_move_4h   REAL,
                    outcome_4h       TEXT
                )
            """)
            # V7.0: Signal events log — tracks every crossover & why it was blocked
            cur.execute("""
                CREATE TABLE IF NOT EXISTS signal_events
                (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp   REAL,
                    symbol      TEXT,
                    direction   TEXT,
                    price       REAL,
                    blocked_by  TEXT,
                    traded      INTEGER DEFAULT 0,
                    adx         REAL,
                    vol_ratio   REAL,
                    trend_4h    TEXT,
                    trend_daily TEXT
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS backtest_cache
                (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_timestamp   REAL,
                    model_mtime     REAL,
                    stats_json      TEXT,
                    total_trades    INTEGER,
                    total_pnl       REAL,
                    final_balance   REAL,
                    savings         REAL DEFAULT 0.0,
                    savings_count   INTEGER DEFAULT 0
                )
            """)
            # V3.0.22 — CLV Logger (Closing Line Value, sports-betting analog).
            # Measures whether price drifted in trade direction 30 min after entry.
            # CLV is a low-variance proxy for signal quality: ~50 trades give
            # statistical significance vs ~500 needed for raw P&L.
            cur.execute("""
                CREATE TABLE IF NOT EXISTS clv_log
                (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_ts          REAL,
                    symbol            TEXT,
                    direction         TEXT,
                    entry_price       REAL,
                    atr_at_entry      REAL,
                    mode              TEXT DEFAULT 'PAPER',
                    mid_price_t30m    REAL DEFAULT NULL,
                    clv_atr_units     REAL DEFAULT NULL,
                    recorded_at       REAL DEFAULT NULL,
                    signal_price      REAL DEFAULT NULL,
                    signal_ts         REAL DEFAULT NULL
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS pending_orders
                (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at      TEXT,
                    order_type      TEXT,
                    side            TEXT,
                    symbol          TEXT DEFAULT 'XRP/USDT',
                    trigger_price   REAL,
                    trigger_price_2 REAL DEFAULT NULL,
                    margin_pct      REAL,
                    leverage        REAL,
                    sl_price        REAL,
                    tp_price        REAL,
                    valid_until     TEXT DEFAULT NULL,
                    status          TEXT DEFAULT 'PENDING',
                    executed_at     TEXT DEFAULT NULL,
                    executed_price  REAL DEFAULT NULL,
                    trade_id        INTEGER DEFAULT NULL,
                    note            TEXT DEFAULT NULL,
                    mode            TEXT DEFAULT 'PAPER'
                )
            """)
            # V3.0.36 (2026-05-23): APEX One VIP subscriptions table
            # Tracks: pending payments, active VIP subs, expired records.
            # Used by apex_subscriptions.SubscriptionManager.
            cur.execute("""
                CREATE TABLE IF NOT EXISTS subscriptions
                (
                    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
                    telegram_user_id         INTEGER NOT NULL UNIQUE,
                    telegram_username        TEXT,
                    first_name               TEXT,
                    last_seen_at             REAL,

                    -- Latest payment
                    payment_tx_hash          TEXT,
                    payment_amount_usdc      REAL,
                    payment_received_at      REAL,
                    payment_verified         INTEGER DEFAULT 0,

                    -- Subscription period
                    subscription_start       REAL,
                    subscription_end         REAL,
                    status                   TEXT DEFAULT 'pending'
                                              CHECK (status IN ('pending','active','expired','cancelled')),

                    -- Channel membership
                    invite_link_sent         TEXT,
                    invite_link_used         INTEGER DEFAULT 0,

                    -- Reminder tracking (за idempotency)
                    last_reminder_day        INTEGER DEFAULT 999,

                    -- Audit
                    notes                    TEXT,
                    created_at               REAL DEFAULT (strftime('%s','now')),
                    updated_at               REAL DEFAULT (strftime('%s','now'))
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_subs_status ON subscriptions(status)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_subs_end ON subscriptions(subscription_end)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_subs_user ON subscriptions(telegram_user_id)")
            self.conn.commit()

    def check_and_update_schema(self):
        """Schema migration — добавя колони липсващи в стари бази.

        Pattern: `SELECT col FROM table LIMIT 1` в try/except. При
        `sqlite3.OperationalError` означава, че колоната липсва — ALTER
        TABLE я добавя. Idempotent — на следващ старт SELECT-ът ще успее
        и ALTER ще се пропусне.

        Edge case: ако базата вече е била migrate-вана с грешна стойност,
        тази миграция НЯМА да го поправи — изисква се ръчно UPDATE.
        """
        with self._lock:
            cur = self._cur()
            # CHG-001 (2026-05-29): След drop-а на V1 `trades` таблицата по-долу
            # ALTER TABLE-овете не са приложими. Skip-ваме ги ако `trades` не
            # съществува (DB е вече V2+).
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='trades'"
            )
            v1_trades_exists = cur.fetchone() is not None

            if v1_trades_exists:
                try:
                    cur.execute("SELECT mode FROM trades LIMIT 1")
                except sqlite3.OperationalError:
                    cur.execute("ALTER TABLE trades ADD COLUMN mode TEXT DEFAULT 'PAPER'")
                    self.conn.commit()

                try:
                    cur.execute("SELECT roi FROM trades LIMIT 1")
                except sqlite3.OperationalError:
                    logger.info("SQL: Adding ROI, Drawdown and Regime columns...")
                    cur.execute("ALTER TABLE trades ADD COLUMN drawdown REAL DEFAULT 0.0")
                    cur.execute("ALTER TABLE trades ADD COLUMN roi REAL DEFAULT 0.0")
                    cur.execute("ALTER TABLE trades ADD COLUMN regime TEXT DEFAULT '---'")
                    self.conn.commit()

                # V2.0: Add symbol column
                try:
                    cur.execute("SELECT symbol FROM trades LIMIT 1")
                except sqlite3.OperationalError:
                    logger.info("SQL: Adding symbol column...")
                    cur.execute("ALTER TABLE trades ADD COLUMN symbol TEXT DEFAULT 'XRP/USDT'")
                    self.conn.commit()

                # V3.0: Add partial_pnl column (for partial close tracking)
                try:
                    cur.execute("SELECT partial_pnl FROM trades LIMIT 1")
                except sqlite3.OperationalError:
                    logger.info("SQL: Adding partial_pnl column to trades...")
                    cur.execute("ALTER TABLE trades ADD COLUMN partial_pnl REAL DEFAULT 0")
                    self.conn.commit()

            # V4.2.1: Add 4h verification columns to predictions
            # (predictions table все още съществува — не е драстично преструктурирана)
            try:
                cur.execute("SELECT direction_correct_4h FROM predictions LIMIT 1")
            except sqlite3.OperationalError:
                logger.info("SQL: Adding 4h verification columns to predictions...")
                cur.execute("ALTER TABLE predictions ADD COLUMN direction_correct_4h INTEGER")
                cur.execute("ALTER TABLE predictions ADD COLUMN actual_move_4h REAL")
                cur.execute("ALTER TABLE predictions ADD COLUMN outcome_4h TEXT")
                self.conn.commit()

            # V2.0.1 legacy purge (само ако _migrations има стария purged flag
            # и V1 trades още съществува — иначе няма смисъл)
            if v1_trades_exists:
                try:
                    cur.execute("SELECT purged FROM _migrations LIMIT 1")
                except sqlite3.OperationalError:
                    cur.execute("CREATE TABLE IF NOT EXISTS _migrations (purged INTEGER DEFAULT 0)")
                    cur.execute("INSERT INTO _migrations (purged) VALUES (0)")
                    self.conn.commit()

                try:
                    cur.execute("SELECT purged FROM _migrations LIMIT 1")
                    row = cur.fetchone()
                    if row and row[0] == 0:
                        count = cur.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
                        if count > 0:
                            logger.info(f"SQL: Purging {count} old trades with unreliable symbol data...")
                            cur.execute("DELETE FROM trades")
                            cur.execute("UPDATE _migrations SET purged = 1")
                            self.conn.commit()
                            logger.info("SQL: Old trades purged. Fresh start with correct symbol tracking.")
                        else:
                            cur.execute("UPDATE _migrations SET purged = 1")
                            self.conn.commit()
                except sqlite3.OperationalError:
                    # _migrations.purged колоната липсва — DB е по-нова, skip
                    pass

            # V3.0.22 — CLV log table for existing DBs that pre-date the change
            try:
                cur.execute("SELECT id FROM clv_log LIMIT 1")
            except sqlite3.OperationalError:
                logger.info("SQL: Creating clv_log table for existing DB...")
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS clv_log
                    (
                        id                INTEGER PRIMARY KEY AUTOINCREMENT,
                        entry_ts          REAL,
                        symbol            TEXT,
                        direction         TEXT,
                        entry_price       REAL,
                        atr_at_entry      REAL,
                        mode              TEXT DEFAULT 'PAPER',
                        mid_price_t30m    REAL DEFAULT NULL,
                        clv_atr_units     REAL DEFAULT NULL,
                        recorded_at       REAL DEFAULT NULL,
                        signal_price      REAL DEFAULT NULL,
                        signal_ts         REAL DEFAULT NULL
                    )
                """)
            # V3.0.42 — CLV instrumentation: signal_price + signal_ts за измерване
            # на signal→entry slippage (forensics 2026-05-31 показа че липсват).
            # ALTER за DB-та които имат clv_log но pre-V3.0.42 (нашия production случай).
            for _clv_col in ("signal_price", "signal_ts"):
                try:
                    cur.execute(f"ALTER TABLE clv_log ADD COLUMN {_clv_col} REAL DEFAULT NULL")
                    logger.info(f"SQL: clv_log ALTER ADD {_clv_col} (V3.0.42 instrumentation)")
                except sqlite3.OperationalError:
                    pass  # колоната вече съществува — idempotent
                self.conn.commit()

        # V3.0.22 (2026-05-09) — 15M direction tracking columns (idempotent)
        self._ensure_15m_columns()
        # V3.0.25 (2026-05-10) — signal_events: 15M conf + macro + MPI columns
        self._ensure_signal_events_columns()
        # V3.0.72 (2026-07-02) — trades_v2: entry_path + signal_snapshot_json (D0)
        self._ensure_trades_v2_d0_columns()

    def _ensure_trades_v2_d0_columns(self):
        """V3.0.72 (2026-07-02, D0 инструментиране): entry_path + signal_snapshot_json.

        Одитът от 2 юли показа, че в −141.53 XRP LIVE загуба PATH 1/2, ръчните
        и pending входовете са неразличими (PATH 4/5 личат само по regime
        префикс-хак). Без attribution по път kill решенията са слепи.
        Idempotent — безопасно при всеки startup. Стари редове остават NULL.
        Columns:
          - entry_path TEXT           : 'PATH1'..'PATH5' / 'MANUAL' / 'PENDING' (NULL = преди V3.0.72 или adopted)
          - signal_snapshot_json TEXT : immutable audit snapshot на сигналния контекст при вход
        """
        with self._lock:
            cur = self._cur()
            try:
                cur.execute("PRAGMA table_info(trades_v2)")
                existing = {row[1] for row in cur.fetchall()}
            except Exception as e:
                logger.error(f"DB MIGRATION: PRAGMA table_info(trades_v2) failed: {e}")
                return

            added = 0
            for col_name, col_type in [("entry_path", "TEXT"),
                                       ("signal_snapshot_json", "TEXT")]:
                if col_name not in existing:
                    try:
                        cur.execute(f"ALTER TABLE trades_v2 ADD COLUMN {col_name} {col_type}")
                        logger.info(f"DB MIGRATION: Added column trades_v2.{col_name} {col_type}")
                        added += 1
                    except Exception as e:
                        logger.error(f"DB MIGRATION failed for trades_v2.{col_name}: {e}")

            if added > 0:
                try:
                    cur.execute("CREATE INDEX IF NOT EXISTS idx_trades_v2_path ON trades_v2(entry_path)")
                except Exception as e:
                    logger.error(f"DB MIGRATION: idx_trades_v2_path failed: {e}")
                self.conn.commit()
                logger.info(f"DB MIGRATION: trades_v2 D0 columns — {added} new column(s) added")
            else:
                logger.debug("DB MIGRATION: trades_v2 D0 columns already present, no-op")

    def _ensure_signal_events_columns(self):
        """V3.0.25 (2026-05-10): Add Pure 15M-relevant columns to signal_events table.
        Replaces obsolete 4H/Daily-trend columns with metrics that drive Pure 15M decisions.
        Idempotent — safe to run on every startup. Old rows return NULL → display '—' in UI.
        Columns:
          - confidence_15m REAL : 15M ensemble confidence at signal time (0.00-1.00)
          - macro_trend TEXT    : macro_trend at signal time ('UP'/'DOWN'/'NEUTRAL')
          - mpi_score INTEGER   : Manipulation Pressure Index 0-6 at signal time
        """
        with self._lock:
            cur = self._cur()
            try:
                cur.execute("PRAGMA table_info(signal_events)")
                existing = {row[1] for row in cur.fetchall()}
            except Exception as e:
                logger.error(f"DB MIGRATION: PRAGMA table_info(signal_events) failed: {e}")
                return

            new_cols = [
                ("confidence_15m", "REAL"),
                ("macro_trend", "TEXT"),
                ("mpi_score", "INTEGER"),
            ]

            added = 0
            for col_name, col_type in new_cols:
                if col_name not in existing:
                    try:
                        cur.execute(
                            f"ALTER TABLE signal_events ADD COLUMN {col_name} {col_type}"
                        )
                        logger.info(
                            f"DB MIGRATION: Added column signal_events.{col_name} {col_type}"
                        )
                        added += 1
                    except Exception as e:
                        logger.error(f"DB MIGRATION failed for signal_events.{col_name}: {e}")

            if added > 0:
                self.conn.commit()
                logger.info(f"DB MIGRATION: signal_events Pure 15M columns — {added} new column(s) added")
            else:
                logger.debug("DB MIGRATION: signal_events Pure 15M columns already present, no-op")

    def _ensure_15m_columns(self):
        """V3.0.22 (2026-05-09): Add 15M direction tracking columns to predictions table.
        Symmetric to existing 1H + 4H tracking. Idempotent — safe to run on every startup.
        Columns:
          - signal_15m TEXT          : predicted direction at 15M check ('LONG'/'SHORT'/'HOLD')
          - price_15m REAL           : spot price at 15M check (15 min after entry)
          - direction_correct_15m INT: 1 if predicted dir matches actual move sign, else 0
          - actual_move_15m REAL     : % move from entry to 15M check
          - outcome_15m TEXT         : 'TP' / 'SL' / 'DRIFT' (15min window outcome)
        """
        with self._lock:
            cur = self._cur()
            try:
                cur.execute("PRAGMA table_info(predictions)")
                existing = {row[1] for row in cur.fetchall()}
            except Exception as e:
                logger.error(f"DB MIGRATION: PRAGMA table_info failed: {e}")
                return

            new_cols = [
                ("signal_15m", "TEXT"),
                ("price_15m", "REAL"),
                ("direction_correct_15m", "INTEGER"),
                ("actual_move_15m", "REAL"),
                ("outcome_15m", "TEXT"),
            ]

            added = 0
            for col_name, col_type in new_cols:
                if col_name not in existing:
                    try:
                        cur.execute(
                            f"ALTER TABLE predictions ADD COLUMN {col_name} {col_type}"
                        )
                        logger.info(
                            f"DB MIGRATION: Added column predictions.{col_name} {col_type}"
                        )
                        added += 1
                    except Exception as e:
                        logger.error(f"DB MIGRATION failed for {col_name}: {e}")

            if added > 0:
                self.conn.commit()
                logger.info(f"DB MIGRATION: 15M tracking — {added} new column(s) added")
            else:
                logger.debug("DB MIGRATION: 15M columns already present, no-op")

    # ============================================================
    # V3.0.35 (2026-05-23) — Schema V1 → V2 migration auto-trigger
    # ============================================================
    def _get_schema_version(self):
        """Връща current schema version (0 ако schema_version table липсва)."""
        try:
            cur = self._cur()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
            )
            if not cur.fetchone():
                return 0
            cur.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version")
            row = cur.fetchone()
            return int(row[0]) if row else 0
        except Exception as e:
            logger.warning(f"V2 MIGRATION: schema_version check failed: {e}")
            return 0

    def _create_views(self):
        """CHG-001 (2026-05-29): Mode-филтрирани view-та за дашборд и анализ.

        Създава три view-та върху `trades_v2` — `v_live_trades`,
        `v_backtest_trades`, `v_paper_trades`. Идемпотентни: CREATE VIEW
        IF NOT EXISTS се пропуска при следващ старт. Не променя trades_v2,
        не lock-ва writes. Безопасно при работещ бот.

        Note: `v_daily_pnl` остава непроменена — тя вече групира по mode.
        """
        with self._lock:
            try:
                cur = self._cur()
                # LIVE-only — за UI дашборд и stats (по подразбиране)
                cur.execute("""
                    CREATE VIEW IF NOT EXISTS v_live_trades AS
                    SELECT * FROM trades_v2
                    WHERE mode = 'LIVE'
                      AND status IN ('CLOSED', 'RECOVERED', 'OPEN')
                """)
                # BACKTEST — за simulation analytics
                cur.execute("""
                    CREATE VIEW IF NOT EXISTS v_backtest_trades AS
                    SELECT * FROM trades_v2
                    WHERE mode = 'BACKTEST'
                      AND status IN ('CLOSED', 'RECOVERED')
                """)
                # PAPER — за post-deploy soak validation
                cur.execute("""
                    CREATE VIEW IF NOT EXISTS v_paper_trades AS
                    SELECT * FROM trades_v2
                    WHERE mode = 'PAPER'
                      AND status IN ('CLOSED', 'RECOVERED')
                """)
                self.conn.commit()
            except Exception as e:
                logger.warning(f"CHG-001: _create_views failed: {e}")

    def _run_v2_migration_if_needed(self):
        """V3.0.35: Auto-apply V1→V2 schema migration ако version < 2.

        Reads migrate_v1_to_v2.sql от same directory и го изпълнява в
        single transaction. Включва timestamp fix (BG TZ → UTC epoch)
        за legacy `trades` redove.

        Idempotent: пропуска ако schema_version >= 2.

        Safety: бот в startup phase, no concurrent writes. Migration RENAME-ва
        старите таблици → новите CREATE-и + INSERT-и.
        """
        with self._lock:
            current = self._get_schema_version()
            if current >= 2:
                logger.debug(f"V2 MIGRATION: schema_version={current}, skipping")
                return

            # Check дали legacy `trades` table още съществува (preconditions)
            cur = self._cur()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='trades'"
            )
            if not cur.fetchone():
                # Стъпка 2 (2026-05-29): няма legacy 'trades'. Две възможности:
                # (а) trades_v2 вече съществува → нищо за миграция.
                # (б) свежа/изтрита DB → създай V2 schema от нулата (idempotent),
                #     иначе log_trade гърми с 'no such table: trades_v2' →
                #     позиция отворена БЕЗ journal запис (реален капитал без следа).
                cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='trades_v2'"
                )
                if cur.fetchone():
                    logger.debug("V2 MIGRATION: trades_v2 вече съществува, няма какво да се мигрира")
                else:
                    logger.info("V2 MIGRATION: свежа DB — създавам V2 schema директно (без data migration)")
                    self._create_v2_schema_fresh()
                return

            # Find migration SQL file
            import os
            module_dir = os.path.dirname(os.path.abspath(__file__))
            sql_path = os.path.join(module_dir, "migrate_v1_to_v2.sql")
            if not os.path.exists(sql_path):
                logger.error(f"V2 MIGRATION: SQL file not found: {sql_path}")
                return

            logger.info(f"V2 MIGRATION: starting (current version={current})...")

            try:
                with open(sql_path, "r", encoding="utf-8") as f:
                    sql = f.read()

                # Auto-backup преди migration
                import shutil
                backup_path = self._db_path + f".pre_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
                try:
                    shutil.copy2(self._db_path, backup_path)
                    logger.info(f"V2 MIGRATION: backup saved → {backup_path}")
                except Exception as e:
                    logger.error(f"V2 MIGRATION: backup failed: {e} — aborting")
                    return

                # Execute migration script
                self.conn.executescript(sql)

                # Fix timestamps (BG TZ → UTC epoch) for migrated trades
                cur.execute("SELECT id, timestamp FROM trades_v1_archive")
                rows = cur.fetchall()
                fixed = 0
                for trade_id, ts_text in rows:
                    if not ts_text:
                        continue
                    try:
                        dt_bg = datetime.strptime(ts_text, "%Y-%m-%d %H:%M").replace(tzinfo=BG_TZ)
                        epoch_utc = dt_bg.timestamp()
                        cur.execute(
                            "UPDATE trades_v2 SET opened_at = ?, closed_at = ? WHERE id = ?",
                            (epoch_utc, epoch_utc, trade_id),
                        )
                        fixed += 1
                    except (ValueError, TypeError):
                        continue
                self.conn.commit()

                new_version = self._get_schema_version()
                logger.info(
                    f"V2 MIGRATION: SUCCESS — schema_version {current} → {new_version}, "
                    f"timestamps fixed: {fixed}. Backup: {backup_path}"
                )

            except Exception as e:
                logger.error(f"V2 MIGRATION: FAILED — {e}", exc_info=True)
                logger.error(f"V2 MIGRATION: Restore от backup: cp '{backup_path}' '{self._db_path}'")

    def _create_v2_schema_fresh(self):
        """Стъпка 2 (2026-05-29): Създава V2 schema от нулата за свежа DB.

        Извиква се от `_run_v2_migration_if_needed` когато няма нито legacy
        `trades`, нито `trades_v2` (нова инсталация или изтрит .db файл).
        executescript-ва `create_v2_schema.sql` (idempotent CREATE IF NOT EXISTS).

        ВАЖНО: caller (`_run_v2_migration_if_needed`) ВЕЧЕ държи `self._lock` —
        този метод НЕ взима lock (threading.Lock не е reentrant → deadlock).
        """
        import os
        sql_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "create_v2_schema.sql"
        )
        if not os.path.exists(sql_path):
            logger.error(f"FRESH SCHEMA: SQL file not found: {sql_path}")
            return
        try:
            with open(sql_path, "r", encoding="utf-8") as f:
                self.conn.executescript(f.read())
            self.conn.commit()
            logger.info(
                "FRESH SCHEMA: V2 schema създадена успешно "
                "(trades_v2 + fills + events + signals + predictions_v2 + views)"
            )
        except Exception as e:
            logger.error(f"FRESH SCHEMA: failed — {e}", exc_info=True)

    # ============================================================
    # V3.0.35 (2026-05-23) — Event-sourced trades API (V2 schema)
    # ============================================================
    def log_trade_open(self, symbol, direction, mode, contracts, entry_price,
                       margin_xrp, leverage, *,
                       initial_sl=None, initial_tp=None,
                       bitget_position_id=None, bitget_entry_order=None,
                       bitget_sl_order=None, bitget_tp_order=None,
                       confidence_15m=None, confidence_1h=None,
                       p_up=None, p_down=None, agreement=None,
                       macro_trend=None, regime=None, hmm_regime=None,
                       adx_value=None, vol_ratio=None, mpi_score=None,
                       atr_at_entry=None, funding_rate_open=None,
                       entry_signal_price=None, notional_usd=0.0,
                       opened_at=None,
                       entry_path=None, signal_snapshot_json=None):
        """V3.0.35: Записва нов OPEN trade в trades_v2. Връща trade_id.

        Извиква се при successful open_position. Запазва signal + regime
        snapshot който е довел до отварянето — без него анализът на
        loss/win cases е невъзможен.

        Args:
            symbol: 'XRP/USDT' etc.
            direction: 'LONG' / 'SHORT' (ASCII).
            mode: 'PAPER' / 'LIVE' / 'BACKTEST'.
            contracts: int брой контракти.
            entry_price: average actual fill price.
            margin_xrp: original margin (base asset XRP).
            leverage: 1-100.
            initial_sl, initial_tp: snapshot SL/TP при отваряне.
            bitget_*: order/position IDs за reconciliation (NULL за PAPER).
            confidence_*, p_up, p_down, agreement: ML context.
            macro_trend, regime, hmm_regime, adx_value, vol_ratio,
                mpi_score, atr_at_entry, funding_rate_open: regime context.
            opened_at: epoch на реалното отваряне; None → сега. V3.0.63 —
                позволява backdated запис когато open+close се пишат наведнъж
                при затваряне (виж _log_closed_trade в main app).

        Returns:
            int: trade_id (lastrowid).
        """
        direction_ascii = "LONG" if direction in ("LONG", "ДЪЛГА") else "SHORT"
        direction_bg = "ДЪЛГА" if direction_ascii == "LONG" else "КЪСА"
        opened_at = float(opened_at) if opened_at else _time.time()

        with self._lock:
            cur = self._cur()
            cur.execute("""
                INSERT INTO trades_v2 (
                    symbol, direction, direction_bg, mode,
                    bitget_position_id, bitget_entry_order, bitget_sl_order, bitget_tp_order,
                    opened_at, status,
                    entry_price, entry_signal_price,
                    contracts, contracts_remaining, margin_xrp, leverage, notional_usd,
                    initial_sl, initial_tp, final_sl, final_tp,
                    confidence_15m, confidence_1h, p_up, p_down, agreement, macro_trend,
                    regime, hmm_regime, adx_value, vol_ratio, mpi_score, atr_at_entry,
                    funding_rate_open
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, 'OPEN',
                    ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?
                )
            """, (
                symbol, direction_ascii, direction_bg, mode,
                bitget_position_id, bitget_entry_order, bitget_sl_order, bitget_tp_order,
                opened_at,
                entry_price, entry_signal_price,
                contracts, contracts, margin_xrp, leverage, notional_usd,
                initial_sl, initial_tp, initial_sl, initial_tp,
                confidence_15m, confidence_1h, p_up, p_down, agreement, macro_trend,
                regime or '---', hmm_regime, adx_value, vol_ratio, mpi_score, atr_at_entry,
                funding_rate_open,
            ))
            self.conn.commit()
            trade_id = cur.lastrowid

            # V3.0.72 (D0): entry_path + snapshot — отделен UPDATE (колоните са
            # от idempotent миграция; отделно за да не пипаме дългия INSERT).
            if entry_path or signal_snapshot_json:
                try:
                    cur.execute(
                        "UPDATE trades_v2 SET entry_path = ?, signal_snapshot_json = ? WHERE id = ?",
                        (entry_path, signal_snapshot_json, trade_id))
                    self.conn.commit()
                except Exception as e:
                    logger.warning(f"DB: entry_path/snapshot update fail id={trade_id}: {e}")

            # Auto-log OPEN event
            cur.execute("""
                INSERT INTO trade_events (
                    trade_id, event_ts, event_type, new_value, note, price_at_event
                ) VALUES (?, ?, 'OPEN', ?, ?, ?)
            """, (
                trade_id, opened_at, entry_price,
                f"{direction_ascii} {contracts}c @ {entry_price:.6f}, lev={leverage}x", entry_price
            ))
            self.conn.commit()

            logger.info(
                f"DB ({mode}): trade_v2 OPEN id={trade_id} {direction_bg} "
                f"{contracts}c @ {entry_price:.6f} SL={initial_sl} TP={initial_tp}"
            )
            return trade_id

    def log_trade_close(self, trade_id, exit_price, close_reason, net_pnl, *,
                        gross_pnl=None, fees_total=0.0, funding_total=0.0,
                        partial_pnl=None, roi_pct=None, max_drawdown_pct=None,
                        max_favorable_pct=None, net_pnl_usd=None,
                        close_reason_detail=None, status='CLOSED'):
        """V3.0.35: Update-ва съществуващ trade като CLOSED.

        Извиква се от check_market() при TP/SL hit или от emergency_close()/
        manual_close при ръчно затваряне.

        Args:
            trade_id: ID от log_trade_open.
            exit_price: weighted-average exit (всички fills).
            close_reason: enum от ('TP_HIT','SL_HIT','MANUAL_FULL','MANUAL_PARTIAL',
                'EMERGENCY','BE_WIN','MAX_LOSS','RECOVERED','SYNC_CLOSE').
            net_pnl: ФИНАЛЕН net PnL (gross - fees + partial + funding).
            gross_pnl: преди такси, без partial (informational).
            fees_total: entry + exit + всички partial exit fees.
            funding_total: earned (+) или paid (-).
            partial_pnl: cumulative от partial_close-ове (за audit).
            roi_pct: net_pnl / original_margin × 100.
            max_drawdown_pct: най-голяма negative excursion.
            max_favorable_pct: най-голяма positive excursion.
            net_pnl_usd: USD конверсия при close.
            close_reason_detail: free-form audit string (e.g. legacy "TP (TEST)").
            status: 'CLOSED' (default) или 'RECOVERED' / 'ERROR' за special cases.
        """
        # V3.0.72 (D0): санитарен guard — етикетът да не противоречи на PnL.
        # id 5824 (−76.24 XRP, 54% от LIVE загубата) влезе като "TP_HIT" от
        # proximity евристиката при stop=0 и отрови категорийната статистика.
        # Не сменяме reason-а (не гадаем) — флагваме за одит + WARNING.
        try:
            _np_f = float(net_pnl) if net_pnl is not None else None
            _roi_f = float(roi_pct) if roi_pct is not None else None
            if close_reason == 'TP_HIT' and _np_f is not None and _np_f < 0:
                logger.warning(
                    f"DB: REASON_PNL_MISMATCH id={trade_id} — TP_HIT с net_pnl={_np_f:+.4f} (<0). "
                    f"Вероятен stop=0/proximity артефакт — виж _determine_close_reason.")
                close_reason_detail = f"{close_reason_detail or ''} | REASON_PNL_MISMATCH".strip(" |")
            elif close_reason == 'SL_HIT' and _roi_f is not None and _roi_f > 5.0:
                logger.warning(
                    f"DB: REASON_PNL_MISMATCH id={trade_id} — SL_HIT с roi={_roi_f:+.2f}% (>+5%). "
                    f"Вероятно BE/trail win без be_moved флаг.")
                close_reason_detail = f"{close_reason_detail or ''} | REASON_PNL_MISMATCH".strip(" |")
        except (TypeError, ValueError):
            pass

        closed_at = _time.time()
        with self._lock:
            cur = self._cur()
            # Compute hold_duration if opened_at известно
            cur.execute("SELECT opened_at FROM trades_v2 WHERE id = ?", (trade_id,))
            row = cur.fetchone()
            hold_sec = None
            if row and row[0]:
                hold_sec = int(closed_at - row[0])

            cur.execute("""
                UPDATE trades_v2 SET
                    closed_at = ?, hold_duration_sec = ?, status = ?,
                    exit_price = ?, close_reason = ?, close_reason_detail = ?,
                    gross_pnl = COALESCE(?, gross_pnl),
                    partial_pnl = COALESCE(?, partial_pnl),
                    fees_total = ?, funding_total = ?, net_pnl = ?,
                    net_pnl_usd = COALESCE(?, net_pnl_usd),
                    roi_pct = COALESCE(?, roi_pct),
                    max_drawdown_pct = COALESCE(?, max_drawdown_pct),
                    max_favorable_pct = COALESCE(?, max_favorable_pct),
                    updated_at = ?
                WHERE id = ?
            """, (
                closed_at, hold_sec, status,
                exit_price, close_reason, close_reason_detail,
                gross_pnl, partial_pnl,
                fees_total, funding_total, net_pnl,
                net_pnl_usd, roi_pct, max_drawdown_pct, max_favorable_pct,
                closed_at, trade_id,
            ))
            self.conn.commit()

            logger.info(
                f"DB: trade_v2 CLOSE id={trade_id} reason={close_reason} "
                f"net_pnl={net_pnl:+.4f} roi={roi_pct if roi_pct is not None else 'N/A'}% "
                f"hold={hold_sec}s"
            )

    def log_trade_fill(self, trade_id, fill_type, contracts_closed, fill_price,
                       gross_pnl, net_pnl, *,
                       pct_of_original=None, fee_paid=0.0,
                       triggered_by=None, bitget_order_id=None,
                       pnl_pct_at_fill=None, profit_pct_at_fill=None,
                       regime_at_fill=None, fill_ts=None, sequence_num=None):
        """V3.0.35: INSERT в trade_fills за partial close или final fill.

        Args:
            trade_id: parent trade_id от log_trade_open.
            fill_type: 'PARTIAL' / 'FINAL' / 'EMERGENCY'.
            contracts_closed: брой контракти затворени с този fill.
            fill_price: actual fill price.
            gross_pnl: signed XRP.
            net_pnl: gross - fee.
            pct_of_original: 0.30 = 30% от original позицията.
            fee_paid: signed XRP.
            triggered_by: 'TP'/'SL'/'MANUAL_BUTTON'/'TRAILING'/'BE_LOCK'/
                'STAGE_1'/'STAGE_2'/'STAGE_3'/'EMERGENCY'/'SYNC'.
            bitget_order_id: за reconciliation.
            pnl_pct_at_fill, profit_pct_at_fill: snapshots за анализ.
            regime_at_fill: ако режимът се е променил mid-trade.
            fill_ts: override timestamp (default = now).
            sequence_num: override sequence (default = auto от COUNT).
        """
        if fill_ts is None:
            fill_ts = _time.time()
        with self._lock:
            cur = self._cur()
            if sequence_num is None:
                cur.execute(
                    "SELECT COALESCE(MAX(sequence_num), 0) + 1 FROM trade_fills WHERE trade_id = ?",
                    (trade_id,)
                )
                sequence_num = cur.fetchone()[0]

            if pct_of_original is None:
                cur.execute("SELECT contracts FROM trades_v2 WHERE id = ?", (trade_id,))
                row = cur.fetchone()
                if row and row[0]:
                    pct_of_original = contracts_closed / row[0]
                else:
                    pct_of_original = 0.0

            cur.execute("""
                INSERT INTO trade_fills (
                    trade_id, fill_ts, sequence_num, fill_type,
                    contracts_closed, fill_price, pct_of_original,
                    gross_pnl, fee_paid, net_pnl,
                    triggered_by, bitget_order_id,
                    pnl_pct_at_fill, profit_pct_at_fill, regime_at_fill
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_id, fill_ts, sequence_num, fill_type,
                contracts_closed, fill_price, pct_of_original,
                gross_pnl, fee_paid, net_pnl,
                triggered_by, bitget_order_id,
                pnl_pct_at_fill, profit_pct_at_fill, regime_at_fill,
            ))
            # Update parent's contracts_remaining + accumulate partial_pnl ако PARTIAL
            if fill_type == 'PARTIAL':
                cur.execute("""
                    UPDATE trades_v2 SET
                        contracts_remaining = contracts_remaining - ?,
                        partial_pnl = COALESCE(partial_pnl, 0) + ?,
                        updated_at = ?
                    WHERE id = ?
                """, (contracts_closed, net_pnl, _time.time(), trade_id))
            self.conn.commit()
            logger.info(
                f"DB: trade_v2 FILL id={trade_id} seq={sequence_num} type={fill_type} "
                f"{contracts_closed}c @ {fill_price:.6f} pnl={net_pnl:+.4f} trig={triggered_by}"
            )

    def log_trade_event(self, trade_id, event_type, *,
                        old_value=None, new_value=None, note=None,
                        payload_json=None, price_at_event=None,
                        pnl_at_event=None, event_ts=None):
        """V3.0.35: INSERT в trade_events (append-only log).

        Args:
            trade_id: parent trade_id.
            event_type: 'OPEN'/'SL_MOVED'/'TP_MOVED'/'BE_TRIGGERED'/'TRAIL_UPDATE'/
                'STAGE_LOCK'/'PARTIAL_INTENT'/'RECOVERY_ATTEMPT'/'WARNING'/'ERROR'/
                'MANUAL_ACTION'/'SYNC_DETECTED'.
            old_value, new_value: за value-change events (SL/TP move).
            note: free-form text.
            payload_json: JSON string за rich context (SHAP, etc.).
            price_at_event, pnl_at_event: market snapshot.
            event_ts: override (default = now).
        """
        if event_ts is None:
            event_ts = _time.time()
        with self._lock:
            cur = self._cur()
            cur.execute("""
                INSERT INTO trade_events (
                    trade_id, event_ts, event_type,
                    old_value, new_value, note, payload_json,
                    price_at_event, pnl_at_event
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_id, event_ts, event_type,
                old_value, new_value, note, payload_json,
                price_at_event, pnl_at_event,
            ))
            self.conn.commit()
            # Side-effect: ако SL_MOVED/TP_MOVED → обнови final_sl/final_tp в trades_v2
            if event_type == 'SL_MOVED' and new_value is not None:
                cur.execute(
                    "UPDATE trades_v2 SET final_sl = ?, updated_at = ? WHERE id = ?",
                    (new_value, _time.time(), trade_id)
                )
                self.conn.commit()
            elif event_type == 'TP_MOVED' and new_value is not None:
                cur.execute(
                    "UPDATE trades_v2 SET final_tp = ?, updated_at = ? WHERE id = ?",
                    (new_value, _time.time(), trade_id)
                )
                self.conn.commit()

    # ============================================================
    # V3.0.22 — CLV Logger (Day 1-2)
    # ============================================================
    def log_clv_entry(self, symbol, direction, entry_price, atr_at_entry,
                      mode="PAPER", signal_price=None, signal_ts=None):
        """
        Записва entry за CLV tracking. Връща id за future update.
        Извиква се при отваряне на позиция в brain_loop.

        V3.0.42 (2026-05-31): signal_price + signal_ts — цената+времето когато
        сигналът ПЪРВО се появи (преди confirmation/fill). Позволява измерване
        на signal→entry slippage = entry_price − signal_price (forensics
        разкри че latency декомпозицията беше невъзможна без тях). NULL за
        paths които не минават през 15M confirmation (breakout/manual).

        V3.0.23 (2026-05-09): atr_at_entry units changed from 1H ATR to 15M ATR.
        Legacy entries (before 2026-05-09d) are 1H ATR — keep for reference,
        но clv_atr_units stats from мixed periods са non-comparable. Нови entries
        са в 15M ATR units (~25% от 1H ATR magnitude). Filter by entry_ts when
        aggregating CLV stats across the cutover.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        with self._lock:
            cur = self._cur()
            entry_ts = _time.time()
            cur.execute("""
                INSERT INTO clv_log (entry_ts, symbol, direction,
                                     entry_price, atr_at_entry, mode,
                                     signal_price, signal_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (entry_ts, symbol, direction, entry_price, atr_at_entry, mode,
                  signal_price, signal_ts))
            self.conn.commit()
            clv_id = cur.lastrowid
            _slip = ""
            if signal_price and signal_price > 0 and atr_at_entry and atr_at_entry > 0:
                _sign = 1.0 if direction == "LONG" else -1.0
                _slip_atr = ((entry_price - signal_price) / atr_at_entry) * _sign
                _slip = f" | signal={signal_price:.4f} slippage={_slip_atr:+.3f} ATR"
            logger.info(f"CLV: entry logged id={clv_id} {direction} @ {entry_price:.4f} "
                        f"ATR={atr_at_entry:.4f}{_slip}")
            return clv_id

    def update_clv_t30m(self, clv_id, mid_price_t30m):
        """
        Попълва t+30min mid price + изчислява CLV в ATR units.
        Извиква се ~30 мин след entry от async timer.
        CLV формула: (mid_30m - entry) / atr * direction_sign
        Положителен CLV = цената е drift-нала в наша посока (signal quality OK).
        """
        with self._lock:
            cur = self._cur()
            cur.execute(
                "SELECT direction, entry_price, atr_at_entry FROM clv_log WHERE id = ?",
                (clv_id,)
            )
            row = cur.fetchone()
            if row is None:
                logger.warning(f"CLV: id={clv_id} not found, skipping update")
                return None
            direction, entry_price, atr = row
            if atr is None or atr <= 0:
                logger.warning(f"CLV: id={clv_id} invalid atr={atr}, skipping")
                return None

            sign = 1.0 if direction == "LONG" else -1.0
            clv = ((mid_price_t30m - entry_price) / atr) * sign
            recorded_at = _time.time()
            cur.execute("""
                UPDATE clv_log SET mid_price_t30m = ?, clv_atr_units = ?,
                                   recorded_at = ?
                WHERE id = ?
            """, (mid_price_t30m, clv, recorded_at, clv_id))
            self.conn.commit()
            logger.info(f"CLV: id={clv_id} t+30m recorded mid={mid_price_t30m:.4f} "
                        f"CLV={clv:+.3f} ATR-units")
            return clv

    def get_clv_summary(self, days=30, symbol=None):
        """
        Връща agreggate CLV stats за последните N дни.
        За t-test: ако mean > 0 и p < 0.05 → signal quality e реален.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        cutoff = _time.time() - (days * 86400)
        with self._lock:
            cur = self._cur()
            cur.execute("""
                SELECT clv_atr_units, direction FROM clv_log
                WHERE symbol = ? AND entry_ts >= ?
                  AND clv_atr_units IS NOT NULL
            """, (symbol, cutoff))
            rows = cur.fetchall()

        if not rows:
            return {
                "n": 0, "mean": 0.0, "std": 0.0, "tstat": 0.0,
                "long_n": 0, "long_mean": 0.0,
                "short_n": 0, "short_mean": 0.0,
            }

        clv_vals = [r[0] for r in rows]
        long_vals = [r[0] for r in rows if r[1] == "LONG"]
        short_vals = [r[0] for r in rows if r[1] == "SHORT"]

        count = len(clv_vals)
        mean = sum(clv_vals) / count
        var = sum((x - mean) ** 2 for x in clv_vals) / max(count - 1, 1)
        std = var ** 0.5
        # t-statistic за нулевата хипотеза H0: mean=0
        # Ако |tstat| > 2 → 95% увереност, че signal quality е реален.
        tstat = (mean / (std / (count ** 0.5))) if std > 0 else 0.0

        return {
            "n": count,
            "mean": mean,
            "std": std,
            "tstat": tstat,
            "long_n": len(long_vals),
            "long_mean": (sum(long_vals) / len(long_vals)) if long_vals else 0.0,
            "short_n": len(short_vals),
            "short_mean": (sum(short_vals) / len(short_vals)) if short_vals else 0.0,
        }

    def get_pending_clv(self, max_age_seconds=None):
        """
        Връща записи с попълнен entry_ts но без mid_price_t30m.
        Използва се при startup — recovery на pending CLV updates.
        """
        with self._lock:
            cur = self._cur()
            if max_age_seconds:
                cutoff = _time.time() - max_age_seconds
                cur.execute("""
                    SELECT id, entry_ts, symbol, direction, entry_price, atr_at_entry
                    FROM clv_log
                    WHERE mid_price_t30m IS NULL
                      AND entry_ts >= ?
                    ORDER BY entry_ts ASC
                """, (cutoff,))
            else:
                cur.execute("""
                    SELECT id, entry_ts, symbol, direction, entry_price, atr_at_entry
                    FROM clv_log
                    WHERE mid_price_t30m IS NULL
                    ORDER BY entry_ts ASC
                """)
            return cur.fetchall()

    def log_trade(self, trade_type, entry, exit_p, pnl, reason,
                  mode="PAPER", drawdown=0.0, roi=0.0, regime="---", symbol=None,
                  partial_pnl=0.0):
        """Записва затворена сделка в `trades` таблицата.

        Args:
            trade_type: 'LONG' / 'SHORT'.
            entry: Цена на влизане.
            exit_p: Цена на излизане.
            pnl: PnL в XRP (base currency за inverse perpetuals).
            reason: Низ описващ защо позицията е затворена (TP/SL/Manual).
            mode: 'PAPER' или 'LIVE'.
            drawdown: Максимален drawdown по време на сделката (% от баланса).
            roi: ROI спрямо margin-а (%).
            regime: Режимът при отваряне ('trending_bull' и т.н.).
            symbol: CCXT символ; None → ACTIVE_SYMBOL.
            partial_pnl: PnL от вече извършените partial close-ове.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        # V3.0.35: Legacy adapter — INSERT в trades_v2 (single-row open+close).
        # Запазва старата сигнатура за callers които още не са refactor-нати.
        # Препоръчва се новите callers да ползват log_trade_open + log_trade_close.
        direction_ascii = "LONG" if trade_type in ("LONG", "ДЪЛГА") else "SHORT"
        direction_bg = "ДЪЛГА" if direction_ascii == "LONG" else "КЪСА"

        # Map legacy reason → close_reason enum
        reason_str = str(reason or "").upper()
        if reason_str.startswith("TP"):
            close_reason_enum = "TP_HIT"
        elif reason_str.startswith("SL"):
            close_reason_enum = "SL_HIT"
        elif reason_str.startswith("MAX_LOSS"):
            close_reason_enum = "MAX_LOSS"
        elif reason_str == "EMERGENCY":
            close_reason_enum = "EMERGENCY"
        elif reason_str in ("MANUAL_FULL", "MANUAL_FULL_CLOSE", "MANUAL"):
            close_reason_enum = "MANUAL_FULL"
        elif reason_str == "RECOVERED":
            close_reason_enum = "RECOVERED"
        elif reason_str == "BE_WIN":
            close_reason_enum = "BE_WIN"
        elif reason_str == "SYNC_CLOSE":
            close_reason_enum = "SYNC_CLOSE"
        else:
            close_reason_enum = None  # позволено в schema (CHECK IS NULL OR IN(...))

        now_epoch = _time.time()

        with self._lock:
            cur = self._cur()
            cur.execute("""
                INSERT INTO trades_v2 (
                    symbol, direction, direction_bg, mode,
                    opened_at, closed_at, status,
                    entry_price, exit_price,
                    contracts, margin_xrp, leverage, notional_usd,
                    close_reason, close_reason_detail,
                    partial_pnl, net_pnl, roi_pct, max_drawdown_pct,
                    regime
                ) VALUES (
                    ?, ?, ?, ?,
                    ?, ?, 'CLOSED',
                    ?, ?,
                    0, 0, 10.0, 0,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?
                )
            """, (
                symbol, direction_ascii, direction_bg, mode,
                now_epoch, now_epoch,
                entry, exit_p,
                close_reason_enum, reason,
                partial_pnl, pnl, roi, drawdown,
                regime,
            ))
            self.conn.commit()
            trade_id = cur.lastrowid
            logger.info(f"SQL ({mode}): trades_v2 logged id={trade_id} {direction_bg} "
                        f"PnL={pnl:+.4f} ROI={roi:.2f}% partial={partial_pnl:+.2f} reason={reason}")

    def fetch_all_trades(self, symbol=None, mode='LIVE'):
        """V3.0.35 + CHG-001: Извлича последните 1000 сделки от trades_v2.

        Output format: (id, timestamp_text, type_bg, entry_price, exit_price,
        pnl_xrp, mode, reason, drawdown, roi, regime). Запазен legacy за
        backward compat с UI callers.

        Args:
            symbol: CCXT символ; None → ACTIVE_SYMBOL.
            mode: 'LIVE' (по подразбиране за UI), 'BACKTEST', 'PAPER' или
                None за всички режими (ad-hoc анализ). CHG-001 (2026-05-29):
                добавено за разделяне на дашборда от backtest замърсяването.

        Returns:
            Списък от 11-tuples (как преди).
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        with self._lock:
            cur = self._cur()
            # CHG-001: режимен филтър. mode=None → пропусни AND-клаузата.
            if mode is None:
                cur.execute("""
                    SELECT
                        id,
                        strftime('%Y-%m-%d %H:%M', closed_at, 'unixepoch', '+3 hours') AS ts,
                        direction_bg AS type,
                        entry_price,
                        exit_price,
                        COALESCE(net_pnl, 0),
                        mode,
                        COALESCE(close_reason_detail, close_reason, '') AS reason,
                        COALESCE(max_drawdown_pct, 0),
                        COALESCE(roi_pct, 0),
                        COALESCE(regime, '---')
                    FROM trades_v2
                    WHERE symbol = ? AND status IN ('CLOSED', 'RECOVERED')
                    ORDER BY closed_at DESC LIMIT 1000
                """, (symbol,))
            else:
                cur.execute("""
                    SELECT
                        id,
                        strftime('%Y-%m-%d %H:%M', closed_at, 'unixepoch', '+3 hours') AS ts,
                        direction_bg AS type,
                        entry_price,
                        exit_price,
                        COALESCE(net_pnl, 0),
                        mode,
                        COALESCE(close_reason_detail, close_reason, '') AS reason,
                        COALESCE(max_drawdown_pct, 0),
                        COALESCE(roi_pct, 0),
                        COALESCE(regime, '---')
                    FROM trades_v2
                    WHERE symbol = ? AND mode = ? AND status IN ('CLOSED', 'RECOVERED')
                    ORDER BY closed_at DESC LIMIT 1000
                """, (symbol, mode))
            return cur.fetchall()

    def get_detailed_stats(self, symbol=None, mode='LIVE'):
        """Агрегира 8 ключови метрики за UI dashboard-а.

        Args:
            symbol: CCXT символ; None → ACTIVE_SYMBOL.
            mode: 'LIVE' (по подразбиране за UI), 'BACKTEST', 'PAPER' или
                None за всички режими. CHG-001 (2026-05-29): добавено за
                спиране на BACKTEST замърсяването в дашборда.

        Returns:
            8-кортеж: total_pnl, wins, losses, max_win, max_loss,
            total_count, best_roi, worst_dd. При празна история — всички
            нулеви.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        with self._lock:
            try:
                cur = self._cur()
                # CHG-001: режимен филтър. mode=None → пропусни AND-клаузата.
                if mode is None:
                    query = ("SELECT SUM(net_pnl), MAX(net_pnl), MIN(net_pnl), "
                             "COUNT(*), MAX(roi_pct), MIN(max_drawdown_pct) FROM trades_v2 "
                             "WHERE symbol = ? AND status IN ('CLOSED','RECOVERED')")
                    cur.execute(query, (symbol,))
                else:
                    query = ("SELECT SUM(net_pnl), MAX(net_pnl), MIN(net_pnl), "
                             "COUNT(*), MAX(roi_pct), MIN(max_drawdown_pct) FROM trades_v2 "
                             "WHERE symbol = ? AND mode = ? AND status IN ('CLOSED','RECOVERED')")
                    cur.execute(query, (symbol, mode))
                row = cur.fetchone()

                total_pnl = row[0] if row[0] else 0.0
                max_win = row[1] if row[1] else 0.0
                max_loss = row[2] if row[2] else 0.0
                total_count = row[3]
                best_roi = row[4] if row[4] else 0.0
                worst_dd = row[5] if row[5] else 0.0

                if total_count == 0:
                    return 0.0, 0, 0, 0.0, 0.0, 0, 0.0, 0.0

                if mode is None:
                    cur.execute(
                        "SELECT COUNT(*) FROM trades_v2 WHERE net_pnl > 0 AND symbol = ? "
                        "AND status IN ('CLOSED','RECOVERED')",
                        (symbol,)
                    )
                else:
                    cur.execute(
                        "SELECT COUNT(*) FROM trades_v2 WHERE net_pnl > 0 AND symbol = ? "
                        "AND mode = ? AND status IN ('CLOSED','RECOVERED')",
                        (symbol, mode)
                    )
                wins = cur.fetchone()[0]
                losses = total_count - wins

                return total_pnl, wins, losses, max_win, max_loss, total_count, best_roi, worst_dd

            except Exception as e:
                logger.error(f"Stats Error: {e}")
                return 0.0, 0, 0, 0.0, 0.0, 0, 0.0, 0.0

    def execute_raw(self, query, params=None):
        """Изпълнява сурова SQL заявка под lock защита.

        Връща fetched rows (НЕ cursor) — cursor-ите не трябва да преминават
        между нишки. Подходящо за ad-hoc analytics queries от UI.
        """
        with self._lock:
            cur = self._cur()
            if params:
                cur.execute(query, params)
            else:
                cur.execute(query)
            self.conn.commit()
            return cur.fetchall()

    def fetchone_raw(self, query, params=None):
        """Извлича един ред под lock защита (за SELECT single value)."""
        with self._lock:
            cur = self._cur()
            if params:
                cur.execute(query, params)
            else:
                cur.execute(query)
            return cur.fetchone()

    # --- Prediction Accuracy Tracker ---

    def log_prediction(self, signal, price, confidence, p_up, p_down,
                       predicted_move_pct, passed_filters, symbol=None):
        """Записва ML прогноза за по-късна accuracy верификация.

        За всяка прогноза по-късно се прави `verify_prediction` (1h + 4h
        прозорец след timestamp-а), което попълва direction_correct,
        actual_move_pct, max_favorable, max_adverse.

        Args:
            signal: 'LONG' / 'SHORT' / 'HOLD'.
            price: Цената при предсказването.
            confidence: Калибрирана увереност в [0, 1].
            p_up, p_down: Сурова вероятностна посока.
            predicted_move_pct: Очаквана magnitude (%).
            passed_filters: 1 ако сигналът мина всички gate-ове.
            symbol: CCXT символ; None → ACTIVE_SYMBOL.

        Returns:
            int: lastrowid за бъдещ verify update.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        # V3.0.35: Routes към predictions_v2 с timeframe='1H'
        with self._lock:
            cur = self._cur()
            cur.execute("""
                INSERT INTO predictions_v2 (timestamp, timeframe, symbol,
                    signal, price, confidence, p_up, p_down, predicted_move,
                    passed_filters)
                VALUES (?, '1H', ?, ?, ?, ?, ?, ?, ?, ?)
            """, (_time.time(), symbol, signal, price, confidence,
                  p_up, p_down, predicted_move_pct, int(passed_filters)))
            self.conn.commit()
            pred_id = cur.lastrowid
            logger.info(f"PRED_1H: id={pred_id} signal={signal} "
                        f"price={price:.4f} conf={confidence:.3f} "
                        f"pf={int(passed_filters)}")
            return pred_id

    def update_prediction_filters(self, pred_id, passed):
        """Обновява passed_filters за указано предсказание.

        V3.0.74 (Ремонт 2, бъг 2): UPDATE-ът беше останал върху legacy
        `predictions` (0 реда) след V3.0.35 миграцията → тих no-op завинаги,
        всичките 6000+ прогнози стояха pf=0 и връзката прогноза↔сделка беше
        мъртва. Сега пише в predictions_v2 (където log_prediction вмъква).
        """
        with self._lock:
            cur = self._cur()
            cur.execute(
                "UPDATE predictions_v2 SET passed_filters = ? WHERE id = ?",
                (int(passed), pred_id))
            self.conn.commit()

    def fetch_all_predictions(self, symbol=None, limit=500):
        """V3.0.35: Извлича 1H verified прогнози от predictions_v2.

        Output формат остава legacy compatible (16 колони). 4h колоните връщат NULL —
        4h verification не се ползва в V3.0 (само 1H + 15M).
        """
        with self._lock:
            cur = self._cur()
            base_select = (
                "SELECT id, timestamp, signal, price, confidence, predicted_move, "
                "passed_filters, verified, outcome, direction_correct, actual_move_pct, "
                "NULL AS outcome_4h, NULL AS direction_correct_4h, NULL AS actual_move_4h, "
                "max_favorable, max_adverse "
                "FROM predictions_v2 WHERE timeframe = '1H' "
            )
            if symbol:
                cur.execute(
                    base_select + "AND symbol = ? ORDER BY timestamp DESC LIMIT ?",
                    (symbol, limit))
            else:
                cur.execute(
                    base_select + "ORDER BY timestamp DESC LIMIT ?",
                    (limit,))
            return cur.fetchall()

    def get_unverified_predictions(self, min_age_seconds=3600):
        """V3.0.35: Връща 1H non-verified прогнози от predictions_v2.

        Използва се от async verifier-а в brain loop — взима до 50 на
        итерация и им изчислява outcomes.
        """
        cutoff = _time.time() - min_age_seconds
        with self._lock:
            cur = self._cur()
            cur.execute(
                "SELECT id, timestamp, signal, price, predicted_move, symbol "
                "FROM predictions_v2 WHERE timeframe = '1H' AND verified = 0 AND timestamp < ? "
                "ORDER BY timestamp ASC LIMIT 50", (cutoff,))
            return cur.fetchall()

    def mark_prediction_terminal(self, pred_id, reason='EXPIRED'):
        """V3.0.74 (Ремонт 2, бъг 1в): маркира прогноза като ТЕРМИНАЛНО
        неизползваема — verified=2.

        Семантика на verified: 0 = чака верификация, 1 = верифицирана (влиза
        в статистики), 2 = терминална (EXPIRED/замърсена — НЕ се ре-верифицира,
        НЕ влиза в статистики; всички заявки сравняват точно с 0 или 1).

        Защо не outcome='EXPIRED': schema CHECK ограничава outcome до
        TP/SL/DRIFT/TARGET_HIT/DIRECTION_OK/PARTIAL/WRONG. reason отива само
        в лога — детайлите живеят в backup-а при карантини.
        """
        with self._lock:
            cur = self._cur()
            cur.execute(
                "UPDATE predictions_v2 SET verified = 2, verified_at = ?, "
                "outcome = NULL, direction_correct = NULL, actual_move_pct = NULL "
                "WHERE id = ?",
                (_time.time(), pred_id))
            self.conn.commit()
        logger.info(f"PRED terminal ({reason}): id={pred_id}")

    def verify_prediction(self, pred_id, price_1h, price_4h, max_favorable,
                          max_adverse, direction_correct, actual_move_pct, outcome,
                          direction_correct_4h=None, actual_move_4h=None, outcome_4h=None):
        """Записва verification резултати за дадено предсказание.

        Args:
            pred_id: ID върнат от `log_prediction`.
            price_1h, price_4h: Цените 1h и 4h след timestamp-а.
            max_favorable, max_adverse: Maximum движение в желаната / нежеланата
                посока по време на верификационния прозорец.
            direction_correct: 1 ако знакът на (price - entry) съответства
                на предвидения сигнал.
            actual_move_pct: % разлика от entry до price_1h.
            outcome: 'TP' / 'SL' / 'DRIFT' (категоричен изход).
            direction_correct_4h, actual_move_4h, outcome_4h: Същите но за
                4h прозореца.
        """
        with self._lock:
            cur = self._cur()
            # V3.0.35: UPDATE на predictions_v2 (4h колоните се игнорират — не са в V2 schema)
            cur.execute("""
                UPDATE predictions_v2 SET
                    verified = 1,
                    verified_at = ?,
                    outcome = ?,
                    direction_correct = ?,
                    actual_move_pct = ?,
                    price_t1h = ?,
                    price_t4h = ?,
                    max_favorable = ?,
                    max_adverse = ?
                WHERE id = ?
            """, (_time.time(), outcome,
                  # V3.0.74 (Ремонт 2, бъг 1в): None-safe — EXPIRED редовете
                  # пишат direction_correct=NULL (не влизат в accuracy).
                  int(direction_correct) if direction_correct is not None else None,
                  actual_move_pct,
                  price_1h, price_4h, max_favorable, max_adverse, pred_id))
            self.conn.commit()

    # ============================================================
    # V3.0.22 (2026-05-09) — 15M Direction Tracking
    # ============================================================
    def log_15m_prediction(self, signal, price, confidence, p_up, p_down,
                           symbol=None):
        """V3.0.22 (2026-05-09): Log a 15M ML prediction. Returns prediction ID.
        Distinct from log_prediction() which is 1H. Stored in same predictions table
        with signal_15m / price_15m columns. The `signal` column gets prefixed value
        'PRED_15M_<DIR>' so 15M predictions are NOT mixed with 1H predictions in stats.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        # Normalize direction
        direction = (signal or "HOLD").upper().strip()
        if direction not in ("LONG", "SHORT", "HOLD"):
            direction = "HOLD"
        # V3.0.35: Routes към predictions_v2 с timeframe='15M' (без PRED_15M_* tag)
        with self._lock:
            cur = self._cur()
            cur.execute("""
                INSERT INTO predictions_v2 (timestamp, timeframe, symbol,
                    signal, price, confidence, p_up, p_down,
                    predicted_move, passed_filters, price_t15m)
                VALUES (?, '15M', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (_time.time(), symbol, direction, price, confidence,
                  p_up, p_down, 0.0, 0, price))
            self.conn.commit()
            pred_id = cur.lastrowid
            logger.info(f"PRED_15M: id={pred_id} dir={direction} "
                        f"price={price:.4f} conf={confidence:.3f}")
            return pred_id

    def verify_15m_predictions(self, current_price, atr_pct=0.005, symbol=None):
        """V3.0.22 (2026-05-09): Verify 15M predictions older than 15 minutes.
        Called periodically (e.g., every 5 min) from brain loop.

        V3.0.74 (Ремонт 2, бъг 4а): приема `symbol` и верифицира САМО прогнозите
        на този символ — иначе при смяна на символа XRP прогнози се сверяваха
        срещу BTC/SOL цена (|move| до 5.8M% в predictions_v2, 12 реда 21-22.07).
        Прогнози на неактивен символ остават verified=0 до връщането му.

        For each unverified 15M pred:
          move_pct = (current_price - price_15m) / price_15m * 100
          threshold = 0.5 * atr_pct * 100  (in pct units; default 0.25%)
          direction_correct_15m = 1 if move sign matches LONG/SHORT, 0 otherwise (NULL for HOLD)
          outcome_15m = 'TP'    if move beyond +threshold (LONG) / -threshold (SHORT)
                      = 'SL'    if move opposite beyond same threshold
                      = 'DRIFT' otherwise
          actual_move_15m = move_pct

        Args:
            current_price: latest spot price
            atr_pct: ATR as decimal of price (e.g., 0.005 = 0.5%)

        Returns:
            int: count of newly verified 15M predictions.
        """
        threshold_pct = abs(atr_pct) * 0.5 * 100.0  # 0.5 ATR in % units
        cutoff_ts = _time.time() - (15 * 60)  # 15 min ago
        verified_count = 0

        # V3.0.35: SELECT/UPDATE на predictions_v2 WHERE timeframe='15M'
        # V3.0.74: + символен филтър (бъг 4а — кръстосано замърсяване).
        with self._lock:
            cur = self._cur()
            _sym_sql = " AND symbol = ?" if symbol else ""
            _params = (cutoff_ts, symbol) if symbol else (cutoff_ts,)
            cur.execute(f"""
                SELECT id, signal, price, timestamp FROM predictions_v2
                WHERE timeframe = '15M'
                  AND verified = 0
                  AND outcome IS NULL
                  AND timestamp <= ?{_sym_sql}
                ORDER BY timestamp ASC
                LIMIT 100
            """, _params)
            rows = cur.fetchall()

            for pred_id, signal_15m, price_15m, ts in rows:
                if price_15m is None or price_15m <= 0:
                    logger.warning(f"PRED_15M verify skip id={pred_id}: invalid price")
                    continue

                move_pct = (current_price - price_15m) / price_15m * 100.0

                if signal_15m == "HOLD":
                    dir_correct = None
                    outcome = "DRIFT"
                elif signal_15m == "LONG":
                    dir_correct = 1 if move_pct > 0 else 0
                    outcome = ("TP" if move_pct >= threshold_pct
                               else "SL" if move_pct <= -threshold_pct
                               else "DRIFT")
                elif signal_15m == "SHORT":
                    dir_correct = 1 if move_pct < 0 else 0
                    outcome = ("TP" if move_pct <= -threshold_pct
                               else "SL" if move_pct >= threshold_pct
                               else "DRIFT")
                else:
                    logger.warning(f"PRED_15M verify skip id={pred_id}: unknown signal={signal_15m}")
                    continue

                cur.execute("""
                    UPDATE predictions_v2
                    SET verified = 1,
                        verified_at = ?,
                        direction_correct = ?,
                        actual_move_pct = ?,
                        outcome = ?
                    WHERE id = ?
                """, (
                    _time.time(),
                    int(dir_correct) if dir_correct is not None else None,
                    move_pct,
                    outcome,
                    pred_id
                ))
                verified_count += 1

            if verified_count > 0:
                self.conn.commit()
                logger.info(f"PRED_15M verify: {verified_count} prediction(s) verified "
                            f"@ price={current_price:.4f} thr={threshold_pct:.3f}%")

        return verified_count

    def get_15m_accuracy_stats(self, window_days=7, symbol=None):
        """V3.0.22 (2026-05-09): Returns 15M direction accuracy stats for UI.

        Returns:
            dict with:
              total            : verified predictions count (LONG+SHORT, excludes HOLD)
              correct          : count where direction_correct_15m = 1
              accuracy_pct     : correct / total * 100
              long_correct     : LONG predictions correct
              long_total       : LONG predictions total
              short_correct    : SHORT predictions correct
              short_total      : SHORT predictions total
              drift_count      : non-conclusive outcomes (DRIFT)
              tp_count         : TP outcome count
              sl_count         : SL outcome count
              window_days      : echoed back
        """
        cutoff_ts = _time.time() - (window_days * 86400)
        params = [cutoff_ts]
        sym_clause = ""
        if symbol is not None:
            sym_clause = " AND symbol = ?"
            params.append(symbol)

        result = {
            'total': 0,
            'correct': 0,
            'accuracy_pct': 0.0,
            'long_correct': 0,
            'long_total': 0,
            'short_correct': 0,
            'short_total': 0,
            'drift_count': 0,
            'tp_count': 0,
            'sl_count': 0,
            'window_days': window_days,
        }

        with self._lock:
            try:
                cur = self._cur()
                # Directional totals (LONG/SHORT only — direction_correct_15m IS NOT NULL filters out HOLD)
                # V3.0.53 FIX: чете predictions_v2 (15M се пишат там), не старата predictions.
                # predictions_v2: timeframe='15M' + колони signal/direction_correct (без _15m суфикс).
                cur.execute(f"""
                    SELECT signal,
                           COUNT(*) as cnt,
                           SUM(CASE WHEN direction_correct = 1 THEN 1 ELSE 0 END) as correct
                    FROM predictions_v2
                    WHERE timeframe = '15M'
                      AND signal IN ('LONG','SHORT')
                      AND direction_correct IS NOT NULL
                      AND timestamp > ?
                      {sym_clause}
                    GROUP BY signal
                """, params)
                for row in cur.fetchall():
                    sig, cnt, corr = row
                    cnt = cnt or 0
                    corr = corr or 0
                    if sig == "LONG":
                        result['long_total'] = cnt
                        result['long_correct'] = corr
                    elif sig == "SHORT":
                        result['short_total'] = cnt
                        result['short_correct'] = corr

                result['total'] = result['long_total'] + result['short_total']
                result['correct'] = result['long_correct'] + result['short_correct']
                if result['total'] > 0:
                    result['accuracy_pct'] = result['correct'] / result['total'] * 100.0

                # Outcome distribution (includes HOLD which always = DRIFT)
                cur.execute(f"""
                    SELECT outcome, COUNT(*) FROM predictions_v2
                    WHERE timeframe = '15M'
                      AND outcome IS NOT NULL
                      AND timestamp > ?
                      {sym_clause}
                    GROUP BY outcome
                """, params)
                for outcome, cnt in cur.fetchall():
                    cnt = cnt or 0
                    if outcome == "TP":
                        result['tp_count'] = cnt
                    elif outcome == "SL":
                        result['sl_count'] = cnt
                    elif outcome == "DRIFT":
                        result['drift_count'] = cnt

            except Exception as e:
                logger.error(f"15M accuracy stats error: {e}")

        return result

    def get_accuracy_stats(self, symbol=None, days=None):
        """Агрегира prediction accuracy метрики за UI.

        Метрики включват:
        - **Overall**: всички verified предсказания.
        - **Filtered**: само тези минали филтрите (passed_filters=1).
        - **Magnitude**: дял достигнали predicted_move (target hit ratio).
        - **4h**: симетрично за 4h прозореца.

        Args:
            symbol: Опционален филтър.
            days: Опционален rolling прозорец (default — цялата история).

        Returns:
            Dict с 17 ключа (total, correct, accuracy_pct, filtered_*,
            mag_*, total_4h, mag4h_* и т.н.).
        """
        # V3.0.69 (audit): чете predictions_v2 (1H прогнози) — старата `predictions`
        # таблица е празна от V3.0.35 (писането мигрира), затова UI показваше нули.
        where = ["verified = 1", "timeframe = '1H'"]
        params = []
        if symbol:
            where.append("symbol = ?")
            params.append(symbol)
        if days:
            cutoff = _time.time() - days * 86400
            where.append("timestamp > ?")
            params.append(cutoff)
        where_sql = " AND ".join(where)

        with self._lock:
            try:
                cur = self._cur()
                # Overall direction accuracy
                cur.execute(
                    f"SELECT COUNT(*), SUM(direction_correct) FROM predictions_v2 "
                    f"WHERE {where_sql}", params)
                row = cur.fetchone()
                total = row[0] or 0
                correct = row[1] or 0

                # Filtered-only accuracy (signals that passed all filters)
                cur.execute(
                    f"SELECT COUNT(*), SUM(direction_correct) FROM predictions_v2 "
                    f"WHERE {where_sql} AND passed_filters = 1", params)
                row2 = cur.fetchone()
                filtered_total = row2[0] or 0
                filtered_correct = row2[1] or 0

                # Magnitude stats: when predicted X%, how often reached it
                cur.execute(
                    f"SELECT predicted_move, actual_move_pct, direction_correct "
                    f"FROM predictions_v2 WHERE {where_sql} "
                    f"AND predicted_move > 0", params)
                mag_rows = cur.fetchall()
                reached_target = 0
                exceeded_target = 0
                fell_short = 0
                for pred_m, actual_m, d_correct in mag_rows:
                    if actual_m is None:
                        continue
                    if d_correct and actual_m >= pred_m:
                        exceeded_target += 1
                    elif d_correct and actual_m >= pred_m * 0.5:
                        reached_target += 1
                    else:
                        fell_short += 1
                mag_total = reached_target + exceeded_target + fell_short

                # V3.0.69 (audit): 4h колоните НЕ съществуват в predictions_v2 (V3.0.35
                # махна 4h verification — само 1H + 15M). Връщаме 0 за UI съвместимост,
                # вместо да четем празната стара `predictions` таблица.
                total_4h = correct_4h = 0
                mag4h_total = hit_4h = partial_4h = miss_4h = 0

                return {
                    'total': total,
                    'correct': correct,
                    'accuracy_pct': (correct / total * 100) if total > 0 else 0,
                    'filtered_total': filtered_total,
                    'filtered_correct': filtered_correct,
                    'filtered_accuracy_pct': (filtered_correct / filtered_total * 100) if filtered_total > 0 else 0,
                    'mag_total': mag_total,
                    'exceeded_target': exceeded_target,
                    'reached_target': reached_target,
                    'fell_short': fell_short,
                    'target_hit_pct': ((exceeded_target + reached_target) / mag_total * 100) if mag_total > 0 else 0,
                    # 4h stats
                    'total_4h': total_4h,
                    'correct_4h': correct_4h,
                    'accuracy_4h_pct': (correct_4h / total_4h * 100) if total_4h > 0 else 0,
                    'mag4h_total': mag4h_total,
                    'hit_4h': hit_4h,
                    'partial_4h': partial_4h,
                    'miss_4h': miss_4h,
                    'target_4h_pct': ((hit_4h + partial_4h) / mag4h_total * 100) if mag4h_total > 0 else 0,
                }
            except Exception as e:
                logger.error(f"Accuracy stats error: {e}")
                return {'total': 0, 'correct': 0, 'accuracy_pct': 0,
                        'filtered_total': 0, 'filtered_correct': 0, 'filtered_accuracy_pct': 0,
                        'mag_total': 0, 'exceeded_target': 0, 'reached_target': 0,
                        'fell_short': 0, 'target_hit_pct': 0,
                        'total_4h': 0, 'correct_4h': 0, 'accuracy_4h_pct': 0,
                        'mag4h_total': 0, 'hit_4h': 0, 'partial_4h': 0,
                        'miss_4h': 0, 'target_4h_pct': 0}

    # --- Signal Events (V7.0; V3.0.25 Pure 15M refactor 2026-05-10) ---

    def log_signal_event(self, direction, price, blocked_by, traded,
                         adx, vol_ratio, trend_4h=None, trend_daily=None,
                         symbol=None, confidence_15m=None,
                         macro_trend=None, mpi_score=None, trade_id=None):
        """Log every signal evaluation event — traded or blocked.

        V3.0.25 (2026-05-10): Added Pure 15M-relevant fields:
          - confidence_15m, macro_trend, mpi_score
        V3.0.35 (2026-05-23): Routes към `signals` table (V2 schema).
        Legacy `signal_events` е renamed → signal_events_v1_archive след
        auto-migration. trend_4h/trend_daily параметрите се игнорират
        (legacy 1H ML era). Добавен `trade_id` за FK линк ако traded.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        # Map BG/legacy direction → ASCII
        direction_ascii = direction
        if direction in ("ДЪЛГА", "LONG"):
            direction_ascii = "LONG"
        elif direction in ("КЪСА", "SHORT"):
            direction_ascii = "SHORT"
        elif direction in ("HOLD", None):
            direction_ascii = "HOLD"

        with self._lock:
            cur = self._cur()
            cur.execute("""
                INSERT INTO signals (
                    signal_ts, symbol, direction, price, blocked_by, traded,
                    adx, vol_ratio, confidence_15m, macro_trend, mpi_score,
                    trade_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (_time.time(), symbol, direction_ascii, price,
                  blocked_by, int(traded), adx, vol_ratio,
                  confidence_15m, macro_trend, mpi_score, trade_id))
            self.conn.commit()

    def fetch_signal_events(self, symbol=None, limit=200):
        """Извлича скорошни signal events за UI history табела.

        V3.0.25 (2026-05-10): SELECT включва confidence_15m, macro_trend,
        mpi_score колоните (Pure 15M era). Стари редове връщат NULL за
        тях; UI кодът показва '—' при NULL.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        with self._lock:
            cur = self._cur()
            # V3.0.35: SELECT от signals (V2 table). trend_4h/trend_daily
            # вече не съществуват — wrapped NULL за compat с UI.
            cur.execute("""
                SELECT id, signal_ts, symbol, direction, price, blocked_by, traded,
                       adx, vol_ratio, NULL AS trend_4h, NULL AS trend_daily,
                       confidence_15m, macro_trend, mpi_score
                FROM signals WHERE symbol = ?
                ORDER BY signal_ts DESC LIMIT ?
            """, (symbol, limit))
            return cur.fetchall()

    def get_signal_block_stats(self, symbol=None, days=7):
        """Брой блокирани сигнали по филтър за последните N дни.

        Полезно за филтър tuning — кой gate блокира най-много сделки и
        дали това е валидно (regime-shift) или преоптимизиране.
        """
        if symbol is None:
            symbol = _cfg.ACTIVE_SYMBOL
        cutoff = _time.time() - days * 86400
        with self._lock:
            cur = self._cur()
            # V3.0.35: SELECT от signals (V2)
            cur.execute(
                "SELECT COUNT(*), COALESCE(SUM(traded), 0) FROM signals WHERE symbol = ? AND signal_ts > ?",
                (symbol, cutoff))
            row = cur.fetchone()
            total  = row[0] if row else 0
            traded = int(row[1]) if row else 0

            cur.execute("""
                SELECT blocked_by, COUNT(*) FROM signals
                WHERE symbol = ? AND signal_ts > ? AND traded = 0
                GROUP BY blocked_by ORDER BY COUNT(*) DESC
            """, (symbol, cutoff))
            by_reason = {r[0] if r[0] else '—': r[1] for r in cur.fetchall()}

            return {'total': total, 'traded': traded, 'by_reason': by_reason}

    # --- Backtest Cache ---

    def save_backtest_cache(self, model_mtime, stats):
        """Записва бектест резултати в кеш — пази само последния запис.

        Args:
            model_mtime: Модификационен timestamp на pkl-овете при този
                бектест (за skip-if-fresh логиката).
            stats: Dict със stats — сериализира се в JSON колоната.
        """
        import time
        with self._lock:
            cur = self._cur()
            cur.execute("DELETE FROM backtest_cache")
            cur.execute("""
                INSERT INTO backtest_cache
                    (run_timestamp, model_mtime, stats_json,
                     total_trades, total_pnl, final_balance,
                     savings, savings_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                time.time(), model_mtime,
                json.dumps(stats),
                stats.get('total_trades', 0),
                stats.get('total_pnl', 0),
                stats.get('final_balance', 0),
                stats.get('savings', 0),
                stats.get('savings_count', 0),
            ))
            self.conn.commit()
            logger.info(f"Backtest cache saved: {stats.get('total_trades', 0)} trades, "
                        f"PnL={stats.get('total_pnl', 0):.2f}")

    def load_backtest_cache(self, max_age_hours=24):
        """Зарежда кеширани backtest stats ако са достатъчно свежи.

        Бектестът използва собствен walk-forward XGBoost, независим от
        production моделите → cache invalidation е time-based, не
        model-mtime-based.

        Args:
            max_age_hours: Колко стар може да е кешът (default 24h).

        Returns:
            Dict със stats или None ако кешът е stale/липсва.
        """
        import time as _time
        with self._lock:
            try:
                cur = self._cur()
                cur.execute(
                    "SELECT run_timestamp, stats_json FROM backtest_cache "
                    "ORDER BY run_timestamp DESC LIMIT 1")
                row = cur.fetchone()
            except Exception:
                return None

        if not row:
            return None

        run_ts, stats_json = row
        age_hours = (_time.time() - run_ts) / 3600
        if age_hours > max_age_hours:
            logger.info(f"Backtest cache stale: {age_hours:.1f}h old (max {max_age_hours}h)")
            return None

        try:
            stats = json.loads(stats_json)
            mc = stats.get('monte_carlo', {})
            for key in ('ci_95_pnl', 'ci_95_max_dd'):
                if key in mc and isinstance(mc[key], list):
                    mc[key] = tuple(mc[key])
            logger.info(f"Backtest cache loaded: {stats.get('total_trades', 0)} trades, "
                        f"PnL={stats.get('total_pnl', 0):.2f} ({age_hours:.1f}h old)")
            return stats
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Backtest cache parse error: {e}")
            return None

    # ───────────────────────────────────────────────────────────────────────
    # V3.0.28 (2026-05-11): Търговски пулт — чакащи поръчки (trigger orders)
    # ───────────────────────────────────────────────────────────────────────

    def insert_pending_order(self, order_type, side, trigger_price, margin_pct,
                             leverage, sl_price=None, tp_price=None,
                             trigger_price_2=None, valid_until=None,
                             symbol='XRP/USDT', mode='PAPER', note=None):
        """Записва нова чакаща поръчка. Връща id-то.

        order_type: STOP_BUY, STOP_SELL, LIMIT_BUY, LIMIT_SELL, OCO
        side:       LONG / SHORT
        valid_until: ISO timestamp низ или None ("до отмяна")
        """
        created_at = datetime.now(BG_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            try:
                cur = self._cur()
                cur.execute("""
                    INSERT INTO pending_orders
                    (created_at, order_type, side, symbol, trigger_price,
                     trigger_price_2, margin_pct, leverage, sl_price, tp_price,
                     valid_until, status, note, mode)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """, (created_at, order_type, side, symbol, trigger_price,
                      trigger_price_2, margin_pct, leverage, sl_price, tp_price,
                      valid_until, note, mode))
                self.conn.commit()
                order_id = cur.lastrowid
                logger.info(
                    f"PENDING_ORDER: #{order_id} {order_type} {side} "
                    f"@trigger=${trigger_price:.4f} SL=${sl_price} TP=${tp_price} "
                    f"margin={margin_pct}% lev={leverage}x mode={mode}"
                )
                return order_id
            except Exception as e:
                logger.error(f"insert_pending_order error: {e}")
                return None

    def get_pending_orders(self, status='PENDING', symbol=None):
        """Извлича всички поръчки в дадено състояние.

        Връща списък с речници (по-удобно от tuple-и за UI кода).

        Args:
            status: 'PENDING' / 'EXECUTED' / 'CANCELLED' / 'EXPIRED' / ...
            symbol: Опционален филтър по символ.

        Returns:
            Списък от dict-ове, всеки представящ ред от pending_orders.
        """
        with self._lock:
            try:
                cur = self._cur()
                query = "SELECT * FROM pending_orders WHERE status = ?"
                params = [status]
                if symbol:
                    query += " AND symbol = ?"
                    params.append(symbol)
                query += " ORDER BY id DESC"
                cur.execute(query, params)
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
            except Exception as e:
                logger.error(f"get_pending_orders error: {e}")
                return []

    def update_order_status(self, order_id, status, executed_price=None,
                            trade_id=None, note=None):
        """Обновява статуса на поръчка (EXECUTED, CANCELLED, EXPIRED, BLOCKED, FAILED_RISK).

        При EXECUTED записва executed_at, executed_price, trade_id.
        """
        executed_at = datetime.now(BG_TZ).strftime("%Y-%m-%d %H:%M:%S") if status == 'EXECUTED' else None
        with self._lock:
            try:
                cur = self._cur()
                if status == 'EXECUTED':
                    cur.execute("""
                        UPDATE pending_orders
                        SET status = ?, executed_at = ?, executed_price = ?,
                            trade_id = ?, note = COALESCE(?, note)
                        WHERE id = ?
                    """, (status, executed_at, executed_price, trade_id, note, order_id))
                else:
                    cur.execute("""
                        UPDATE pending_orders
                        SET status = ?, note = COALESCE(?, note)
                        WHERE id = ?
                    """, (status, note, order_id))
                self.conn.commit()
                logger.info(f"PENDING_ORDER: #{order_id} → {status}")
                return True
            except Exception as e:
                logger.error(f"update_order_status error: {e}")
                return False

    def cancel_order(self, order_id):
        """Отменя чакаща поръчка. Работи само за PENDING."""
        with self._lock:
            try:
                cur = self._cur()
                cur.execute(
                    "SELECT status FROM pending_orders WHERE id = ?",
                    (order_id,)
                )
                row = cur.fetchone()
                if not row:
                    return False
                if row[0] != 'PENDING':
                    logger.warning(
                        f"cancel_order: #{order_id} не е в състояние PENDING "
                        f"(текущо: {row[0]})"
                    )
                    return False
                cancelled_at = datetime.now(BG_TZ).strftime("%Y-%m-%d %H:%M:%S")
                cur.execute(
                    "UPDATE pending_orders SET status = 'CANCELLED', "
                    "executed_at = ? WHERE id = ?",
                    (cancelled_at, order_id)
                )
                self.conn.commit()
                logger.info(f"PENDING_ORDER: #{order_id} → CANCELLED")
                return True
            except Exception as e:
                logger.error(f"cancel_order error: {e}")
                return False

    def get_order_history(self, limit=20, symbol=None):
        """Извлича последните изпълнени/отменени поръчки.

        Args:
            limit: Брой записи (default 20).
            symbol: Опционален филтър по символ.

        Returns:
            Списък от dict-ове в descending order на id.
        """
        with self._lock:
            try:
                cur = self._cur()
                query = ("SELECT * FROM pending_orders "
                         "WHERE status IN ('EXECUTED', 'CANCELLED', 'EXPIRED', "
                         "'BLOCKED', 'FAILED_RISK')")
                params = []
                if symbol:
                    query += " AND symbol = ?"
                    params.append(symbol)
                query += " ORDER BY id DESC LIMIT ?"
                params.append(limit)
                cur.execute(query, params)
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
            except Exception as e:
                logger.error(f"get_order_history error: {e}")
                return []

    def expire_old_orders(self):
        """Маркира изтекли поръчки като EXPIRED. Извиква се периодично."""
        now_iso = datetime.now(BG_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            try:
                cur = self._cur()
                cur.execute("""
                    UPDATE pending_orders
                    SET status = 'EXPIRED'
                    WHERE status = 'PENDING'
                      AND valid_until IS NOT NULL
                      AND valid_until < ?
                """, (now_iso,))
                expired_count = cur.rowcount
                if expired_count > 0:
                    self.conn.commit()
                    logger.info(f"PENDING_ORDERS: маркирани {expired_count} като EXPIRED")
                return expired_count
            except Exception as e:
                logger.error(f"expire_old_orders error: {e}")
                return 0
