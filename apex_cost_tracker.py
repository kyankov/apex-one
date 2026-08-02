"""apex_cost_tracker.py — локално проследяване на Anthropic API разхода.

V3.0.56: Защо локално, не през официалния Usage/Cost Admin API: Admin API е
НЕДОСТЪПЕН за лични (individual) акаунти — иска организация + sk-ant-admin ключ.
Затова броим сами: всеки messages.create() връща response.usage (input/output/
cache токени); умножаваме по цената на модела и трупаме в малка SQLite таблица.
Резултат — real-time, точен разход НА БОТА (новини Haiku + per-trade анализ
Sonnet + сутрешен доклад Opus), без да пипаме акаунта.

ВАЖНО: тук е само ИЗХАРЧЕНОТО. Balance-ът (оставащ кредит) НЕ се проследява —
недостъпен е през никакъв API (нарочно, финансово чувствително), вижда се само
в Console → Billing.

Цени (USD/MTok, потвърдени 2026-06-03 от platform.claude.com/docs/pricing):
    Opus 4.5-4.8: input $5,  output $25, cache_write $6.25, cache_read $0.50
    Sonnet 4.5-6: input $3,  output $15, cache_write $3.75, cache_read $0.30
    Haiku 4.5:    input $1,  output $5,  cache_write $1.25, cache_read $0.10
Старите Opus 4/4.1 бяха $15/$75 — НЕ ги ползваме, затова не са в таблицата.

Всичко е graceful: грешка в проследяването НИКОГА не бива да чупи новините/
анализа/доклада — log_usage() гълта всичко в try/except и връща 0.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time as _time
from datetime import datetime, timezone, timedelta

logger = logging.getLogger("apex_cost_tracker")

# (input, output, cache_write_5m, cache_read) — USD за МИЛИОН токени.
# Ключът е префикс; match-ва се по startswith (claude-opus-4-8-2026… → opus).
_PRICING = {
    "claude-opus-4":   (5.0, 25.0, 6.25, 0.50),
    "claude-sonnet-4": (3.0, 15.0, 3.75, 0.30),
    "claude-haiku-4":  (1.0,  5.0, 1.25, 0.10),
    "claude-haiku-3":  (0.80, 4.0, 1.00, 0.08),
}
# Неизвестен модел → Sonnet цени (консервативна средна, не подценява разхода).
_DEFAULT_PRICE = (3.0, 15.0, 3.75, 0.30)


def _price_for(model):
    """USD/MTok кортеж за модела. Match по префикс, после по ключова дума."""
    m = (model or "").lower()
    for prefix, price in _PRICING.items():
        if m.startswith(prefix):
            return price
    if "opus" in m:
        return _PRICING["claude-opus-4"]
    if "sonnet" in m:
        return _PRICING["claude-sonnet-4"]
    if "haiku" in m:
        return _PRICING["claude-haiku-4"]
    logger.warning(f"Cost tracker: непознат модел '{model}' → Sonnet цени")
    return _DEFAULT_PRICE


def _model_family(model):
    """Кратко име на семейството за UI/групиране (Opus/Sonnet/Haiku)."""
    m = (model or "").lower()
    if "opus" in m:
        return "Opus"
    if "sonnet" in m:
        return "Sonnet"
    if "haiku" in m:
        return "Haiku"
    return model or "?"


class CostTracker:
    """SQLite-базиран брояч на API разхода. Thread-safe (own lock + per-call conn)."""

    def __init__(self, db_path="api_cost.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path, timeout=10)

    def _init_db(self):
        try:
            with self._conn() as c:
                c.execute(
                    """
                    CREATE TABLE IF NOT EXISTS api_cost_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        day TEXT NOT NULL,
                        model TEXT NOT NULL,
                        family TEXT NOT NULL,
                        input_tokens INTEGER DEFAULT 0,
                        output_tokens INTEGER DEFAULT 0,
                        cache_read_tokens INTEGER DEFAULT 0,
                        cache_creation_tokens INTEGER DEFAULT 0,
                        cost_usd REAL NOT NULL,
                        source TEXT
                    )
                    """
                )
                c.execute("CREATE INDEX IF NOT EXISTS idx_cost_day ON api_cost_log(day)")
        except Exception as e:
            logger.error(f"Cost tracker DB init err: {e}")

    def log(self, model, usage, source="?"):
        """Логва един API call. ``usage`` = response.usage (SDK обект или dict).

        Връща изчисления разход в USD (или 0 при грешка). НИКОГА не вдига —
        cost tracking е странична функция, не бива да чупи извикващия код.
        """
        try:
            def _g(name):
                if usage is None:
                    return 0
                if isinstance(usage, dict):
                    return usage.get(name, 0) or 0
                return getattr(usage, name, 0) or 0

            in_tok = _g("input_tokens")
            out_tok = _g("output_tokens")
            cr_tok = _g("cache_read_input_tokens")
            cc_tok = _g("cache_creation_input_tokens")
            p_in, p_out, p_cw, p_cr = _price_for(model)
            cost = (in_tok * p_in + out_tok * p_out
                    + cc_tok * p_cw + cr_tok * p_cr) / 1_000_000.0
            now = _time.time()
            day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            with self._lock, self._conn() as c:
                c.execute(
                    "INSERT INTO api_cost_log (ts, day, model, family, input_tokens, "
                    "output_tokens, cache_read_tokens, cache_creation_tokens, cost_usd, "
                    "source) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (now, day, model, _model_family(model), in_tok, out_tok,
                     cr_tok, cc_tok, cost, source),
                )
            logger.info(f"Cost: {_model_family(model)} [{source}] "
                        f"in={in_tok} out={out_tok} → ${cost:.5f}")
            return cost
        except Exception as e:
            logger.warning(f"Cost log err: {e}")
            return 0.0

    def get_summary(self):
        """dict: разход днес/7д/30д (UTC) + разбивка по семейство за днес.

        Връща празна но валидна структура при всяка грешка — UI винаги има какво
        да покаже.
        """
        empty = {"today": 0.0, "week": 0.0, "month": 0.0, "total": 0.0, "by_family": []}
        try:
            now = datetime.now(timezone.utc)
            today = now.strftime("%Y-%m-%d")
            d7 = (now - timedelta(days=6)).strftime("%Y-%m-%d")
            d30 = (now - timedelta(days=29)).strftime("%Y-%m-%d")
            with self._conn() as c:
                today_total = c.execute(
                    "SELECT COALESCE(SUM(cost_usd),0) FROM api_cost_log WHERE day=?",
                    (today,)).fetchone()[0]
                week_total = c.execute(
                    "SELECT COALESCE(SUM(cost_usd),0) FROM api_cost_log WHERE day>=?",
                    (d7,)).fetchone()[0]
                month_total = c.execute(
                    "SELECT COALESCE(SUM(cost_usd),0) FROM api_cost_log WHERE day>=?",
                    (d30,)).fetchone()[0]
                grand_total = c.execute(
                    "SELECT COALESCE(SUM(cost_usd),0) FROM api_cost_log").fetchone()[0]
                rows = c.execute(
                    "SELECT family, SUM(cost_usd), SUM(input_tokens), SUM(output_tokens), "
                    "COUNT(*) FROM api_cost_log WHERE day=? GROUP BY family "
                    "ORDER BY SUM(cost_usd) DESC", (today,)).fetchall()
            by_family = [{"family": r[0], "cost": r[1] or 0, "in": r[2] or 0,
                          "out": r[3] or 0, "calls": r[4] or 0} for r in rows]
            return {"today": today_total or 0.0, "week": week_total or 0.0,
                    "month": month_total or 0.0, "total": grand_total or 0.0,
                    "by_family": by_family}
        except Exception as e:
            logger.warning(f"Cost summary err: {e}")
            return empty


_tracker = None


def init_cost_tracker(db_path="api_cost.db"):
    """Factory — създава глобалния CostTracker. Връща instance."""
    global _tracker
    _tracker = CostTracker(db_path)
    logger.info("Cost tracker initialized")
    return _tracker


def get_tracker():
    return _tracker


def log_usage(model, usage, source="?"):
    """Модул-ниво helper за hook-овете — безопасен no-op ако tracker-ът липсва.

    Така hook-ът е един ред (``log_usage(model, resp.usage, "news")``) и не носи
    риск: ако init не е минал или нещо гръмне, връща 0 без да вдига.
    """
    if _tracker is not None:
        return _tracker.log(model, usage, source)
    return 0.0
