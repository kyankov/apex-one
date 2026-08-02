"""apex_data.py — Споделен кеш и извличане на пазарни данни.

Този модул е единственото място, през което APEX One V3.0 говори с
външните борси и кешира OHLCV / order book / funding / sentiment данни.

Архитектура:

- **`DataCache`** — централизиран TTL кеш за горещите REST повиквания.
  Всички брайн loop fetcher-и минават през него, за да не удавим Bitget
  с дублирани заявки.
- **Многоборсови fetcher-и** — primary е Bitget (search venue), но
  имаме fallback пътища към:
  - Bybit V5 (исторически OI, L/S, funding преди USA geo-block).
  - OKX (USA-достъпен заместник на Bybit и Binance Futures Stats).
  - Binance Futures API (legacy, използва се само ако има локален cache).
  - yfinance (резервен за BTC дневните свещи).
- **Микроструктурни функции** — futures basis (perp vs spot premium),
  spot/perp volume ratio, открит интерес (OI).
- **Аналитични класове** — `OrderFlowAnalyzer`, `LiquidityHeatmap`,
  `PerformanceTracker`, `DataCollector` (SQLite back-end).

ВАЖНО за поддръжката:

- НЕ преименувай аргументите на ccxt извикванията (`symbol`, `timeframe`,
  `limit`) — те са фиксиран външен API.
- Bitget V2 history-candles формат е [ts_ms, open, high, low, close,
  vol_base, vol_quote]. Изходният 7-колонен формат тук добавя funding rate
  на 7-та позиция (placeholder 0.0001) за паритет с OKX/Binance helper-ите.
- Кеш файловете `cache_bitget_*.pkl`, `cache_binance_*.pkl` са локални
  артефакти, gitignored. Pickle е избран за паритет с легасито.
- USA geo-block: Binance Futures блокира HTTP 451. Затова Bitget direct
  е primary, Binance е fallback с дисков кеш.

Зависимости:
    time, sqlite3, threading, collections.deque, bisect (стандартни);
    numpy, requests (трети страни);
    apex_config (logger, exchange, get_sym), apex_storage (Parquet cache).
"""

import time
import sqlite3
import threading
from collections import deque
import bisect

import numpy as np
import requests

from apex_config import (
    logger, exchange, binance_exchange,
    SYMBOL_TAPE, BINANCE_SYMBOL,
    ensure_connections, get_sym, ACTIVE_SYMBOL
)


# ==========================================
# DATA CACHE (Rec 15: TTL-based caching)
# ==========================================

class DataCache:
    """TTL-кеш с thread-safe достъп — единен източник на market data.

    Класът имплементира мързелив pattern: при `get()` проверява дали имаме
    скорошна стойност (по TTL); ако не — извиква `fetcher()` извън lock-а
    (за да не блокираме други нишки докато REST-ът отговаря) и запазва.

    Защо TTL вместо invalidation: повечето пазарни данни остаряват, не се
    инвалидират. Order book = 3s, ticker = 5s, OHLCV 1m = 5s, OHLCV >= 1h
    = 30s, funding = 30s. Параметрите са настроени така, че brain loop-ът
    да не пуска нови REST при всеки tick.

    При фейл на fetcher-а: 3 опита с экспоненциален backoff (1.5s, 3s),
    после връща stale данни ако ги има, иначе None.

    Attributes:
        _cache: Dict с ключ → (data, timestamp_unix).
        _lock: threading.Lock — само за защита на самия cache dict.
    """

    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()

    def get(self, key, fetcher, ttl_seconds=5):
        """Връща кеширани данни или извиква fetcher при изтекъл TTL.

        Args:
            key: Уникален ключ на кеша (по конвенция формат "type:symbol:tf").
            fetcher: Lambda/callable без аргументи което прави REST извикване.
            ttl_seconds: Колко секунди данните се смятат „свежи".

        Returns:
            Стойността от `fetcher()` или последно успешно кеширана при
            фейл. None, ако никога не е имало успех.
        """
        with self._lock:
            if key in self._cache:
                data, timestamp = self._cache[key]
                if time.time() - timestamp < ttl_seconds:
                    return data

        # Fetch outside lock to avoid blocking — retry with backoff
        result = None
        for attempt in range(3):
            try:
                result = fetcher()
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))  # 1.5s, 3s
                    continue
                logger.error(f"DataCache fetch error for {key} (attempt {attempt+1}): {e}")
                # Return stale data if available
                with self._lock:
                    if key in self._cache:
                        return self._cache[key][0]
                return None

        with self._lock:
            self._cache[key] = (result, time.time())
        return result

    def invalidate(self, key=None):
        """Изчиства запис в кеша или целия кеш.

        Args:
            key: Конкретен ключ за изчистване. None → изчиства всичко.
        """
        with self._lock:
            if key:
                self._cache.pop(key, None)
            else:
                self._cache.clear()

    def get_ohlcv(self, symbol, timeframe, limit=200):
        """Кеширан OHLCV (TTL=5s за 1m/5m, 30s за по-големи рамки)."""
        ttl = 5 if timeframe in ('1m', '5m') else 30
        key = f"ohlcv:{symbol}:{timeframe}:{limit}"
        return self.get(
            key,
            lambda: exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit),
            ttl_seconds=ttl
        )

    def get_ticker(self, symbol):
        """Кеширан ticker (TTL=5s)."""
        return self.get(
            f"ticker:{symbol}",
            lambda: exchange.fetch_ticker(symbol),
            ttl_seconds=5
        )

    def get_order_book(self, symbol, limit=15):
        """Кеширан order book (TTL=3s — най-кратко, променя се бързо)."""
        return self.get(
            f"book:{symbol}:{limit}",
            lambda: exchange.fetch_order_book(symbol, limit=limit),
            ttl_seconds=3
        )

    def get_trades(self, symbol, limit=50):
        """Кеширани последни сделки (TTL=2s)."""
        return self.get(
            f"trades:{symbol}",
            lambda: exchange.fetch_trades(symbol, limit=limit),
            ttl_seconds=2
        )

    def get_funding_rate(self, symbol):
        """Кеширан funding rate (TTL=30s — обновяванията са на 8h)."""
        return self.get(
            f"funding:{symbol}",
            lambda: exchange.fetch_funding_rate(symbol),
            ttl_seconds=30
        )

    def update_from_ws(self, key, data):
        """Пряко обновяване от WebSocket поток (заобикаля TTL fetch).

        Използва се когато WebSocket пуска по-свежи данни от което и да е
        REST повикване — например live trades / order book updates.
        """
        with self._lock:
            self._cache[key] = (data, time.time())


# Global cache instance
data_cache = DataCache()


# ==========================================
# DATA FETCHING FUNCTIONS
# ==========================================

def fetch_funding_history(symbol=None, limit=500):
    """Извлича исторически funding rates от Bitget.

    Args:
        symbol: CCXT символ; None → използва активния от config.
        limit: Брой исторически записи.

    Returns:
        Dict `{timestamp_ms: funding_rate}` или празен dict при грешка.
    """
    if symbol is None:
        symbol = get_sym()['bitget_tape']
    try:
        funding_hist = exchange.fetch_funding_rate_history(
            symbol, limit=limit
        )
        return {
            item['timestamp']: item['fundingRate']
            for item in funding_hist
        }
    except Exception as e:
        logger.error(f"Funding history fetch error: {e}")
        return {}


def fetch_detailed_sentiment(symbol=None):
    """Long/Short съотношения с 30-минутен тренд от Binance Futures Data API.

    Връща два сигнала:
    1. **Global Accounts** (Retail) — голяма извадка от всички акаунти.
    2. **Top Positions** (Smart Money) — top traders по реализирана печалба.

    Колоните `_change` показват разлика спрямо ~30 минути назад (6 свещи
    по 5 минути). Положителна стойност = повече длъги от преди → потенциален
    bullish изместване на sentiment-а.

    Args:
        symbol: Binance Futures символ ('XRPUSDT'); None → от config.

    Returns:
        Tuple `(global_longs, smart_longs, smart_ratio, global_change,
        smart_change)`. При грешка — неутрални (50, 50, 1.0, 0, 0).
    """
    if symbol is None:
        symbol = get_sym()['binance_futures']
    try:
        url_global = ("https://fapi.binance.com/futures/data/"
                      "globalLongShortAccountRatio?"
                      f"symbol={symbol}&period=5m&limit=7")
        r_glob = requests.get(url_global, timeout=3).json()

        global_longs = 50.0
        global_change = 0.0
        if isinstance(r_glob, list) and len(r_glob) > 0:
            global_longs = float(r_glob[-1]['longAccount']) * 100
            if len(r_glob) >= 6:
                old_val = float(r_glob[0]['longAccount']) * 100
                global_change = global_longs - old_val

        url_top = ("https://fapi.binance.com/futures/data/"
                   "topLongShortPositionRatio?"
                   f"symbol={symbol}&period=5m&limit=7")
        r_top = requests.get(url_top, timeout=3).json()

        smart_longs = 50.0
        smart_ratio = 1.0
        smart_change = 0.0
        if isinstance(r_top, list) and len(r_top) > 0:
            data = r_top[-1]
            smart_ratio = float(data['longShortRatio'])
            smart_longs = (smart_ratio / (smart_ratio + 1)) * 100
            if len(r_top) >= 6:
                old_r = float(r_top[0]['longShortRatio'])
                old_smart = (old_r / (old_r + 1)) * 100
                smart_change = smart_longs - old_smart

        return global_longs, smart_longs, smart_ratio, global_change, smart_change

    except Exception as e:
        logger.error(f"Sentiment Error: {e}")
        return 50.0, 50.0, 1.0, 0.0, 0.0


def fetch_open_interest_history(symbol=None, period='1h', limit=200):
    """Исторически Open Interest от Binance Futures API.

    NOTE: Binance Futures Data API е блокиран от USA (HTTP 451). Тази
    функция работи само през VPN или от не-USA локация. За USA-достъпни
    данни виж `fetch_okx_open_interest_bulk` и `fetch_open_interest_bulk`
    (Bybit).

    Args:
        symbol: Binance Futures символ ('XRPUSDT'); None → от config.
        period: Гранулация ('5m', '15m', '1h', '4h', '1d').
        limit: Макс брой записи (Binance максимум 500).

    Returns:
        Списък от dict-ове с ключове `timestamp`, `sumOpenInterest`,
        `sumOpenInterestValue`. Празен при грешка/блокировка.
    """
    if symbol is None:
        symbol = get_sym()['binance_futures']
    try:
        url = (f"https://fapi.binance.com/futures/data/openInterestHist?"
               f"symbol={symbol}&period={period}&limit={limit}")
        response = requests.get(url, timeout=5).json()
        if response and isinstance(response, list):
            return [
                {
                    'timestamp': int(item['timestamp']),
                    'sumOpenInterest': float(item['sumOpenInterest']),
                    'sumOpenInterestValue': float(item['sumOpenInterestValue']),
                }
                for item in response
            ]
    except Exception as e:
        logger.error(f"OI History Error: {e}")
    return []


def fetch_open_interest_bulk(symbol=None, interval='1h', days=730):
    """Bulk исторически OI от Bybit V5 (cursor пагинация).

    Защо Bybit, а не Binance: Bybit пази OI назад до listing-а на символа
    (години), докато Binance Futures Data API ограничава до 30 дни и е
    блокиран в USA.

    NOTE: Bybit също е блокиран в USA — за training в USA използвай
    OKX варианта (`fetch_okx_open_interest_bulk`).

    Args:
        symbol: Bybit символ ('XRPUSDT'); None → от config.
        interval: Гранулация ('5min', '15min', '30min', '1h', '4h', '1d').
        days: Колко дни назад да издърпаме.

    Returns:
        Dict `{timestamp_ms: open_interest_contracts}`. Празен при грешка.
    """
    if symbol is None:
        symbol = get_sym()['bybit']
    import time as _time
    result = {}
    now_ms = int(_time.time() * 1000)
    target_start = now_ms - (days * 24 * 3600 * 1000)

    params = {
        'category': 'linear',
        'symbol': symbol,
        'intervalTime': interval,
        'limit': 200,
    }

    for _ in range(200):
        try:
            response = requests.get(
                'https://api.bybit.com/v5/market/open-interest',
                params=params, timeout=10
            )
            data = response.json()

            if data.get('retCode') != 0:
                logger.error(f"Bybit OI error: {data.get('retMsg')}")
                break

            records = data.get('result', {}).get('list', [])
            if not records:
                break

            for item in records:
                ts = int(item['timestamp'])
                result[ts] = float(item['openInterest'])

            oldest_ts = min(int(item['timestamp']) for item in records)
            if oldest_ts <= target_start:
                break

            cursor = data.get('result', {}).get('nextPageCursor', '')
            if not cursor:
                break
            params['cursor'] = cursor

            _time.sleep(0.05)

        except Exception as e:
            logger.error(f"Bybit OI bulk error: {e}")
            break

    logger.info(f"OI bulk (Bybit {interval}): fetched {len(result)} data points "
                f"({days}d requested)")
    return result


def fetch_long_short_bulk(symbol=None, period='1h', days=730):
    """Bulk Long/Short съотношение от Bybit V5 (cursor пагинация).

    Bybit пази историята от юли 2020 г. — много по-надеждно от Binance
    (само 30 дни). NOTE: блокирано в USA.

    Args:
        symbol: Bybit символ; None → от config.
        period: Гранулация на агрегацията.
        days: Колко дни назад.

    Returns:
        Dict `{timestamp_ms: long_short_ratio}`. Конвертирано към формата
        на Binance (buy/sell ratio) за съвместимост.
    """
    if symbol is None:
        symbol = get_sym()['bybit']
    import time as _time
    result = {}
    now_ms = int(_time.time() * 1000)
    target_start = now_ms - (days * 24 * 3600 * 1000)

    params = {
        'category': 'linear',
        'symbol': symbol,
        'period': period,
        'limit': 500,
    }

    for _ in range(200):
        try:
            response = requests.get(
                'https://api.bybit.com/v5/market/account-ratio',
                params=params, timeout=10
            )
            data = response.json()

            if data.get('retCode') != 0:
                logger.error(f"Bybit L/S error: {data.get('retMsg')}")
                break

            records = data.get('result', {}).get('list', [])
            if not records:
                break

            for item in records:
                ts = int(item['timestamp'])
                buy_ratio = float(item['buyRatio'])
                sell_ratio = float(item['sellRatio'])
                # Конвертираме към L/S съотношение (buy/sell) — съвместимо
                # с Binance формата, който останалият код очаква.
                ls_ratio = buy_ratio / sell_ratio if sell_ratio > 0 else 1.0
                result[ts] = ls_ratio

            oldest_ts = min(int(item['timestamp']) for item in records)
            if oldest_ts <= target_start:
                break

            cursor = data.get('result', {}).get('nextPageCursor', '')
            if not cursor:
                break
            params['cursor'] = cursor

            _time.sleep(0.05)

        except Exception as e:
            logger.error(f"Bybit L/S bulk error: {e}")
            break

    logger.info(f"L/S bulk (Bybit {period}): fetched {len(result)} data points "
                f"({days}d requested)")
    return result


def fetch_funding_rate_bulk(symbol=None, days=730):
    """Bulk исторически funding rates от Bybit V5 (time-window пагинация).

    Funding rate се плаща на всеки 8 часа (3x дневно). За 1h alignment
    в обучителните данни е необходим forward-fill.

    Args:
        symbol: Bybit символ; None → от config.
        days: Колко дни назад.

    Returns:
        Dict `{timestamp_ms: funding_rate}`. Празен при грешка.
    """
    if symbol is None:
        symbol = get_sym()['bybit']
    import time as _time
    result = {}
    now_ms = int(_time.time() * 1000)
    target_start = now_ms - (days * 24 * 3600 * 1000)
    end_time = now_ms

    for _ in range(100):
        if end_time <= target_start:
            break
        try:
            response = requests.get(
                'https://api.bybit.com/v5/market/funding/history',
                params={
                    'category': 'linear',
                    'symbol': symbol,
                    'endTime': end_time,
                    'limit': 200,
                },
                timeout=10
            )
            data = response.json()

            if data.get('retCode') != 0:
                logger.error(f"Bybit funding error: {data.get('retMsg')}")
                break

            records = data.get('result', {}).get('list', [])
            if not records:
                break

            for item in records:
                ts = int(item['fundingRateTimestamp'])
                result[ts] = float(item['fundingRate'])

            oldest_ts = min(int(item['fundingRateTimestamp']) for item in records)
            end_time = oldest_ts - 1

            if len(records) < 200:
                break

            _time.sleep(0.05)

        except Exception as e:
            logger.error(f"Bybit funding bulk error: {e}")
            break

    if result:
        ts_min = min(result.keys())
        ts_max = max(result.keys())
        logger.info(f"Funding bulk (Bybit): fetched {len(result)} data points "
                    f"(range: {ts_min} - {ts_max}, {days}d requested)")
    else:
        logger.info(f"Funding bulk (Bybit): fetched 0 data points ({days}d requested)")
    return result


def fetch_open_interest_recent(symbol=None, interval='1h', limit=25):
    """Скорошни OI данни от Bybit за real-time предсказания.

    Тази функция отива в `_build_realtime_X` за OI-price divergence
    feature. Малък prefix (default 25 бара) — достатъчно за derivatives.

    Returns:
        Списък с float-ове в хронологичен ред (oldest first). Празен при
        грешка.
    """
    if symbol is None:
        symbol = get_sym()['bybit']
    try:
        response = requests.get(
            'https://api.bybit.com/v5/market/open-interest',
            params={
                'category': 'linear',
                'symbol': symbol,
                'intervalTime': interval,
                'limit': limit,
            },
            timeout=5
        )
        data = response.json()
        if data.get('retCode') == 0:
            records = data.get('result', {}).get('list', [])
            # Bybit returns newest first, reverse for chronological order
            return [float(item['openInterest']) for item in reversed(records)]
    except Exception as e:
        logger.error(f"Bybit OI recent error: {e}")
    return []


def fetch_long_short_recent(symbol=None, period='1h', limit=5):
    """Скорошни L/S съотношения от Bybit за real-time предсказания.

    Returns:
        Списък с float-ове (buy/sell ratio) в хронологичен ред. Празен при
        грешка.
    """
    if symbol is None:
        symbol = get_sym()['bybit']
    try:
        response = requests.get(
            'https://api.bybit.com/v5/market/account-ratio',
            params={
                'category': 'linear',
                'symbol': symbol,
                'period': period,
                'limit': limit,
            },
            timeout=5
        )
        data = response.json()
        if data.get('retCode') == 0:
            records = data.get('result', {}).get('list', [])
            # Convert to L/S ratio, reverse for chronological order
            ratios = []
            for item in reversed(records):
                buy = float(item['buyRatio'])
                sell = float(item['sellRatio'])
                ratios.append(buy / sell if sell > 0 else 1.0)
            return ratios
    except Exception as e:
        logger.error(f"Bybit L/S recent error: {e}")
    return []


def fetch_okx_open_interest_recent(inst_id='XRP-USDT-SWAP', period='1H', limit=25):
    """V3.0.11: Скорошни OI стойности от OKX (USA-достъпен).

    OKX OI endpoint изисква `instId` (пълно perp име, напр. `XRP-USDT-SWAP`)
    — НЕ `ccy`.

    Args:
        inst_id: OKX символ.
        period: Гранулация (case-sensitive: '5m','15m','30m','1H','4H','1D').
        limit: Брой бара.

    Returns:
        Списък в хронологичен ред (oldest first); празен при грешка.
    """
    try:
        url = (f"https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history"
               f"?instId={inst_id}&period={period}&limit={limit}")
        response = requests.get(url, timeout=5)
        if response.status_code != 200:
            return []
        try:
            payload = response.json()
        except ValueError:
            return []
        if payload.get('code') != '0':
            return []
        batch = payload.get('data', [])
        # OKX връща newest first — обръщаме за хронологичен ред
        return [float(row[1]) for row in reversed(batch)]
    except Exception as e:
        logger.debug(f"OKX OI recent error: {e}")
        return []


def fetch_okx_long_short_recent(ccy='XRP', period='1H', limit=13):
    """V3.0.11: Скорошни L/S съотношения от OKX (USA-достъпен).

    Различава се от OI endpoint-а — L/S приема `ccy` (короткото име на
    валутата), не `instId`.

    Returns:
        Списък с float-ове в хронологичен ред; празен при грешка.
    """
    try:
        url = (f"https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio"
               f"?ccy={ccy}&period={period}&limit={limit}")
        response = requests.get(url, timeout=5)
        if response.status_code != 200:
            return []
        try:
            payload = response.json()
        except ValueError:
            return []
        if payload.get('code') != '0':
            return []
        batch = payload.get('data', [])
        return [float(row[1]) for row in reversed(batch)]
    except Exception as e:
        logger.debug(f"OKX L/S recent error: {e}")
        return []


class DerivativesSnapshotCache:
    """V3.0.75 (derivatives проект, ml-doctor spec 24.07): единен snapshot на
    OI/L-S данните, опресняван най-много веднъж на refresh_s — вместо 12 живи
    HTTP заявки на predict (6× _build_realtime_X × 2 fetch-а), които: (а) ядяха
    ~2.8s мрежа на прогноза (~45% от надвремето на brain цикъла), (б) периодично
    удряха тих OKX 429 (връща [] БЕЗ лог) и (в) даваха РАЗЛИЧНИ стойности на
    6-те под-вектора в ЕДНА прогноза → изкуствено междумоделно разногласие
    (dispersion HOLD-ове).

    Семантика (урок 2026-05-03): остаряла-но-валидна стойност > прясна грешка
    > мълчалива нула. При провал старите стойности се пазят (брояч + WARNING
    на всеки 5-и провал); над hard_stale_s връщаме празно = старото поведение
    при провал (моделът е трениран на нули за тези колони).

    NB: символите са закотвени на XRP — паритет със стария код, който също
    фетчваше XRP derivatives независимо от активния символ.
    """

    def __init__(self, refresh_s=60, hard_stale_s=900):
        self._lock = threading.Lock()
        self.refresh_s = refresh_s
        self.hard_stale_s = hard_stale_s
        self._oi_vals = []
        self._ls_vals = []
        self._fetched_at = 0.0
        self._consecutive_failures = 0

    def _refresh_locked(self):
        oi = fetch_okx_open_interest_recent(inst_id='XRP-USDT-SWAP', period='1H', limit=25)
        if not oi:
            try:
                oi = fetch_open_interest_recent(symbol='XRPUSDT', interval='1h', limit=25)
            except Exception:
                oi = []
        ls = fetch_okx_long_short_recent(ccy='XRP', period='1H', limit=13)
        if not ls:
            try:
                ls = fetch_long_short_recent(symbol='XRPUSDT', period='1h', limit=13)
            except Exception:
                ls = []
        if oi or ls:
            if oi:
                self._oi_vals = oi
            if ls:
                self._ls_vals = ls
            self._fetched_at = time.time()
            self._consecutive_failures = 0
        else:
            self._consecutive_failures += 1
            if self._consecutive_failures % 5 == 0:
                logger.warning(f"DerivCache: {self._consecutive_failures} поредни "
                               f"неуспешни refresh-а (OKX+Bybit)")

    def get(self):
        """Връща (oi_vals, ls_vals, age_s, stale_flag).

        Мързеливо опреснява при age > refresh_s (първият викач на минутата
        плаща ~0.5s, останалите четат памет). Над hard_stale_s → празни списъци.
        """
        with self._lock:
            age = time.time() - self._fetched_at
            if age > self.refresh_s:
                self._refresh_locked()
                age = time.time() - self._fetched_at
            if self._fetched_at == 0 or age > self.hard_stale_s:
                return [], [], age, True
            return list(self._oi_vals), list(self._ls_vals), age, age > self.refresh_s


# Глобален инстанс — predict страната чете само оттук (apex_ensemble
# _get_current_derivatives). 2 HTTP заявки/минута общо, под OKX лимита.
derivatives_cache = DerivativesSnapshotCache()


def fetch_aggregated_ohlcv(timeframe='1h', limit=8760, use_parquet=True, symbol=None):
    """OHLCV с funding rate приложен на bar-ово ниво.

    Този fetcher е оркестратор:
    1. Опитва се да чете от Parquet кеш (бързо).
    2. Допълва от REST само липсващите свещи.
    3. Сваля funding history и го прилага на всеки бар чрез
       `bisect.bisect_right` (последно известно funding преди ts).

    Защо bisect, а не dict lookup: funding-ът е на 8h, но bar-овете на 1h
    → трябва forward-fill. Sorted list + bisect = O(log N) за всеки bar.

    Args:
        timeframe: '1h', '4h', '15m'.
        limit: Брой бара в върнатия списък.
        use_parquet: Опитваме се с Parquet кеша.
        symbol: CCXT символ; None → от config.

    Returns:
        Списък от [ts_ms, open, high, low, close, vol, funding_rate].
    """
    if symbol is None:
        from apex_config import SYMBOL_TAPE as _st
        symbol = _st
    parquet_store = None
    cached_data = []

    # Try Parquet cache first
    if use_parquet:
        try:
            from apex_storage import ParquetStore
            parquet_store = ParquetStore()
            cached_data = parquet_store.read_candles(symbol, timeframe)
        except ImportError:
            pass
        except Exception as e:
            logger.error(f"Parquet read error: {e}")

    try:
        # V3.0.74 (Ремонт 2, бъг 1а): застоял Parquet кеш тровеше верификацията —
        # априлски XRP кеш (2100 реда > limit) се връщаше "успешно" месеци наред
        # и 1H verify умря тихо. Кешът е валиден САМО ако последната свещ е в
        # рамките на 2 периода от сега; иначе пада към REST gap-fill логиката.
        _tf_ms = {'1m': 60_000, '5m': 300_000, '15m': 900_000,
                  '1h': 3_600_000, '4h': 14_400_000, '1d': 86_400_000}.get(timeframe, 3_600_000)
        _cache_fresh = bool(cached_data) and \
            (cached_data[-1][0] >= (time.time() * 1000 - 2 * _tf_ms))
        if cached_data and len(cached_data) >= limit and _cache_fresh:
            # We have enough cached data
            logger.debug(f"Using {len(cached_data)} cached candles from Parquet")
            return cached_data[-limit:]
        if cached_data and not _cache_fresh:
            # V3.0.74 (qa B1): застоял кеш НЕ се мержи с REST резултата —
            # слепването дава поредица с многомесечна ДУПКА по средата (тихо
            # отравя ATR/EMA/фийчъри). Пълен fresh REST fetch; при REST провал
            # връщаме [] (честен провал) вместо отровен кеш.
            logger.warning(f"Parquet cache for {symbol} {timeframe} is STALE "
                           f"(last candle {(time.time()*1000 - cached_data[-1][0]) / 3_600_000:.1f}h old) — full REST refetch, cache discarded for this call")
            cached_data = []

        # Fetch from REST (only what we need)
        rest_limit = limit
        # V3.0.74 (Ремонт 2, бъг 1а): gap-оптимизацията САМО при свеж кеш.
        # Застоял кеш > limit даваше отрицателен rest_limit → счупен REST fetch
        # → fallback пак към отровения кеш. При stale: пълен fresh fetch.
        if cached_data and _cache_fresh:
            # Only fetch the gap
            last_cached_ts = cached_data[-1][0]
            rest_limit = min(limit, limit - len(cached_data) + 100)  # +100 overlap for safety
            rest_limit = max(rest_limit, 50)  # никога ≤0 (кеш по-голям от limit)

        main_ohlcv = None
        for _attempt in range(3):
            try:
                main_ohlcv = exchange.fetch_ohlcv(
                    symbol, timeframe=timeframe, limit=rest_limit
                )
                break
            except Exception as _e:
                if _attempt < 2:
                    logger.warning(f"OHLCV fetch retry {_attempt+1}/3: {_e}")
                    time.sleep(2 * (_attempt + 1))
                else:
                    raise
        if not main_ohlcv:
            return cached_data[-limit:] if cached_data else []

        funding_map = fetch_funding_history(limit=3000)
        sorted_funding_times = sorted(funding_map.keys())

        processed_data = []
        for row in main_ohlcv:
            ts, op, hi, lo, cl, vo = row[0], row[1], row[2], row[3], row[4], row[5]

            idx = bisect.bisect_right(sorted_funding_times, ts)
            last_known = 0.0001
            if idx > 0:
                last_ts = sorted_funding_times[idx - 1]
                last_known = funding_map[last_ts]

            processed_data.append([ts, op, hi, lo, cl, vo, last_known])

        # Append to Parquet cache
        if parquet_store and processed_data:
            try:
                added = parquet_store.append_candles(symbol, timeframe, processed_data)
                if added > 0:
                    logger.info(f"Parquet: Cached {added} new candles")
            except Exception as e:
                logger.error(f"Parquet append error: {e}")

        # Merge cached + new, deduplicate by timestamp
        if cached_data:
            all_data = cached_data + processed_data
            seen_ts = set()
            deduplicated = []
            for row in all_data:
                ts = row[0]
                if ts not in seen_ts:
                    seen_ts.add(ts)
                    deduplicated.append(row)
            deduplicated.sort(key=lambda x: x[0])
            return deduplicated[-limit:]

        return processed_data
    except Exception as e:
        logger.error(f"Data Fetch Error: {e}")
        return cached_data[-limit:] if cached_data else []


def fetch_yfinance_ohlcv(symbol=None, interval="1h", period="730d"):
    """Историческо OHLCV от Yahoo Finance — резервен път за бектестинг.

    Yahoo не дава funding rate → попълваме с 0.0001 (неутрално) на всеки
    бар, за паритет с останалите 7-колонни fetcher-и.

    Ограничения на Yahoo за hourly:
    - period максимум ~730 дни (~17500 свещи).
    - Aggregator-и могат да оставят дупки → за надеждна история използвай
      Bitget direct (`fetch_bitget_paginated_ohlcv`).

    Args:
        symbol: Yahoo тикер ('BTC-USD', 'XRP-USD'); None → от config.
        interval: '1h', '1d' (Yahoo конвенция, не CCXT).
        period: Период като низ ('730d', '1y').

    Returns:
        Списък от 7-колонни редове или празен списък при грешка.
    """
    if symbol is None:
        symbol = get_sym()['yfinance']
    try:
        import yfinance as yf

        logger.info(f"yfinance: Downloading {symbol} {interval} data (period={period})...")
        df = yf.download(symbol, period=period, interval=interval, progress=False)

        if df is None or df.empty:
            logger.warning("yfinance: No data returned")
            return []

        # Flatten MultiIndex columns if present (yfinance >= 0.2.31)
        if hasattr(df.columns, 'levels') and len(df.columns.levels) > 1:
            df.columns = df.columns.get_level_values(0)

        data = []
        for idx, row in df.iterrows():
            ts = int(idx.timestamp() * 1000)  # Convert to ms
            data.append([
                ts,
                float(row['Open']),
                float(row['High']),
                float(row['Low']),
                float(row['Close']),
                float(row['Volume']),
                0.0001,  # neutral funding rate
            ])

        logger.info(f"yfinance: Got {len(data)} candles "
                    f"({data[0][0]} -> {data[-1][0]})" if data else "yfinance: empty")
        return data

    except ImportError:
        logger.error("yfinance not installed: pip install yfinance")
        return []
    except Exception as e:
        logger.error(f"yfinance fetch error: {e}")
        return []


def fetch_okx_funding_rate_bulk(symbol='XRP-USDT-SWAP', days=1095):
    """V3.0.8: Bulk funding rates от OKX (USA-достъпен заместник на Bybit).

    Funding се плаща на всеки 8 часа (3x на ден). 3 години ≈ 3285 записа.

    Args:
        symbol: OKX perp символ.
        days: Прозорец назад (default 1095 = 3 години).

    Returns:
        Dict `{timestamp_ms: funding_rate (float)}`.
    """
    import time as _time
    base_url = "https://www.okx.com/api/v5/public/funding-rate-history"
    cutoff_ms = int(_time.time() * 1000) - (days * 24 * 3600 * 1000)
    after = int(_time.time() * 1000)
    result = {}
    try:
        while after > cutoff_ms:
            url = f"{base_url}?instId={symbol}&after={after}&limit=100"
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                logger.warning(f"OKX funding HTTP {resp.status_code}")
                break
            payload = resp.json()
            if payload.get('code') != '0':
                logger.warning(f"OKX funding API error: {payload.get('msg', 'unknown')}")
                break
            batch = payload.get('data', [])
            if not batch:
                break
            for row in batch:
                ts = int(row['fundingTime'])
                rate = float(row['fundingRate'])
                result[ts] = rate
            after = int(batch[-1]['fundingTime'])
            if len(batch) < 100:
                break
            _time.sleep(0.2)  # 5 req/s, well within OKX limit (10 req/2s)
        logger.info(f"OKX funding bulk: fetched {len(result)} data points ({days}d requested)")
        return result
    except Exception as e:
        logger.error(f"OKX funding bulk error: {e}")
        return result


def fetch_okx_open_interest_bulk(symbol='XRP-USDT-SWAP', period='1H', days=730):
    """
    V3.0.11: Fetch historical OI from OKX (USA-accessible).
    Endpoint: /api/v5/rubik/stat/contracts/open-interest-history
    OKX OI endpoint requires instId (full perp symbol, e.g. XRP-USDT-SWAP).
    Period values: '5m','15m','30m','1H','4H','1D'.
    Returns dict: {timestamp_ms: open_interest}
    """
    import time as _time
    base_url = "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history"
    cutoff_ms = int(_time.time() * 1000) - (days * 24 * 3600 * 1000)
    after = int(_time.time() * 1000)
    result = {}
    try:
        for _ in range(200):
            if after <= cutoff_ms:
                break
            url = f"{base_url}?instId={symbol}&period={period}&after={after}&limit=100"
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                logger.warning(f"OKX OI HTTP {resp.status_code}")
                break
            try:
                payload = resp.json()
            except ValueError:
                logger.warning("OKX OI returned non-JSON (HTML?)")
                break
            if payload.get('code') != '0':
                logger.warning(f"OKX OI API error: {payload.get('msg', 'unknown')}")
                break
            batch = payload.get('data', [])
            if not batch:
                break
            # OKX OI history format: [ts, oi_ccy, oi_usd]
            for row in batch:
                ts = int(row[0])
                oi_val = float(row[1])  # OI in contracts (base currency)
                result[ts] = oi_val
            oldest = int(batch[-1][0])
            if oldest >= after:
                break
            after = oldest
            if len(batch) < 100:
                break
            _time.sleep(0.15)
        logger.info(f"OKX OI bulk: fetched {len(result)} data points ({days}d requested)")
        return result
    except Exception as e:
        logger.error(f"OKX OI bulk error: {e}")
        return result


def fetch_okx_long_short_bulk(symbol='XRP-USDT-SWAP', period='1H', days=730):
    """
    V3.0.11: Fetch historical L/S account ratio from OKX (USA-accessible).
    Endpoint: /api/v5/rubik/stat/contracts/long-short-account-ratio
    Returns dict: {timestamp_ms: long_short_ratio}
    """
    import time as _time
    ccy = symbol.split('-')[0] if '-' in symbol else symbol
    base_url = "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio"
    cutoff_ms = int(_time.time() * 1000) - (days * 24 * 3600 * 1000)
    after = int(_time.time() * 1000)
    result = {}
    try:
        for _ in range(200):
            if after <= cutoff_ms:
                break
            url = f"{base_url}?ccy={ccy}&period={period}&after={after}&limit=100"
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                logger.warning(f"OKX L/S HTTP {resp.status_code}")
                break
            try:
                payload = resp.json()
            except ValueError:
                logger.warning("OKX L/S returned non-JSON (HTML?)")
                break
            if payload.get('code') != '0':
                logger.warning(f"OKX L/S API error: {payload.get('msg', 'unknown')}")
                break
            batch = payload.get('data', [])
            if not batch:
                break
            # OKX L/S format: [ts, ls_ratio]
            for row in batch:
                ts = int(row[0])
                ls_ratio = float(row[1])
                result[ts] = ls_ratio
            oldest = int(batch[-1][0])
            if oldest >= after:
                break
            after = oldest
            if len(batch) < 100:
                break
            _time.sleep(0.15)
        logger.info(f"OKX L/S bulk: fetched {len(result)} data points ({days}d requested)")
        return result
    except Exception as e:
        logger.error(f"OKX L/S bulk error: {e}")
        return result


def fetch_okx_paginated_ohlcv(symbol='XRP-USDT-SWAP', interval='1h', years=3):
    """V3.1: Многогодишно OHLCV от OKX Futures Swap (USA-достъпен).

    Работи от USA без VPN — за разлика от Binance/Bybit. Връща същия
    7-колонен формат както останалите fetchers.

    OKX bar mapping: '1h' → '1H', '4h' → '4H', '15m' → '15m' (case-sensitive).
    Rate limit: 20 req / 2s. Пагинация чрез `after=<oldest_ms>` (назад
    във времето).

    Args:
        symbol: OKX perp символ.
        interval: CCXT-стилово име ('1h', '4h', '15m').
        years: Колко години назад.

    Returns:
        Списък от 7-колонни редове в ascending хронологичен ред.
    """
    import time as _time
    bar_map = {'1h': '1H', '4h': '4H', '15m': '15m', '1H': '1H', '4H': '4H'}
    bar = bar_map.get(interval, interval)
    limit = 300
    total_candles = years * 365 * (24 if bar == '1H' else (6 if bar == '4H' else 96))
    after = int(_time.time() * 1000)
    all_data = []

    logger.info(f"OKX paginated fetch: {symbol} {bar} {years}y target={total_candles} candles")

    try:
        while len(all_data) < total_candles:
            url = (
                f"https://www.okx.com/api/v5/market/history-candles"
                f"?instId={symbol}&bar={bar}&after={after}&limit={limit}"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                logger.warning(f"OKX HTTP {resp.status_code}")
                break
            payload = resp.json()
            if payload.get('code') != '0':
                logger.warning(f"OKX API error: {payload.get('msg', 'unknown')}")
                break
            batch = payload.get('data', [])
            if not batch:
                break
            # OKX format: [ts_ms, open, high, low, close, vol_contracts, vol_base, vol_quote, confirm]
            for k in batch:
                all_data.append([
                    int(k[0]),       # timestamp ms
                    float(k[1]),     # open
                    float(k[2]),     # high
                    float(k[3]),     # low
                    float(k[4]),     # close
                    float(k[5]),     # volume (contracts)
                    0.0001,          # funding rate (neutral placeholder — matches Binance helper)
                ])
            # Next page: before the oldest we got (batch is newest-first)
            after = int(batch[-1][0])
            if len(batch) < limit:
                break  # reached beginning of available history
            _time.sleep(0.15)  # ~6.6 req/sec, well within OKX public rate limit

        all_data.sort(key=lambda x: x[0])  # ascending order
        logger.info(f"OKX paginated: got {len(all_data)} candles for {symbol} {bar}")
        return all_data

    except Exception as e:
        logger.error(f"OKX paginated fetch error: {e}")
        return all_data  # return partial if any


def fetch_bitget_paginated_ohlcv(symbol=None, interval='1h', years=3, use_cache=True, cache_max_age_h=24, cache_suffix=''):
    """
    V3.0.10: Fetch multi-year OHLCV directly from Bitget USDT-M perpetual (execution venue).
    Eliminates OKX -> Bitget data drift -- training data = execution data.

    V3.0.15 (Plan C Phase 2): Added optional disk cache (cache_bitget_<tf>.pkl) to
    speed up repeated training runs. Cache is invalidated after `cache_max_age_h` hours.

    Uses raw HTTP to Bitget Mix V2 history-candles endpoint:
      https://api.bitget.com/api/v2/mix/market/history-candles

    Endpoint specifics (tested 2026-04-23):
    - max limit per call = 200 (ccxt silently enforces same when using `since`)
    - Backward pagination via endTime parameter (moving `cursor` back in time)
    - Granularity: '1H' / '4H' / '15m' (caps are Bitget convention)

    Cache file format: pickle (matches existing cache_binance_*.pkl convention from
    fetch_binance_paginated_ohlcv at line ~979). Pickle used for parity with the
    legacy code path; cache files are local-only artifacts written by this module.

    Returns [ts_ms, open, high, low, close, volume, funding_rate_placeholder].
    """
    import time as _time
    import requests

    # Bitget native symbol format (different from ccxt!)
    if symbol is None:
        bitget_symbol = 'XRPUSDT'
    else:
        # If user passed ccxt format ('XRP/USDT:USDT'), strip to raw
        bitget_symbol = symbol.split('/')[0] + 'USDT' if '/' in symbol else symbol

    # Bitget granularity naming: '1m','5m','15m','30m','1H','4H','6H','12H','1D'
    gran_map = {'15m': '15m', '1h': '1H', '4h': '4H'}
    granularity = gran_map.get(interval, '1H')

    tf_candle_sec = {'1h': 3600, '4h': 14400, '15m': 900}.get(interval, 3600)
    tf_ms = tf_candle_sec * 1000
    total_candles = int(years * 365 * 86400 / tf_candle_sec)
    limit = 200  # Bitget V2 history-candles hard cap
    now_ms = int(_time.time() * 1000)

    # V3.0.15: Disk cache check (cache_bitget_<tf>.pkl in module dir)
    # NOTE: легасити cache_binance_*.pkl файлове вече не се auto-load-ват;
    # безопасно за изтриване.
    if use_cache:
        try:
            import os as _os, pickle as _pickle  # noqa: S403 (паритет с cache_binance pattern)
            module_dir = _os.path.dirname(_os.path.abspath(__file__))
            _suffix = f"_{cache_suffix}" if cache_suffix else ""
            _cache = _os.path.join(module_dir, f"cache_bitget_{interval}{_suffix}.pkl")
            if _os.path.exists(_cache):
                _age_h = (_time.time() - _os.path.getmtime(_cache)) / 3600.0
                if _age_h < cache_max_age_h:
                    with open(_cache, 'rb') as _f:
                        _cached = _pickle.load(_f)  # noqa: S301 (locally-written file)
                    if _cached and len(_cached) > 100:
                        logger.info(f"Bitget cache-hit ({interval}{_suffix}): {len(_cached)} candles "
                                    f"(age={_age_h:.1f}h, max={cache_max_age_h}h)")
                        return _cached
                else:
                    logger.info(f"Bitget cache stale ({interval}{_suffix}): age={_age_h:.1f}h > "
                                f"{cache_max_age_h}h, re-fetching")
        except Exception as _e:
            logger.warning(f"Bitget cache read failed ({interval}): {_e}, proceeding to live fetch")

    logger.info(f"Bitget paginated fetch (V2 raw HTTP): {bitget_symbol} {granularity} {years}y "
                f"target={total_candles} candles")

    endpoint = 'https://api.bitget.com/api/v2/mix/market/history-candles'
    all_data = []
    cursor_end = now_ms  # Backwards pagination: endTime cursor moves older
    calls = 0

    try:
        while len(all_data) < total_candles:
            cursor_start = cursor_end - (limit * tf_ms)
            params = {
                'symbol': bitget_symbol,
                'productType': 'usdt-futures',
                'granularity': granularity,
                'startTime': str(cursor_start),
                'endTime': str(cursor_end),
                'limit': str(limit),
            }
            try:
                response = requests.get(endpoint, params=params, timeout=15)
                json_data = response.json()
                if json_data.get('code') != '00000':
                    logger.warning(f"Bitget API returned code={json_data.get('code')} msg={json_data.get('msg')}")
                    break
                batch = json_data.get('data', []) or []
            except Exception as fe:
                logger.warning(f"Bitget HTTP batch error: {fe}")
                break

            if not batch:
                logger.info(f"Bitget reached end of history at cursor_end={cursor_end}")
                break

            # V2 history-candles format: [ts_ms, open, high, low, close, volume_base, volume_quote]
            for k in batch:
                all_data.append([
                    int(k[0]),
                    float(k[1]),
                    float(k[2]),
                    float(k[3]),
                    float(k[4]),
                    float(k[5]),
                    0.0001,  # funding rate placeholder — consistent with OKX/Binance helpers
                ])

            # Move cursor backwards — start from oldest ts we received
            oldest_ts = min(int(k[0]) for k in batch)
            new_cursor_end = oldest_ts
            if new_cursor_end >= cursor_end:
                # No progress — would loop forever
                break
            cursor_end = new_cursor_end
            calls += 1

            if calls > 500:
                # Safety: avoid infinite loops
                logger.warning(f"Bitget fetcher exceeded 500 calls — stopping")
                break

            _time.sleep(0.3)  # ~3.3 req/sec, well under Bitget ~10/sec limit

        # De-duplicate and sort ascending
        if all_data:
            seen = set()
            deduped = []
            for row in all_data:
                if row[0] not in seen:
                    seen.add(row[0])
                    deduped.append(row)
            deduped.sort(key=lambda x: x[0])
            all_data = deduped

        logger.info(f"Bitget paginated: got {len(all_data)} candles for {bitget_symbol} "
                    f"{granularity} ({calls} calls)")

        # V3.0.15: Записваме кеш за бърз следващ старт (локално, gitignored).
        # Кешираме само ако имаме достатъчно свещи за да си струва (>=2000 за 1h).
        if use_cache and all_data and len(all_data) >= 2000:
            try:
                import os as _os, pickle as _pickle  # noqa: S403 (локален cache файл, паритет с binance helper)
                module_dir = _os.path.dirname(_os.path.abspath(__file__))
                _suffix = f"_{cache_suffix}" if cache_suffix else ""
                _cache = _os.path.join(module_dir, f"cache_bitget_{interval}{_suffix}.pkl")
                with open(_cache, 'wb') as _f:
                    _pickle.dump(all_data, _f)
                logger.info(f"Bitget cache written ({interval}{_suffix}): {len(all_data)} candles to {_cache}")
            except Exception as _ce:
                logger.warning(f"Bitget cache write failed ({interval}): {_ce}")

        return all_data

    except Exception as e:
        logger.error(f"Bitget paginated fetch error: {e}")
        return all_data  # partial OK


def fetch_binance_paginated_ohlcv(symbol=None, interval='1h', years=3):
    """
    V9.1: Fetch multi-year 1H OHLCV from Binance Futures via pagination.
    Bypasses yfinance 730-day limit. Returns same format as fetch_yfinance_ohlcv.
    years=3 -> ~26,280 candles (vs yfinance's ~17,520 max).

    V3.0.10-EXP (2026-04-23): Cache-first -- ako cache_binance_{interval}.pkl
    sashtestvuva v modula's dir, zarezhda ot tam (raboti offline bez VPN).

    V3.0.15 (Plan C Phase 2, 2026-04-25): DEMOTED to Priority 2 in
    `_prepare_training_data`. Bitget direct V2 (apex_data.fetch_bitget_paginated_ohlcv)
    is now Priority 1 -- it matches the execution venue, eliminates training/runtime
    drift, and works without VPN. This function is retained as a fallback for
    machines that already have cache_binance_*.pkl on disk and need offline training.
    SAFE TO DELETE legacy cache_binance_*.pkl files; they will no longer be
    auto-consumed at training start.
    """
    # Cache check — критично за USA users без активен VPN
    try:
        import os as _os, pickle as _pickle
        module_dir = _os.path.dirname(_os.path.abspath(__file__))
        _cache = _os.path.join(module_dir, f"cache_binance_{interval}.pkl")
        if _os.path.exists(_cache):
            with open(_cache, 'rb') as _f:
                _cached = _pickle.load(_f)
            if _cached and len(_cached) > 100:
                logger.info(f"Binance cache-hit ({interval}): {len(_cached)} candles from {_cache}")
                return _cached
    except Exception as _e:
        logger.warning(f"Binance cache read failed ({interval}): {_e} — falling back to live fetch")

    if symbol is None:
        symbol = get_sym().get('binance_futures', 'XRPUSDT')
    try:
        import time as _time
        limit = 1000
        # V3.0.10-EXP fix: total_candles зависи от interval (преди: винаги × 24 за 1h)
        _interval_hours = {'1m': 1/60, '5m': 1/12, '15m': 0.25, '30m': 0.5,
                           '1h': 1, '2h': 2, '4h': 4, '6h': 6, '12h': 12, '1d': 24}.get(interval, 1)
        total_candles = int(years * 365 * 24 / _interval_hours)
        end_ms = int(_time.time() * 1000)
        all_data = []

        logger.info(f"Binance paginated fetch: {symbol} {interval} {years}y target={total_candles} candles")

        while len(all_data) < total_candles:
            url = (
                f"https://fapi.binance.com/fapi/v1/klines"
                f"?symbol={symbol}&interval={interval}&limit={limit}&endTime={end_ms}"
            )
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                break
            batch = resp.json()
            if not batch:
                break
            # Binance klines: [open_time, open, high, low, close, volume, ...]
            for k in batch:
                all_data.append([
                    int(k[0]),       # timestamp ms
                    float(k[1]),     # open
                    float(k[2]),     # high
                    float(k[3]),     # low
                    float(k[4]),     # close
                    float(k[5]),     # volume
                    0.0001,          # funding rate (neutral placeholder)
                ])
            end_ms = int(batch[0][0]) - 1  # go further back
            if len(batch) < limit:
                break  # reached beginning of data

        all_data.sort(key=lambda x: x[0])  # ascending order
        logger.info(f"Binance paginated: got {len(all_data)} candles for {symbol}")
        return all_data

    except Exception as e:
        logger.error(f"Binance paginated fetch error: {e}")
        return []


def fetch_btc_ohlcv_bulk(interval='1h', days=730):
    """1B: Fetch BTC historical closes for cross-asset features.

    Returns dict {timestamp_ms: close_price}.

    Sprint 3 Fix #4 (2026-04-26): Switched primary source from yfinance to Bitget
    USDT-perp BTCUSDT (matches our execution venue's BTC perp). yfinance retained
    as last-resort fallback.

    Why yfinance was unreliable:
      - period >= "730d" silently truncated to ~17,500 1h bars
      - aggregator gaps cause empty dict → all-zero cross-asset features
      - rate limits trigger silent failures with no error code

    Bitget direct gives us:
      - same venue as XRP execution data (no cross-source drift)
      - guaranteed 24/7 crypto candles, no aggregator gaps
      - cached on disk as cache_bitget_<interval>_BTCUSDT.pkl (separate from XRP cache)
    """
    # ---- Primary: Bitget direct (same exchange we trade on) ----
    try:
        years_needed = max(1, int(days / 365) + 1)  # round up; cap by yfinance hourly limit
        bitget_data = fetch_bitget_paginated_ohlcv(
            symbol='BTCUSDT',
            interval=interval,
            years=years_needed,
            use_cache=True,
            cache_max_age_h=24,
            cache_suffix='BTCUSDT',  # avoid overwriting the XRP cache
        )
        if bitget_data and len(bitget_data) >= 100:
            # Trim to requested window: keep only candles within last `days`
            cutoff_ms = int((time.time() - days * 86400) * 1000)
            result = {int(row[0]): float(row[4]) for row in bitget_data if int(row[0]) >= cutoff_ms}
            if len(result) >= 100:
                logger.info(f"Bitget BTC: Got {len(result)} BTC candles "
                            f"(window={days}d, interval={interval})")
                return result
            else:
                logger.warning(f"Bitget BTC: only {len(result)} candles inside {days}d window — "
                               f"falling back to yfinance")
        else:
            logger.warning(f"Bitget BTC fetch returned {len(bitget_data) if bitget_data else 0} candles "
                           f"— falling back to yfinance")
    except Exception as e:
        logger.warning(f"Bitget BTC fetch failed: {e} — falling back to yfinance")

    # ---- Fallback: yfinance (legacy path; kept for resilience if Bitget endpoint is down) ----
    try:
        import yfinance as yf

        period = f"{days}d"
        logger.info(f"yfinance fallback: Downloading BTC-USD {interval} (period={period})...")
        df = yf.download("BTC-USD", period=period, interval=interval, progress=False)

        if df is None or df.empty:
            logger.warning("yfinance: No BTC data returned")
            return {}

        if hasattr(df.columns, 'levels') and len(df.columns.levels) > 1:
            df.columns = df.columns.get_level_values(0)

        result = {}
        for idx, row in df.iterrows():
            ts = int(idx.timestamp() * 1000)
            result[ts] = float(row['Close'])

        logger.info(f"yfinance fallback: Got {len(result)} BTC candles")
        return result

    except ImportError:
        logger.warning("yfinance not installed for BTC fallback")
        return {}
    except Exception as e:
        logger.warning(f"BTC yfinance fallback error: {e}")
        return {}


# ==========================================
# V3.0: MARKET MICROSTRUCTURE DATA
# ==========================================

def fetch_futures_basis():
    """
    V3.0: Futures basis (perp premium/discount vs spot) from Bitget.
    Returns dict with basis_pct, spot_price, perp_price, index_price, funding_rate.
    Positive basis = premium (longs crowded). Negative = discount (shorts crowded).
    """
    try:
        r_spot = requests.get(
            "https://api.bitget.com/api/v2/spot/market/tickers",
            params={"symbol": "XRPUSDT"}, timeout=3
        ).json()
        r_perp = requests.get(
            "https://api.bitget.com/api/v2/mix/market/ticker",
            params={"productType": "USDT-FUTURES", "symbol": "XRPUSDT"}, timeout=3
        ).json()

        spot_price = float(r_spot['data'][0]['lastPr'])
        perp = r_perp['data'][0]
        perp_price = float(perp['lastPr'])
        index_price = float(perp['indexPrice'])
        funding_rate = float(perp['fundingRate'])

        basis_pct = (perp_price - spot_price) / spot_price * 100

        return {
            'spot_price': spot_price,
            'perp_price': perp_price,
            'index_price': index_price,
            'basis_pct': basis_pct,
            'funding_rate': funding_rate,
        }
    except Exception as e:
        logger.error(f"Basis fetch error: {e}")
        return None


def fetch_spot_perp_volume():
    """
    V3.0: Spot vs Perpetual 24h volume from Bitget.
    Returns dict with spot_vol, perp_vol, ratio, oi_contracts.
    High ratio (>15x) = speculative/leverage-driven (fragile).
    Low ratio (<6x) = organic (sustainable).
    """
    try:
        r_spot = requests.get(
            "https://api.bitget.com/api/v2/spot/market/tickers",
            params={"symbol": "XRPUSDT"}, timeout=3
        ).json()
        r_perp = requests.get(
            "https://api.bitget.com/api/v2/mix/market/ticker",
            params={"productType": "USDT-FUTURES", "symbol": "XRPUSDT"}, timeout=3
        ).json()

        spot_vol = float(r_spot['data'][0]['quoteVolume'])
        perp_data = r_perp['data'][0]
        perp_vol = float(perp_data['quoteVolume'])
        oi_contracts = float(perp_data['holdingAmount'])

        ratio = perp_vol / spot_vol if spot_vol > 0 else 0.0

        return {
            'spot_vol': spot_vol,
            'perp_vol': perp_vol,
            'ratio': ratio,
            'oi_contracts': oi_contracts,
        }
    except Exception as e:
        logger.error(f"Spot/Perp volume error: {e}")
        return None


def fetch_daily_ohlcv_for_macro(symbol=None, limit=220):
    """
    V3.0: Fetch daily OHLCV for macro trend (200 SMA check).
    Uses Bitget spot candles.
    Returns list of [timestamp, open, high, low, close, volume].
    """
    if symbol is None:
        symbol = "XRPUSDT"
    try:
        # Bitget V2 spot candles — granularity '1Dutc' = дневни UTC свещи
        response = requests.get(
            "https://api.bitget.com/api/v2/spot/market/candles",
            params={"symbol": symbol, "granularity": "1Dutc", "limit": str(limit)},
            timeout=10
        ).json()
        candles = response.get('data', [])
        if not candles:
            return []
        # Bitget returns: [timestamp, open, high, low, close, baseVol, quoteVol]
        # Already chronological (oldest first)
        result = []
        for c in candles:
            result.append([
                int(c[0]),        # timestamp ms
                float(c[1]),      # open
                float(c[2]),      # high
                float(c[3]),      # low
                float(c[4]),      # close
                float(c[5]),      # volume
            ])
        return result
    except Exception as e:
        logger.error(f"Daily OHLCV error: {e}")
        return []


def resample_ohlcv_2d(daily_candles):
    """V3.0.59: Ресемплва 1D свещи в 2D (2-дневни) за PATH 5 Green Diamond.

    Bitget няма native 2D свещи (само 1d/3d/1w), затова групираме 1D по двойки.

    Alignment (КРИТИЧНО за TV parity): 2D барът започва на ЧЕТЕН epoch ден
    (ts_ms // 86400000 % 2 == 0). Това дава СТАБИЛЕН календарен alignment, който
    НЕ се плъзга всеки ден (за разлика от "последните 2 дни назад"). TradingView
    може да ползва друг origin — затова при първо включване СВЕРИ визуално
    последните Green Diamond дати с TV 2D график; ако са изместени с 1 ден,
    обърни четността тук (`% 2 == 1`).

    Args:
        daily_candles: list [ts_ms, open, high, low, close, volume] хронологично.

    Returns:
        list [ts_ms, open, high, low, close, volume] 2D свещи, хронологично.
        OHLC агрегация: open=първи, high=max, low=min, close=последен, vol=сума.
    """
    if not daily_candles:
        return []
    buckets = {}
    order = []
    for c in daily_candles:
        epoch_day = int(c[0]) // 86400000
        bucket_day = epoch_day - (epoch_day % 2)  # подравни към четен epoch ден
        b = buckets.get(bucket_day)
        if b is None:
            buckets[bucket_day] = [bucket_day * 86400000,
                                   float(c[1]), float(c[2]), float(c[3]),
                                   float(c[4]), float(c[5])]
            order.append(bucket_day)
        else:
            b[2] = max(b[2], float(c[2]))   # high
            b[3] = min(b[3], float(c[3]))   # low
            b[4] = float(c[4])              # close (последен ден в кофата)
            b[5] += float(c[5])             # volume сума
    return [buckets[k] for k in sorted(order)]


def compute_macro_trend(daily_candles):
    """
    V3.0: Compute macro trend from daily OHLCV.
    Returns dict with sma200, above_sma200, trend_direction, daily_change_pct.
    """
    if not daily_candles or len(daily_candles) < 50:
        return None

    closes = [c[4] for c in daily_candles]
    current = closes[-1]

    # 200 SMA (or as many as available)
    sma_len = min(200, len(closes))
    sma200 = sum(closes[-sma_len:]) / sma_len

    # 50 SMA for trend direction
    sma50 = sum(closes[-50:]) / 50 if len(closes) >= 50 else sma200

    # EMA 21 на дневни свещи — за по-краткосрочна посока
    # k_value = alpha константа за EMA(span=21): 2 / (21 + 1) = 2/22
    ema21 = closes[0]
    k_value = 2 / 22
    for c in closes[1:]:
        ema21 = c * k_value + ema21 * (1 - k_value)

    above_sma200 = current > sma200
    daily_change = (current - closes[-2]) / closes[-2] * 100 if len(closes) >= 2 else 0

    # Trend direction
    if sma50 > sma200 and current > ema21:
        direction = 'UP'
    elif sma50 < sma200 and current < ema21:
        direction = 'DOWN'
    else:
        direction = 'NEUTRAL'

    return {
        'sma200': round(sma200, 4),
        'sma50': round(sma50, 4),
        'ema21': round(ema21, 4),
        'current': current,
        'above_sma200': above_sma200,
        'direction': direction,
        'daily_change_pct': round(daily_change, 2),
        'dist_to_sma200_pct': round((current - sma200) / sma200 * 100, 1),
    }


# ==========================================
# ORDER FLOW ANALYZER (Rec 6: deque)
# ==========================================

class OrderFlowAnalyzer:
    """Класификация на агресивна страна в потока от сделки.

    Поддържа bounded история (deque, max=1000) от изпълнените сделки и
    предоставя две функции:
    - `get_aggressive_ratio`: дял на агресивните купувачи (taker buys)
      в последните N сделки.
    - `detect_absorption`: дали една цена концентрира > threshold от обема
      (силен ценов магнит / поглъщане).

    Attributes:
        symbol: Символът върху който се наблюдава потокът.
        trades_history: deque с последните 1000 сделки.
    """

    def __init__(self, symbol):
        self.symbol = symbol
        # Rec 6: deque вместо list с ръчно trimming
        self.trades_history = deque(maxlen=1000)

    def add_trade(self, trade):
        """Добавя сделка в буфера (eviction при > maxlen)."""
        self.trades_history.append(trade)

    def get_aggressive_ratio(self, lookback=100):
        """Дял на агресивните купувачи в последните N сделки.

        Args:
            lookback: Колко скорошни сделки да гледаме.

        Returns:
            Float в [0, 1]: 0.5 = балансирано, > 0.5 = повече buy aggressors.
        """
        if len(self.trades_history) < lookback:
            lookback = len(self.trades_history)

        if lookback == 0:
            return 0.5

        recent = list(self.trades_history)[-lookback:]
        buy_volume = sum(
            t.get('amount', 0) for t in recent if t.get('side') == 'buy'
        )
        sell_volume = sum(
            t.get('amount', 0) for t in recent if t.get('side') == 'sell'
        )

        total = buy_volume + sell_volume
        if total == 0:
            return 0.5

        return buy_volume / total

    def detect_absorption(self, threshold=0.8):
        """Засича absorption — една цена поема > threshold от обема.

        Идеята: когато > 80% от обема на последните 50 сделки минава през
        една и съща цена, това е знак за силен limit order (поглъщане) на
        тази цена. Често предхожда reversal.

        Args:
            threshold: Дял на обема за да броим за absorption (default 0.8).

        Returns:
            Tuple `(detected, price, side)`. При липса на absorption:
            `(False, None, None)`.
        """
        if len(self.trades_history) < 50:
            return False, None, None

        recent = list(self.trades_history)[-50:]

        price_counts = {}
        for t in recent:
            price = round(t.get('price', 0), 6)
            if price not in price_counts:
                price_counts[price] = {'count': 0, 'volume': 0}
            price_counts[price]['count'] += 1
            price_counts[price]['volume'] += t.get('amount', 0)

        total_volume = sum(d['volume'] for d in price_counts.values())
        if total_volume == 0:
            return False, None, None

        for price, data in price_counts.items():
            volume_pct = data['volume'] / total_volume
            if volume_pct > threshold:
                side = "BUY" if recent[-1].get('side') == 'buy' else "SELL"
                return True, price, side

        return False, None, None


# ==========================================
# LIQUIDITY HEATMAP (Rec 6: deque)
# ==========================================

class LiquidityHeatmap:
    """Карта на устойчивите нива в order book (top-5 най-плътни зони).

    Поддържа buffer от последните 100 snapshot-а на book-а. На всяко
    извикване на `find_liquidity_zones` агрегира ликвидността по цена и
    връща топ-5 най-устойчивите (по тотален обем) зони.

    Persistence (брой snapshot-и в които нивото се появява) е допълнителен
    показател за устойчивост — гладко изпълняван limit order остава.
    """

    def __init__(self):
        # Rec 6: deque с maxlen — автоматично eviction
        self.order_book_snapshots = deque(maxlen=100)

    def add_snapshot(self, order_book):
        """Добавя нов snapshot (top-20 от bid и ask страните)."""
        snapshot = {
            'timestamp': time.time(),
            'bids': order_book.get('bids', [])[:20],
            'asks': order_book.get('asks', [])[:20]
        }
        self.order_book_snapshots.append(snapshot)

    def find_liquidity_zones(self):
        """Намира топ-5 най-плътни ценови зони.

        Returns:
            Списък от dict-ове с ключове `price`, `liquidity` (общ обем),
            `persistence` (брой snapshot-и), `type` ('support' / 'resistance').
            Сортирано по `liquidity` низходящо.
        """
        if not self.order_book_snapshots:
            return []

        price_liquidity = {}
        for snap in self.order_book_snapshots:
            for price, amount in snap['bids']:
                price = round(price, 4)
                if price not in price_liquidity:
                    price_liquidity[price] = {'bid': 0, 'ask': 0, 'count': 0}
                price_liquidity[price]['bid'] += amount
                price_liquidity[price]['count'] += 1

            for price, amount in snap['asks']:
                price = round(price, 4)
                if price not in price_liquidity:
                    price_liquidity[price] = {'bid': 0, 'ask': 0, 'count': 0}
                price_liquidity[price]['ask'] += amount
                price_liquidity[price]['count'] += 1

        zones = []
        for price, data in price_liquidity.items():
            total_liq = data['bid'] + data['ask']
            zones.append({
                'price': price,
                'liquidity': total_liq,
                'persistence': data['count'],
                'type': 'support' if data['bid'] > data['ask'] else 'resistance'
            })

        zones.sort(key=lambda x: x['liquidity'], reverse=True)
        return zones[:5]


# ==========================================
# PERFORMANCE TRACKER
# ==========================================

class PerformanceTracker:
    """Натрупва статистика на затворени сделки и форматира резюме.

    Тракерът работи върху списък от dict-ове със следните очаквани ключове:
    `pnl`, `margin_xrp` (или fallback `entry`, `size`), `timestamp`.

    Резюмето в `get_statistics()` връща Win Rate, Total/Avg PnL, Profit
    Factor, Max Drawdown и Sharpe Ratio (annualized) в формат за UI.
    """

    def __init__(self):
        self.trades = []

    def add_trade(self, trade):
        """Добавя завършена сделка към статистиката."""
        self.trades.append(trade)

    def get_statistics(self):
        """Изчислява и форматира 8-те ключови метрики като dict.

        Sharpe Ratio се annualize-ва базирано на наблюдаваната честота
        на сделките (а не фиксирани 252 — APEX обикновено прави повече
        от 1 сделка на ден).

        Returns:
            Dict с 8 ключа: Total Trades, Win Rate, Total PnL, Avg Win,
            Avg Loss, Profit Factor, Max Drawdown, Sharpe Ratio. Всичко
            форматирано като low-overhead UI strings.
        """
        if not self.trades:
            return {
                'Total Trades': 0,
                'Win Rate': '0.00%',
                'Total PnL': '$0.00',
                'Avg Win': '$0.00',
                'Avg Loss': '$0.00',
                'Profit Factor': '0.00',
                'Max Drawdown': '0.00%',
                'Sharpe Ratio': '0.00'
            }

        wins = [t for t in self.trades if t.get('pnl', 0) > 0]
        losses = [t for t in self.trades if t.get('pnl', 0) < 0]

        total_pnl = sum(t.get('pnl', 0) for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100 if self.trades else 0

        avg_win = sum(t.get('pnl', 0) for t in wins) / len(wins) if wins else 0
        avg_loss = sum(t.get('pnl', 0) for t in losses) / len(losses) if losses else 0

        gross_profit = sum(t.get('pnl', 0) for t in wins)
        gross_loss = abs(sum(t.get('pnl', 0) for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        try:
            cumulative = np.cumsum([t.get('pnl', 0) for t in self.trades])
            peak = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - peak) / np.where(peak == 0, 1, peak) * 100
            max_drawdown = abs(drawdown.min()) if len(drawdown) > 0 else 0
        except Exception:
            max_drawdown = 0

        try:
            # V2 Fix: Use margin-based returns instead of t.get('size', 1) which never exists
            returns = []
            for t in self.trades:
                margin = t.get('margin_xrp', t.get('margin', 0))
                if margin > 0:
                    returns.append(t.get('pnl', 0) / margin)
                else:
                    # Fallback: estimate return based on entry price and PnL
                    entry = t.get('entry', 1)
                    if entry > 0:
                        returns.append(t.get('pnl', 0) / entry)
                    else:
                        returns.append(0)

            if len(returns) > 1 and np.std(returns) > 0:
                # Annualize based on actual trade frequency
                # Estimate avg hours between trades
                n_trades = len(self.trades)
                first_ts = self.trades[0].get('timestamp', 0)
                last_ts = self.trades[-1].get('timestamp', 0)
                if first_ts > 0 and last_ts > 0 and last_ts > first_ts:
                    hours_span = (last_ts - first_ts) / 3600
                    trades_per_year = n_trades / max(hours_span / 8760, 0.001)
                else:
                    trades_per_year = 252  # Fallback: ~1 trade/day

                annualization = np.sqrt(trades_per_year)
                sharpe = (np.mean(returns) / np.std(returns)) * annualization
            else:
                sharpe = 0
        except Exception:
            sharpe = 0

        return {
            'Total Trades': len(self.trades),
            'Win Rate': f"{win_rate:.2f}%",
            'Total PnL': f"${total_pnl:.2f}",
            'Avg Win': f"${avg_win:.2f}",
            'Avg Loss': f"${avg_loss:.2f}",
            'Profit Factor': f"{profit_factor:.2f}",
            'Max Drawdown': f"{max_drawdown:.2f}%",
            'Sharpe Ratio': f"{sharpe:.2f}"
        }


# ==========================================
# DATA COLLECTOR (SQLite storage)
# ==========================================

class DataCollector:
    """Тънък SQLite слой за дългосрочно съхранение на market data.

    Поддържа две таблици:
    - `ohlcv`: ценова история по символ + timeframe.
    - `order_book`: snapshot-и на top-of-book.

    ВАЖНО: SQL колонните имена са замразени (миграция при промяна).

    Thread safety: всеки достъп минава през `_lock`.
    """

    def __init__(self, db_path='market_data.db'):
        self._lock = threading.Lock()
        # check_same_thread=False — позволяваме multi-thread достъп,
        # но всички операции минават през `_lock`.
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.create_tables()

    def create_tables(self):
        """Създава схемата ако не съществува (idempotent)."""
        with self._lock:
            cursor = self.db.cursor()

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS ohlcv (
                    timestamp INTEGER,
                    symbol TEXT,
                    timeframe TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume REAL,
                    PRIMARY KEY (timestamp, symbol, timeframe)
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS order_book (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER,
                    symbol TEXT,
                    bid_1_price REAL,
                    bid_1_amount REAL,
                    ask_1_price REAL,
                    ask_1_amount REAL,
                    spread REAL
                )
            ''')

            self.db.commit()

    def save_ohlcv(self, symbol, timeframe, candles):
        """Bulk insert/replace на OHLCV свещи."""
        with self._lock:
            cursor = self.db.cursor()
            for candle in candles:
                try:
                    cursor.execute('''
                        INSERT OR REPLACE INTO ohlcv
                        (timestamp, symbol, timeframe, open, high, low, close, volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (candle[0], symbol, timeframe, *candle[1:]))
                except Exception as e:
                    logger.error(f"OHLCV save error: {e}")
            self.db.commit()

    def get_historical_data(self, symbol, timeframe, start_time, end_time):
        """Извлича OHLCV в диапазон от време (chronological)."""
        with self._lock:
            cursor = self.db.cursor()
            cursor.execute('''
                SELECT * FROM ohlcv
                WHERE symbol = ? AND timeframe = ?
                AND timestamp BETWEEN ? AND ?
                ORDER BY timestamp ASC
            ''', (symbol, timeframe, start_time, end_time))
            return cursor.fetchall()
