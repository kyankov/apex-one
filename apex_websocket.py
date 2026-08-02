"""apex_websocket.py — Binance WebSocket feed с автоматично преподключване.

Модулът реализира WebSocketManager — поддържа постоянна връзка към Binance
futures stream-овете (trade, bookTicker, kline 1m) за активния символ +
винаги BTC. При прекъсване автоматично reconnect-ва с експоненциален
backoff; при дълъг outage (>30s) активира REST polling fallback през CCXT,
така че брайн loop-ът никога не остава без свежи данни.

Ключови класове:
    - WebSocketManager: thread-safe subscribe + dispatch на callbacks.

Зависимости:
    websocket-client (lazy import), threading, json,
    apex_config (logger + exchange instance-и за fallback).

Защо съществува:
    Сепарира мрежовата сложност (auto-reconnect, fallback, message routing)
    от логиката на брайн loop-а — той просто subscribe-ва за канали и
    получава callback-и, без да знае дали идват от WS или REST.
"""

import time
import json
import threading
from collections import defaultdict

from apex_config import logger, BINANCE_SYMBOL, BTC_SYMBOL, SYMBOL_REGISTRY, get_sym, ACTIVE_SYMBOL

# WebSocket streams
WS_BASE_URL = "wss://fstream.binance.com/ws"


def build_ws_streams(symbol_key=None):
    """Генерира имената на WebSocket потоците за дадения символ.

    Args:
        symbol_key: Ключ от SYMBOL_REGISTRY (напр. 'XRP/USDT'). None =
            използва се ACTIVE_SYMBOL.

    Returns:
        dict с ключове 'trade', 'bookTicker', 'kline_1m' и 'btc_trade'.
        Всяка стойност е stream name готов за combined-stream URL.
    """
    if symbol_key is None:
        from apex_config import ACTIVE_SYMBOL
        symbol_key = ACTIVE_SYMBOL
    slug = SYMBOL_REGISTRY[symbol_key]['ws_stream']
    return {
        'trade': f'{slug}@trade',
        'bookTicker': f'{slug}@bookTicker',
        'kline_1m': f'{slug}@kline_1m',
        'btc_trade': 'btcusdt@trade',  # Always BTC for correlation
    }


# Legacy reference (will be rebuilt on reconnect)
WS_STREAMS = build_ws_streams()


class WebSocketManager:
    """Управлява Binance WebSocket връзка с auto-reconnect и REST fallback.

    Архитектура:
      - Един backgroumd thread държи WS connection-а.
      - При прекъсване — експоненциален backoff 1s → 60s cap.
      - При прекъсване > 30s — стартира втори thread с REST polling
        през CCXT exchange/binance_exchange (apex_config).
      - Callbacks се регистрират през subscribe(channel, fn) и се
        викат при всяко съответно съобщение под lock защита.

    Attributes:
        _callbacks: defaultdict(list) channel → списък от callable-и.
        _lock: threading.Lock за защита на _callbacks и dispatch.
        _running: Флаг за управление на main loop-а.
        _ws: Активен websocket клиент (или None при disconnect).
        _ws_thread: Background thread за основния loop.
        _reconnect_delay: Текущ backoff в секунди.
        _fallback_active: Дали REST polling fallback е активен.
        _connected: True докато WS-ът активно получава съобщения.
    """

    def __init__(self):
        self._callbacks = defaultdict(list)
        self._lock = threading.Lock()
        self._running = False
        self._ws = None
        self._ws_thread = None
        self._last_message_time = 0
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 60.0
        self._disconnect_time = 0
        self._fallback_active = False
        self._fallback_thread = None
        self._connected = False

    def subscribe(self, channel, callback):
        """Регистрира callback за конкретен канал.

        Args:
            channel: Името на канала ('trade', 'bookTicker', 'kline_1m',
                'btc_trade').
            callback: Callable(data_dict) → None, извиква се при всяко
                съобщение от този канал.
        """
        with self._lock:
            self._callbacks[channel].append(callback)
            logger.info(f"WS: Subscribed to '{channel}' ({len(self._callbacks[channel])} listeners)")

    def _dispatch(self, channel, data):
        """Разпраща съобщение към всички регистрирани callbacks за канала.

        Копира списъка от callbacks под lock и после ги извиква извън lock-а,
        за да не блокира subscribe-ове от други нишки.
        """
        with self._lock:
            callbacks = list(self._callbacks.get(channel, []))
        for cb in callbacks:
            try:
                cb(data)
            except Exception as e:
                logger.error(f"WS callback error on '{channel}': {e}")

    def start(self):
        """Стартира фонов thread с основния reconnection loop.

        Безопасно при двойно извикване — само log warning ако вече тече.
        """
        if self._running:
            logger.warning("WS: Already running")
            return

        self._running = True
        self._ws_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._ws_thread.start()
        logger.info("WS: Manager started")

    def stop(self):
        """Спира WebSocket връзката и евентуалния REST fallback.

        Сетва _running=False, затваря активния WS клиент. Не join-ва
        thread-а — той ще излезе сам при следващата итерация на loop-а.
        """
        self._running = False
        self._connected = False
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        logger.info("WS: Manager stopped")

    def reconnect(self, symbol_key=None):
        """Преподключва WS с поток-имена за нов символ.

        Извиква stop() → rebuild WS_STREAMS → start(). Малка пауза от 0.5s
        между stop и start, за да се убеди че старият socket е затворен.

        Args:
            symbol_key: Нов символ за streams. None = ACTIVE_SYMBOL.
        """
        global WS_STREAMS
        logger.info(f"WS: Reconnecting for symbol: {symbol_key or ACTIVE_SYMBOL}")
        self.stop()
        # Rebuild streams for new symbol
        WS_STREAMS = build_ws_streams(symbol_key)
        # Small delay to ensure clean disconnect
        import time as _time
        _time.sleep(0.5)
        self.start()

    @property
    def is_connected(self):
        return self._connected

    @property
    def is_fallback(self):
        return self._fallback_active

    def _run_loop(self):
        """Главен loop с reconnection и експоненциален backoff.

        При прекъсване делегира към _start_fallback() ако disconnected > 30s.
        Backoff удвоява се при всеки неуспех, reset-ва се при успешен connect.
        """
        while self._running:
            try:
                self._connect_and_listen()
            except Exception as e:
                logger.error(f"WS: Connection error: {e}")

            if not self._running:
                break

            # Track disconnect time for fallback
            if self._disconnect_time == 0:
                self._disconnect_time = time.time()

            # Check if we should activate REST fallback
            elapsed_disconnect = time.time() - self._disconnect_time
            if elapsed_disconnect > 30 and not self._fallback_active:
                self._start_fallback()

            # Exponential backoff
            logger.info(f"WS: Reconnecting in {self._reconnect_delay:.1f}s...")
            time.sleep(self._reconnect_delay)
            self._reconnect_delay = min(
                self._reconnect_delay * 2,
                self._max_reconnect_delay
            )

    def _connect_and_listen(self):
        """Свързва се към Binance combined stream и чете съобщения.

        Lazy import на websocket-client (за да не bloat-ва apex_config).
        При успешен connect: reset backoff, stop fallback ако е активен,
        чете до StopIteration или connection-closed.
        """
        try:
            import websocket
        except ImportError:
            logger.error("WS: 'websocket-client' not installed. pip install websocket-client")
            time.sleep(10)
            return

        streams = "/".join(WS_STREAMS.values())
        url = f"{WS_BASE_URL}/{streams}"

        logger.info(f"WS: Connecting to {url}")

        ws = websocket.WebSocket()
        ws.settimeout(10)

        try:
            ws.connect(url)
        except Exception as e:
            logger.error(f"WS: Failed to connect: {e}")
            raise

        self._ws = ws
        self._connected = True
        self._reconnect_delay = 1.0  # Reset backoff on successful connect
        self._disconnect_time = 0
        self._last_message_time = time.time()

        # Stop fallback if it was active
        if self._fallback_active:
            self._fallback_active = False
            logger.info("WS: Reconnected, stopping REST fallback")

        logger.info("WS: Connected successfully")

        try:
            while self._running:
                try:
                    raw = ws.recv()
                    if not raw:
                        continue

                    self._last_message_time = time.time()
                    data = json.loads(raw)
                    self._route_message(data)

                except websocket.WebSocketTimeoutException:
                    # Check if connection is stale
                    if time.time() - self._last_message_time > 30:
                        logger.warning("WS: No messages for 30s, reconnecting...")
                        break
                except websocket.WebSocketConnectionClosedException:
                    logger.warning("WS: Connection closed")
                    break
                except json.JSONDecodeError as e:
                    logger.error(f"WS: JSON decode error: {e}")
        finally:
            self._connected = False
            try:
                ws.close()
            except Exception:
                pass

    def _route_message(self, data):
        """Маршрутизира входящо WS съобщение към подходящ канал.

        Парсира event_type ('trade', 'bookTicker', 'kline'), нормализира
        полетата според чакания формат на callback-ите и извиква _dispatch.
        BTC trade-овете отиват в отделния 'btc_trade' канал.
        """
        stream = data.get('stream', '')
        event_data = data.get('data', data)
        event_type = event_data.get('e', '')

        if event_type == 'trade':
            symbol = event_data.get('s', '').upper()
            trade_data = {
                'id': event_data.get('t'),
                'price': float(event_data.get('p', 0)),
                'amount': float(event_data.get('q', 0)),
                'side': 'sell' if event_data.get('m', False) else 'buy',
                'timestamp': event_data.get('T', 0),
                'symbol': symbol,
            }
            if 'BTC' in symbol:
                self._dispatch('btc_trade', trade_data)
            else:
                self._dispatch('trade', trade_data)

        elif event_type == 'bookTicker':
            book_data = {
                'best_bid': float(event_data.get('b', 0)),
                'best_bid_qty': float(event_data.get('B', 0)),
                'best_ask': float(event_data.get('a', 0)),
                'best_ask_qty': float(event_data.get('A', 0)),
                'timestamp': event_data.get('T', 0),
            }
            self._dispatch('bookTicker', book_data)

        elif event_type == 'kline':
            kline = event_data.get('k', {})
            kline_data = {
                'open_time': kline.get('t'),
                'close_time': kline.get('T'),
                'open': float(kline.get('o', 0)),
                'high': float(kline.get('h', 0)),
                'low': float(kline.get('l', 0)),
                'close': float(kline.get('c', 0)),
                'volume': float(kline.get('v', 0)),
                'is_closed': kline.get('x', False),
                'interval': kline.get('i', '1m'),
            }
            self._dispatch('kline_1m', kline_data)

    def _start_fallback(self):
        """Активира REST polling fallback (WS down > 30s).

        Стартира втори фонов thread (или го reuse-ва ако вече има жив).
        Logger.warning се пуска веднъж при активиране.
        """
        self._fallback_active = True
        logger.warning("WS: Activating REST fallback (disconnected > 30s)")

        if self._fallback_thread is None or not self._fallback_thread.is_alive():
            self._fallback_thread = threading.Thread(
                target=self._fallback_loop, daemon=True
            )
            self._fallback_thread.start()

    def _fallback_loop(self):
        """REST polling fallback loop — върви докато WS не е възстановен.

        На всеки 3s pull-ва last 10 trades за активния символ + 5 за BTC
        + top-of-book през CCXT, после ги диспетчира към същите callbacks.
        Грешките се log-ват и не прекъсват loop-а.
        """
        from apex_config import exchange, binance_exchange

        while self._running and self._fallback_active:
            try:
                # Fetch trades via REST for active symbol
                from apex_config import SYMBOL_TAPE
                trades = exchange.fetch_trades(SYMBOL_TAPE, limit=10)
                for t in trades:
                    trade_data = {
                        'id': t['id'],
                        'price': float(t['price']),
                        'amount': float(t['amount']),
                        'side': t['side'],
                        'timestamp': t['timestamp'],
                        'symbol': 'XRPUSDT',
                        'source': 'rest_fallback',
                    }
                    self._dispatch('trade', trade_data)
            except Exception as e:
                logger.error(f"WS Fallback: Trade fetch error: {e}")

            try:
                # Fetch BTC trades via REST
                btc_trades = binance_exchange.fetch_trades(BTC_SYMBOL, limit=5)
                for t in btc_trades:
                    trade_data = {
                        'id': t['id'],
                        'price': float(t['price']),
                        'amount': float(t['amount']),
                        'side': t['side'],
                        'timestamp': t['timestamp'],
                        'symbol': 'BTCUSDT',
                        'source': 'rest_fallback',
                    }
                    self._dispatch('btc_trade', trade_data)
            except Exception as e:
                logger.error(f"WS Fallback: BTC fetch error: {e}")

            try:
                # Fetch order book top via REST
                from apex_config import SYMBOL_TAPE
                book = exchange.fetch_order_book(SYMBOL_TAPE, limit=1)
                if book['bids'] and book['asks']:
                    book_data = {
                        'best_bid': float(book['bids'][0][0]),
                        'best_bid_qty': float(book['bids'][0][1]),
                        'best_ask': float(book['asks'][0][0]),
                        'best_ask_qty': float(book['asks'][0][1]),
                        'timestamp': int(time.time() * 1000),
                        'source': 'rest_fallback',
                    }
                    self._dispatch('bookTicker', book_data)
            except Exception as e:
                logger.error(f"WS Fallback: Book fetch error: {e}")

            time.sleep(3)  # REST poll interval

    def get_status(self):
        """Връща текущото състояние на връзката.

        Returns:
            dict със ключове:
                - connected: bool, дали WS-ът активно получава съобщения.
                - fallback_active: bool, дали REST polling е активен.
                - last_message_age: float секунди от последно съобщение
                    (-1 ако никога не е имало).
                - reconnect_delay: текущ backoff в секунди.
        """
        return {
            'connected': self._connected,
            'fallback_active': self._fallback_active,
            'last_message_age': time.time() - self._last_message_time if self._last_message_time > 0 else -1,
            'reconnect_delay': self._reconnect_delay,
        }
