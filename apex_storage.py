"""apex_storage.py — Append-only Parquet съхранение за OHLCV исторически данни.

Модулът реализира ParquetStore — thread-safe append-only хранилище за свещи
(OHLCV + опционален funding). Един файл на двойка (symbol, timeframe) във
формат data/<SAFE_SYMBOL>_<TF>.parquet. Дубликати се откриват по timestamp
и се отхвърлят при запис.

Ключови класове:
    - ParquetStore: append/read/range/count API върху PyArrow таблици.

Зависимости:
    pyarrow (lazy import при ползване), numpy, threading.

Защо съществува:
    Раздели persistence-а от data fetcher-а (apex_data.py) и брайн loop-а.
    Backtest-ите четат същите файлове, които brain loop-ът периодично updates.
"""

import os
import threading

import numpy as np

from apex_config import logger

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_SCRIPT_DIR, 'data')


class ParquetStore:
    """Thread-safe append-only хранилище за OHLCV в Parquet формат.

    Един файл на (symbol, timeframe). Дедупликация по timestamp колоната —
    нови свещи с вече съществуваща timestamp стойност се игнорират. Това
    позволява брайн loop-а да re-fetch-ва overlapping прозорци без да дублира
    данни.

    Attributes:
        _data_dir: Корен на data директорията (по подразбиране ./data/).
        _lock: threading.Lock за защита на concurrent write-ове.
    """

    def __init__(self, data_dir=None):
        self._data_dir = data_dir or DATA_DIR
        # Един lock на целия store — пишещи операции са редки (на свещ),
        # затова крупна гранулация е приемлива.
        self._lock = threading.Lock()
        os.makedirs(self._data_dir, exist_ok=True)

    def _file_path(self, symbol, timeframe):
        """Генерира пътя до Parquet файла за дадена двойка symbol/timeframe.

        Args:
            symbol: Trading symbol (напр. "XRP/USDT:USDT").
            timeframe: Таймфрейм string ('1m', '5m', '1h', '4h', '1d', ...).

        Returns:
            Абсолютен път от вида data/XRP_USDT_USDT_1h.parquet.
        """
        safe_symbol = symbol.replace('/', '_').replace(':', '_')
        return os.path.join(self._data_dir, f"{safe_symbol}_{timeframe}.parquet")

    def append_candles(self, symbol, timeframe, candles):
        """Добавя свещи към Parquet файла с timestamp дедупликация.

        Чете съществуващите timestamp-и, филтрира новите само за unique
        стойности, мерджва и сортира хронологично, записва обратно.

        Args:
            symbol: Trading symbol във формат CCXT.
            timeframe: Таймфрейм string ('1h', '4h', и т.н.).
            candles: list от [timestamp, open, high, low, close, volume, ...].
                Минимум 6 колони; седма колона ако присъства се записва като
                'funding'.

        Returns:
            int: Брой реално добавени нови редове (без дубликати).
        """
        if not candles:
            return 0

        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            logger.error("ParquetStore: pyarrow not installed. pip install pyarrow")
            return 0

        with self._lock:
            filepath = self._file_path(symbol, timeframe)

            # Build new data array
            new_data = np.array(candles, dtype=float)
            if new_data.ndim == 1:
                new_data = new_data.reshape(1, -1)

            # Ensure at least 6 columns (ts, o, h, l, c, v)
            if new_data.shape[1] < 6:
                logger.error("ParquetStore: Candles must have >= 6 columns")
                return 0

            # Load existing data if file exists
            existing_timestamps = set()
            if os.path.exists(filepath):
                try:
                    existing_table = pq.read_table(filepath)
                    existing_ts = existing_table.column('timestamp').to_pylist()
                    existing_timestamps = set(existing_ts)

                    # Convert existing to numpy for merging
                    existing_np = np.column_stack([
                        existing_table.column(col).to_numpy()
                        for col in existing_table.column_names
                    ])
                except Exception as e:
                    logger.error(f"ParquetStore: Error reading existing file: {e}")
                    existing_np = np.empty((0, new_data.shape[1]))
            else:
                existing_np = np.empty((0, new_data.shape[1]))

            # Дедупликация: пускаме само нови timestamp-и,
            # които липсват в съществуващия файл.
            mask = np.array([
                ts not in existing_timestamps
                for ts in new_data[:, 0]
            ])
            new_unique = new_data[mask]

            if len(new_unique) == 0:
                return 0

            # Merge and sort by timestamp
            if len(existing_np) > 0 and existing_np.shape[1] == new_unique.shape[1]:
                combined = np.vstack([existing_np, new_unique])
            elif len(existing_np) > 0:
                # Несъответствие в броя колони — pad-ваме до общия максимум
                # (стари файлове може да са без funding колоната).
                target_cols = max(existing_np.shape[1], new_unique.shape[1])
                if existing_np.shape[1] < target_cols:
                    pad = np.zeros((len(existing_np), target_cols - existing_np.shape[1]))
                    existing_np = np.hstack([existing_np, pad])
                if new_unique.shape[1] < target_cols:
                    pad = np.zeros((len(new_unique), target_cols - new_unique.shape[1]))
                    new_unique = np.hstack([new_unique, pad])
                combined = np.vstack([existing_np, new_unique])
            else:
                combined = new_unique

            combined = combined[combined[:, 0].argsort()]

            # Имената на колоните се строят динамично според реалния брой.
            # Седмата колона по конвенция е funding rate.
            base_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            extra_cols = [f'col_{i}' for i in range(6, combined.shape[1])]
            if len(extra_cols) >= 1:
                extra_cols[0] = 'funding'
            col_names = base_cols + extra_cols

            # Write to Parquet
            table = pa.table({
                col_names[i]: combined[:, i]
                for i in range(combined.shape[1])
            })

            pq.write_table(table, filepath, compression='snappy')
            added = int(mask.sum())
            logger.info(f"ParquetStore: Appended {added} candles to {filepath} "
                        f"(total: {len(combined)})")
            return added

    def read_candles(self, symbol, timeframe, start_ts=None, end_ts=None):
        """Чете свещи от Parquet файл с опционално филтриране по период.

        Args:
            symbol: Trading symbol.
            timeframe: Таймфрейм string.
            start_ts: Минимална timestamp (включително). None = без долна граница.
            end_ts: Максимална timestamp (включително). None = без горна граница.

        Returns:
            list от списъци [timestamp, open, high, low, close, volume, ...].
            Празен list ако файлът липсва или има грешка при четене.
        """
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return []

        filepath = self._file_path(symbol, timeframe)
        if not os.path.exists(filepath):
            return []

        with self._lock:
            try:
                table = pq.read_table(filepath)
                data = np.column_stack([
                    table.column(col).to_numpy()
                    for col in table.column_names
                ])

                if start_ts is not None:
                    data = data[data[:, 0] >= start_ts]
                if end_ts is not None:
                    data = data[data[:, 0] <= end_ts]

                return data.tolist()

            except Exception as e:
                logger.error(f"ParquetStore: Read error: {e}")
                return []

    def get_available_range(self, symbol, timeframe):
        """Връща min/max timestamp за съхранените свещи.

        Args:
            symbol: Trading symbol.
            timeframe: Таймфрейм string.

        Returns:
            tuple (min_ts, max_ts) като float. (None, None) ако файлът липсва
            или е празен.
        """
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return None, None

        filepath = self._file_path(symbol, timeframe)
        if not os.path.exists(filepath):
            return None, None

        with self._lock:
            try:
                table = pq.read_table(filepath, columns=['timestamp'])
                ts = table.column('timestamp').to_numpy()
                if len(ts) == 0:
                    return None, None
                return float(ts.min()), float(ts.max())
            except Exception as e:
                logger.error(f"ParquetStore: Range query error: {e}")
                return None, None

    def get_candle_count(self, symbol, timeframe):
        """Връща броя на съхранените свещи без зареждане на цялата таблица.

        Чете само Parquet metadata — много по-бързо от пълен read.

        Args:
            symbol: Trading symbol.
            timeframe: Таймфрейм string.

        Returns:
            int: Брой свещи. 0 ако файлът липсва.
        """
        try:
            import pyarrow.parquet as pq
        except ImportError:
            return 0

        filepath = self._file_path(symbol, timeframe)
        if not os.path.exists(filepath):
            return 0

        with self._lock:
            try:
                metadata = pq.read_metadata(filepath)
                return metadata.num_rows
            except Exception:
                return 0
