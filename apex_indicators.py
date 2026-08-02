"""apex_indicators.py — Технически индикатори за APEX One V3.0.

Този модул е **единственият източник на истината** за индикаторните функции
използвани от целия APEX код — основния brain loop, бектестинг, ML features
и UI диагностики. Всяка функция е дефинирана веднъж, без дубликати.

Архитектурно разделение:

- **NumPy варианти** (`*_np` суфикс) — бързи, в-place изчисления върху масиви.
  Това са hot-path функциите, които brain loop вика на всяка итерация.
  Не алокират пандас обекти, използват само numpy масиви и стандартни
  Python loop-и за рекурентните формули (EMA, ATR Wilder smoothing).

- **Pandas варианти** (без суфикс) — за работа върху DataFrame с именувани
  колони. Удобни за обогатяване на feature таблици в обучителния пайплайн
  и за интерактивни анализи в notebook-и. По-бавни, но по-четливи.

Двата варианта дават **идентични числови резултати** при еднакви параметри.
Числовата паритетност се поддържа умишлено — преминаването от един вариант
към друг не трябва да променя поведението на бота.

Ключови групи функции:

1. Базови индикатори: EMA, RSI, MACD, ADX, ATR, SuperTrend.
2. KoKali B 5-индикаторно сливане (WaveTrend, StochRSI, MFI, RSI, VWAP).
3. StochRSI Flip — авторски pattern на Koko (rejection в crossover).
4. `calculate_advanced_features` — обогатяване на DataFrame с 16+ feature-а
   за ML обучение (изтегля се от `apex_features_smc.py` пайплайна).

ВАЖНО за поддръжката:

- Имената на колоните в outputs (`rsi_14`, `atr_14`, `wt1`, `wt2`, и т.н.)
  са замразени — pkl моделите ги очакват точно с тези имена.
- ADX rising/DI ред в `calculate_adx_full_np` връща tuple във фиксиран ред:
  (adx_now, adx_prev, plus_di, minus_di) — извикващият код позиционно
  деструктурира.
- Wilder smoothing в ADX/ATR използва `(prev * (n-1) + curr) / n` рекурентна
  формула — НЕ простото SMA. Това е стандартът на Welles Wilder.

Зависимости:
    numpy, pandas, apex_config.logger.
"""

import numpy as np
import pandas as pd

from apex_config import logger


# ==========================================
# NumPy ВАРИАНТИ (бързи, използват се в brain loop)
# ==========================================

def calculate_ema_np(prices, span):
    """Експоненциална пълзяща средна с NumPy (рекурентно).

    Защо рекурентно, а не векторизирано: EMA има state — всеки нов
    елемент зависи от предходния. Стандартната дефиниция alpha = 2 / (span+1)
    отговаря на pandas `ewm(span=span)` без adjust=True (което би
    рестартирало теглата).

    Args:
        prices: 1D numpy масив с цени или friendly iterable.
        span: Период на EMA (например 12 за бърз MACD компонент).

    Returns:
        Масив със същата дължина като входа; първият елемент е равен на
        първата цена (seeding).
    """
    alpha = 2 / (span + 1)
    ema = np.zeros_like(prices, dtype=float)
    ema[0] = prices[0]
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i - 1]
    return ema


def calculate_rsi_np(prices, period=14):
    """Relative Strength Index (RSI) с numpy.

    Имплементира класическото Wilder seeding: първите `period` стойности
    се запълват с 50.0 (неутрални), на `period`-ия индекс се изчислява
    seed RSI, след което всеки следващ бар се обновява рекурентно с
    Wilder smoothing `(prev * (n-1) + curr) / n`.

    Защо period=14 по подразбиране: оригиналната дефиниция на Welles
    Wilder. Не променяй без преобучение на моделите — повечето pkl-и
    очакват `rsi_14` точно с този период.

    Args:
        prices: 1D numpy масив с цени close.
        period: Прозорец за RSI (default 14, оригинала на Wilder).

    Returns:
        Масив със същата дължина като входа; първите `period` стойности
        са 50.0 (преди да има достатъчно данни).
    """
    if len(prices) < period:
        return np.full_like(prices, 50.0, dtype=float)

    deltas = np.diff(prices)
    seed = deltas[:period + 1]

    up = seed[seed >= 0].sum() / period
    down = -seed[seed < 0].sum() / period

    rs = up / down if down != 0 else 0
    rsi = np.zeros_like(prices, dtype=float)

    rsi[:period] = 50.0
    rsi[period] = 100.0 - 100.0 / (1.0 + rs)

    for i in range(period + 1, len(prices)):
        delta = deltas[i - 1]

        if delta > 0:
            upval = delta
            downval = 0.0
        else:
            upval = 0.0
            downval = -delta

        # Wilder smoothing (RMA): тегло (period-1)/period за миналото,
        # 1/period за новата стойност. Различно от SMA.
        up = (up * (period - 1) + upval) / period
        down = (down * (period - 1) + downval) / period

        rs = up / down if down != 0 else 0
        rsi[i] = 100.0 - 100.0 / (1.0 + rs)

    return rsi


def calculate_macd_np(prices, fast=12, slow=26, signal=9, return_arrays=False):
    """MACD (Moving Average Convergence/Divergence) с numpy.

    Args:
        prices: 1D масив с цени close.
        fast: Период на бързата EMA (default 12 — оригинал Appel).
        slow: Период на бавната EMA (default 26).
        signal: Период на сигналната EMA върху MACD line (default 9).
        return_arrays: Ако True, връща tuple от 3 масива (macd, signal, hist);
            в противен случай — последните scalar стойности (macd, signal).

    Returns:
        Когато `return_arrays=False`: `(macd_last, signal_last)` — две скаларни
        стойности; когато `return_arrays=True`: `(macd_line, signal_line,
        histogram)` — три numpy масива.
    """
    if len(prices) < slow + signal:
        if return_arrays:
            n_bars = len(prices)
            return np.zeros(n_bars), np.zeros(n_bars), np.zeros(n_bars)
        return 0, 0

    ema_fast = calculate_ema_np(prices, fast)
    ema_slow = calculate_ema_np(prices, slow)

    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema_np(macd_line, signal)
    histogram = macd_line - signal_line

    if return_arrays:
        return macd_line, signal_line, histogram

    return macd_line[-1], signal_line[-1]


def calculate_adx_np(highs, lows, closes, period=14, return_array=False):
    """Average Directional Index (ADX) — сила на тренда.

    Имплементацията следва оригиналната формула на Welles Wilder:
    1. True Range = max(H-L, |H-Cp|, |L-Cp|) където Cp = предишен close.
    2. +DM = (H - Hp) ако > (Lp - L) и > 0, иначе 0; аналогично за -DM.
    3. Wilder smoothing върху TR, +DM, -DM.
    4. +DI = 100 * smooth(+DM) / ATR; -DI = 100 * smooth(-DM) / ATR.
    5. DX = 100 * |+DI - -DI| / (+DI + -DI).
    6. ADX = Wilder smoothing на DX.

    Защо period=14: стандартът на Welles Wilder. APEX филтри изискват
    ADX >= 20 и rising — преоценявай прага само при regime change, не
    при минорни fine-tune опити.

    Args:
        highs, lows, closes: 1D numpy масиви със същата дължина.
        period: Прозорец за Wilder smoothing (default 14).
        return_array: Когато True, връща пълен ADX масив с дължина len(closes).
            Когато False — само скаларен последен ADX.

    Returns:
        Скаларен ADX (default) или numpy масив. При len(closes) < period*2
        връща 0 (скалар) или масив с 25.0 (неутрални — нито тренд, нито range).
    """
    n_bars = len(closes)
    if n_bars < period * 2:
        return np.full(n_bars, 25.0) if return_array else 0

    # True Range компоненти — позиционни (изместени с 1 спрямо closes/highs/lows)
    tr1 = highs[1:] - lows[1:]
    tr2 = np.abs(highs[1:] - closes[:-1])
    tr3 = np.abs(lows[1:] - closes[:-1])
    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    up_move = highs[1:] - highs[:-1]
    down_move = lows[:-1] - lows[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    def smooth(data, per):
        """Wilder smoothing — рекурентна (prev * (n-1) + curr) / n форма."""
        res = np.zeros_like(data, dtype=float)
        res[0] = np.mean(data[:per])
        for i in range(1, len(data)):
            res[i] = (res[i - 1] * (per - 1) + data[i]) / per
        return res

    atr = smooth(tr, period)
    plus_di = 100 * (smooth(plus_dm, period) / atr)
    minus_di = 100 * (smooth(minus_dm, period) / atr)

    sum_di = plus_di + minus_di
    dx = 100 * np.abs(plus_di - minus_di) / np.where(sum_di == 0, 1, sum_di)
    adx = smooth(dx, period)

    if return_array:
        # `tr` и сродните губят 1 елемент от np.diff — допълваме отпред
        # с първата стойност, за да съответства дължината на closes.
        full_adx = np.empty(n_bars)
        full_adx[0] = adx[0]
        full_adx[1:] = adx
        return full_adx

    return adx[-1]


def calculate_adx_full_np(highs, lows, closes, period=14):
    """ADX + предишен ADX + +DI/-DI за rising/DI checks (V8.0+).

    Защо отделна функция: основните APEX филтри изискват не само текущ
    ADX, но и:
    - ADX `rising` (adx_now > adx_prev) — потвърждение че трендът се засилва.
    - +DI/-DI aligned with direction — LONG само ако +DI > -DI.

    Returned tuple запазва позиционен ред. Извикващият код пише:
    `adx_now, adx_prev, p_di, m_di = calculate_adx_full_np(...)`.

    Args:
        highs, lows, closes: Numpy масиви с пазарни данни.
        period: Период за Wilder smoothing (default 14).

    Returns:
        4-кортеж от float-и: `(adx_current, adx_previous, plus_di, minus_di)`.
        При недостатъчни данни (< period*2) — всички 25.0 (неутрални).
    """
    n_bars = len(closes)
    if n_bars < period * 2:
        return (25.0, 25.0, 25.0, 25.0)

    tr1 = highs[1:] - lows[1:]
    tr2 = np.abs(highs[1:] - closes[:-1])
    tr3 = np.abs(lows[1:] - closes[:-1])
    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    up_move = highs[1:] - highs[:-1]
    down_move = lows[:-1] - lows[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    def smooth(data, per):
        """Wilder RMA smoothing (същата като в calculate_adx_np)."""
        res = np.zeros_like(data, dtype=float)
        res[0] = np.mean(data[:per])
        for i in range(1, len(data)):
            res[i] = (res[i - 1] * (per - 1) + data[i]) / per
        return res

    atr_s = smooth(tr, period)
    plus_di = 100 * (smooth(plus_dm, period) / atr_s)
    minus_di = 100 * (smooth(minus_dm, period) / atr_s)

    sum_di = plus_di + minus_di
    dx = 100 * np.abs(plus_di - minus_di) / np.where(sum_di == 0, 1, sum_di)
    adx = smooth(dx, period)

    return (float(adx[-1]), float(adx[-2]), float(plus_di[-1]), float(minus_di[-1]))


def calculate_atr_np(highs, lows, closes, period=14):
    """Average True Range (ATR) — мярка за абсолютна волатилност в ценови единици.

    True Range на бар i = max(H_i - L_i, |H_i - C_{i-1}|, |L_i - C_{i-1}|).
    ATR = Wilder smoothing на TR с период (default) 14.

    APEX използва ATR за SL/TP множители (например SL = entry - 2.0 * ATR
    за LONG). Затова ATR се връща в **същите единици като цената**, не
    като процент.

    Args:
        highs, lows, closes: 1D numpy масиви с пазарни данни.
        period: Прозорец на Wilder smoothing (default 14, оригинал).

    Returns:
        Numpy масив с дължина len(closes). Първите `period - 1` стойности
        са 0 (преди да има достатъчно данни).
    """
    tr1 = highs[1:] - lows[1:]
    tr2 = np.abs(highs[1:] - closes[:-1])
    tr3 = np.abs(lows[1:] - closes[:-1])
    tr = np.maximum(tr1, np.maximum(tr2, tr3))

    # diff загуби 1 елемент — компенсираме чрез вмъкване на tr[0] отпред
    tr = np.insert(tr, 0, tr[0])

    atr = np.zeros_like(closes, dtype=float)
    atr_val = np.mean(tr[:period])
    atr[period - 1] = atr_val

    for i in range(period, len(closes)):
        # Wilder smoothing (RMA)
        atr_val = (atr_val * (period - 1) + tr[i]) / period
        atr[i] = atr_val

    return atr


def calculate_supertrend_np(highs, lows, closes, period=10, factor=3.0):
    """SuperTrend индикатор — ATR-базиран тренд филтър.

    Алгоритъмът поддържа две „ленти" около hl2 = (high + low) / 2:
    - Горна лента = hl2 + factor * ATR.
    - Долна лента = hl2 - factor * ATR.

    Лентите се „заковават" (не позволяват да се разтворят навътре, докато
    cena не пробие). Когато cena затвори над предишната горна лента —
    превключваме на bullish и проследяваме долната лента като SL. И
    обратно — затваряне под долната → bearish тренд.

    Защо factor=3.0: стандартен баланс между фалшиви сигнали (по-нисък
    multiplier) и забавяне (по-висок). APEX 4H SuperTrend се ползва като
    macro gate за Path 2 breakout.

    Args:
        highs, lows, closes: Numpy масиви с пазарни данни.
        period: Период за ATR (default 10).
        factor: Множител на ATR за лентите (default 3.0).

    Returns:
        Tuple от 2 numpy масива:
            - `direction`: +1.0 за bullish тренд, -1.0 за bearish (по бар).
            - `supertrend`: Стойността на активната лента (SL ниво).
    """
    atr = calculate_atr_np(highs, lows, closes, period)
    hl2 = (highs + lows) / 2.0

    raw_upper = hl2 + factor * atr
    raw_lower = hl2 - factor * atr

    n_bars = len(closes)
    final_upper = raw_upper.copy()
    final_lower = raw_lower.copy()
    direction  = np.ones(n_bars, dtype=float)
    supertrend = np.zeros(n_bars, dtype=float)

    # Seed-ваме първия бар спрямо позицията на close vs hl2
    supertrend[0] = raw_lower[0] if closes[0] >= hl2[0] else raw_upper[0]
    direction[0]  = 1.0 if closes[0] >= hl2[0] else -1.0

    for i in range(1, n_bars):
        # Final upper band — „заковано" освен ако raw е по-ниско, или ако
        # предишният close е пробил нагоре старата горна.
        if raw_upper[i] < final_upper[i-1] or closes[i-1] > final_upper[i-1]:
            final_upper[i] = raw_upper[i]
        else:
            final_upper[i] = final_upper[i-1]
        # Final lower band — симетрично
        if raw_lower[i] > final_lower[i-1] or closes[i-1] < final_lower[i-1]:
            final_lower[i] = raw_lower[i]
        else:
            final_lower[i] = final_lower[i-1]
        # Превключване на режима — close пробива съответната лента
        prev_st = supertrend[i-1]
        if prev_st == final_upper[i-1]:
            if closes[i] > final_upper[i]:
                direction[i] = 1.0
                supertrend[i] = final_lower[i]
            else:
                direction[i] = -1.0
                supertrend[i] = final_upper[i]
        else:
            if closes[i] < final_lower[i]:
                direction[i] = -1.0
                supertrend[i] = final_upper[i]
            else:
                direction[i] = 1.0
                supertrend[i] = final_lower[i]

    return direction, supertrend


# ---- помощници за KoKali B индикаторите ----

def _sma_np(data, period):
    """Проста пълзяща средна (numpy).

    Реализация чрез np.cumsum — O(n), не O(n*period). Първите `period - 1`
    позиции остават NaN, защото няма достатъчно данни за пълен прозорец.

    Args:
        data: 1D numpy масив.
        period: Прозорец на средната.

    Returns:
        Масив със същата дължина; NaN преди period-ия индекс.
    """
    out = np.full_like(data, np.nan, dtype=float)
    if len(data) < period:
        return out
    cs = np.cumsum(data, dtype=float)
    out[period - 1] = cs[period - 1] / period
    out[period:] = (cs[period:] - cs[:-period]) / period
    return out


def _rolling_min_np(data, period):
    """Rolling минимум в прозорец `period`. NaN до пълнота на прозореца."""
    n_bars = len(data)
    out = np.full(n_bars, np.nan, dtype=float)
    for i in range(period - 1, n_bars):
        out[i] = np.min(data[i - period + 1:i + 1])
    return out


def _rolling_max_np(data, period):
    """Rolling максимум в прозорец `period`. NaN до пълнота на прозореца."""
    n_bars = len(data)
    out = np.full(n_bars, np.nan, dtype=float)
    for i in range(period - 1, n_bars):
        out[i] = np.max(data[i - period + 1:i + 1])
    return out


# ==========================================
# KoKali B ИНДИКАТОРНИ ФУНКЦИИ (NumPy)
# ==========================================

def calculate_wavetrend_np(closes, highs, lows, channel_len=9, avg_len=12, ma_len=3):
    """WaveTrend Oscillator (ядрото на Market Cipher).

    Изчислява двукомпонентен momentum осцилатор:

    1. hlc3 = средна от high, low, close.
    2. esa = EMA(hlc3, channel_len) — гладко „центриране".
    3. d = EMA(|hlc3 - esa|, channel_len) — мярка за разпръснатост.
    4. ci = (hlc3 - esa) / (0.015 * d) — нормализирано отклонение.
    5. wt1 = EMA(ci, avg_len) — основната линия.
    6. wt2 = SMA(wt1, ma_len) — сигналната линия.

    Cross събитията на wt1 спрямо wt2 са основни сигнали в Market Cipher
    методологията и Koko ги използва като ALGO #1 в confluence-а.

    Args:
        closes, highs, lows: 1D масиви с пазарни данни.
        channel_len: Период за esa и за d (default 9).
        avg_len: Период за EMA на ci → wt1 (default 12).
        ma_len: Период за SMA на wt1 → wt2 (default 3).

    Returns:
        Tuple от 2 numpy масива `(wt1, wt2)`. Дължина = len(closes).
    """
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    n_bars = len(closes)

    if n_bars < max(channel_len, avg_len, ma_len) + 1:
        return np.zeros(n_bars), np.zeros(n_bars)

    # hlc3 — типичната цена
    ap = (highs + lows + closes) / 3.0

    # esa = EMA(ap, channel_len) — гладко „средно ниво"
    esa = calculate_ema_np(ap, channel_len)

    # d_stoch = EMA(|ap - esa|, channel_len) — мярка за разпръснатост
    d_stoch = calculate_ema_np(np.abs(ap - esa), channel_len)

    # ci = (ap - esa) / (0.015 * d_stoch). 0.015 е константата на LazyBear.
    # При d == 0 пазим от деление на 0 → подменяме с 1.0, после нулираме ci.
    d_safe = np.where(d_stoch == 0, 1.0, d_stoch)
    ci = (ap - esa) / (0.015 * d_safe)
    ci = np.where(d_stoch == 0, 0.0, ci)

    # tci = EMA(ci, avg_len) → това е wt1
    wt1 = calculate_ema_np(ci, avg_len)

    # wt2 = SMA(wt1, ma_len)
    wt2 = _sma_np(wt1, ma_len)
    # Запълваме NaN в началото с wt1 — иначе масивите не са usable надолу.
    nan_mask = np.isnan(wt2)
    wt2[nan_mask] = wt1[nan_mask]

    return wt1, wt2


def calculate_stochrsi_np(closes, rsi_len=14, stoch_len=14, k_smooth=3, d_smooth=3, use_log=False):
    """StochRSI с %K и %D smoothing — momentum осцилатор от втори ред.

    Алгоритъм:
    1. Изчисли RSI с прозорец `rsi_len`.
    2. Намери rolling min/max на RSI в `stoch_len` бара.
    3. stoch_rsi = (RSI - RSI_min) / (RSI_max - RSI_min) * 100.
    4. %K = SMA(stoch_rsi, k_smooth).
    5. %D = SMA(%K, d_smooth).

    Защо двойно гладене: суровият stochRSI е много „нервен" — крос-овете
    идват често и създават шум. SMA гладенето стабилизира сигнала.

    Args:
        closes: Numpy масив с close цени.
        rsi_len: Прозорец на първичния RSI (default 14).
        stoch_len: Прозорец за rolling min/max (default 14).
        k_smooth: SMA период за %K (default 3).
        d_smooth: SMA период за %D (default 3).
        use_log: Ако True, RSI се смята върху `log(close)` — паритет с KoKali B
            (Pine `stochUseLog=true` default). False (default) = каноничен
            Chande/Kroll StochRSI върху суров close = текущо production поведение.
            Виж `STOCH_USE_LOG` (apex_config) за централен контрол.

    Returns:
        Tuple от 2 масива `(k_stoch, d_stoch)`. При недостатъчни данни —
        масиви запълнени с 50.0 (неутрални).
    """
    closes = np.asarray(closes, dtype=float)
    n_bars = len(closes)

    if n_bars < rsi_len + stoch_len:
        return np.full(n_bars, 50.0), np.full(n_bars, 50.0)

    # use_log=True → RSI върху log(close) за паритет с KoKali B (stochUseLog=true).
    # use_log=False (default) → каноничен StochRSI върху суров close = текущо поведение.
    # np.maximum floor: повреден Bitget 0/отрицателен бар → np.log(0)=-inf, който
    # NaN guard-овете долу НЕ хващат (np.isnan(-inf)=False) → би се просмукал неуловен.
    # 1e-9 floor пази True пътя + бектеста. False пътят (else closes) е непокътнат.
    rsi_src = np.log(np.maximum(closes, 1e-9)) if use_log else closes
    rsi = calculate_rsi_np(rsi_src, rsi_len)

    rsi_min = _rolling_min_np(rsi, stoch_len)
    rsi_max = _rolling_max_np(rsi, stoch_len)

    denom = rsi_max - rsi_min
    denom_safe = np.where(denom == 0, 1.0, denom)
    stoch_rsi = np.where(denom == 0, 50.0, (rsi - rsi_min) / denom_safe * 100.0)

    # NaN от rolling helpers — нулираме до неутрални 50
    stoch_rsi = np.where(np.isnan(stoch_rsi), 50.0, stoch_rsi)

    k_stoch = _sma_np(stoch_rsi, k_smooth)
    k_stoch = np.where(np.isnan(k_stoch), 50.0, k_stoch)

    d_stoch = _sma_np(k_stoch, d_smooth)
    d_stoch = np.where(np.isnan(d_stoch), 50.0, d_stoch)

    return k_stoch, d_stoch


def calculate_mfi_body_np(opens, closes, highs, lows, period=60, multiplier=150.0):
    """Money Flow Index (метод със съотношение на свещното тяло).

    Това НЕ е класическият MFI на TradingView (volume-weighted price). Това
    е „body-ratio" вариантът от Market Cipher B: измерва от каква част на
    range-а е оформено тялото на свещта, после гладено със SMA.

    body_ratio = (close - open) / (high - low) — стойност в [-1, 1].
    MFI = SMA(body_ratio, period) * multiplier.

    Положителните стойности = bullish напор, отрицателните = bearish.

    Args:
        opens, closes, highs, lows: Numpy масиви с OHLC.
        period: SMA прозорец (default 60 — дълъг, за стабилност).
        multiplier: Скалиращ множител (default 150.0, Market Cipher оригинал).

    Returns:
        Numpy масив с MFI стойности. Нули преди прозорецът да се напълни.
    """
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    n_bars = len(closes)

    if n_bars < period:
        return np.zeros(n_bars)

    body = closes - opens
    range_ = highs - lows
    range_safe = np.where(range_ == 0, 1.0, range_)
    body_ratio = np.where(range_ == 0, 0.0, body / range_safe)

    mfi = _sma_np(body_ratio, period) * multiplier
    mfi = np.where(np.isnan(mfi), 0.0, mfi)

    return mfi


def _bars_since_np(cond_arr, max_bars=10000):
    """Numpy еквивалент на Pine ta.barssince(cond).

    Връща масив, в който всеки елемент е „броят барове откак `cond` беше
    True за последно", или `max_bars` ако никога не е било.

    Args:
        cond_arr: Boolean масив (или iterable, кастира се към bool).
        max_bars: Максимална стойност (default 10000 — практически „никога").

    Returns:
        Целочислен numpy масив със същата дължина.
    """
    cond = np.asarray(cond_arr, dtype=bool)
    n_bars = len(cond)
    out = np.full(n_bars, max_bars, dtype=int)
    counter = max_bars
    for i in range(n_bars):
        if cond[i]:
            counter = 0
        else:
            counter = min(counter + 1, max_bars)
        out[i] = counter
    return out


def calculate_kokali_confluence_np(closes, highs, lows, opens, volumes=None,
                                    wt_params=None, rsi_period=14, mfi_period=60,
                                    stoch_rsi_len=14, stoch_k_smooth=3,
                                    vwap_len=20, algo_lookback=3, stoch_use_log=False):
    """KoKali B 5-индикаторна confluence машина.

    Парира Pine V6.4 имплементацията (KoKali_B_V6_4.pine:343-363). Брои
    колко от 5-те ALGO теста сочат в bullish/bearish посока:

    - ALGO #1 (WaveTrend cross): `bars_since(wt_cross_up) <= algo_lookback`.
    - ALGO #2 (MFI):             `mfi > 0` (моментно).
    - ALGO #3 (VWAP gradient):   `wt1 - wt2 > 0` (НЕ price-vs-VWMA).
    - ALGO #4 (RSI):             `rsi > 50` (моментно).
    - ALGO #5 (StochRSI cross):  `bars_since(stoch_bull_cross) <= algo_lookback`.

    Резултатът е tuple от два брояча (0–5 всеки) на барова резолюция, плюс
    диагностичните стойности на всички sub-индикатори (за UI и логване).

    ВАЖНО за поддръжката: ключовете в върнатия речник (`'algo_bull'`,
    `'wt1'`, `'rsi'` и т.н.) са консумирани от brain loop-а и UI кода —
    не ги преименувай без широк grep.

    Args:
        closes, highs, lows, opens: Numpy масиви с OHLC.
        volumes: Опционален volume масив (за VWMA approximation).
        wt_params: Dict с WaveTrend параметри (`channel_len`, `avg_len`,
            `ma_len`); None → default-и.
        rsi_period: Прозорец за RSI (default 14).
        mfi_period: Прозорец за body-ratio MFI (default 60).
        stoch_rsi_len: Прозорец за StochRSI (default 14).
        stoch_k_smooth: SMA период за StochRSI %K (default 3).
        vwap_len: Прозорец за legacy VWAP (default 20).
        algo_lookback: Rolling прозорец за cross-базирани ALGO-та
            (default 3, Pine конвенция); 0 = legacy моментно поведение.
        stoch_use_log: Подава се на StochRSI — `log(close)` source за KoKali B
            паритет (default False = суров close). Виж `STOCH_USE_LOG` (config).

    Returns:
        Dict с ключове: `algo_bull`, `algo_bear` (брояци 0–5),
        `wt1`, `wt2`, `rsi`, `mfi`, `stoch_k`, `stoch_d`,
        `vwap_cross`, `vwap`, `wt_gradient`,
        `wt_cross_up`, `wt_cross_down`, `stoch_bull_cross`, `stoch_bear_cross`.
    """
    closes = np.asarray(closes, dtype=float)
    highs = np.asarray(highs, dtype=float)
    lows = np.asarray(lows, dtype=float)
    opens = np.asarray(opens, dtype=float)
    n_bars = len(closes)

    # --- Изчисляваме sub-индикаторите ---

    # WaveTrend
    if wt_params is None:
        wt_params = {}
    wt1, wt2 = calculate_wavetrend_np(
        closes, highs, lows,
        channel_len=wt_params.get('channel_len', 9),
        avg_len=wt_params.get('avg_len', 12),
        ma_len=wt_params.get('ma_len', 3)
    )

    # RSI
    rsi = calculate_rsi_np(closes, rsi_period)

    # MFI (body-ratio Market Cipher вариант)
    mfi = calculate_mfi_body_np(opens, closes, highs, lows, period=mfi_period)

    # StochRSI
    stoch_k, stoch_d = calculate_stochrsi_np(closes, rsi_len=stoch_rsi_len,
                                              k_smooth=stoch_k_smooth,
                                              use_log=stoch_use_log)

    # VWAP апроксимация (rolling VWMA) — запазен за backward compat / UI
    if volumes is not None:
        volumes = np.asarray(volumes, dtype=float)
        vol_safe = np.where(volumes == 0, 1.0, volumes)
        vp = closes * vol_safe
        vwap = _sma_np(vp, vwap_len) / np.where(
            _sma_np(vol_safe, vwap_len) == 0, 1.0, _sma_np(vol_safe, vwap_len)
        )
        vwap = np.where(np.isnan(vwap), closes, vwap)
    else:
        vwap = _sma_np(closes, vwap_len)
        vwap = np.where(np.isnan(vwap), closes, vwap)

    vwap_cross = closes > vwap  # legacy display поле

    # --- WT gradient (Pine: wtVwap = wt1 - wt2) ---
    wt_gradient = wt1 - wt2

    # --- Детекция на cross-овете (1-bar преход) ---
    # wt_cross_up: wt1 току-що прекоси над wt2 (било е <=, сега е >)
    wt1_prev = np.concatenate([[wt1[0]], wt1[:-1]])
    wt2_prev = np.concatenate([[wt2[0]], wt2[:-1]])
    wt_cross_up   = (wt1_prev <= wt2_prev) & (wt1 > wt2)
    wt_cross_down = (wt1_prev >= wt2_prev) & (wt1 < wt2)

    sk_prev = np.concatenate([[stoch_k[0]], stoch_k[:-1]])
    sd_prev = np.concatenate([[stoch_d[0]], stoch_d[:-1]])
    stoch_bull_cross = (sk_prev <= sd_prev) & (stoch_k > stoch_d)
    stoch_bear_cross = (sk_prev >= sd_prev) & (stoch_k < stoch_d)

    # --- Брояене на confluence-а на всеки бар ---
    algo_bull = np.zeros(n_bars, dtype=int)
    algo_bear = np.zeros(n_bars, dtype=int)

    if algo_lookback and algo_lookback > 0:
        # Pine V6.4 режим — rolling N-bar прозорец за cross-базирани ALGO-та
        bs_wt_up   = _bars_since_np(wt_cross_up)
        bs_wt_dn   = _bars_since_np(wt_cross_down)
        bs_st_bull = _bars_since_np(stoch_bull_cross)
        bs_st_bear = _bars_since_np(stoch_bear_cross)

        # ALGO #1: WT cross в lookback прозореца
        algo_bull += (bs_wt_up <= algo_lookback).astype(int)
        algo_bear += (bs_wt_dn <= algo_lookback).astype(int)

        # ALGO #5: StochRSI cross в lookback прозореца
        algo_bull += (bs_st_bull <= algo_lookback).astype(int)
        algo_bear += (bs_st_bear <= algo_lookback).astype(int)
    else:
        # Legacy моментен режим — backward compat
        algo_bull += (wt1 > wt2).astype(int)
        algo_bear += (wt1 < wt2).astype(int)
        algo_bull += (stoch_k > stoch_d).astype(int)
        algo_bear += (stoch_k < stoch_d).astype(int)

    # ALGO #2: MFI > 0 / < 0 (моментен в Pine)
    algo_bull += (mfi > 0).astype(int)
    algo_bear += (mfi < 0).astype(int)

    # ALGO #3 (Pine "hasVwapBull/Bear"): знак на WT gradient — wt1 - wt2 > 0
    # Pine V6.4 line 243+346: wtVwap = wt1 - wt2; hasVwapBull = wtVwap > 0
    algo_bull += (wt_gradient > 0).astype(int)
    algo_bear += (wt_gradient < 0).astype(int)

    # ALGO #4: RSI > 50 / < 50 (моментен)
    algo_bull += (rsi > 50).astype(int)
    algo_bear += (rsi < 50).astype(int)

    return {
        'algo_bull': algo_bull,
        'algo_bear': algo_bear,
        'wt1': wt1,
        'wt2': wt2,
        'rsi': rsi,
        'mfi': mfi,
        'stoch_k': stoch_k,
        'stoch_d': stoch_d,
        'vwap_cross': vwap_cross,
        'vwap': vwap,
        'wt_gradient': wt_gradient,
        'wt_cross_up': wt_cross_up,
        'wt_cross_down': wt_cross_down,
        'stoch_bull_cross': stoch_bull_cross,
        'stoch_bear_cross': stoch_bear_cross,
    }


def calculate_stochrsi_flip_np(k, d, lookback=5, wt1=None, wt2=None):
    """StochRSI Flip — patternът открит от Koko (momentum rejection).

    Идеята: когато StochRSI прави bull cross, последван бързо (в `lookback`
    барове) от bear cross — това е „flip" сигнал за rejection на момента.
    И симетрично — bear cross последван от bull cross = bull flip.

    Enhanced версията допълнително изисква:
    - Crossroad-ът да е в extreme зона (K <= 20 за bull, K >= 70 за bear), ИЛИ
    - WaveTrend потвърждение в същата посока.

    Това намалява шума и оставя само силните rejection сигнали.

    ВАЖНО: параметрите `k` и `d` тук НЕ са преименувани на `k_stoch` /
    `d_stoch` защото са публични имена на параметрите — извикващият код
    ги подава с тези имена и преименуването е BC break.

    Args:
        k: Numpy масив с %K на StochRSI.
        d: Numpy масив с %D на StochRSI.
        lookback: Колко бара назад да гледаме за обратния cross (default 5).
        wt1, wt2: Опционални WaveTrend линии за enhanced confirmation.

    Returns:
        Dict с булеви масиви: `bull_flip`, `bear_flip`,
        `bull_flip_enhanced`, `bear_flip_enhanced`. Дължина = len(k).
    """
    k_stoch = np.asarray(k, dtype=float)
    d_stoch = np.asarray(d, dtype=float)
    n_bars = len(k_stoch)

    bull_flip = np.zeros(n_bars, dtype=bool)
    bear_flip = np.zeros(n_bars, dtype=bool)
    bull_flip_enhanced = np.zeros(n_bars, dtype=bool)
    bear_flip_enhanced = np.zeros(n_bars, dtype=bool)

    if n_bars < 2:
        return {
            'bull_flip': bull_flip,
            'bear_flip': bear_flip,
            'bull_flip_enhanced': bull_flip_enhanced,
            'bear_flip_enhanced': bear_flip_enhanced,
        }

    # Засичаме crossover-ите (1-bar преход)
    bull_cross = np.zeros(n_bars, dtype=bool)
    bear_cross = np.zeros(n_bars, dtype=bool)
    for i in range(1, n_bars):
        bull_cross[i] = (k_stoch[i] > d_stoch[i]) and (k_stoch[i - 1] <= d_stoch[i - 1])
        bear_cross[i] = (k_stoch[i] < d_stoch[i]) and (k_stoch[i - 1] >= d_stoch[i - 1])

    # Брояци „барове от последен cross" за всяка посока
    bars_since_bull = np.zeros(n_bars, dtype=int)
    bars_since_bear = np.zeros(n_bars, dtype=int)
    last_bull = -1
    last_bear = -1

    for i in range(n_bars):
        if bull_cross[i]:
            last_bull = i
        if bear_cross[i]:
            last_bear = i

        bars_since_bull[i] = (i - last_bull) if last_bull >= 0 else -1
        bars_since_bear[i] = (i - last_bear) if last_bear >= 0 else -1

    # Flip сигнали — обратен cross скоро след първоначалния
    for i in range(1, n_bars):
        # bear_flip: bear cross скоро след bull cross (момент отхвърлен)
        if bear_cross[i] and bars_since_bull[i] > 0 and bars_since_bull[i] <= lookback:
            bear_flip[i] = True

        # bull_flip: bull cross скоро след bear cross
        if bull_cross[i] and bars_since_bear[i] > 0 and bars_since_bear[i] <= lookback:
            bull_flip[i] = True

    # Enhanced: flip в extreme зона ИЛИ WT потвърждение
    has_wt = (wt1 is not None) and (wt2 is not None)
    if has_wt:
        wt1 = np.asarray(wt1, dtype=float)
        wt2 = np.asarray(wt2, dtype=float)

    for i in range(n_bars):
        if bull_flip[i]:
            in_extreme = k_stoch[i] <= 20
            wt_confirm = (wt1[i] > wt2[i]) if has_wt else False
            if in_extreme or wt_confirm:
                bull_flip_enhanced[i] = True

        if bear_flip[i]:
            in_extreme = k_stoch[i] >= 70
            wt_confirm = (wt1[i] < wt2[i]) if has_wt else False
            if in_extreme or wt_confirm:
                bear_flip_enhanced[i] = True

    return {
        'bull_flip': bull_flip,
        'bear_flip': bear_flip,
        'bull_flip_enhanced': bull_flip_enhanced,
        'bear_flip_enhanced': bear_flip_enhanced,
    }


def calculate_big_sell_signal_1h(df_1h, ob_level=60,
                                 channel_len=9, avg_len=12, ma_len=3):
    """Port на KoKali B Big Sell за PATH 3 SHORT на бота.

    БГ обяснение:
        Big Sell е честият червен "Sell" сигнал от KoKali B (за разлика от
        рядкия Gold Sell). Две условия на текущия бар:
        1. WT мечи кросовър (wt1 пресича ПОД wt2) — momentum обрат надолу.
        2. WT overbought: wt2 >= ob_level — претовареност.
        БЕЗ дивергенция, БЕЗ RSI филтър (затова е чест и навременен).

    Pine източник (KoKali_B_V6_5.pine:417):
        bigSellSignal = wtCross and wtCrossDown and wtOverbought
        wtOverbought = wt2 >= obLevel   (Pine default obLevel = 53)

    Koko 2026-06-06: PATH 3 смени Gold Sell → Big Sell (Gold беше твърде
    рядък, ~0/година). ob_level=60 (Level 2, НЕ default 53) — на 1H +53 е
    твърде шумно (crypto-daytrader audit: +60 реже false shorts в range).

    Аргументи:
        df_1h: pandas.DataFrame с колони close (+ high/low за WT). 1H ресолюция.
        ob_level: WT overbought праг (default 60 = Level 2).
        channel_len, avg_len, ma_len: WaveTrend параметри (9/12/3 Pine defaults).

    Връща dict:
        - big_sell_triggered: bool (WT crossunder + overbought на текущ бар)
        - wt_cross_down: bool (WT мечи cross)
        - wt_overbought: bool (wt2 >= ob_level)
        - wt1, wt2: текущи WT стойности (за terminal видимост)
        - ob_level: използваното ниво (за UI)
    """
    if 'close' not in df_1h.columns:
        raise ValueError("calculate_big_sell_signal_1h: липсва колона 'close'")
    empty = {
        'big_sell_triggered': False, 'wt_cross_down': False, 'wt_overbought': False,
        'wt1': float('nan'), 'wt2': float('nan'), 'ob_level': float(ob_level),
    }
    closes = df_1h['close'].to_numpy(dtype=float)
    if len(closes) < 30:
        return empty
    highs = df_1h['high'].to_numpy(dtype=float) if 'high' in df_1h.columns else closes
    lows = df_1h['low'].to_numpy(dtype=float) if 'low' in df_1h.columns else closes

    wt1, wt2 = calculate_wavetrend_np(closes, highs, lows,
                                      channel_len=channel_len, avg_len=avg_len, ma_len=ma_len)
    if np.isnan(wt1[-1]) or np.isnan(wt2[-1]):
        return empty

    # WT crossunder (wt1 пресича ПОД wt2) — същата explicit >=/< двойка като
    # Blood Diamond red_diamond (qa-inspector parity 2026-05-31: sign-product
    # пропускаше equality барове → по-малко сигнали от TV).
    wt_cross_down = bool(wt1[-2] >= wt2[-2] and wt1[-1] < wt2[-1])
    # Overbought: wt2 на текущия бар >= ob_level (Pine wtOverbought).
    wt_overbought = bool(wt2[-1] >= float(ob_level))

    return {
        'big_sell_triggered': bool(wt_cross_down and wt_overbought),
        'wt_cross_down': wt_cross_down,
        'wt_overbought': wt_overbought,
        'wt1': float(wt1[-1]), 'wt2': float(wt2[-1]),
        'ob_level': float(ob_level),
    }


def calculate_blood_diamond_signal_1h(df_1h, ema1_len=5, ema2_len=11,
                                      channel_len=9, avg_len=12, ma_len=3):
    """Port на KoKali A V6.3 Blood Diamond за PATH 4 SHORT на бота.

    БГ обяснение:
        Blood Diamond е рядък bearish entry сигнал от KoKali A:
        redDiamond + redCross на СЪЩИЯ бар (силно мечо двойно потвърждение).
        - redDiamond = WT мечи кросовър (wt1 пресича под wt2) = momentum.
        - redCross   = EMA5 пресича под EMA11 (ribbon мечи cross) = тренд.

    Pine източник (KoKali_A_V6_3.pine:126-181):
        ema1 = ta.ema(close, 5); ema2 = ta.ema(close, 11)
        [wt1, wt2] = f_wavetrend(...)
        wtCross = ta.cross(wt1, wt2); wtCrossDown = wt1 < wt2
        redDiamond   = wtCross and wtCrossDown
        redCross     = ta.crossunder(ema1, ema2)
        bloodDiamond = redDiamond and redCross

    За разлика от Gold Sell — НЯМА fractal/divergence, само 2 crossover-а на
    текущия бар → точен port без latency компенсация.

    Връща dict:
        - blood_diamond_triggered: bool (двата cross-а на текущия бар)
        - red_diamond: bool (WT мечи cross)
        - red_cross: bool (EMA5/11 мечи cross)
        - wt1, wt2, ema1, ema2: текущи стойности (за terminal видимост)
    """
    if 'close' not in df_1h.columns:
        raise ValueError("calculate_blood_diamond_signal_1h: липсва колона 'close'")
    empty = {
        'blood_diamond_triggered': False, 'red_diamond': False, 'red_cross': False,
        'wt1': float('nan'), 'wt2': float('nan'),
        'ema1': float('nan'), 'ema2': float('nan'),
    }
    closes = df_1h['close'].to_numpy(dtype=float)
    if len(closes) < 30:
        return empty
    highs = df_1h['high'].to_numpy(dtype=float) if 'high' in df_1h.columns else closes
    lows = df_1h['low'].to_numpy(dtype=float) if 'low' in df_1h.columns else closes

    wt1, wt2 = calculate_wavetrend_np(closes, highs, lows,
                                      channel_len=channel_len, avg_len=avg_len, ma_len=ma_len)
    ema1 = calculate_ema_np(closes, ema1_len)
    ema2 = calculate_ema_np(closes, ema2_len)

    if (np.isnan(wt1[-1]) or np.isnan(wt2[-1]) or
            np.isnan(ema1[-1]) or np.isnan(ema2[-1])):
        return empty

    # redDiamond = WT crossunder (wt1 пресича ПОД wt2). Pine: wtCross and wtCrossDown.
    # Explicit >=/< двойка (НЕ sign-product) → parity с Pine ta.cross дори при
    # допир-барове (qa-inspector 2026-05-31: sign-product пропускаше equality барове
    # → по-малко сигнали от TV, чупеше parity verify-а заради който port-ът съществува).
    red_diamond = bool(wt1[-2] >= wt2[-2] and wt1[-1] < wt2[-1])

    # redCross: ema1 crossunder ema2 (беше >=, сега <).
    red_cross = bool(ema1[-2] >= ema2[-2] and ema1[-1] < ema2[-1])

    return {
        'blood_diamond_triggered': bool(red_diamond and red_cross),
        'red_diamond': red_diamond,
        'red_cross': red_cross,
        'wt1': float(wt1[-1]), 'wt2': float(wt2[-1]),
        'ema1': float(ema1[-1]), 'ema2': float(ema2[-1]),
    }


def calculate_green_diamond_signal(df, ema1_len=5, ema2_len=11,
                                   channel_len=9, avg_len=12, ma_len=3):
    """Port на KoKali A V6.3 Green Diamond за PATH 5 LONG — ОГЛЕДАЛО на Blood Diamond.

    БГ обяснение:
        Green Diamond е рядък bullish entry сигнал от KoKali A:
        greenDiamond + greenCross на СЪЩИЯ бар (силно бичо двойно потвърждение).
        - greenDiamond = WT бичи кросовър (wt1 пресича НАД wt2) = momentum.
        - greenCross   = EMA5 пресича НАД EMA11 (ribbon бичи cross) = тренд.

    Pine източник (KoKali_A_V6_3.pine, огледало на bloodDiamond):
        greenDiamond   = wtCross and wtCrossUp    (wt1 > wt2)
        greenCross     = ta.crossover(ema1, ema2)
        greenDiamondSig = greenDiamond and greenCross

    ВАЖНО — TF-agnostic: подай df на ЖЕЛАНИЯ timeframe. PATH 5 го вика с 2D df
    (ресемпл 1D→2D, виж apex_data.resample_ohlcv_2d), затова param е `df`, не
    `df_1h`. Математиката е същата за всеки TF — crossover на последния бар.

    Връща dict:
        - green_diamond_triggered: bool (двата cross-а НАГОРЕ на текущия бар)
        - green_diamond: bool (WT бичи cross)
        - green_cross: bool (EMA5/11 бичи cross)
        - wt1, wt2, ema1, ema2: текущи стойности (за terminal видимост)
    """
    if 'close' not in df.columns:
        raise ValueError("calculate_green_diamond_signal: липсва колона 'close'")
    empty = {
        'green_diamond_triggered': False, 'green_diamond': False, 'green_cross': False,
        'wt1': float('nan'), 'wt2': float('nan'),
        'ema1': float('nan'), 'ema2': float('nan'),
    }
    closes = df['close'].to_numpy(dtype=float)
    if len(closes) < 30:
        return empty
    highs = df['high'].to_numpy(dtype=float) if 'high' in df.columns else closes
    lows = df['low'].to_numpy(dtype=float) if 'low' in df.columns else closes

    wt1, wt2 = calculate_wavetrend_np(closes, highs, lows,
                                      channel_len=channel_len, avg_len=avg_len, ma_len=ma_len)
    ema1 = calculate_ema_np(closes, ema1_len)
    ema2 = calculate_ema_np(closes, ema2_len)

    if (np.isnan(wt1[-1]) or np.isnan(wt2[-1]) or
            np.isnan(ema1[-1]) or np.isnan(ema2[-1])):
        return empty

    # greenDiamond = WT crossover (wt1 пресича НАД wt2). Огледало на redDiamond.
    # Explicit <=/> двойка (НЕ sign-product) → parity с Pine ta.cross при допир-барове.
    green_diamond = bool(wt1[-2] <= wt2[-2] and wt1[-1] > wt2[-1])

    # greenCross: ema1 crossover ema2 (огледало на redCross crossunder).
    green_cross = bool(ema1[-2] <= ema2[-2] and ema1[-1] > ema2[-1])

    return {
        'green_diamond_triggered': bool(green_diamond and green_cross),
        'green_diamond': green_diamond,
        'green_cross': green_cross,
        'wt1': float(wt1[-1]), 'wt2': float(wt2[-1]),
        'ema1': float(ema1[-1]), 'ema2': float(ema2[-1]),
    }


# ==========================================
# PANDAS ВАРИАНТИ (за DataFrame / разширени feature-и)
# ==========================================

def calculate_rsi(prices, period=14):
    """RSI чрез pandas. Приема Series или list/array.

    Различия от `calculate_rsi_np`:
    - Използва pandas `.rolling(...).mean()` вместо ръчно Wilder smoothing.
      Резултатът е числено близък, но не идентичен (rolling mean ≠ RMA в
      ранните барове).
    - По-удобен за DataFrame обогатяване, по-бавен за hot path.

    Args:
        prices: pandas Series или list/numpy масив с close цени.
        period: RSI прозорец (default 14).

    Returns:
        pandas Series със същата дължина. NaN преди period-ия индекс.
    """
    if isinstance(prices, pd.Series):
        delta = prices.diff()
    else:
        prices = pd.Series(prices)
        delta = prices.diff()

    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_atr(df, period=14):
    """ATR чрез pandas DataFrame (изисква колони 'high', 'low', 'close').

    Args:
        df: DataFrame с минимум 'high', 'low', 'close' колони.
        period: Прозорец (default 14).

    Returns:
        pandas Series с ATR стойности (rolling mean на TR).
    """
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())

    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    return true_range.rolling(period).mean()


def calculate_macd(prices, fast=12, slow=26, signal=9):
    """MACD чрез pandas.

    Args:
        prices: Series или list/array с close цени.
        fast, slow, signal: Стандартни MACD параметри (default 12/26/9).

    Returns:
        Tuple `(macd_line, signal_line)` — две pandas Series.
    """
    if not isinstance(prices, pd.Series):
        prices = pd.Series(prices)

    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal).mean()

    return macd_line, signal_line


def calculate_stochastic(df, period=14):
    """Stochastic Oscillator чрез pandas DataFrame.

    Различава се от StochRSI — тук базата е цената (close vs high/low),
    не RSI. Класическа дефиниция на George Lane.

    Args:
        df: DataFrame с 'high', 'low', 'close'.
        period: Прозорец (default 14).

    Returns:
        Tuple `(k_stoch, d_stoch)` — две pandas Series. %D = SMA(%K, 3).
    """
    low_min = df['low'].rolling(window=period).min()
    high_max = df['high'].rolling(window=period).max()

    k_stoch = 100 * (df['close'] - low_min) / (high_max - low_min)
    d_stoch = k_stoch.rolling(window=3).mean()

    return k_stoch, d_stoch


def calculate_adx(df, period=14):
    """ADX чрез pandas DataFrame.

    Различие от numpy варианта: тук smoothing-ът е rolling mean (SMA), не
    Wilder RMA — затова стойностите се различават в първите ~30 бара.
    За production logic използвай `calculate_adx_np`.

    Args:
        df: DataFrame с 'high', 'low', 'close'.
        period: Wilder period (default 14).

    Returns:
        Скаларен последен ADX или 0 при празен DataFrame.
    """
    high_diff = df['high'].diff()
    low_diff = -df['low'].diff()

    plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
    minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)

    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.rolling(period).mean()

    return adx.iloc[-1] if len(adx) > 0 else 0


def calculate_advanced_features(df):
    """Обогатява DataFrame с 16+ технически индикатори за ML.

    Това е „eat the kitchen sink" функция — добавя всички feature-и, които
    се очакват от ML обучителния пайплайн в едно място. Поддръжката е по
    конвенция: имената на колоните се замразяват в pkl-овете (`feature_names_`).

    ВАЖНО: имената на колоните тук са pkl-зависими. НЕ преименувай:
    - `rsi`, `atr`, `macd`, `macd_signal`, `stoch_k`, `stoch_d`
    - `ema_9`, `ema_21`, `ema_50`, `vwap`
    - V9.1 recovery features: `pct_from_30d_low`, `pct_from_90d_low`,
      `drawdown_from_peak`, `price_vs_200sma`, `rsi_30_bars_ago`,
      `consecutive_green`.

    V9.1 контекстни feature-и: целта е моделът да различава „RSI=80 след
    дъно" (вероятна продължаваща мощ) от „RSI=80 на върха" (вероятен
    reversal). Без тях RSI се отчита еднакво и в двата случая.

    Args:
        df: pandas DataFrame с OHLCV колони (`open`, `high`, `low`,
            `close`, `volume`).

    Returns:
        Същият DataFrame с добавени feature колони (in-place + return).
    """
    df['volume_ma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma']

    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(20).std()
    df['atr'] = calculate_atr(df, 14)

    df['rsi'] = calculate_rsi(df['close'], 14)
    df['macd'], df['macd_signal'] = calculate_macd(df['close'])
    df['stoch_k'], df['stoch_d'] = calculate_stochastic(df)

    df['ema_9'] = df['close'].ewm(span=9).mean()
    df['ema_21'] = df['close'].ewm(span=21).mean()
    df['ema_50'] = df['close'].ewm(span=50).mean()

    df['higher_high'] = (df['high'] > df['high'].shift(1)).astype(int)
    df['lower_low'] = (df['low'] < df['low'].shift(1)).astype(int)

    df['vwap'] = (df['volume'] * df['close']).cumsum() / df['volume'].cumsum()

    # V9.1: Recovery/контекстни feature-и — учат модела, че RSI=80 след
    # дъно е различно от RSI=80 на върха.
    df['pct_from_30d_low']  = (df['close'] - df['low'].rolling(30).min()) / df['low'].rolling(30).min().replace(0, np.nan)
    df['pct_from_90d_low']  = (df['close'] - df['low'].rolling(90).min()) / df['low'].rolling(90).min().replace(0, np.nan)
    df['drawdown_from_peak'] = (df['close'] - df['high'].rolling(90).max()) / df['high'].rolling(90).max().replace(0, np.nan)
    df['price_vs_200sma']   = (df['close'] - df['close'].ewm(span=200).mean()) / df['close'].ewm(span=200).mean()
    df['rsi_30_bars_ago']   = df['rsi'].shift(30)
    _green = df['close'] > df['open']
    _groups = (_green != _green.shift()).cumsum()
    df['consecutive_green'] = _green.groupby(_groups).cumcount() + 1
    df.loc[~_green, 'consecutive_green'] = 0

    return df
