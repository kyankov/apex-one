"""apex_helpers.py — Обратно-съвместими re-export-и за стария монолитен модул.

Преди V3.0 целият код за индикатори, данни, анализ, риск и AI беше в един
огромен файл. По Rec 2 от рефактора всичко беше разнесено по dedicated модули
(apex_indicators, apex_data, apex_analysis, apex_trading, apex_ai). Този файл
оцелява само като thin wrapper — re-export-ва публичния API, за да не се
чупят стари import-и от външен код или legacy скриптове.

Ключови експорти:
    - Indicators: calculate_rsi/atr/macd/stochastic/adx, calculate_advanced_features
    - Data: OrderFlowAnalyzer, LiquidityHeatmap, PerformanceTracker, DataCollector
    - Analysis: MarketRegimeDetector
    - Trading: AdvancedRiskManager
    - AI: ImprovedTradingModel, AIEngine
    - Standalone wrappers за AIEngine static/instance методи

Зависимости:
    apex_indicators, apex_data, apex_analysis, apex_trading, apex_ai.

Защо съществува:
    Backward compatibility shim — нов код трябва да import-ва директно от
    специализираните модули, не от apex_helpers.
"""

# Indicators (apex_indicators.py)
from apex_indicators import (
    calculate_rsi,
    calculate_atr,
    calculate_macd,
    calculate_stochastic,
    calculate_adx,
    calculate_advanced_features,
)

# Data & Order Flow (apex_data.py)
from apex_data import (
    OrderFlowAnalyzer,
    LiquidityHeatmap,
    PerformanceTracker,
    DataCollector,
)

# Market Analysis (apex_analysis.py)
from apex_analysis import MarketRegimeDetector

# Trading & Risk (apex_trading.py)
from apex_trading import AdvancedRiskManager

# AI Models (apex_ai.py)
from apex_ai import ImprovedTradingModel, AIEngine

# Локален AIEngine instance — обслужва standalone wrapper-ите по-долу.
# Държи се на module-level, за да не се преобучава всеки път, когато
# външен код извика validate_market_data().
ai_local = AIEngine()


def validate_market_data(data):
    """Валидира входни OHLCV/feature данни през глобалния AIEngine.

    Тънък wrapper срещу `ai_local.validate_market_data`, за да позволи
    на legacy callers да викат функцията без да създават собствен AIEngine.

    Args:
        data: OHLCV масив или dict с feature стойности (формат специфичен
            за AIEngine.validate_market_data).

    Returns:
        Резултатът от AIEngine.validate_market_data — обикновено bool или
        tuple (is_valid, reason).
    """
    return ai_local.validate_market_data(data)


def cleanup_memory():
    """Освобождава GPU/CPU кеш-овете използвани от AIEngine.

    Делегира към статичния метод AIEngine.cleanup_memory. Полезно за
    извикване след тежки training/backtest сесии.
    """
    AIEngine.cleanup_memory()


def load_model_safely(model_path, device):
    """Зарежда сериализиран модел с try/except защита.

    Args:
        model_path: Път до .pkl или .pth файла.
        device: torch.device на което да се натовари моделът (cpu/cuda).

    Returns:
        Зареденият модел или None при грешка (AIEngine.load_model_safely
        обработва изключенията вътрешно).
    """
    return AIEngine.load_model_safely(model_path, device)
