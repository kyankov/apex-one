"""apex_backtest.py — Walk-forward бектестър за APEX One (V2.8+).

Този модул е offline валидатор на ML стратегията. Имплементира:

1. **Walk-forward rolling window**: train 60 дни → test 7 дни → shift 7 дни.
   На всеки прозорец тренираме чисто нов XGBRegressor двойник (UP/DOWN
   binary:logistic), за да избегнем data leak.
2. **Soft labels** (steepness=1.5) — мач с production training scheme.
3. **Slippage model** — реалистична симулация на market impact (виж
   `apex_trading.SlippageModel`).
4. **Comprehensive statistics** — Sharpe / Sortino / Calmar, R:R, Monte
   Carlo confidence intervals (1000 sim resampling).
5. **Savings logic** — изтегляне на печалба над прага (3x старт), запазва
   запас за следваща сесия.

Защо XGBRegressor (binary:logistic) вместо XGBClassifier: production
ensemble също използва regressor с soft labels (steepness=1.5), което
позволява да дадем „мек" вероятностен сигнал вместо твърд клас. Бектестът
огледало това поведение.

ВАЖНО за поддръжката:

- Train/val split вътре в прозореца е **chronological** (последните 15%
  като валидация), не random. По-стар random split (random_state=42)
  leak-ваше бъдещи свещи в обучението (фиксирано 2026-04-30, quant-researcher
  audit).
- Cooldown логиката (`_cooldown_candles = 3` след загуба) огледало live
  3h cooldown на 1H данни.
- Session filter блокира UTC часове 1 и 5 (03:00 / 07:00 EET) — наблюдавани
  най-слаби за XRP исторически.

Зависимости:
    time, datetime, numpy, xgboost (lazy import); apex_config (logger,
    TIME_STEP, STARTING_BALANCE); apex_trading (PaperTrader, SlippageModel);
    apex_ai (AIEngine); apex_indicators (RSI, EMA, MACD, ADX, ATR).
"""

import time
from datetime import datetime

import numpy as np

from apex_config import logger, TIME_STEP, STARTING_BALANCE
from apex_trading import PaperTrader, SlippageModel
from apex_ai import AIEngine
from apex_indicators import (
    calculate_rsi_np, calculate_ema_np, calculate_macd_np,
    calculate_adx_np, calculate_atr_np
)


class BacktestReport:
    """Forming-engine за пълна backtest статистика.

    Включва:
    - Класически метрики: win rate, total PnL, profit factor, max drawdown.
    - Risk-adjusted return: Sharpe, Sortino, Calmar ratios.
    - Per-trade R:R анализ.
    - Monte Carlo (1000 симулации с resampling) → 95% CI за финален PnL +
      max drawdown + вероятност за печалбоносност.

    Attributes:
        trades: Списък от dict-ове, представящи всяка сделка.
        initial_balance: Начален баланс в base currency (XRP).
        savings: Изтеглена печалба над прага.
        savings_count: Брой случаи на withdrawal.
        coin_start_price: Цена на първата свещ (за USDT конверсия).
        last_price: Цена на последната свещ.
    """

    def __init__(self, trades, initial_balance=STARTING_BALANCE, savings=0.0,
                 savings_count=0, coin_start_price=1.0, last_price=1.0):
        self.trades = trades
        self.initial_balance = initial_balance
        self.savings = savings
        self.savings_count = savings_count
        self.coin_start_price = coin_start_price
        self.last_price = last_price

    def compute(self):
        """Изчислява пълния пакет от метрики. Връща dict с 22 ключа."""
        if not self.trades:
            return self._empty_report()

        pnls = np.array([t['pnl'] for t in self.trades])
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]

        total_pnl = float(pnls.sum())
        win_rate = len(wins) / len(pnls) * 100 if len(pnls) > 0 else 0
        avg_win = float(wins.mean()) if len(wins) > 0 else 0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0

        gross_profit = float(wins.sum()) if len(wins) > 0 else 0
        gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        # Max drawdown
        cumulative = np.cumsum(pnls)
        peak = np.maximum.accumulate(cumulative + self.initial_balance)
        drawdown_pct = (cumulative + self.initial_balance - peak) / np.where(peak == 0, 1, peak) * 100
        max_drawdown = float(abs(drawdown_pct.min())) if len(drawdown_pct) > 0 else 0

        # Proper Sharpe Ratio: (mean(returns) - Rf) / std(returns) * sqrt(8760) for hourly
        returns = self._compute_returns()
        sharpe = self._sharpe_ratio(returns)
        sortino = self._sortino_ratio(returns)

        # Calmar Ratio: annualized return / max drawdown
        # final_balance = actual remaining balance (after savings withdrawn)
        final_balance = self.initial_balance + total_pnl - self.savings
        # total_return uses full value (balance + savings) for accurate ratios
        total_value = final_balance + self.savings
        total_return_pct = ((total_value / self.initial_balance) - 1) * 100
        # Annualize based on trade span
        trade_span_hours = self._trade_span_hours()
        annualized_return = total_return_pct * (8760 / max(trade_span_hours, 1))
        calmar = annualized_return / max(max_drawdown, 0.01)

        # Per-trade R:R
        rr_ratios = [t.get('rr', 0) for t in self.trades if 'rr' in t]
        avg_rr = float(np.mean(rr_ratios)) if rr_ratios else 0

        # Monte Carlo
        mc = self._monte_carlo(pnls)

        return {
            'total_trades': len(pnls),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar,
            'annualized_return': annualized_return,
            'avg_rr': avg_rr,
            'final_balance': final_balance,
            'monte_carlo': mc,
            'savings': self.savings,
            'savings_count': self.savings_count,
            'total_value': final_balance + self.savings,
            'coin_start_price': self.coin_start_price,
            'last_price': self.last_price,
            'total_pnl_usdt': total_pnl * self.last_price,
            'total_value_usdt': (final_balance + self.savings) * self.last_price,
            'initial_balance_usdt': STARTING_BALANCE,
        }

    def _compute_returns(self):
        """Per-trade доходност като % от margin (или от initial_balance fallback)."""
        returns = []
        for t in self.trades:
            margin = t.get('margin', t.get('margin_xrp', 0))
            if margin > 0:
                returns.append(t['pnl'] / margin)
            elif self.initial_balance > 0:
                returns.append(t['pnl'] / self.initial_balance)
        return np.array(returns) if returns else np.array([0])

    def _sharpe_ratio(self, returns, risk_free_rate=0.0):
        """Sharpe ratio (mean - Rf) / std * sqrt(annualization).

        Annualization factor е базиран на действителната честота на
        сделките (trades_per_year от time span), не фиксирано 252 — APEX
        обикновено прави повече от 1 сделка на ден.
        """
        if len(returns) < 2 or np.std(returns) == 0:
            return 0

        # Estimate trades per year from actual data
        trade_span_hours = self._trade_span_hours()
        trades_per_year = len(returns) / max(trade_span_hours / 8760, 0.001)
        annualization = np.sqrt(trades_per_year)

        excess_return = np.mean(returns) - risk_free_rate
        return float(excess_return / np.std(returns) * annualization)

    def _sortino_ratio(self, returns, risk_free_rate=0.0):
        """Sortino ratio — Sharpe но само с downside std.

        Идеята: upside волатилност не е „риск" в трейдинг — печалбата
        винаги е добре дошла. Sortino наказва само нежеланата (надолу)
        волатилност.
        """
        if len(returns) < 2:
            return 0

        downside = returns[returns < 0]
        if len(downside) == 0:
            return 0 if np.mean(returns) <= 0 else 99.0

        downside_std = np.std(downside)
        if downside_std == 0:
            return 0

        trade_span_hours = self._trade_span_hours()
        trades_per_year = len(returns) / max(trade_span_hours / 8760, 0.001)
        annualization = np.sqrt(trades_per_year)

        excess_return = np.mean(returns) - risk_free_rate
        return float(excess_return / downside_std * annualization)

    def _trade_span_hours(self):
        """Оценка на общата временна продължителност (в часове) на сделките.

        При липса на timestamp-и в trade dict-овете → fallback оценка
        4h/сделка (типична XRP честота).
        """
        if len(self.trades) < 2:
            return 24

        first_ts = self.trades[0].get('timestamp', 0)
        last_ts = self.trades[-1].get('timestamp', 0)

        if first_ts > 0 and last_ts > 0:
            return max((last_ts - first_ts) / 3600, 1)

        # Fallback: estimate 1 trade per 4 hours
        return len(self.trades) * 4

    def _monte_carlo(self, pnls, n_simulations=1000):
        """Monte Carlo bootstrap — resampling на trade PnL последователностите.

        Идеята: оригиналната PnL последователност е едно възможно реализация.
        Resampling-ът ни дава представа какво може да се случи, ако сделките
        бяха в друг ред. 95% CI ни казва границите на „нормалния" резултат
        + вероятност за печалбоносност.

        Args:
            pnls: numpy масив с PnL стойностите на всяка сделка.
            n_simulations: Брой симулации (default 1000 — баланс точност/скорост).

        Returns:
            Dict с `ci_95_pnl` (tuple), `ci_95_max_dd` (tuple), `prob_profitable`,
            `median_pnl`, `worst_case_pnl` (5-ти persentil).
        """
        if len(pnls) < 5:
            return {
                'ci_95_pnl': (0, 0),
                'ci_95_max_dd': (0, 0),
                'prob_profitable': 0,
            }

        n_trades = len(pnls)
        final_pnls = []
        max_drawdowns = []

        for _ in range(n_simulations):
            # Resample with replacement
            resampled = np.random.choice(pnls, size=n_trades, replace=True)
            cumulative = np.cumsum(resampled)

            final_pnls.append(cumulative[-1])

            peak = np.maximum.accumulate(cumulative + self.initial_balance)
            dd = (cumulative + self.initial_balance - peak) / np.where(peak == 0, 1, peak) * 100
            max_drawdowns.append(abs(dd.min()))

        final_pnls = np.array(final_pnls)
        max_drawdowns = np.array(max_drawdowns)

        return {
            'ci_95_pnl': (
                float(np.percentile(final_pnls, 2.5)),
                float(np.percentile(final_pnls, 97.5))
            ),
            'ci_95_max_dd': (
                float(np.percentile(max_drawdowns, 2.5)),
                float(np.percentile(max_drawdowns, 97.5))
            ),
            'prob_profitable': float((final_pnls > 0).mean() * 100),
            'median_pnl': float(np.median(final_pnls)),
            'worst_case_pnl': float(np.percentile(final_pnls, 5)),
        }

    def _empty_report(self):
        return {
            'total_trades': 0, 'win_rate': 0, 'total_pnl': 0,
            'avg_win': 0, 'avg_loss': 0, 'profit_factor': 0,
            'max_drawdown': 0, 'sharpe_ratio': 0, 'sortino_ratio': 0,
            'calmar_ratio': 0, 'annualized_return': 0, 'avg_rr': 0,
            'final_balance': self.initial_balance,
            'monte_carlo': {'ci_95_pnl': (0, 0), 'ci_95_max_dd': (0, 0), 'prob_profitable': 0},
            'savings': 0.0, 'savings_count': 0, 'total_value': self.initial_balance,
        }

    def format_report(self):
        """Форматира резултатите като човешки-четим текст за UI/log."""
        stats = self.compute()
        mc = stats['monte_carlo']
        lp = stats.get('last_price', 1.0)

        lines = [
            f"=== BACKTEST REPORT ===",
            f"Start: {stats.get('initial_balance_usdt', 0):.0f} USDT → {stats.get('total_trades', 0)} trades",
            f"Win Rate: {stats['win_rate']:.1f}%",
            f"Total PnL: {stats['total_pnl']:.2f} coins (${stats['total_pnl'] * lp:.2f})",
            f"Final Balance: {stats['final_balance']:.2f} coins (${stats['final_balance'] * lp:.2f})",
            f"Avg Win: {stats['avg_win']:.2f} | Avg Loss: {stats['avg_loss']:.2f}",
            f"Profit Factor: {stats['profit_factor']:.2f}",
            f"Max Drawdown: {stats['max_drawdown']:.2f}%",
            f"",
            f"--- Risk-Adjusted Returns ---",
            f"Sharpe Ratio: {stats['sharpe_ratio']:.2f}",
            f"Sortino Ratio: {stats['sortino_ratio']:.2f}",
            f"Calmar Ratio: {stats['calmar_ratio']:.2f}",
            f"Avg R:R: {stats['avg_rr']:.2f}",
            f"",
            f"--- Monte Carlo (1000 sims) ---",
            f"95% CI PnL: [{mc['ci_95_pnl'][0]:.2f}, {mc['ci_95_pnl'][1]:.2f}] coins",
            f"95% CI MaxDD: [{mc['ci_95_max_dd'][0]:.1f}%, {mc['ci_95_max_dd'][1]:.1f}%]",
            f"P(Profitable): {mc['prob_profitable']:.1f}%",
        ]

        if stats.get('savings', 0) > 0:
            lines.append("")
            lines.append(f"--- Savings ---")
            lines.append(f"Savings: {stats['savings']:.2f} coins (${stats['savings'] * lp:.2f})")
            lines.append(f"Total Value: {stats['total_value']:.2f} coins (${stats['total_value'] * lp:.2f})")

        return "\n".join(lines)


class WalkForwardBacktester:
    """Walk-forward бектестър с rolling прозорци.

    Архитектура:
    - Train прозорец: 60 дни (~1440 свещи на 1h).
    - Test прозорец: 7 дни (~168 свещи).
    - Shift: 7 дни (test прозорецът се хлъзга стъпка по стъпка).
    - XGBoost тренира НА ВСЕКИ прозорец отделно с early stopping и
      chronological validation split (последните 15%).

    Защо walk-forward, не train-once: при time series, моделът остарява —
    режимната промяна (regime shift) бавно деградира предсказването. Walk-
    forward огледало това: оценява стратегията във **всеки** прозорец на
    исторически данни, не само в последния.

    Attributes:
        train_candles, test_candles, shift_candles: Прозоречните размери.
        initial_balance: Стартов капитал.
        slippage: Slippage модел (default апроксимация на market impact).
        max_risk_per_trade: Hard cap на риск на сделка.
        savings_threshold, savings_keep: Параметри на „автоматично изтегляне".
        _consecutive_losses: Брояч persistent между прозорци (V4.4).
        _cooldown_candles: Cooldown counter (3 свещи = 3h, мач с live).
    """

    def __init__(self, train_days=60, test_days=7, initial_balance=STARTING_BALANCE,
                 slippage_model=None, max_risk_per_trade=0.02,
                 savings_threshold=STARTING_BALANCE * 3, savings_keep=STARTING_BALANCE,
                 margin_pct=None, max_loss_pct=0.05, leverage=3.0):
        self.train_candles = train_days * 24
        self.test_candles = test_days * 24
        self.shift_candles = test_days * 24
        self.initial_balance = initial_balance
        self.slippage = slippage_model or SlippageModel()
        self.max_risk_per_trade = max_risk_per_trade
        self.margin_pct = margin_pct
        self.max_loss_pct = max_loss_pct
        self.leverage = leverage
        self.savings_threshold = savings_threshold
        self.savings_keep = savings_keep
        self.savings = 0.0
        self.savings_count = 0
        self._all_trades = []
        self._consecutive_losses = 0  # V4.4: persistent across windows
        self._cooldown_candles = 0    # V4.4: cooldown counter
        self._last_loss_triggered = False  # V6.0: single-loss cooldown (matches live)

    def run(self, data, progress_callback=None):
        """Изпълнява walk-forward бектест с XGBoost на всеки прозорец.

        Args:
            data: Списък от [ts, o, h, l, c, v, funding] редове.
            progress_callback: Опционална f(pct, message) функция за GUI updates.

        Returns:
            BacktestReport обект с пълните метрики.
        """
        try:
            import xgboost as xgb
        except ImportError:
            logger.error("XGBoost not installed for backtest: pip install xgboost")
            return BacktestReport([], self.initial_balance)

        data_np = np.array(data)
        n_bars = len(data_np)
        total_required = self.train_candles + self.test_candles

        if n_bars < total_required + TIME_STEP:
            logger.warning(f"WalkForward: Not enough data ({n_bars} candles, "
                           f"need {total_required + TIME_STEP})")
            return BacktestReport([], self.initial_balance)

        self._all_trades = []

        # V4.4: Convert USDT balance to coin units at first candle price
        first_price = float(data_np[0, 4])  # first close price
        coin_balance = self.initial_balance / first_price if first_price > 0 else self.initial_balance
        self._coin_start_price = first_price
        logger.info(f"WalkForward: {self.initial_balance:.0f} USDT → {coin_balance:.2f} coins @ {first_price:.4f}")
        balance = coin_balance

        # Pre-compute features and labels on FULL dataset (all indicators are causal)
        all_features = AIEngine._build_features_v3(data_np)

        closes = data_np[:, 4]
        highs = data_np[:, 2]
        lows = data_np[:, 3]

        atr_arr = calculate_atr_np(highs, lows, closes, period=14)
        # Soft labels matching production: steepness=1.5
        y_up_all, y_down_all = AIEngine._build_soft_labels(
            closes, atr_arr, lookahead=12, atr_mult=1.0, steepness=1.5
        )

        # Add derivatives features (9: OI, funding, L/S + acceleration/momentum)
        from apex_ensemble import EnsemblePredictor
        timestamps_ms = data_np[:, 0].astype(np.int64)
        ens_pred = EnsemblePredictor()
        deriv_features = ens_pred._build_derivatives_features(timestamps_ms)
        if deriv_features is not None and deriv_features.shape[1] > 0:
            all_features = np.column_stack((all_features, deriv_features))

        # Add time features (4: cyclic sin/cos encoding)
        time_features = EnsemblePredictor._build_time_features(timestamps_ms)
        all_features = np.column_stack((all_features, time_features))

        # Add interaction features (5: rsi×stoch, macd×adx, bb×rsi, oi×funding, vol×atr)
        interactions = EnsemblePredictor._build_interaction_features(all_features)
        all_features = np.column_stack((all_features, interactions))

        # Add regime features (2: volatility_regime, trend_regime)
        regime_features = EnsemblePredictor._build_regime_features(all_features)
        all_features = np.column_stack((all_features, regime_features))

        # Add cross-asset features (3: btc_returns_4h, btc_returns_24h, btc_xrp_corr_24h)
        cross_features = EnsemblePredictor._build_cross_asset_features(timestamps_ms, closes)
        all_features = np.column_stack((all_features, cross_features))

        # Add extra lag features (6: rsi_lag2, rsi_lag8, macd_hist_lag8, oi_change_lag4, returns_48h, adx_lag8)
        extra_lags = EnsemblePredictor._build_extra_lags(all_features)
        all_features = np.column_stack((all_features, extra_lags))

        logger.info(f"WalkForward: {all_features.shape[1]} features "
                    f"(22 OHLCV + 9 derivatives + 4 time + 5 interactions + 2 regime + 3 cross-asset + 6 lags)")

        # Pre-compute indicators for confirmation filters (full dataset)
        all_rsi = calculate_rsi_np(closes)
        all_macd_line, all_macd_signal, all_macd_hist = calculate_macd_np(
            closes, return_arrays=True
        )
        all_adx = calculate_adx_np(highs, lows, closes, return_array=True)
        all_ema20 = calculate_ema_np(closes, 20)
        all_ema50 = calculate_ema_np(closes, 50)
        all_atr = atr_arr
        timestamps = data_np[:, 0]

        # Изчисляваме броя прозорци на бектеста
        num_windows = max(1, (n_bars - self.train_candles - TIME_STEP) // self.shift_candles)

        logger.info(f"WalkForward: {num_windows} windows, "
                    f"train={self.train_candles}, test={self.test_candles} "
                    f"(XGBoost per window)")

        t_start = time.time()

        for window_idx in range(num_windows):
            start_idx = window_idx * self.shift_candles
            train_end = start_idx + self.train_candles
            test_end = min(train_end + self.test_candles, n_bars)

            if train_end >= n_bars or test_end <= train_end:
                break

            if progress_callback:
                pct = int((window_idx / num_windows) * 100)
                progress_callback(pct, f"Window {window_idx + 1}/{num_windows}")

            # Train binary XGBoost on this window's training data
            xgb_up, xgb_down = self._train_window_xgb(
                xgb, all_features, y_up_all, y_down_all, train_end
            )

            if xgb_up is None or xgb_down is None:
                logger.warning(f"WalkForward: Window {window_idx} XGB training failed")
                continue

            # Test on this window
            window_trades = self._test_window(
                data_np, xgb_up, xgb_down, all_features,
                all_rsi, all_atr, all_macd_hist, all_adx,
                all_ema20, all_ema50, timestamps,
                train_end, test_end, balance
            )

            # Update balance and persistent consecutive losses
            for t in window_trades:
                balance += t['pnl']
                t['balance_after'] = balance
                self._all_trades.append(t)
                if t['pnl'] < 0:
                    self._consecutive_losses += 1
                else:
                    self._consecutive_losses = 0

            # Savings logic: withdraw when balance >= 3x starting coin balance
            coin_threshold = coin_balance * 3
            coin_keep = coin_balance
            if balance >= coin_threshold:
                save = balance - coin_keep
                self.savings += save
                self.savings_count += 1
                balance = coin_keep
                logger.info(f"WalkForward: Savings withdrawal #{self.savings_count}: "
                            f"{save:.2f} coins -> total savings={self.savings:.2f}")

            logger.info(f"WalkForward: Window {window_idx + 1} - "
                        f"{len(window_trades)} trades, balance={balance:.2f}")

        elapsed = time.time() - t_start

        if progress_callback:
            progress_callback(100, "Complete")

        last_price = float(data_np[-1, 4])
        report = BacktestReport(self._all_trades, coin_balance,
                                savings=self.savings,
                                savings_count=self.savings_count,
                                coin_start_price=first_price,
                                last_price=last_price)
        logger.info(f"WalkForward complete: {len(self._all_trades)} total trades "
                    f"in {elapsed:.1f}s, savings={self.savings:.2f} coins "
                    f"({self.savings_count}x)")
        return report

    def _train_window_xgb(self, xgb, features, y_up, y_down, train_end):
        """
        Train 2 XGBRegressor models with soft labels for a backtest window.
        Matches ensemble architecture: binary:logistic, lr=0.03, ES=50.
        Returns: (xgb_up, xgb_down) or (None, None) on failure
        """
        try:
            from sklearn.model_selection import train_test_split

            valid_start = TIME_STEP
            valid_end = train_end - 12  # lookahead

            if valid_end <= valid_start:
                return None, None

            X = features[valid_start:valid_end]
            y_u = y_up[valid_start:valid_end]
            y_d = y_down[valid_start:valid_end]

            mask = np.isfinite(X).all(axis=1)
            X = X[mask]
            y_u = y_u[mask]
            y_d = y_d[mask]

            if len(X) < 100:
                return None, None

            # Chronological train/val split (last 15% as validation, no shuffle).
            # Random train_test_split(random_state=42) leaked future bars into training.
            # Fix per quant-researcher audit 2026-04-30 — temporal-leak-aware ES.
            n_val = max(int(len(X) * 0.15), 1)
            n_train = len(X) - n_val
            X_train, X_val = X[:n_train], X[n_train:]
            yu_train, yu_val = y_u[:n_train], y_u[n_train:]
            yd_train, yd_val = y_d[:n_train], y_d[n_train:]

            # Train UP model (XGBRegressor with binary:logistic accepts soft labels)
            # Hyperparams match production: depth=7, min_child_weight=3, lambda=1.5
            xgb_up = xgb.XGBRegressor(
                n_estimators=2000, max_depth=7, learning_rate=0.03,
                objective='binary:logistic',
                subsample=0.8, colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1, reg_alpha=0.1, reg_lambda=1.5,
                eval_metric='logloss', verbosity=0,
                early_stopping_rounds=50,
            )
            xgb_up.fit(X_train, yu_train,
                      eval_set=[(X_val, yu_val)], verbose=False)

            # Train DOWN model
            xgb_down = xgb.XGBRegressor(
                n_estimators=2000, max_depth=7, learning_rate=0.03,
                objective='binary:logistic',
                subsample=0.8, colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1, reg_alpha=0.1, reg_lambda=1.5,
                eval_metric='logloss', verbosity=0,
                early_stopping_rounds=50,
            )
            xgb_down.fit(X_train, yd_train,
                        eval_set=[(X_val, yd_val)], verbose=False)

            return xgb_up, xgb_down

        except Exception as e:
            logger.error(f"WalkForward XGB train error: {e}")
            return None, None

    def _test_window(self, data_np, xgb_up, xgb_down, features,
                     all_rsi, all_atr, all_macd_hist, all_adx,
                     all_ema20, all_ema50, timestamps,
                     test_start, test_end, balance):
        """Run trades on a test window using binary XGBoost classifiers."""
        closes = data_np[:, 4]

        tester = PaperTrader(
            start_balance=balance, silent_mode=True,
            max_risk_per_trade=self.max_risk_per_trade,
            slippage_model=self.slippage,
            margin_pct=self.margin_pct,
            max_loss_pct=self.max_loss_pct,
            leverage=self.leverage
        )
        trades = []

        for i in range(max(test_start, TIME_STEP + 1), test_end - 1):
            current_price = closes[i]

            # V4.4: Progressive trailing stop (ATR-based steps)
            if tester.position:
                position = tester.position
                cur_atr = all_atr[i] if i < len(all_atr) else current_price * 0.01
                if cur_atr <= 0:
                    cur_atr = current_price * 0.01

                if position['type'] in ("LONG", "\u0414\u042a\u041b\u0413\u0410"):
                    profit_atr = (current_price - position['entry']) / cur_atr
                    if profit_atr >= 2.0:
                        # \u041f\u0440\u0438 2+ ATR \u043f\u0435\u0447\u0430\u043b\u0431\u0430 \u2192 trail SL \u043d\u0430 1 ATR \u043f\u043e\u0434 \u0446\u0435\u043d\u0430\u0442\u0430
                        new_stop = current_price - cur_atr * 1.0
                        if new_stop > position['stop']:
                            tester.update_stop_loss(new_stop)
                    elif profit_atr >= 1.0 and position['stop'] < position['entry']:
                        # \u041f\u0440\u0438 1+ ATR \u2192 BE (move stop to entry)
                        tester.update_stop_loss(position['entry'])
                elif position['type'] in ("SHORT", "\u041a\u042a\u0421\u0410"):
                    profit_atr = (position['entry'] - current_price) / cur_atr
                    if profit_atr >= 2.0:
                        new_stop = current_price + cur_atr * 1.0
                        if new_stop < position['stop']:
                            tester.update_stop_loss(new_stop)
                    elif profit_atr >= 1.0 and position['stop'] > position['entry']:
                        tester.update_stop_loss(position['entry'])

                res = tester.check_market(current_price)
                if res:
                    res['timestamp'] = timestamps[i]
                    res['margin'] = res.get('margin_xrp', 0)
                    trades.append(res)
                    # Track consecutive losses + trigger cooldown flag
                    if res.get('pnl', 0) < 0:
                        self._consecutive_losses += 1
                        self._last_loss_triggered = True  # V6.0: single-loss cooldown
                    else:
                        self._consecutive_losses = 0
                continue

            # V6.0: Single-loss cooldown (3 candles = 3h on 1h data — matches live 3h cooldown)
            if self._cooldown_candles > 0:
                self._cooldown_candles -= 1
                continue
            if self._last_loss_triggered:
                self._cooldown_candles = 3
                self._last_loss_triggered = False
                continue

            # V4.4: Session filter (UTC hours) — skip worst-performing hours
            ts_ms = timestamps[i] if i < len(timestamps) else 0
            if ts_ms > 1e12:
                ts_ms = ts_ms / 1000
            utc_hour = int((ts_ms % 86400) / 3600) if ts_ms > 0 else 12
            if utc_hour in (1, 5):  # 01:00 UTC (03:00 EET), 05:00 UTC (07:00 EET)
                continue

            # Look for new signals via XGBoost (binary classifiers)
            try:
                X = features[i:i + 1].copy()
                X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

                # Support both XGBClassifier (.predict_proba) and XGBRegressor (.predict)
                if hasattr(xgb_up, 'predict_proba'):
                    p_up = float(xgb_up.predict_proba(X)[0, 1])
                    p_down = float(xgb_down.predict_proba(X)[0, 1])
                else:
                    p_up = float(xgb_up.predict(X)[0])
                    p_down = float(xgb_down.predict(X)[0])

                if p_up > 0.52 and p_up > p_down:
                    signal = "\u0414\u042a\u041b\u0413\u0410"
                elif p_down > 0.52 and p_down > p_up:
                    signal = "\u041a\u042a\u0421\u0410"
                else:
                    signal = None

                # Multi-confirmation filters
                if signal:
                    confirmations = 0
                    cur_macd_hist = all_macd_hist[i] if i < len(all_macd_hist) else 0
                    cur_adx = all_adx[i] if i < len(all_adx) else 0
                    cur_ema20 = all_ema20[i] if i < len(all_ema20) else 0
                    cur_ema50 = all_ema50[i] if i < len(all_ema50) else 0
                    cur_rsi = all_rsi[i] if i < len(all_rsi) else 50

                    if signal == "\u0414\u042a\u041b\u0413\u0410" and cur_macd_hist > 0:
                        confirmations += 1
                    elif signal == "\u041a\u042a\u0421\u0410" and cur_macd_hist < 0:
                        confirmations += 1

                    if signal == "\u0414\u042a\u041b\u0413\u0410" and cur_ema20 > cur_ema50:
                        confirmations += 1
                    elif signal == "\u041a\u042a\u0421\u0410" and cur_ema20 < cur_ema50:
                        confirmations += 1

                    if cur_adx > 25:  # V6.0: matches live ADX regime gate (>25 = trending)
                        confirmations += 1

                    if confirmations < 3:
                        signal = None

                    # RSI filter
                    if signal == "\u0414\u042a\u041b\u0413\u0410" and cur_rsi > 70:
                        signal = None
                    if signal == "\u041a\u042a\u0421\u0410" and cur_rsi < 30:
                        signal = None

                if signal:
                    cur_atr = all_atr[i] if i < len(all_atr) else current_price * 0.01
                    if cur_atr <= 0:
                        cur_atr = current_price * 0.01

                    # V4.4: Dynamic SL/TP based on ADX (matches live trading)
                    if cur_adx > 35:
                        sl_mult = 1.8
                        tp_mult = 4.5
                    elif cur_adx > 25:
                        sl_mult = 1.5
                        tp_mult = 3.6
                    else:
                        sl_mult = 1.5
                        tp_mult = 3.0

                    sl_dist = cur_atr * sl_mult
                    tp_dist = cur_atr * tp_mult

                    # Cap SL distance so max loss doesn't exceed max_loss_pct
                    if self.max_loss_pct:
                        max_sl_dist = current_price * (self.max_loss_pct / tester.leverage)
                        sl_dist = min(sl_dist, max_sl_dist)

                    if signal == "\u0414\u042a\u041b\u0413\u0410":
                        sl = current_price - sl_dist
                        tp = current_price + tp_dist
                    else:
                        sl = current_price + sl_dist
                        tp = current_price - tp_dist

                    # V4.4: Compute regime for backtest trades
                    lookback = min(24, i)
                    if lookback >= 2:
                        recent = closes[i - lookback:i + 1]
                        vol_pct = (np.std(recent) / np.mean(recent)) * 100 if np.mean(recent) > 0 else 1.5
                    else:
                        vol_pct = 1.5
                    if vol_pct < 0.5:
                        vol_r = "НИСКА ВОЛАТИЛНОСТ"
                    elif vol_pct < 1.2:
                        vol_r = "НОРМАЛНА ВОЛАТИЛНОСТ"
                    else:
                        vol_r = "ВИСОКА ВОЛАТИЛНОСТ"
                    if cur_adx < 20:
                        trend_r = "РЕЙНДЖ"
                    elif cur_adx < 35:
                        trend_r = "ТРЕНД"
                    else:
                        trend_r = "СИЛЕН ТРЕНД"
                    regime_str = f"РЕЖИМ: {trend_r} + {vol_r}"
                    if trend_r == "РЕЙНДЖ" and vol_r == "ВИСОКА ВОЛАТИЛНОСТ":
                        regime_str += " (МЕСОМЕЛАЧКА)"

                    tester.open_position(signal, current_price, sl, tp,
                                         current_regime=regime_str)

            except Exception as e:
                if i == test_start:
                    logger.error(f"WalkForward test error at first candle: {e}")
                continue

        # Close any remaining position at last price
        if tester.position and test_end - 1 < len(closes):
            res = tester.check_market(closes[test_end - 1])
            if res:
                res['timestamp'] = timestamps[test_end - 1]
                trades.append(res)

        return trades

    def get_all_trades(self):
        """Return all trades from all windows."""
        return self._all_trades
