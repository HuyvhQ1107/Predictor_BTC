"""
Enhanced BTC/USD Predictor
Wraps Kronos predictions with Technical Analysis direction bias
to improve direction accuracy and range estimates.
"""

import sys
import os
import numpy as np
import pandas as pd

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


class TechnicalAnalysis:
    """Compute technical indicators from OHLCV data."""
    
    @staticmethod
    def ema(series, period):
        """Exponential Moving Average."""
        return series.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def sma(series, period):
        """Simple Moving Average."""
        return series.rolling(window=period).mean()
    
    @staticmethod
    def rsi(series, period=14):
        """Relative Strength Index (0-100)."""
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def macd(series, fast=12, slow=26, signal=9):
        """MACD line, signal line, and histogram."""
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(series, period=20, std_dev=2):
        """Bollinger Bands: middle, upper, lower."""
        middle = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = middle + std_dev * std
        lower = middle - std_dev * std
        return middle, upper, lower
    
    @staticmethod
    def atr(high, low, close, period=14):
        """Average True Range — volatility measure."""
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()
    
    @staticmethod
    def compute_all(df):
        """Compute all indicators from a DataFrame with OHLCV columns."""
        close = df['close']
        high = df['high']
        low = df['low']
        
        indicators = {}
        
        # EMAs
        indicators['ema_8'] = TechnicalAnalysis.ema(close, 8)
        indicators['ema_21'] = TechnicalAnalysis.ema(close, 21)
        indicators['ema_50'] = TechnicalAnalysis.ema(close, 50)
        
        # EMA cross signal: +1 if bullish, -1 if bearish
        indicators['ema_cross'] = np.where(
            indicators['ema_8'] > indicators['ema_21'], 1, -1
        )
        
        # RSI
        indicators['rsi'] = TechnicalAnalysis.rsi(close, 14)
        
        # MACD
        macd_line, signal_line, histogram = TechnicalAnalysis.macd(close)
        indicators['macd'] = macd_line
        indicators['macd_signal'] = signal_line
        indicators['macd_hist'] = histogram
        
        # MACD cross signal
        indicators['macd_cross'] = np.where(macd_line > signal_line, 1, -1)
        
        # Bollinger Bands
        bb_mid, bb_upper, bb_lower = TechnicalAnalysis.bollinger_bands(close)
        indicators['bb_mid'] = bb_mid
        indicators['bb_upper'] = bb_upper
        indicators['bb_lower'] = bb_lower
        
        # BB position: where price is relative to bands (0=lower, 1=upper)
        bb_width = bb_upper - bb_lower
        indicators['bb_position'] = (close - bb_lower) / (bb_width + 1e-10)
        
        # ATR (volatility)
        indicators['atr'] = TechnicalAnalysis.atr(high, low, close)
        
        # Price momentum (rate of change)
        indicators['momentum_3'] = close.pct_change(3)
        indicators['momentum_6'] = close.pct_change(6)
        indicators['momentum_12'] = close.pct_change(12)
        
        return indicators


def get_ta_direction_signal(df):
    """
    Compute a consensus direction signal from technical indicators.
    
    Returns:
        direction_score: float in [-1, 1], positive = bullish
        confidence: float in [0, 1], how strong the consensus is
        details: dict with individual signal info
    """
    indicators = TechnicalAnalysis.compute_all(df)
    
    # Get latest values
    signals = []
    weights = []
    details = {}
    
    # 1. EMA Cross (weight: 2.0) — strong trend signal
    ema_signal = indicators['ema_cross'][-1]
    # Bonus: strength based on gap between EMAs
    ema_gap_pct = (indicators['ema_8'].iloc[-1] - indicators['ema_21'].iloc[-1]) / indicators['ema_21'].iloc[-1] * 100
    signals.append(ema_signal)
    weights.append(2.0)
    details['ema_cross'] = {'signal': ema_signal, 'gap_pct': ema_gap_pct}
    
    # 2. EMA 50 trend (weight: 1.5) — medium-term trend
    ema50_signal = 1 if df['close'].iloc[-1] > indicators['ema_50'].iloc[-1] else -1
    signals.append(ema50_signal)
    weights.append(1.5)
    details['ema_50_trend'] = {'signal': ema50_signal}
    
    # 3. RSI (weight: 1.5) — momentum
    rsi_val = indicators['rsi'].iloc[-1]
    if rsi_val > 60:
        rsi_signal = 1       # Bullish momentum
    elif rsi_val < 40:
        rsi_signal = -1      # Bearish momentum
    else:
        rsi_signal = 0        # Neutral
    signals.append(rsi_signal)
    weights.append(1.5)
    details['rsi'] = {'value': rsi_val, 'signal': rsi_signal}
    
    # 4. MACD Cross (weight: 2.0) — trend change
    macd_signal = indicators['macd_cross'][-1]
    macd_hist = indicators['macd_hist'].iloc[-1]
    # Bonus: histogram direction (accelerating or decelerating)
    hist_direction = 1 if macd_hist > indicators['macd_hist'].iloc[-2] else -1
    signals.append(macd_signal)
    weights.append(2.0)
    details['macd'] = {'signal': macd_signal, 'histogram': macd_hist, 'hist_accel': hist_direction}
    
    # 5. MACD Histogram acceleration (weight: 1.0)
    signals.append(hist_direction)
    weights.append(1.0)
    
    # 6. Momentum (weight: 1.5) — recent price trend
    mom_3 = indicators['momentum_3'].iloc[-1]
    mom_6 = indicators['momentum_6'].iloc[-1]
    mom_signal = 1 if (mom_3 > 0 and mom_6 > 0) else (-1 if (mom_3 < 0 and mom_6 < 0) else 0)
    signals.append(mom_signal)
    weights.append(1.5)
    details['momentum'] = {'3_candle': mom_3, '6_candle': mom_6, 'signal': mom_signal}
    
    # 7. Bollinger Band position (weight: 1.0) — mean reversion
    bb_pos = indicators['bb_position'].iloc[-1]
    if bb_pos > 0.8:
        bb_signal = -0.5    # Near upper band → potential reversal down
    elif bb_pos < 0.2:
        bb_signal = 0.5     # Near lower band → potential reversal up
    else:
        bb_signal = 0
    signals.append(bb_signal)
    weights.append(1.0)
    details['bollinger'] = {'position': bb_pos, 'signal': bb_signal}
    
    # Weighted average direction score
    signals = np.array(signals)
    weights = np.array(weights)
    direction_score = np.average(signals, weights=weights)
    
    # Confidence: how aligned are the signals (0 = conflicting, 1 = all agree)
    sign_agreement = np.abs(np.mean(np.sign(signals[signals != 0]))) if np.any(signals != 0) else 0
    confidence = sign_agreement
    
    details['atr'] = indicators['atr'].iloc[-1]
    details['bb_width'] = (indicators['bb_upper'].iloc[-1] - indicators['bb_lower'].iloc[-1])
    
    return direction_score, confidence, details


def enhance_prediction(pred_df, hist_df, direction_score, confidence, atr_value):
    """
    Adjust Kronos prediction based on TA direction signal.
    
    Strategy:
    - Compute a TA-projected trend from recent momentum
    - Blend Kronos prediction with TA trend based on confidence
    - When TA strongly disagrees with Kronos → override more aggressively
    - Widen H/L range using ATR for better coverage
    """
    enhanced_df = pred_df.copy()
    
    current_price = hist_df['close'].iloc[-1]
    pred_prices = enhanced_df['close'].values.copy()
    n_candles = len(pred_prices)
    
    # Kronos predicted direction
    kronos_final_change = (pred_prices[-1] - current_price) / current_price
    kronos_direction = np.sign(kronos_final_change)
    ta_direction = np.sign(direction_score)
    
    # ── Step 1: Compute TA-projected trend line ──
    # Use recent momentum to project where price "should" go according to TA
    recent_closes = hist_df['close'].values[-12:]
    avg_candle_change = np.mean(np.diff(recent_closes))
    
    # Scale the projection by TA direction and strength
    ta_projected = np.zeros(n_candles)
    for i in range(n_candles):
        ta_projected[i] = current_price + avg_candle_change * (i + 1) * np.sign(direction_score)
    
    # ── Step 2: Blend Kronos with TA projection ──
    # Blend weight depends on:
    #   - TA confidence (higher = trust TA more)
    #   - Direction agreement (disagree = blend more TA)
    directions_agree = (kronos_direction == ta_direction) or kronos_direction == 0 or ta_direction == 0
    
    if directions_agree:
        # Same direction: light reinforcement (15-30% TA blend)
        blend_weight = 0.15 + 0.15 * confidence
    else:
        # Opposite direction: strong correction (40-70% TA blend)
        blend_weight = 0.40 + 0.30 * confidence
    
    for i in range(n_candles):
        # Progressive blending: later candles are more influenced by TA
        progress = 0.6 + 0.4 * (i / max(n_candles - 1, 1))
        effective_blend = blend_weight * progress
        
        blended_close = pred_prices[i] * (1 - effective_blend) + ta_projected[i] * effective_blend
        
        # Apply to all price columns
        price_shift = blended_close - pred_prices[i]
        enhanced_df.iloc[i, enhanced_df.columns.get_loc('close')] = blended_close
        enhanced_df.iloc[i, enhanced_df.columns.get_loc('open')] += price_shift * 0.8
        enhanced_df.iloc[i, enhanced_df.columns.get_loc('high')] += price_shift * 1.0
        enhanced_df.iloc[i, enhanced_df.columns.get_loc('low')] += price_shift * 1.0
    
    # ── Step 3: Widen range based on ATR ──
    if atr_value > 0:
        for i in range(n_candles):
            mid = enhanced_df.iloc[i]['close']
            atr_half = atr_value * 0.8  # 80% of ATR for range
            
            enhanced_df.iloc[i, enhanced_df.columns.get_loc('high')] = max(
                enhanced_df.iloc[i]['high'], mid + atr_half
            )
            enhanced_df.iloc[i, enhanced_df.columns.get_loc('low')] = min(
                enhanced_df.iloc[i]['low'], mid - atr_half
            )
    
    return enhanced_df


class EnhancedKronosPredictor:
    """
    Wraps KronosPredictor with Technical Analysis direction bias.
    Same interface as predict_btc.predict_btc() for backtest compatibility.
    """
    
    def __init__(self, kronos_predictor):
        self.predictor = kronos_predictor
    
    def predict(self, x_df, x_timestamp, y_timestamp, pred_len,
                hist_df, temperature=0.7, top_p=0.85, sample_count=10, verbose=False):
        """
        Enhanced prediction: Kronos + TA direction bias.
        
        Args:
            x_df: OHLCV data for Kronos context
            x_timestamp: timestamps for context
            y_timestamp: future timestamps
            pred_len: prediction horizon
            hist_df: full historical data (for TA computation, needs 50+ candles)
            temperature, top_p, sample_count: Kronos sampling params
        
        Returns:
            enhanced_pred_df, ta_details
        """
        # 1. Raw Kronos prediction
        raw_pred = self.predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=temperature,
            top_p=top_p,
            sample_count=sample_count,
            verbose=verbose
        )
        
        # 2. Compute TA signals from historical data (need at least 50 candles)
        if len(hist_df) < 50:
            return raw_pred, {'note': 'Not enough data for TA (need 50+ candles)'}
        
        direction_score, confidence, ta_details = get_ta_direction_signal(hist_df)
        
        ta_details['direction_score'] = direction_score
        ta_details['confidence'] = confidence
        
        atr_value = ta_details.get('atr', 0)
        
        # 3. Enhance prediction with TA bias
        enhanced_pred = enhance_prediction(raw_pred, hist_df, direction_score, confidence, atr_value)
        
        return enhanced_pred, ta_details


if __name__ == "__main__":
    # Quick test
    import warnings
    warnings.filterwarnings("ignore", message=".*Tried to instantiate class.*")
    
    sys.path.insert(0, os.path.dirname(__file__))
    from fetch_btc_data import fetch_btc_ohlcv, generate_future_timestamps
    from predict_btc import load_model
    
    print("Loading model...")
    predictor, model_size = load_model("mini", "cpu")
    
    print("\nFetching data...")
    df = fetch_btc_ohlcv(interval="1h", lookback_candles=300)
    
    # Prepare Kronos inputs
    lookback = 200
    start_idx = len(df) - lookback
    x_df = df.loc[start_idx:, ['open', 'high', 'low', 'close', 'volume']].reset_index(drop=True)
    x_timestamp = pd.Series(df.loc[start_idx:, 'timestamps'].values).reset_index(drop=True)
    
    last_ts = x_timestamp.iloc[-1]
    y_timestamp = generate_future_timestamps(last_ts, "1h", 6)
    
    # Enhanced prediction
    enhanced = EnhancedKronosPredictor(predictor)
    pred_df, ta_info = enhanced.predict(
        x_df, x_timestamp, y_timestamp, pred_len=6,
        hist_df=df.tail(100).reset_index(drop=True)
    )
    
    print(f"\nTA Direction Score: {ta_info['direction_score']:+.3f}")
    print(f"TA Confidence: {ta_info['confidence']:.3f}")
    print(f"\nSignals:")
    for key in ['ema_cross', 'ema_50_trend', 'rsi', 'macd', 'momentum', 'bollinger']:
        if key in ta_info:
            print(f"  {key}: {ta_info[key]}")
    
    current_price = df['close'].iloc[-1]
    pred_final = pred_df['close'].iloc[-1]
    change_pct = (pred_final - current_price) / current_price * 100
    direction = "BULLISH" if change_pct > 0 else "BEARISH"
    
    print(f"\nCurrent: ${current_price:,.2f}")
    print(f"Predicted: ${pred_final:,.2f} ({change_pct:+.2f}%) {direction}")
