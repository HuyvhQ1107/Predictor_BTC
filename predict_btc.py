"""
BTC/USD Price Prediction using Kronos Foundation Model
Supports multiple timeframes: 1h, 3h, 1d
Auto-detects GPU capability and falls back gracefully
"""

import sys
import os
import warnings
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# Suppress PyTorch 2.6+ torch.classes warning
warnings.filterwarnings("ignore", message=".*Tried to instantiate class.*")
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from model import Kronos, KronosTokenizer, KronosPredictor
from fetch_btc_data import fetch_btc_ohlcv, generate_future_timestamps
from enhanced_predictor import EnhancedKronosPredictor, get_ta_direction_signal


# ─── Model configurations ───────────────────────────────────────────
MODEL_CONFIGS = {
    "base": {
        "model": "NeoQuasar/Kronos-base",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "vram_mb": 1500,  # Approximate VRAM needed
    },
    "small": {
        "model": "NeoQuasar/Kronos-small",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
        "vram_mb": 800,
    },
    "mini": {
        "model": "NeoQuasar/Kronos-mini",
        "tokenizer": "NeoQuasar/Kronos-Tokenizer-2k",
        "vram_mb": 400,
    }
}

# Prediction lengths per timeframe
PRED_LENS = {
    "1h": 24,   # 24 hours ahead
    "3h": 24,   # 72 hours ahead (24 x 3h)
    "1d": 14,   # 14 days ahead
}


def detect_best_device_and_model(preferred_model="base"):
    """
    Auto-detect the best device and model size based on available hardware.
    MX330 has ~2GB VRAM, so we need to be careful.
    """
    if torch.cuda.is_available():
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🖥️  GPU detected: {gpu_name} ({vram_mb:.0f} MB VRAM)")
        
        # Try preferred model first, then fall back
        model_priority = ["base", "small", "mini"]
        if preferred_model in model_priority:
            idx = model_priority.index(preferred_model)
            model_priority = model_priority[idx:]
        
        for model_name in model_priority:
            if MODEL_CONFIGS[model_name]["vram_mb"] < vram_mb * 0.8:  # 80% safety margin
                print(f"✅ Selected model: kronos-{model_name} (needs ~{MODEL_CONFIGS[model_name]['vram_mb']}MB)")
                return "cuda:0", model_name
        
        print("⚠️  GPU VRAM may be insufficient. Trying GPU with smallest model...")
        return "cuda:0", "mini"
    else:
        print("💻 No CUDA GPU detected. Using CPU (inference will be slower)")
        return "cpu", preferred_model


def load_model(model_size="base", device=None):
    """Load Kronos model and tokenizer with error handling."""
    if device is None:
        device, model_size = detect_best_device_and_model(model_size)
    
    config = MODEL_CONFIGS[model_size]
    
    print(f"\n📥 Loading Kronos-{model_size}...")
    print(f"   Model: {config['model']}")
    print(f"   Tokenizer: {config['tokenizer']}")
    
    try:
        tokenizer = KronosTokenizer.from_pretrained(config["tokenizer"])
        model = Kronos.from_pretrained(config["model"])
        
        predictor = KronosPredictor(model, tokenizer, device=device, max_context=512)
        print(f"✅ Model loaded successfully on {device}")
        return predictor, model_size
    
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            print(f"⚠️  GPU out of memory with kronos-{model_size}. Falling back...")
            torch.cuda.empty_cache()
            
            # Try smaller model
            fallback_order = {"base": "small", "small": "mini", "mini": None}
            next_model = fallback_order.get(model_size)
            
            if next_model:
                return load_model(next_model, device)
            else:
                print("🔄 Falling back to CPU...")
                return load_model("base", "cpu")
        raise


def predict_btc(predictor, interval="1h", lookback=400, pred_len=None, 
                sample_count=5, temperature=1.0, top_p=0.9):
    """
    Fetch BTC/USD data and generate Enhanced price predictions.
    Uses Kronos + Technical Analysis direction bias.
    
    Args:
        predictor: KronosPredictor instance
        interval: "1h", "3h", or "1d"
        lookback: Number of historical candles (max 512)
        pred_len: Number of future candles to predict
        sample_count: Number of ensemble samples (more = smoother but slower)
        temperature: Sampling temperature (lower = more conservative)
        top_p: Nucleus sampling probability
        
    Returns:
        tuple: (historical_df, prediction_df, interval)
    """
    if pred_len is None:
        pred_len = PRED_LENS.get(interval, 24)
    
    lookback = min(lookback, 512)  # Kronos max context
    
    print(f"\n{'='*60}")
    print(f"🔮 BTC/USD Enhanced Prediction | {interval} | {pred_len} candles")
    print(f"{'='*60}")
    
    # Fetch data (extra for TA computation)
    df = fetch_btc_ohlcv(interval=interval, lookback_candles=lookback + 100)
    
    # Prepare inputs
    actual_lookback = min(lookback, len(df) - pred_len)
    start_idx = len(df) - actual_lookback
    
    x_df = df.loc[start_idx:len(df)-1, ['open', 'high', 'low', 'close', 'volume']].reset_index(drop=True)
    x_timestamp = pd.Series(df.loc[start_idx:len(df)-1, 'timestamps'].values).reset_index(drop=True)
    
    # Generate future timestamps
    last_ts = x_timestamp.iloc[-1]
    y_timestamp = generate_future_timestamps(last_ts, interval, pred_len)
    
    print(f"\n📈 Input: {len(x_df)} candles | Predicting: {pred_len} candles ahead")
    print(f"   Last known price: ${x_df['close'].iloc[-1]:,.2f}")
    print(f"   Prediction period: {y_timestamp.iloc[0]} → {y_timestamp.iloc[-1]}")
    
    # Run Enhanced prediction (Kronos + TA)
    print(f"\n⏳ Running Enhanced inference (Kronos + TA overlay)...")
    
    enhanced = EnhancedKronosPredictor(predictor)
    hist_for_ta = df.tail(100).reset_index(drop=True)
    
    pred_df, ta_info = enhanced.predict(
        x_df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        hist_df=hist_for_ta,
        temperature=temperature,
        top_p=top_p,
        sample_count=sample_count,
        verbose=True
    )
    
    # TA Signal Summary
    if 'direction_score' in ta_info:
        ta_dir = ta_info['direction_score']
        ta_conf = ta_info['confidence']
        ta_label = "BULLISH" if ta_dir > 0 else "BEARISH" if ta_dir < 0 else "NEUTRAL"
        print(f"\n🔬 TA Signals: {ta_label} (score={ta_dir:+.3f}, confidence={ta_conf:.2f})")
        for key in ['ema_cross', 'rsi', 'macd', 'momentum']:
            if key in ta_info:
                sig = ta_info[key]
                if isinstance(sig, dict):
                    print(f"   {key}: signal={sig.get('signal', '?')}")
    
    # Summary
    current_price = x_df['close'].iloc[-1]
    predicted_prices = pred_df['close'].values
    
    print(f"\n{'─'*60}")
    print(f"📊 Prediction Summary:")
    print(f"   Current Price:    ${current_price:,.2f}")
    print(f"   Predicted Range:  ${predicted_prices.min():,.2f} — ${predicted_prices.max():,.2f}")
    print(f"   Final Prediction: ${predicted_prices[-1]:,.2f}")
    
    change_pct = (predicted_prices[-1] - current_price) / current_price * 100
    direction = "📈 BULLISH" if change_pct > 0 else "📉 BEARISH"
    print(f"   Change:           {change_pct:+.2f}% {direction}")
    print(f"{'─'*60}")
    
    return df.loc[start_idx:].reset_index(drop=True), pred_df, interval


def plot_prediction(hist_df, pred_df, interval, save_path=None):
    """Create a timeframe-appropriate prediction visualization."""
    
    # ── Timeframe-specific settings ──
    pred_len = len(pred_df)
    tf_config = {
        "1h": {
            "title": f"BTC/USD — Dự đoán {pred_len} giờ tới (1H)",
            "hist_display": 72,       # Show last 3 days of history
            "date_fmt": "%m/%d %H:%M",
            "date_major": mdates.HourLocator(interval=6),
            "date_minor": mdates.HourLocator(interval=1),
            "bar_width": 0.035,
            "xlabel": "Ngày / Giờ",
            "horizon_label": f"{pred_len}h",
        },
        "3h": {
            "title": f"BTC/USD — Dự đoán {pred_len * 3} giờ tới ({pred_len * 3 / 24:.0f} ngày) (3H)",
            "hist_display": 56,       # Show last 7 days of history
            "date_fmt": "%m/%d %H:%M",
            "date_major": mdates.DayLocator(interval=1),
            "date_minor": mdates.HourLocator(interval=6),
            "bar_width": 0.1,
            "xlabel": "Ngày / Giờ",
            "horizon_label": f"{pred_len*3}h (~{pred_len*3/24:.0f}d)",
        },
        "1d": {
            "title": f"BTC/USD — Dự đoán {pred_len} ngày tới (Daily)",
            "hist_display": 60,       # Show last 2 months of history
            "date_fmt": "%Y-%m-%d",
            "date_major": mdates.WeekdayLocator(byweekday=mdates.MO),
            "date_minor": mdates.DayLocator(interval=1),
            "bar_width": 0.7,
            "xlabel": "Ngày",
            "horizon_label": f"{pred_len}d",
        },
    }
    cfg = tf_config[interval]
    
    # Trim historical data for display (don't overwhelm chart)
    display_hist = hist_df.tail(cfg["hist_display"]).copy().reset_index(drop=True)
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), 
                             gridspec_kw={'height_ratios': [4, 1, 0.6]},
                             facecolor='#0f0c29')
    
    for ax in axes[:2]:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='#ccc', labelsize=9)
        ax.spines['bottom'].set_color('#333')
        ax.spines['left'].set_color('#333')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # ── 1. Price chart ──
    ax1 = axes[0]
    
    hist_timestamps = pd.to_datetime(display_hist['timestamps'])
    pred_timestamps = pred_df.index
    
    # Historical close line
    ax1.plot(hist_timestamps, display_hist['close'], 
             color='#00d2ff', linewidth=1.8, label='Lịch sử (Close)', alpha=0.9, zorder=3)
    
    # Historical high/low band
    ax1.fill_between(hist_timestamps, display_hist['low'], display_hist['high'],
                     alpha=0.08, color='#00d2ff', label='Biên H/L lịch sử')
    
    # Prediction close line
    ax1.plot(pred_timestamps, pred_df['close'], 
             color='#ff6b6b', linewidth=2.5, label='Dự đoán (Close)', 
             linestyle='--', marker='o', markersize=3, zorder=4)
    
    # Prediction High/Low fill
    ax1.fill_between(pred_timestamps, pred_df['low'], pred_df['high'],
                     alpha=0.18, color='#ff6b6b', label='Biên H/L dự đoán', zorder=2)
    
    # Connect historical to prediction
    ax1.plot([hist_timestamps.iloc[-1], pred_timestamps[0]], 
             [display_hist['close'].iloc[-1], pred_df['close'].iloc[0]],
             color='#ff6b6b', linewidth=1.5, linestyle='--', alpha=0.5, zorder=3)
    
    # Vertical separator line
    ax1.axvline(x=hist_timestamps.iloc[-1], color='#ffd93d', 
                linewidth=1.5, linestyle='--', alpha=0.8, label='Bắt đầu dự đoán', zorder=5)
    
    # Annotation: current price
    current_price = display_hist['close'].iloc[-1]
    ax1.annotate(f'  Hiện tại\n  ${current_price:,.0f}', 
                 xy=(hist_timestamps.iloc[-1], current_price),
                 fontsize=9, color='#ffd93d', fontweight='bold',
                 ha='left', va='center',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#1a1a2e', 
                          edgecolor='#ffd93d', alpha=0.9))
    
    # Annotation: final predicted price
    final_pred = pred_df['close'].iloc[-1]
    change_pct = (final_pred - current_price) / current_price * 100
    arrow = "▲" if change_pct > 0 else "▼"
    color = '#00e676' if change_pct > 0 else '#ff5252'
    
    ax1.annotate(f'  {arrow} ${final_pred:,.0f}\n  ({change_pct:+.2f}%)', 
                 xy=(pred_timestamps[-1], final_pred),
                 fontsize=9, color=color, fontweight='bold',
                 ha='left', va='center',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#1a1a2e', 
                          edgecolor=color, alpha=0.9))
    
    ax1.set_title(cfg["title"], fontsize=16, color='white', pad=15, fontweight='bold')
    ax1.set_ylabel('Giá (USD)', fontsize=11, color='#ccc')
    ax1.legend(loc='upper left', fontsize=8.5, facecolor='#1a1a2e', 
               edgecolor='#444', labelcolor='white', ncol=3, framealpha=0.9)
    ax1.grid(True, alpha=0.08, color='white')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    # Set x-axis formatting
    ax1.xaxis.set_major_locator(cfg["date_major"])
    ax1.xaxis.set_minor_locator(cfg["date_minor"])
    ax1.xaxis.set_major_formatter(mdates.DateFormatter(cfg["date_fmt"]))
    
    # ── 2. Volume chart ──
    ax2 = axes[1]
    
    # Color bars by candle direction
    hist_colors = ['rgba(0,230,118,0.5)' if c >= o else 'rgba(255,82,82,0.5)' 
                   for c, o in zip(display_hist['close'], display_hist['open'])]
    hist_colors_mpl = ['#00e676' if c >= o else '#ff5252' 
                       for c, o in zip(display_hist['close'], display_hist['open'])]
    
    ax2.bar(hist_timestamps, display_hist['volume'], 
            color=hist_colors_mpl, alpha=0.4, width=cfg["bar_width"], label='Volume lịch sử')
    
    if 'volume' in pred_df.columns:
        ax2.bar(pred_timestamps, pred_df['volume'].clip(lower=0), 
                color='#ff6b6b', alpha=0.35, width=cfg["bar_width"], label='Volume dự đoán')
    
    ax2.axvline(x=hist_timestamps.iloc[-1], color='#ffd93d', 
                linewidth=1, linestyle='--', alpha=0.5)
    
    ax2.set_ylabel('Volume', fontsize=10, color='#ccc')
    ax2.grid(True, alpha=0.08, color='white')
    ax2.xaxis.set_major_locator(cfg["date_major"])
    ax2.xaxis.set_major_formatter(mdates.DateFormatter(cfg["date_fmt"]))
    
    # Format volume y-axis
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, p: f'{x/1e9:.1f}B' if x >= 1e9 else f'{x/1e6:.0f}M'))
    
    # ── 3. Info bar (summary strip) ──
    ax3 = axes[2]
    ax3.set_facecolor('#0f0c29')
    ax3.axis('off')
    
    pred_high = pred_df['high'].max()
    pred_low = pred_df['low'].min()
    direction_text = "TANG (Bullish)" if change_pct > 0 else "GIAM (Bearish)"
    
    info_text = (
        f"Timeframe: {interval.upper()}    |    "
        f"Horizon: {cfg['horizon_label']}    |    "
        f"Hiện tại: ${current_price:,.0f}    |    "
        f"Dự đoán cuối: ${final_pred:,.0f} ({change_pct:+.2f}%)    |    "
        f"Biên dự đoán: ${pred_low:,.0f} — ${pred_high:,.0f}    |    "
        f"{direction_text}"
    )
    ax3.text(0.5, 0.5, info_text, transform=ax3.transAxes, 
             fontsize=10, color='#aaa', ha='center', va='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.6', facecolor='#16213e', 
                      edgecolor='#333', alpha=0.9))
    
    # Rotate x labels
    for ax in [ax1, ax2]:
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=8.5, color='#ccc')
    
    ax2.set_xlabel(cfg["xlabel"], fontsize=10, color='#ccc')
    
    plt.tight_layout(h_pad=0.5)
    
    if save_path is None:
        save_path = os.path.join(os.path.dirname(__file__), "output", f"btc_prediction_{interval}.png")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"\n🖼️  Chart saved to: {save_path}")
    plt.close()
    
    return save_path


def main():
    parser = argparse.ArgumentParser(description="BTC/USD Price Prediction with Kronos")
    parser.add_argument("--interval", type=str, default="1h", choices=["1h", "3h", "1d"],
                        help="Candle interval (default: 1h)")
    parser.add_argument("--model", type=str, default="base", choices=["base", "small", "mini"],
                        help="Model size (default: base, auto-fallback if GPU too small)")
    parser.add_argument("--lookback", type=int, default=400,
                        help="Number of historical candles (max 512)")
    parser.add_argument("--pred-len", type=int, default=None,
                        help="Number of candles to predict (default: auto based on interval)")
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of ensemble samples (more=smoother, slower)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (lower=more conservative)")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device: cuda:0 or cpu")
    parser.add_argument("--all", action="store_true",
                        help="Run predictions for all timeframes (1h, 3h, 1d)")
    args = parser.parse_args()
    
    # Load model
    if args.device:
        predictor, model_size = load_model(args.model, args.device)
    else:
        predictor, model_size = load_model(args.model)
    
    intervals = ["1h", "3h", "1d"] if args.all else [args.interval]
    
    results = {}
    for interval in intervals:
        try:
            hist_df, pred_df, iv = predict_btc(
                predictor, 
                interval=interval,
                lookback=args.lookback,
                pred_len=args.pred_len,
                sample_count=args.samples,
                temperature=args.temperature
            )
            
            # Save predictions to CSV
            output_dir = os.path.join(os.path.dirname(__file__), "output")
            os.makedirs(output_dir, exist_ok=True)
            
            csv_path = os.path.join(output_dir, f"btc_prediction_{interval}.csv")
            pred_df.to_csv(csv_path)
            print(f"📄 Predictions saved to: {csv_path}")
            
            # Plot
            chart_path = plot_prediction(hist_df, pred_df, interval)
            
            results[interval] = {
                "historical": hist_df,
                "prediction": pred_df,
                "chart": chart_path
            }
            
        except Exception as e:
            print(f"\n❌ Error predicting {interval}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"🎉 Done! Model used: Kronos-{model_size}")
    print(f"{'='*60}")
    
    return results


if __name__ == "__main__":
    main()
