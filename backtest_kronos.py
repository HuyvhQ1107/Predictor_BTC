"""
Backtest Kronos BTC/USD Predictions on Historical Data
Evaluates model accuracy by running predictions at past cutoff points
and comparing against actual prices that followed.
"""

import sys
import os
import warnings
import argparse
import numpy as np
import pandas as pd

# Fix Windows console encoding for emoji characters
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

# Suppress PyTorch warnings
warnings.filterwarnings("ignore", message=".*Tried to instantiate class.*")
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from model import Kronos, KronosTokenizer, KronosPredictor
from fetch_btc_data import fetch_btc_ohlcv, generate_future_timestamps
from predict_btc import load_model, MODEL_CONFIGS


def run_backtest(predictor, interval="1h", lookback=200, pred_len=6,
                 test_points=20, step=None, sample_count=3, temperature=1.0, top_p=0.9,
                 enhanced_predictor=None):
    """
    Run backtest across historical data using a sliding window.
    
    At each test point:
      - Use data[:cutoff] as context (lookback window)  
      - Predict pred_len candles ahead
      - Compare prediction vs actual data[cutoff : cutoff+pred_len]
    
    Returns:
        list of dicts with results for each test point
    """
    # Calculate total data needed
    total_candles_needed = lookback + (test_points * (step or pred_len)) + pred_len + 50
    total_candles_needed = min(total_candles_needed, 5000)
    
    mode_label = "ENHANCED" if enhanced_predictor else "BASELINE"
    print(f"\n{'='*70}")
    print(f"  BACKTEST [{mode_label}] | {interval.upper()} | {test_points} test points | "
          f"lookback={lookback} | pred_len={pred_len}")
    print(f"{'='*70}")
    
    # Fetch enough historical data
    df = fetch_btc_ohlcv(interval=interval, lookback_candles=total_candles_needed)
    print(f"  Total data available: {len(df)} candles")
    
    # Auto-calculate step if not provided
    if step is None:
        available_for_tests = len(df) - lookback - pred_len
        step = max(1, available_for_tests // test_points)
    
    # Determine cutoff points
    first_cutoff = lookback
    last_cutoff = len(df) - pred_len
    
    cutoff_points = list(range(first_cutoff, last_cutoff, step))
    if len(cutoff_points) > test_points:
        # Evenly sample test_points from the available cutoff points
        indices = np.linspace(0, len(cutoff_points) - 1, test_points, dtype=int)
        cutoff_points = [cutoff_points[i] for i in indices]
    
    print(f"  Running {len(cutoff_points)} backtest points (step={step})...")
    print(f"  Date range: {df['timestamps'].iloc[first_cutoff]} → {df['timestamps'].iloc[last_cutoff]}")
    print()
    
    results = []
    
    for i, cutoff in enumerate(cutoff_points):
        # Context window: [cutoff - lookback : cutoff]
        ctx_start = max(0, cutoff - lookback)
        ctx_end = cutoff
        
        x_df = df.loc[ctx_start:ctx_end-1, ['open', 'high', 'low', 'close', 'volume']].reset_index(drop=True)
        x_timestamp = pd.Series(df.loc[ctx_start:ctx_end-1, 'timestamps'].values).reset_index(drop=True)
        
        # Actual future data
        actual_end = min(cutoff + pred_len, len(df))
        actual_df = df.loc[cutoff:actual_end-1].reset_index(drop=True)
        actual_len = len(actual_df)
        
        if actual_len < pred_len:
            continue
        
        # Generate future timestamps
        last_ts = x_timestamp.iloc[-1]
        y_timestamp = generate_future_timestamps(last_ts, interval, pred_len)
        
        cutoff_date = df['timestamps'].iloc[cutoff]
        cutoff_price = df['close'].iloc[cutoff - 1]
        
        print(f"  [{i+1}/{len(cutoff_points)}] Cutoff: {cutoff_date} | "
              f"Price: ${cutoff_price:,.0f}", end="")
        
        try:
            if enhanced_predictor:
                # Enhanced mode: Kronos + TA direction bias
                hist_for_ta = df.loc[max(0, cutoff-100):cutoff-1].reset_index(drop=True)
                pred_df, ta_info = enhanced_predictor.predict(
                    x_df=x_df,
                    x_timestamp=x_timestamp,
                    y_timestamp=y_timestamp,
                    pred_len=pred_len,
                    hist_df=hist_for_ta,
                    temperature=temperature,
                    top_p=top_p,
                    sample_count=sample_count,
                    verbose=False
                )
            else:
                # Baseline: raw Kronos
                pred_df = predictor.predict(
                    df=x_df,
                    x_timestamp=x_timestamp,
                    y_timestamp=y_timestamp,
                    pred_len=pred_len,
                    T=temperature,
                    top_p=top_p,
                    sample_count=sample_count,
                    verbose=False
                )
            
            # Compare prediction vs actual
            pred_close = pred_df['close'].values[:actual_len]
            actual_close = actual_df['close'].values[:actual_len]
            pred_high = pred_df['high'].values[:actual_len]
            pred_low = pred_df['low'].values[:actual_len]
            actual_high = actual_df['high'].values[:actual_len]
            actual_low = actual_df['low'].values[:actual_len]
            
            # --- Metrics ---
            # Price errors
            errors = pred_close - actual_close
            abs_errors = np.abs(errors)
            pct_errors = np.abs(errors / actual_close) * 100
            
            mae = np.mean(abs_errors)
            mape = np.mean(pct_errors)
            rmse = np.sqrt(np.mean(errors ** 2))
            
            # Direction accuracy (did close go up/down correctly?)
            actual_direction = actual_close[-1] - cutoff_price  # positive = up
            pred_direction = pred_close[-1] - cutoff_price
            direction_correct = (actual_direction > 0) == (pred_direction > 0)
            
            # Per-candle direction accuracy
            actual_dirs = np.sign(np.diff(np.concatenate([[cutoff_price], actual_close])))
            pred_dirs = np.sign(np.diff(np.concatenate([[cutoff_price], pred_close])))
            candle_dir_accuracy = np.mean(actual_dirs == pred_dirs)
            
            # Range coverage: did actual close fall within predicted H/L?
            in_range = np.sum((actual_close >= pred_low) & (actual_close <= pred_high))
            range_coverage = in_range / actual_len
            
            # Final price comparison
            final_pred = pred_close[-1]
            final_actual = actual_close[-1]
            final_error_pct = (final_pred - final_actual) / final_actual * 100
            
            emoji = "✅" if direction_correct else "❌"
            print(f" → Actual: ${final_actual:,.0f} | Pred: ${final_pred:,.0f} | "
                  f"Err: {final_error_pct:+.2f}% | Dir: {emoji}")
            
            results.append({
                'cutoff_idx': cutoff,
                'cutoff_date': cutoff_date,
                'cutoff_price': cutoff_price,
                'actual_final': final_actual,
                'pred_final': final_pred,
                'final_error_pct': final_error_pct,
                'mae': mae,
                'mape': mape,
                'rmse': rmse,
                'direction_correct': direction_correct,
                'candle_dir_accuracy': candle_dir_accuracy,
                'range_coverage': range_coverage,
                'pred_close': pred_close,
                'actual_close': actual_close,
                'pred_high': pred_high,
                'pred_low': pred_low,
                'actual_timestamps': actual_df['timestamps'].values[:actual_len],
            })
            
        except Exception as e:
            print(f" → ERROR: {e}")
            continue
    
    return results, df


def compute_summary(results):
    """Compute aggregate backtest statistics."""
    if not results:
        return {}
    
    maes = [r['mae'] for r in results]
    mapes = [r['mape'] for r in results]
    rmses = [r['rmse'] for r in results]
    dir_correct = [r['direction_correct'] for r in results]
    candle_dirs = [r['candle_dir_accuracy'] for r in results]
    range_covs = [r['range_coverage'] for r in results]
    final_errors = [abs(r['final_error_pct']) for r in results]
    
    summary = {
        'test_points': len(results),
        'avg_mae': np.mean(maes),
        'avg_mape': np.mean(mapes),
        'avg_rmse': np.mean(rmses),
        'median_mae': np.median(maes),
        'median_mape': np.median(mapes),
        'direction_accuracy': np.mean(dir_correct) * 100,
        'candle_direction_accuracy': np.mean(candle_dirs) * 100,
        'avg_range_coverage': np.mean(range_covs) * 100,
        'avg_final_error_pct': np.mean(final_errors),
        'median_final_error_pct': np.median(final_errors),
        'max_final_error_pct': np.max(final_errors),
        'min_final_error_pct': np.min(final_errors),
    }
    return summary


def print_summary(summary, interval, pred_len):
    """Print a formatted backtest summary."""
    if not summary:
        print("\n  No results to summarize!")
        return
    
    horizon_map = {
        "1h": f"{pred_len} giờ",
        "3h": f"{pred_len * 3} giờ (~{pred_len * 3 / 24:.0f} ngày)",
        "1d": f"{pred_len} ngày",
    }
    horizon = horizon_map.get(interval, f"{pred_len} candles")
    
    print(f"\n{'='*70}")
    print(f"  BACKTEST RESULTS | {interval.upper()} | Horizon: {horizon}")
    print(f"  {summary['test_points']} test points evaluated")
    print(f"{'='*70}")
    print()
    print(f"  ┌─────────────────────────────────────────────────┐")
    print(f"  │  PRICE ACCURACY                                 │")
    print(f"  │  Avg MAE:          ${summary['avg_mae']:>10,.2f}               │")
    print(f"  │  Median MAE:       ${summary['median_mae']:>10,.2f}               │")
    print(f"  │  Avg MAPE:           {summary['avg_mape']:>8.2f}%                │")
    print(f"  │  Median MAPE:        {summary['median_mape']:>8.2f}%                │")
    print(f"  │  Avg RMSE:         ${summary['avg_rmse']:>10,.2f}               │")
    print(f"  ├─────────────────────────────────────────────────┤")
    print(f"  │  FINAL PRICE ERROR                              │")
    print(f"  │  Avg:                {summary['avg_final_error_pct']:>8.2f}%                │")
    print(f"  │  Median:             {summary['median_final_error_pct']:>8.2f}%                │")
    print(f"  │  Best:               {summary['min_final_error_pct']:>8.2f}%                │")
    print(f"  │  Worst:              {summary['max_final_error_pct']:>8.2f}%                │")
    print(f"  ├─────────────────────────────────────────────────┤")
    print(f"  │  DIRECTION & COVERAGE                           │")
    print(f"  │  Direction Accuracy:   {summary['direction_accuracy']:>6.1f}%                 │")
    print(f"  │  Candle Dir Accuracy:  {summary['candle_direction_accuracy']:>6.1f}%                 │")
    print(f"  │  Range Coverage:       {summary['avg_range_coverage']:>6.1f}%                 │")
    print(f"  └─────────────────────────────────────────────────┘")
    print()
    
    # Rating
    mape = summary['avg_mape']
    dir_acc = summary['direction_accuracy']
    if mape < 1.0 and dir_acc > 60:
        rating = "★★★★★ Excellent"
    elif mape < 2.0 and dir_acc > 55:
        rating = "★★★★☆ Good"
    elif mape < 3.0 and dir_acc >= 50:
        rating = "★★★☆☆ Fair"
    elif mape < 5.0:
        rating = "★★☆☆☆ Poor"
    else:
        rating = "★☆☆☆☆ Very Poor"
    
    print(f"  Overall Rating: {rating}")
    print(f"  (MAPE={mape:.2f}%, Direction={dir_acc:.0f}%)")
    print()


def plot_backtest_report(results, summary, df, interval, pred_len, output_dir):
    """Generate comprehensive backtest visualization report."""
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), facecolor='#0f0c29')
    
    for ax in axes.flat:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='#ccc', labelsize=9)
        ax.spines['bottom'].set_color('#333')
        ax.spines['left'].set_color('#333')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, alpha=0.08, color='white')
    
    horizon_map = {
        "1h": f"{pred_len}h",
        "3h": f"{pred_len*3}h",
        "1d": f"{pred_len}d",
    }
    horizon = horizon_map.get(interval, f"{pred_len}")
    
    # ── 1. Predicted vs Actual final prices ──
    ax1 = axes[0, 0]
    dates = [r['cutoff_date'] for r in results]
    actuals = [r['actual_final'] for r in results]
    preds = [r['pred_final'] for r in results]
    
    ax1.plot(dates, actuals, 'o-', color='#00d2ff', label='Thực tế', 
             markersize=5, linewidth=1.5)
    ax1.plot(dates, preds, 's--', color='#ff6b6b', label='Dự đoán', 
             markersize=5, linewidth=1.5)
    
    # Color markers by correctness
    for r in results:
        color = '#00e676' if r['direction_correct'] else '#ff5252'
        ax1.plot(r['cutoff_date'], r['pred_final'], 'o', color=color, 
                 markersize=7, zorder=5, alpha=0.7)
    
    ax1.set_title(f'Giá dự đoán vs Thực tế ({interval.upper()}, +{horizon})',
                  fontsize=13, color='white', fontweight='bold')
    ax1.set_ylabel('Giá BTC (USD)', color='#ccc')
    ax1.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white', fontsize=9)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha='right', color='#ccc')
    
    # ── 2. Error distribution ──
    ax2 = axes[0, 1]
    final_errors = [r['final_error_pct'] for r in results]
    
    bins = np.linspace(min(final_errors) - 0.5, max(final_errors) + 0.5, 15)
    colors_hist = ['#00e676' if e <= 0 else '#ff5252' for e in 
                   np.histogram(final_errors, bins)[0]]
    
    n, bins_out, patches = ax2.hist(final_errors, bins=bins, 
                                     color='#3a7bd5', alpha=0.7, edgecolor='#555')
    for patch, val in zip(patches, bins_out):
        mid = val + (bins_out[1] - bins_out[0]) / 2
        patch.set_facecolor('#00e676' if abs(mid) < summary['median_final_error_pct'] else '#ff6b6b')
        patch.set_alpha(0.6)
    
    ax2.axvline(x=0, color='#ffd93d', linewidth=1.5, linestyle='--', alpha=0.7, label='Zero error')
    ax2.axvline(x=np.mean(final_errors), color='#ff6b6b', linewidth=1, 
                linestyle=':', alpha=0.7, label=f'Mean: {np.mean(final_errors):+.2f}%')
    
    ax2.set_title('Phân phối sai số giá cuối (%)', fontsize=13, color='white', fontweight='bold')
    ax2.set_xlabel('Sai số (%)', color='#ccc')
    ax2.set_ylabel('Số lần', color='#ccc')
    ax2.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white', fontsize=9)
    
    # ── 3. MAPE per test point ──
    ax3 = axes[1, 0]
    mapes = [r['mape'] for r in results]
    bar_colors = ['#00e676' if m < 2.0 else '#ffab40' if m < 4.0 else '#ff5252' for m in mapes]
    
    ax3.bar(range(len(mapes)), mapes, color=bar_colors, alpha=0.7, edgecolor='#555')
    ax3.axhline(y=summary['avg_mape'], color='#ffd93d', linewidth=1.5, 
                linestyle='--', label=f"Avg MAPE: {summary['avg_mape']:.2f}%")
    ax3.axhline(y=2.0, color='#ff6b6b', linewidth=1, linestyle=':', alpha=0.5, label='2% threshold')
    
    ax3.set_title('MAPE theo từng test point', fontsize=13, color='white', fontweight='bold')
    ax3.set_xlabel('Test Point #', color='#ccc')
    ax3.set_ylabel('MAPE (%)', color='#ccc')
    ax3.legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white', fontsize=9)
    
    # ── 4. Metrics summary table ──
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    dir_acc = summary['direction_accuracy']
    dir_color = '#00e676' if dir_acc > 55 else '#ffab40' if dir_acc >= 50 else '#ff5252'
    mape_val = summary['avg_mape']
    mape_color = '#00e676' if mape_val < 2 else '#ffab40' if mape_val < 4 else '#ff5252'
    
    # Rating
    if mape_val < 1.0 and dir_acc > 60:
        rating = "Excellent"
    elif mape_val < 2.0 and dir_acc > 55:
        rating = "Good"
    elif mape_val < 3.0 and dir_acc >= 50:
        rating = "Fair"
    elif mape_val < 5.0:
        rating = "Poor"
    else:
        rating = "Very Poor"
    
    table_data = [
        ['Metric', 'Value'],
        ['Interval', interval.upper()],
        ['Prediction Horizon', horizon],
        ['Test Points', str(summary['test_points'])],
        ['', ''],
        ['Avg MAPE', f"{mape_val:.2f}%"],
        ['Median MAPE', f"{summary['median_mape']:.2f}%"],
        ['Avg MAE', f"${summary['avg_mae']:,.2f}"],
        ['Avg RMSE', f"${summary['avg_rmse']:,.2f}"],
        ['', ''],
        ['Direction Accuracy', f"{dir_acc:.1f}%"],
        ['Candle Dir Accuracy', f"{summary['candle_direction_accuracy']:.1f}%"],
        ['Range Coverage', f"{summary['avg_range_coverage']:.1f}%"],
        ['', ''],
        ['Avg Final Error', f"{summary['avg_final_error_pct']:.2f}%"],
        ['Best Final Error', f"{summary['min_final_error_pct']:.2f}%"],
        ['Worst Final Error', f"{summary['max_final_error_pct']:.2f}%"],
        ['', ''],
        ['RATING', rating],
    ]
    
    y_start = 0.95
    for i, (label, value) in enumerate(table_data):
        y = y_start - i * 0.05
        if label == 'Metric':
            ax4.text(0.1, y, label, fontsize=11, fontweight='bold', color='#ffd93d',
                     transform=ax4.transAxes)
            ax4.text(0.65, y, value, fontsize=11, fontweight='bold', color='#ffd93d',
                     transform=ax4.transAxes)
        elif label == 'RATING':
            ax4.text(0.1, y, label, fontsize=13, fontweight='bold', color='#00d2ff',
                     transform=ax4.transAxes)
            ax4.text(0.65, y, value, fontsize=13, fontweight='bold', color='#00d2ff',
                     transform=ax4.transAxes)
        elif label == '':
            continue
        else:
            ax4.text(0.1, y, label, fontsize=10, color='#ccc', transform=ax4.transAxes)
            ax4.text(0.65, y, value, fontsize=10, color='white', fontweight='bold',
                     transform=ax4.transAxes)
    
    ax4.set_title('Backtest Summary', fontsize=13, color='white', fontweight='bold')
    
    # Main title
    fig.suptitle(f'Kronos BTC/USD Backtest Report — {interval.upper()} (+{horizon})',
                 fontsize=18, color='white', fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    save_path = os.path.join(output_dir, f"backtest_{interval}.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"  Chart saved: {save_path}")
    plt.close()
    
    return save_path


def save_results_csv(results, summary, interval, output_dir):
    """Save backtest results to CSV."""
    rows = []
    for r in results:
        rows.append({
            'cutoff_date': r['cutoff_date'],
            'cutoff_price': r['cutoff_price'],
            'actual_final': r['actual_final'],
            'pred_final': r['pred_final'],
            'final_error_pct': r['final_error_pct'],
            'mae': r['mae'],
            'mape': r['mape'],
            'rmse': r['rmse'],
            'direction_correct': r['direction_correct'],
            'candle_dir_accuracy': r['candle_dir_accuracy'],
            'range_coverage': r['range_coverage'],
        })
    
    df_results = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, f"backtest_{interval}.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"  Results saved: {csv_path}")
    
    # Also save summary
    summary_path = os.path.join(output_dir, f"backtest_{interval}_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"Kronos BTC/USD Backtest Summary\n")
        f.write(f"Interval: {interval}\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"{'='*50}\n\n")
        for key, val in summary.items():
            if isinstance(val, float):
                f.write(f"{key}: {val:.4f}\n")
            else:
                f.write(f"{key}: {val}\n")
    print(f"  Summary saved: {summary_path}")
    
    return csv_path


def main():
    parser = argparse.ArgumentParser(description="Backtest Kronos BTC/USD Predictions")
    parser.add_argument("--interval", type=str, default="1h", choices=["1h", "3h", "1d"],
                        help="Candle interval (default: 1h)")
    parser.add_argument("--model", type=str, default="base", choices=["base", "small", "mini"],
                        help="Model size (default: base for accuracy)")
    parser.add_argument("--lookback", type=int, default=200,
                        help="Context window size (max 512)")
    parser.add_argument("--pred-len", type=int, default=None,
                        help="Candles to predict ahead (default: auto per interval)")
    parser.add_argument("--test-points", type=int, default=20,
                        help="Number of backtest points (default: 20)")
    parser.add_argument("--step", type=int, default=None,
                        help="Candles between test points (default: auto)")
    parser.add_argument("--samples", type=int, default=3,
                        help="Ensemble samples per prediction (default: 3)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=None,
                        help="Force device: cuda:0 or cpu")
    parser.add_argument("--all", action="store_true",
                        help="Run backtest for all timeframes")
    parser.add_argument("--enhanced", action="store_true",
                        help="Use enhanced predictor with TA direction bias")
    args = parser.parse_args()
    
    # Default pred_len per interval
    pred_len_defaults = {"1h": 6, "3h": 8, "1d": 7}
    
    # Load model
    if args.device:
        predictor, model_size = load_model(args.model, args.device)
    else:
        predictor, model_size = load_model(args.model)
    
    # Enhanced predictor wrapper
    enhanced = None
    if args.enhanced:
        from enhanced_predictor import EnhancedKronosPredictor
        enhanced = EnhancedKronosPredictor(predictor)
        print("\n  TA Enhanced mode: ON (EMA + RSI + MACD + Bollinger + Momentum)")
    
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)
    
    intervals = ["1h", "3h", "1d"] if args.all else [args.interval]
    
    for interval in intervals:
        pred_len = args.pred_len or pred_len_defaults.get(interval, 6)
        
        try:
            results, full_df = run_backtest(
                predictor,
                interval=interval,
                lookback=args.lookback,
                pred_len=pred_len,
                test_points=args.test_points,
                step=args.step,
                sample_count=args.samples,
                temperature=args.temperature,
                top_p=0.9,
                enhanced_predictor=enhanced
            )
            
            if not results:
                print(f"\n  No valid results for {interval}. Skipping.")
                continue
            
            # Compute and print summary
            summary = compute_summary(results)
            print_summary(summary, interval, pred_len)
            
            # Generate report chart
            chart_path = plot_backtest_report(results, summary, full_df, 
                                              interval, pred_len, output_dir)
            
            # Save CSV results
            csv_path = save_results_csv(results, summary, interval, output_dir)
            
        except Exception as e:
            print(f"\n  Error backtesting {interval}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*70}")
    print(f"  Backtest complete! Model: Kronos-{model_size}")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
