"""
BTC/USD Kronos Prediction Dashboard
Real-time Streamlit dashboard with candlestick charts and prediction overlay
"""

import sys
import os
import warnings

# Suppress PyTorch 2.6+ torch.classes warning
warnings.filterwarnings("ignore", message=".*Tried to instantiate class.*")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import torch
from enhanced_predictor import EnhancedKronosPredictor

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

# Page config
st.set_page_config(
    page_title="Kronos BTC/USD Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
        font-family: 'Inter', sans-serif;
    }
    
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: rgba(255,255,255,0.05);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(10px);
        text-align: center;
    }
    
    .metric-label {
        color: #888;
        font-size: 0.85rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 0.5rem;
    }
    
    .bullish { color: #00e676 !important; }
    .bearish { color: #ff5252 !important; }
    .neutral { color: #00d2ff !important; }
    
    .prediction-table {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        overflow: hidden;
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e, #0f0c29);
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #3a7bd5, #00d2ff);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,210,255,0.3);
    }
    
    .status-bar {
        background: rgba(0,210,255,0.1);
        border: 1px solid rgba(0,210,255,0.2);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        color: #00d2ff;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_kronos_model(model_size, device):
    """Load and cache the Kronos model."""
    from model import Kronos, KronosTokenizer, KronosPredictor
    
    MODEL_CONFIGS = {
        "base": {"model": "NeoQuasar/Kronos-base", "tokenizer": "NeoQuasar/Kronos-Tokenizer-base"},
        "small": {"model": "NeoQuasar/Kronos-small", "tokenizer": "NeoQuasar/Kronos-Tokenizer-base"},
        "mini": {"model": "NeoQuasar/Kronos-mini", "tokenizer": "NeoQuasar/Kronos-Tokenizer-2k"},
    }
    
    config = MODEL_CONFIGS[model_size]
    tokenizer = KronosTokenizer.from_pretrained(config["tokenizer"])
    model = Kronos.from_pretrained(config["model"])
    predictor = KronosPredictor(model, tokenizer, device=device, max_context=512)
    return predictor


def create_candlestick_chart(hist_df, pred_df=None, interval="1h", pred_len=0):
    """Create a timeframe-appropriate Plotly candlestick chart with prediction overlay."""
    
    # Timeframe-specific display settings
    tf_config = {
        "1h": {
            "hist_display": 72,
            "title": f"BTC/USD 1H — Dự đoán {pred_len} giờ tới" if pred_df is not None else "BTC/USD 1H",
            "dtick": 6 * 3600 * 1000,  # 6h tick
            "tickformat": "%m/%d %H:%M",
        },
        "3h": {
            "hist_display": 56,
            "title": f"BTC/USD 3H — Dự đoán {pred_len * 3} giờ tới (~{pred_len * 3 / 24:.0f} ngày)" if pred_df is not None else "BTC/USD 3H",
            "dtick": 24 * 3600 * 1000,  # 1 day tick
            "tickformat": "%m/%d %H:%M",
        },
        "1d": {
            "hist_display": 60,
            "title": f"BTC/USD Daily — Dự đoán {pred_len} ngày tới" if pred_df is not None else "BTC/USD Daily",
            "dtick": 7 * 24 * 3600 * 1000,  # 1 week tick
            "tickformat": "%Y-%m-%d",
        },
    }
    cfg = tf_config[interval]
    
    # Trim historical data for appropriate context
    display_hist = hist_df.tail(cfg["hist_display"]).copy().reset_index(drop=True)
    
    fig = make_subplots(
        rows=2, cols=1, 
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=('', ''),
        row_heights=[0.75, 0.25]
    )
    
    hist_timestamps = pd.to_datetime(display_hist['timestamps'])
    
    # Historical candlesticks
    fig.add_trace(go.Candlestick(
        x=hist_timestamps,
        open=display_hist['open'],
        high=display_hist['high'],
        low=display_hist['low'],
        close=display_hist['close'],
        name='Lịch sử',
        increasing_line_color='#00e676',
        decreasing_line_color='#ff5252',
        increasing_fillcolor='rgba(0,230,118,0.3)',
        decreasing_fillcolor='rgba(255,82,82,0.3)',
    ), row=1, col=1)
    
    # Historical volume
    colors = ['rgba(0,230,118,0.4)' if c >= o else 'rgba(255,82,82,0.4)' 
              for c, o in zip(display_hist['close'], display_hist['open'])]
    
    fig.add_trace(go.Bar(
        x=hist_timestamps,
        y=display_hist['volume'],
        marker_color=colors,
        name='Volume',
        showlegend=False
    ), row=2, col=1)
    
    # Prediction overlay
    if pred_df is not None:
        pred_timestamps = pred_df.index
        
        # Predicted candlesticks
        fig.add_trace(go.Candlestick(
            x=pred_timestamps,
            open=pred_df['open'],
            high=pred_df['high'],
            low=pred_df['low'],
            close=pred_df['close'],
            name='Dự đoán',
            increasing_line_color='#ffab40',
            decreasing_line_color='#e040fb',
            increasing_fillcolor='rgba(255,171,64,0.5)',
            decreasing_fillcolor='rgba(224,64,251,0.5)',
        ), row=1, col=1)
        
        # Prediction range fill
        fig.add_trace(go.Scatter(
            x=list(pred_timestamps) + list(pred_timestamps[::-1]),
            y=list(pred_df['high']) + list(pred_df['low'][::-1]),
            fill='toself',
            fillcolor='rgba(255,171,64,0.08)',
            line=dict(color='rgba(255,171,64,0)'),
            name='Biên dự đoán',
            showlegend=True
        ), row=1, col=1)
        
        # Vertical separator line
        sep_x = hist_timestamps.iloc[-1]
        fig.add_vline(
            x=sep_x,
            line_color='rgba(255,215,0,0.5)',
            line_dash='dot',
            line_width=1.5,
            row=1, col=1
        )
        
        # Separator label (added separately to avoid Plotly Timestamp arithmetic bug)
        fig.add_annotation(
            x=sep_x,
            y=1.0,
            yref='paper',
            text="⟵ Dự đoán",
            showarrow=False,
            font=dict(color='rgba(255,215,0,0.7)', size=11),
            xanchor='left',
            yanchor='top',
        )
        
        # Annotation: final predicted price
        current_price = display_hist['close'].iloc[-1]
        final_pred = pred_df['close'].iloc[-1]
        change_pct = (final_pred - current_price) / current_price * 100
        arrow = "▲" if change_pct > 0 else "▼"
        color = '#00e676' if change_pct > 0 else '#ff5252'
        
        fig.add_annotation(
            x=pred_timestamps[-1],
            y=final_pred,
            text=f"  {arrow} ${final_pred:,.0f} ({change_pct:+.1f}%)",
            showarrow=True,
            arrowhead=2,
            arrowcolor=color,
            font=dict(color=color, size=12, family='Inter'),
            bgcolor='rgba(26,26,46,0.9)',
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
            ax=40, ay=-30,
            row=1, col=1
        )
        
        # Predicted volume
        if 'volume' in pred_df.columns:
            fig.add_trace(go.Bar(
                x=pred_timestamps,
                y=pred_df['volume'].clip(lower=0),
                marker_color='rgba(255,171,64,0.4)',
                name='Vol Dự đoán',
                showlegend=False
            ), row=2, col=1)
    
    fig.update_layout(
        title=dict(text=cfg["title"], font=dict(size=18, color='white'), x=0.5),
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(22,33,62,0.8)',
        height=620,
        margin=dict(l=60, r=20, t=60, b=40),
        font=dict(family='Inter', color='#ccc'),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1,
            bgcolor='rgba(0,0,0,0.3)',
            bordercolor='rgba(255,255,255,0.1)',
            borderwidth=1
        ),
        xaxis_rangeslider_visible=False,
        xaxis2_rangeslider_visible=False,
    )
    
    # Timeframe-specific x-axis
    fig.update_xaxes(
        dtick=cfg["dtick"],
        tickformat=cfg["tickformat"],
        gridcolor='rgba(255,255,255,0.05)', 
        zeroline=False,
        tickangle=-30,
    )
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.05)', zeroline=False)
    fig.update_yaxes(title_text="Giá (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    
    return fig


def main():
    # ── Header ──
    st.markdown('<h1 class="main-title">🔮 Kronos BTC/USD Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Powered by Kronos Foundation Model — Pre-trained on 45+ Global Exchanges</p>', 
                unsafe_allow_html=True)
    
    # ── Sidebar ──
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        st.markdown("---")
        
        # Device detection
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**2)
            st.success(f"🖥️ GPU: {gpu_name}\n({vram:.0f} MB VRAM)")
            device_options = ["cuda:0", "cpu"]
        else:
            st.warning("💻 No GPU detected")
            device_options = ["cpu"]
        
        device = st.selectbox("Device", device_options)
        
        model_size = st.selectbox("Model Size", ["base", "small", "mini"], 
                                   help="base=best quality, mini=fastest")
        
        st.markdown("---")
        st.markdown("### 📊 Prediction Settings")
        
        interval = st.selectbox("Timeframe", ["1h", "3h", "1d"], 
                                 format_func=lambda x: {"1h": "1 Hour", "3h": "3 Hours", "1d": "1 Day"}[x])
        
        pred_len_defaults = {"1h": 24, "3h": 24, "1d": 14}
        pred_len = st.slider("Prediction Horizon (candles)", 
                              min_value=1, max_value=48, 
                              value=pred_len_defaults[interval])
        
        horizon_text = {
            "1h": f"{pred_len} hours",
            "3h": f"{pred_len * 3} hours ({pred_len * 3 / 24:.1f} days)",
            "1d": f"{pred_len} days"
        }
        st.info(f"📅 Predicting {horizon_text[interval]} ahead")
        
        lookback = st.slider("Lookback Window", min_value=100, max_value=512, value=400,
                              help="More history = potentially better context")
        
        st.markdown("---")
        st.markdown("### 🎛️ Sampling Parameters")
        
        sample_count = st.slider("Ensemble Samples", min_value=1, max_value=10, value=5,
                                  help="Average multiple prediction paths")
        temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=1.0, step=0.1,
                                 help="Lower = more conservative predictions")
        top_p = st.slider("Top-p (Nucleus)", min_value=0.5, max_value=1.0, value=0.9, step=0.05)
        
        st.markdown("---")
        predict_button = st.button("🔮 Generate Prediction", type="primary", use_container_width=True)
    
    # ── Main Content ──
    
    # Always show current data
    from fetch_btc_data import fetch_btc_ohlcv, generate_future_timestamps
    
    try:
        with st.spinner("📊 Fetching latest BTC/USD data..."):
            hist_df = fetch_btc_ohlcv(interval=interval, lookback_candles=lookback + 50)
    except Exception as e:
        st.error(f"❌ Failed to fetch data: {e}")
        return
    
    # Metric cards with current data
    current_price = hist_df['close'].iloc[-1]
    price_24h_ago = hist_df['close'].iloc[-min(24, len(hist_df))]
    change_24h = (current_price - price_24h_ago) / price_24h_ago * 100
    high_24h = hist_df['high'].tail(24).max()
    low_24h = hist_df['low'].tail(24).min()
    vol_24h = hist_df['volume'].tail(24).sum()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Current Price</div>
            <div class="metric-value neutral">${current_price:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        color_class = "bullish" if change_24h >= 0 else "bearish"
        arrow = "↑" if change_24h >= 0 else "↓"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">24h Change</div>
            <div class="metric-value {color_class}">{arrow} {change_24h:+.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">24h High</div>
            <div class="metric-value bullish">${high_24h:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">24h Low</div>
            <div class="metric-value bearish">${low_24h:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">24h Volume</div>
            <div class="metric-value neutral">{vol_24h/1e9:.2f}B</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ── Prediction Logic ──
    pred_df = None
    
    if predict_button:
        try:
            with st.spinner(f"📥 Loading Kronos-{model_size} model..."):
                predictor = load_kronos_model(model_size, device)
            
            st.success(f"✅ Model loaded on {device}")
            
            with st.spinner(f"⏳ Running Enhanced prediction (Kronos + TA overlay)..."):
                # Prepare data
                actual_lookback = min(lookback, len(hist_df))
                start_idx = len(hist_df) - actual_lookback
                
                x_df = hist_df.loc[start_idx:, ['open', 'high', 'low', 'close', 'volume']].reset_index(drop=True)
                x_timestamp = pd.Series(hist_df.loc[start_idx:, 'timestamps'].values).reset_index(drop=True)
                
                last_ts = x_timestamp.iloc[-1]
                y_timestamp = generate_future_timestamps(last_ts, interval, pred_len)
                
                # Enhanced prediction (Kronos + TA)
                enhanced = EnhancedKronosPredictor(predictor)
                hist_for_ta = hist_df.tail(100).reset_index(drop=True)
                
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
            
            # Show TA signal info
            if 'direction_score' in ta_info:
                ta_dir = ta_info['direction_score']
                ta_conf = ta_info['confidence']
                ta_label = "🟢 BULLISH" if ta_dir > 0 else "🔴 BEARISH" if ta_dir < 0 else "⚪ NEUTRAL"
                st.info(f"🔬 TA Signal: {ta_label} | Score: {ta_dir:+.3f} | Confidence: {ta_conf:.0%}")
            
            st.session_state['pred_df'] = pred_df
            st.session_state['pred_interval'] = interval
            
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            import traceback
            st.code(traceback.format_exc())
    
    # Use cached prediction if available
    if 'pred_df' in st.session_state and st.session_state.get('pred_interval') == interval:
        pred_df = st.session_state['pred_df']
    
    # ── Chart ──
    display_df = hist_df.tail(lookback).reset_index(drop=True)
    fig = create_candlestick_chart(display_df, pred_df, interval, pred_len=pred_len)
    st.plotly_chart(fig, use_container_width=True)
    
    # ── Prediction Details ──
    if pred_df is not None:
        st.markdown("### 📋 Prediction Details")
        
        predicted_final = pred_df['close'].iloc[-1]
        predicted_change = (predicted_final - current_price) / current_price * 100
        direction = "📈 BULLISH" if predicted_change > 0 else "📉 BEARISH"
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            color = "bullish" if predicted_change > 0 else "bearish"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Final Price</div>
                <div class="metric-value {color}">${predicted_final:,.2f}</div>
                <div style="color: #888; margin-top: 0.5rem;">{direction}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Expected Change</div>
                <div class="metric-value {color}">{predicted_change:+.2f}%</div>
                <div style="color: #888; margin-top: 0.5rem;">From current price</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            pred_range = pred_df['high'].max() - pred_df['low'].min()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Range</div>
                <div class="metric-value neutral">${pred_range:,.2f}</div>
                <div style="color: #888; margin-top: 0.5rem;">${pred_df['low'].min():,.0f} — ${pred_df['high'].max():,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Prediction table
        with st.expander("📊 Full Prediction Table", expanded=False):
            display_pred = pred_df.copy()
            display_pred.index = display_pred.index.strftime('%Y-%m-%d %H:%M')
            display_pred = display_pred[['open', 'high', 'low', 'close', 'volume']].round(2)
            st.dataframe(display_pred, use_container_width=True)
        
        # Download button
        csv = pred_df.to_csv()
        st.download_button(
            label="📥 Download Predictions CSV",
            data=csv,
            file_name=f"btc_prediction_{interval}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
    
    # ── Footer ──
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.85rem;">
        ⚠️ <strong>Disclaimer:</strong> This is a research tool. Predictions are generated by AI and should NOT be used as financial advice.
        Always do your own research before making investment decisions.<br><br>
        Powered by <a href="https://github.com/shiyu-coder/Kronos" style="color: #00d2ff;">Kronos Foundation Model</a> | 
        Pre-trained on 45+ Global Exchanges
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
