"""
NEPSE Institutional Terminal — Apple-Inspired Black & Graphite Pro Edition
High-Performance Time Series Analysis & LSTM Predictive Engine
"""

import sys
import os
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
from datetime import datetime

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import streamlit as st
import pandas as pd
import numpy as np
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

from src.utils import load_config, calculate_metrics, set_seed, get_logger
from src.data_loader import NEPSEDataLoader
from src.indicators import TechnicalIndicators
from src.preprocessing import DataPreprocessor
from src.model import StackedLSTM
from src.predict import TimeSeriesPredictor, generate_future_market_timestamps

# Page Configuration
st.set_page_config(
    page_title="NEPSE Terminal | Pro Edition",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apple-Inspired Black & Graphite Dark Theme Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=SF+Pro+Display:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
    
    :root {
        --apple-black: #000000;
        --apple-surface-1: #09090b;
        --apple-surface-2: #121216;
        --apple-surface-3: #18181f;
        --apple-card: rgba(20, 20, 26, 0.65);
        --apple-card-hover: rgba(28, 28, 36, 0.85);
        --apple-border: rgba(255, 255, 255, 0.08);
        --apple-border-hover: rgba(255, 255, 255, 0.2);
        --apple-text-white: #f5f5f7;
        --apple-text-muted: #86868b;
        --apple-text-sub: #a1a1a6;
        --apple-blue: #2997ff;
        --apple-cyan: #00f2fe;
        --apple-emerald: #30d158;
        --apple-red: #ff453a;
        --apple-gold: #ffd60a;
        --apple-purple: #bf5af2;
    }
    
    /* Core Resets */
    html, body, [class*="css"], .stApp {
        font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'SF Pro Display', sans-serif !important;
        background-color: var(--apple-black) !important;
        color: var(--apple-text-white) !important;
        letter-spacing: -0.011em;
    }
    
    /* Hide Default Streamlit Clutter */
    #MainMenu, header, footer {
        visibility: hidden;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 100% !important;
    }
    
    /* Apple-Style Navigation Header */
    .apple-nav-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 16px 24px;
        background: rgba(14, 14, 18, 0.7);
        backdrop-filter: saturate(180%) blur(20px);
        -webkit-backdrop-filter: saturate(180%) blur(20px);
        border: 1px solid var(--apple-border);
        border-radius: 14px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
    }
    
    .apple-brand-box {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    
    .apple-logo-badge {
        width: 38px;
        height: 38px;
        background: linear-gradient(135deg, #1c1c24 0%, #0d0d12 100%);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        color: #ffffff;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.2), 0 4px 12px rgba(0, 0, 0, 0.5);
    }
    
    .apple-title-text {
        font-size: 18px;
        font-weight: 700;
        letter-spacing: -0.4px;
        color: #ffffff;
    }
    
    .apple-subtitle-text {
        font-size: 11px;
        font-weight: 500;
        color: var(--apple-text-muted);
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    
    .apple-pill-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(48, 209, 88, 0.1);
        border: 1px solid rgba(48, 209, 88, 0.25);
        color: var(--apple-emerald);
        font-size: 11px;
        font-weight: 600;
        padding: 5px 12px;
        border-radius: 20px;
        letter-spacing: 0.3px;
        text-transform: uppercase;
    }
    
    .apple-pill-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: var(--apple-emerald);
        box-shadow: 0 0 8px var(--apple-emerald);
    }
    
    /* Apple Glass Metric Cards */
    .apple-card {
        background: var(--apple-card);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--apple-border);
        border-radius: 14px;
        padding: 16px 20px;
        position: relative;
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    
    .apple-card:hover {
        background: var(--apple-card-hover);
        border-color: var(--apple-border-hover);
        transform: translateY(-2px);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5);
    }
    
    .apple-card-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        color: var(--apple-text-muted);
        letter-spacing: 0.6px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .apple-card-value {
        font-family: 'JetBrains Mono', -apple-system, monospace;
        font-size: 24px;
        font-weight: 700;
        color: var(--apple-text-white);
        margin: 6px 0 2px 0;
        letter-spacing: -0.5px;
    }
    
    .apple-card-delta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    
    .apple-card-delta.pos {
        color: var(--apple-emerald);
    }
    
    .apple-card-delta.neg {
        color: var(--apple-red);
    }
    
    .apple-card-sub {
        font-size: 11px;
        color: var(--apple-text-muted);
    }

    /* Model Status Badge */
    .badge-ready {
        background: rgba(48, 209, 88, 0.12);
        color: var(--apple-emerald);
        border: 1px solid rgba(48, 209, 88, 0.3);
        padding: 5px 12px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        letter-spacing: 0.3px;
    }

    .badge-pending {
        background: rgba(255, 214, 10, 0.12);
        color: var(--apple-gold);
        border: 1px solid rgba(255, 214, 10, 0.3);
        padding: 5px 12px;
        border-radius: 8px;
        font-size: 11px;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
        letter-spacing: 0.3px;
    }

    /* Highly Noticeable & Elevated Segmented Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px !important;
        background: #0d111a !important;
        padding: 8px 10px !important;
        border-radius: 14px !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.6) !important;
        margin-bottom: 20px !important;
        display: flex !important;
        flex-wrap: wrap !important;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 10px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        background: rgba(255, 255, 255, 0.04) !important;
        color: #cbd5e1 !important;
        padding: 10px 22px !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        letter-spacing: -0.2px !important;
        transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1) !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.2) !important;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #ffffff !important;
        background: rgba(255, 255, 255, 0.1) !important;
        border-color: rgba(255, 255, 255, 0.28) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4) !important;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00d2ff 0%, #0066ff 100%) !important;
        border: 1px solid #00f2fe !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        box-shadow: 0 0 24px rgba(0, 242, 254, 0.45), 0 4px 14px rgba(0, 0, 0, 0.6) !important;
        transform: translateY(-1px) !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Section Subheaders */
    .apple-section-header {
        font-size: 15px;
        font-weight: 600;
        color: #ffffff;
        letter-spacing: -0.2px;
        margin: 14px 0 16px 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .apple-section-header::before {
        content: '';
        display: inline-block;
        width: 3px;
        height: 14px;
        background: var(--apple-blue);
        border-radius: 2px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #08080b !important;
        border-right: 1px solid var(--apple-border) !important;
    }

    /* Buttons */
    .stDownloadButton>button {
        background: linear-gradient(180deg, #2c2c34 0%, #1a1a20 100%) !important;
        color: #f5f5f7 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 10px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
    }

    .stDownloadButton>button:hover {
        background: linear-gradient(180deg, #383842 0%, #24242c 100%) !important;
        border-color: rgba(255, 255, 255, 0.25) !important;
        transform: translateY(-1px) !important;
    }

    /* Apple Minimal Footer */
    .apple-footer {
        margin-top: 48px;
        padding: 18px 24px;
        border-top: 1px solid var(--apple-border);
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 11px;
        color: var(--apple-text-muted);
        letter-spacing: 0.2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_app_config():
    """Loads configuration with caching."""
    return load_config("config.yaml")


@st.cache_resource
def get_data_loader(data_dir: str = "data/company-wise-hourly"):
    """Initializes and caches the NEPSEDataLoader."""
    return NEPSEDataLoader(data_dir=data_dir)


@st.cache_data(ttl=3600)
def get_available_symbols():
    """Fetches list of all available stock symbols in the dataset directory."""
    loader = get_data_loader()
    return loader.list_available_symbols()


def get_trained_symbols(models_dir: str = "models") -> list:
    """Returns symbols that have a trained model checkpoint in models/."""
    p = Path(models_dir)
    if not p.exists():
        return []
    pt_files = list(p.glob("*_lstm.pt"))
    return sorted([f.stem.replace("_lstm", "").upper() for f in pt_files])


@st.cache_data(ttl=3600)
def load_symbol_data(symbol: str, clean_zero_vol: bool = True):
    """Loads and cleans company stock data with caching."""
    loader = get_data_loader()
    df = loader.load_clean_data(symbol=symbol, clean_zero_volume=clean_zero_vol)
    return df


@st.cache_data(ttl=3600)
def compute_indicators(
    df: pd.DataFrame,
    sma_periods: tuple,
    ema_periods: tuple,
    rsi_period: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    bb_period: int,
    bb_std: float,
    stoch_k: int,
    stoch_d: int,
    atr_period: int,
):
    """Calculates all technical indicators."""
    return TechnicalIndicators.add_all_indicators(
        df=df,
        sma_periods=list(sma_periods),
        ema_periods=list(ema_periods),
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        bb_period=bb_period,
        bb_std=bb_std,
        stoch_k=stoch_k,
        stoch_d=stoch_d,
        atr_period=atr_period,
    )


@st.cache_resource
def load_pretrained_model(
    symbol: str, models_dir: str = "models"
) -> Tuple[Optional[StackedLSTM], Optional[DataPreprocessor], Dict[str, Any]]:
    """Loads saved PyTorch LSTM model and fitted DataPreprocessor."""
    p_models = Path(models_dir)
    model_file = p_models / f"{symbol.upper()}_lstm.pt"
    scaler_file = p_models / f"{symbol.upper()}_scaler.pkl"

    if not model_file.exists() or not scaler_file.exists():
        return None, None, {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = StackedLSTM.load_checkpoint(model_file, device=device)
    preprocessor = DataPreprocessor.load_scaler(scaler_file)

    return model, preprocessor, metadata


# ----------------------------------------------------
# SIDEBAR CONTROLS
# ----------------------------------------------------
config = get_app_config()
available_symbols = get_available_symbols()
trained_symbols = get_trained_symbols(config["paths"].get("models_dir", "models"))

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:20px; padding: 4px 0;">
            <div style="width:32px; height:32px; background:#1c1c24; border:1px solid rgba(255,255,255,0.15); border-radius:8px; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:14px; color:#fff;"></div>
            <div>
                <div style="font-size:14px; font-weight:700; color:#fff; letter-spacing:-0.2px;">NEPSE Terminal</div>
                <div style="font-size:10px; color:#86868b; letter-spacing:0.5px;">PRO INSTITUTIONAL</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### 📁 Asset Selection")

    show_only_trained = st.checkbox(
        f"Only Show Trained ({len(trained_symbols)} Models)",
        value=False,
        help="Filter asset list to only companies with trained LSTM models",
    )

    selectable_symbols = (
        trained_symbols if (show_only_trained and trained_symbols) else available_symbols
    )

    default_idx = 0
    if "ADBL" in selectable_symbols:
        default_idx = selectable_symbols.index("ADBL")

    selected_symbol = st.selectbox(
        "Company Ticker",
        options=selectable_symbols,
        index=default_idx,
        help="Select any company from the NEPSE data warehouse",
    )

    is_trained = selected_symbol.upper() in trained_symbols
    if is_trained:
        st.markdown(
            '<div class="badge-ready">● Model Ready for Inference</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="badge-pending">◌ Backend Training Required</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    clean_zero_vol = st.checkbox(
        "Clean Zero-Volume Bars",
        value=config["data"].get("clean_zero_volume", True),
    )

    st.markdown("---")
    st.markdown("##### ⚙️ Indicator Customization")
    with st.expander("Parameters", expanded=False):
        sma_p1 = st.number_input("Fast SMA", value=20, min_value=2, max_value=200)
        sma_p2 = st.number_input("Mid SMA", value=50, min_value=5, max_value=200)
        sma_p3 = st.number_input("Slow SMA", value=200, min_value=10, max_value=500)
        rsi_p = st.number_input("RSI Period", value=14, min_value=2, max_value=50)
        macd_f = st.number_input("MACD Fast", value=12, min_value=2, max_value=50)
        macd_s = st.number_input("MACD Slow", value=26, min_value=5, max_value=100)
        macd_sig = st.number_input("MACD Signal", value=9, min_value=2, max_value=30)
        bb_p = st.number_input("BB Period", value=20, min_value=5, max_value=100)
        bb_s = st.number_input("BB Std Dev", value=2.0, min_value=0.5, max_value=4.0, step=0.1)
        stoch_k_val = st.number_input("Stochastic %K", value=14, min_value=3, max_value=50)
        stoch_d_val = st.number_input("Stochastic %D", value=3, min_value=1, max_value=20)
        atr_p = st.number_input("ATR Period", value=14, min_value=2, max_value=50)

    st.markdown("---")
    st.markdown("##### 🔮 Projection Settings")
    forecast_horizon = st.slider(
        "Forecast Horizon (Trading Hours)",
        min_value=6,
        max_value=72,
        value=24,
        step=6,
        help="Number of future market hours to recursively project",
    )
    confidence_lvl = st.selectbox(
        "Uncertainty Band",
        options=[0.95, 0.90, 0.99],
        index=0,
        format_func=lambda x: f"{int(x*100)}% Confidence Ribbon",
    )


# ----------------------------------------------------
# DATA LOADING & COMPUTATION
# ----------------------------------------------------
try:
    raw_df = load_symbol_data(selected_symbol, clean_zero_vol=clean_zero_vol)
except Exception as e:
    st.error(f"Error loading dataset for {selected_symbol}: {e}")
    st.stop()

if raw_df.empty:
    st.warning(f"No records found for symbol {selected_symbol}.")
    st.stop()

min_date = raw_df.index.min().date()
max_date = raw_df.index.max().date()

# Compute technical indicators
df_enriched = compute_indicators(
    df=raw_df,
    sma_periods=(sma_p1, sma_p2, sma_p3),
    ema_periods=(12, 26, 50),
    rsi_period=rsi_p,
    macd_fast=macd_f,
    macd_slow=macd_s,
    macd_signal=macd_sig,
    bb_period=bb_p,
    bb_std=bb_s,
    stoch_k=stoch_k_val,
    stoch_d=stoch_d_val,
    atr_period=atr_p,
)

# ----------------------------------------------------
# STICKY APPLE TOP BAR
# ----------------------------------------------------
st.markdown(
    f"""
    <div class="apple-nav-header">
        <div class="apple-brand-box">
            <div class="apple-logo-badge">⚡</div>
            <div>
                <div class="apple-title-text">NEPSE Terminal & AI Projections</div>
                <div class="apple-subtitle-text">Ticker: <span style="color:#ffffff; font-weight:700;">{selected_symbol.upper()}</span> &bull; Hourly Equities Feed</div>
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:16px;">
            <div class="apple-pill-badge">
                <div class="apple-pill-dot"></div> System Live
            </div>
            <div style="font-family:'JetBrains Mono', monospace; font-size:11px; color:#86868b;">
                {datetime.now().strftime("%Y-%m-%d %H:%M")}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------
# HERO METRIC CARDS
# ----------------------------------------------------
latest_close = df_enriched["close"].iloc[-1]
prev_close = df_enriched["close"].iloc[-2] if len(df_enriched) > 1 else latest_close
price_change = latest_close - prev_close
price_pct_change = (price_change / prev_close) * 100 if prev_close != 0 else 0.0

latest_high = df_enriched["high"].iloc[-1]
latest_low = df_enriched["low"].iloc[-1]
latest_volume = df_enriched["traded_quantity"].iloc[-1]
latest_rsi = df_enriched[f"rsi_{rsi_p}"].iloc[-1] if f"rsi_{rsi_p}" in df_enriched.columns else 50.0

delta_class = "pos" if price_change >= 0 else "neg"
delta_sign = "+" if price_change >= 0 else ""
arrow = "▲" if price_change >= 0 else "▼"

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(
        f"""
        <div class="apple-card">
            <div class="apple-card-label">Last Price <span>NPR</span></div>
            <div class="apple-card-value">Rs. {latest_close:,.2f}</div>
            <div class="apple-card-delta {delta_class}">
                {arrow} {delta_sign}{price_change:,.2f} ({delta_sign}{price_pct_change:.2f}%)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="apple-card">
            <div class="apple-card-label">Session Range <span>High / Low</span></div>
            <div class="apple-card-value">Rs. {latest_high:,.1f}</div>
            <div class="apple-card-sub">Low: Rs. {latest_low:,.1f} &bull; Spread: Rs. {(latest_high - latest_low):,.1f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="apple-card">
            <div class="apple-card-label">Volume <span>Shares</span></div>
            <div class="apple-card-value">{int(latest_volume):,}</div>
            <div class="apple-card-sub">20-Bar Avg: {int(df_enriched['traded_quantity'].tail(20).mean()):,}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    rsi_color = "#ff453a" if latest_rsi > 70 else ("#30d158" if latest_rsi < 30 else "#2997ff")
    rsi_state = "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral")
    st.markdown(
        f"""
        <div class="apple-card">
            <div class="apple-card-label">RSI ({rsi_p}) <span>Momentum</span></div>
            <div class="apple-card-value" style="color:{rsi_color};">{latest_rsi:.1f}</div>
            <div class="apple-card-sub" style="font-weight:600; color:{rsi_color};">{rsi_state}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col5:
    st.markdown(
        f"""
        <div class="apple-card">
            <div class="apple-card-label">History Depth <span>Bars</span></div>
            <div class="apple-card-value">{len(df_enriched):,}</div>
            <div class="apple-card-sub">{min_date} to {max_date}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ----------------------------------------------------
# MAIN NAVIGATION TABS
# ----------------------------------------------------
tab_chart, tab_indicators, tab_forecast, tab_model, tab_compare, tab_data = st.tabs(
    [
        "📈 Interactive Candlestick",
        "⚡ Technical Indicators",
        "🔮 LSTM Price Forecast",
        "🎯 Model Performance & Residuals",
        "🔄 Cross-Asset Comparison",
        "📄 Raw Dataset & Summary",
    ]
)

# ----------------------------------------------------
# TAB 1: MAIN CANDLESTICK CHART
# ----------------------------------------------------
with tab_chart:
    st.markdown('<div class="apple-section-header">Candlestick Terminal & Overlays</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([2, 2, 4])
    with c1:
        default_start = max(min_date, max_date - pd.Timedelta(days=180))
        start_date = st.date_input("Start Date", value=default_start, min_value=min_date, max_value=max_date)
    with c2:
        end_date = st.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
    with c3:
        overlays = st.multiselect(
            "Overlays",
            options=[
                f"SMA {sma_p1}",
                f"SMA {sma_p2}",
                f"SMA {sma_p3}",
                "EMA 12",
                "EMA 26",
                "Bollinger Bands",
                "VWAP",
            ],
            default=[f"SMA {sma_p1}", f"SMA {sma_p2}", "Bollinger Bands"],
        )

    # Filter data slice
    mask = (df_enriched.index.date >= start_date) & (df_enriched.index.date <= end_date)
    plot_df = df_enriched.loc[mask]

    if plot_df.empty:
        st.warning("No data available in the selected date range.")
    else:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[0.78, 0.22],
        )

        # Candlesticks
        fig.add_trace(
            go.Candlestick(
                x=plot_df.index,
                open=plot_df["open"],
                high=plot_df["high"],
                low=plot_df["low"],
                close=plot_df["close"],
                name="Price",
                increasing_line_color="#30d158",
                increasing_fillcolor="rgba(48, 209, 88, 0.75)",
                decreasing_line_color="#ff453a",
                decreasing_fillcolor="rgba(255, 69, 58, 0.75)",
                line=dict(width=1),
            ),
            row=1,
            col=1,
        )

        # Overlays with Apple-grade palette
        palette = {
            f"SMA {sma_p1}": "#2997ff",
            f"SMA {sma_p2}": "#ffd60a",
            f"SMA {sma_p3}": "#bf5af2",
            "EMA 12": "#ff375f",
            "EMA 26": "#64d2ff",
            "VWAP": "#e5c07b",
        }

        for ov in [f"SMA {sma_p1}", f"SMA {sma_p2}", f"SMA {sma_p3}"]:
            col_name = f"sma_{ov.split()[-1]}"
            if ov in overlays and col_name in plot_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=plot_df.index,
                        y=plot_df[col_name],
                        name=ov,
                        line=dict(color=palette[ov], width=1.5),
                    ),
                    row=1,
                    col=1,
                )

        if "EMA 12" in overlays and "ema_12" in plot_df.columns:
            fig.add_trace(
                go.Scatter(x=plot_df.index, y=plot_df["ema_12"], name="EMA 12", line=dict(color=palette["EMA 12"], width=1.5)),
                row=1,
                col=1,
            )

        if "EMA 26" in overlays and "ema_26" in plot_df.columns:
            fig.add_trace(
                go.Scatter(x=plot_df.index, y=plot_df["ema_26"], name="EMA 26", line=dict(color=palette["EMA 26"], width=1.5)),
                row=1,
                col=1,
            )

        if "VWAP" in overlays and "vwap" in plot_df.columns:
            fig.add_trace(
                go.Scatter(x=plot_df.index, y=plot_df["vwap"], name="VWAP", line=dict(color=palette["VWAP"], width=1.5, dash="dash")),
                row=1,
                col=1,
            )

        if "Bollinger Bands" in overlays and "bb_upper" in plot_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=plot_df.index,
                    y=plot_df["bb_upper"],
                    name="BB Upper",
                    line=dict(color="rgba(161, 161, 166, 0.35)", width=1),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=plot_df.index,
                    y=plot_df["bb_lower"],
                    name="BB Lower",
                    line=dict(color="rgba(161, 161, 166, 0.35)", width=1),
                    fill="tonexty",
                    fillcolor="rgba(41, 151, 255, 0.04)",
                ),
                row=1,
                col=1,
            )

        # Volume Bar Subplot
        vol_colors = [
            "#30d158" if c >= o else "#ff453a"
            for c, o in zip(plot_df["close"], plot_df["open"])
        ]
        fig.add_trace(
            go.Bar(
                x=plot_df.index,
                y=plot_df["traded_quantity"],
                name="Volume",
                marker_color=vol_colors,
                opacity=0.7,
            ),
            row=2,
            col=1,
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#000000",
            plot_bgcolor="#08080b",
            height=660,
            margin=dict(l=40, r=40, t=20, b=20),
            xaxis_rangeslider_visible=False,
            xaxis2_rangeslider_visible=True,
            xaxis2_rangeslider_thickness=0.05,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1,
                bgcolor="rgba(12, 12, 16, 0.8)",
                bordercolor="rgba(255, 255, 255, 0.08)",
                borderwidth=1,
                font=dict(size=11),
            ),
            hovermode="x unified",
        )
        fig.update_yaxes(title_text="Price (NPR)", row=1, col=1, gridcolor="rgba(255,255,255,0.03)", zerolinecolor="rgba(255,255,255,0.04)")
        fig.update_yaxes(title_text="Volume", row=2, col=1, gridcolor="rgba(255,255,255,0.03)", zerolinecolor="rgba(255,255,255,0.04)")
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.03)")

        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------
# TAB 2: TECHNICAL INDICATORS
# ----------------------------------------------------
with tab_indicators:
    st.markdown('<div class="apple-section-header">Technical Indicators Suite</div>', unsafe_allow_html=True)

    ind_col1, ind_col2 = st.columns(2)

    # 1. RSI
    with ind_col1:
        st.markdown(f"**RSI ({rsi_p}) Momentum**")
        fig_rsi = go.Figure()
        fig_rsi.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df[f"rsi_{rsi_p}"], name="RSI", line=dict(color="#2997ff", width=2))
        )
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#ff453a", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#30d158", annotation_text="Oversold (30)")
        fig_rsi.add_hrect(y0=30, y1=70, fillcolor="rgba(41, 151, 255, 0.04)", line_width=0)
        fig_rsi.update_layout(
            template="plotly_dark",
            paper_bgcolor="#000000",
            plot_bgcolor="#08080b",
            height=300,
            margin=dict(l=30, r=30, t=20, b=20),
            yaxis=dict(range=[0, 100], gridcolor="rgba(255,255,255,0.03)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

    # 2. MACD
    with ind_col2:
        st.markdown(f"**MACD ({macd_f}, {macd_s}, {macd_sig})**")
        fig_macd = go.Figure()
        fig_macd.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["macd"], name="MACD", line=dict(color="#64d2ff", width=1.5))
        )
        fig_macd.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["macd_signal"], name="Signal", line=dict(color="#ff375f", width=1.5))
        )
        hist_colors = ["#30d158" if v >= 0 else "#ff453a" for v in plot_df["macd_hist"]]
        fig_macd.add_trace(
            go.Bar(x=plot_df.index, y=plot_df["macd_hist"], name="Histogram", marker_color=hist_colors)
        )
        fig_macd.update_layout(
            template="plotly_dark",
            paper_bgcolor="#000000",
            plot_bgcolor="#08080b",
            height=300,
            margin=dict(l=30, r=30, t=20, b=20),
            yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
        )
        st.plotly_chart(fig_macd, use_container_width=True)

    ind_col3, ind_col4 = st.columns(2)

    # 3. Stochastic
    with ind_col3:
        st.markdown(f"**Stochastic Oscillator (%K: {stoch_k_val}, %D: {stoch_d_val})**")
        fig_stoch = go.Figure()
        fig_stoch.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["stoch_k"], name="%K", line=dict(color="#ffd60a", width=1.5))
        )
        fig_stoch.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["stoch_d"], name="%D", line=dict(color="#bf5af2", width=1.5))
        )
        fig_stoch.add_hline(y=80, line_dash="dash", line_color="#ff453a", annotation_text="Overbought (80)")
        fig_stoch.add_hline(y=20, line_dash="dash", line_color="#30d158", annotation_text="Oversold (20)")
        fig_stoch.update_layout(
            template="plotly_dark",
            paper_bgcolor="#000000",
            plot_bgcolor="#08080b",
            height=300,
            margin=dict(l=30, r=30, t=20, b=20),
            yaxis=dict(range=[0, 100], gridcolor="rgba(255,255,255,0.03)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
        )
        st.plotly_chart(fig_stoch, use_container_width=True)

    # 4. ATR
    with ind_col4:
        st.markdown(f"**ATR ({atr_p}) Volatility Measure**")
        fig_atr = go.Figure()
        fig_atr.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df[f"atr_{atr_p}"],
                name="ATR",
                line=dict(color="#e5c07b", width=2),
                fill="tozeroy",
                fillcolor="rgba(229, 192, 123, 0.05)",
            )
        )
        fig_atr.update_layout(
            template="plotly_dark",
            paper_bgcolor="#000000",
            plot_bgcolor="#08080b",
            height=300,
            margin=dict(l=30, r=30, t=20, b=20),
            yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
        )
        st.plotly_chart(fig_atr, use_container_width=True)

    # 5. OBV
    st.markdown("**On-Balance Volume (OBV) Cumulative Flow**")
    fig_obv = go.Figure()
    fig_obv.add_trace(
        go.Scatter(x=plot_df.index, y=plot_df["obv"], name="OBV", line=dict(color="#64d2ff", width=2))
    )
    fig_obv.update_layout(
        template="plotly_dark",
        paper_bgcolor="#000000",
        plot_bgcolor="#08080b",
        height=280,
        margin=dict(l=30, r=30, t=20, b=20),
        yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
    )
    st.plotly_chart(fig_obv, use_container_width=True)


# ----------------------------------------------------
# TAB 3: LSTM PREDICTION & FORECASTING
# ----------------------------------------------------
with tab_forecast:
    st.markdown('<div class="apple-section-header">Pretrained Deep Learning Price Projections</div>', unsafe_allow_html=True)

    model, preprocessor, meta = load_pretrained_model(
        symbol=selected_symbol,
        models_dir=config["paths"].get("models_dir", "models"),
    )

    if model is None or preprocessor is None:
        st.warning(
            f"⚠️ **Pretrained model not found for {selected_symbol.upper()}**.\n\n"
            f"To train this model on the backend, run:\n"
            f"```bash\n"
            f"python main.py --symbol {selected_symbol.upper()} --epochs 25\n"
            f"# OR batch train all companies:\n"
            f"python train_all.py\n"
            f"```"
        )
    else:
        metrics = meta.get("metrics", {})
        residual_std = metrics.get("residual_std", 1.0)
        lookback = preprocessor.lookback_window

        # Run Live Multi-step Forecast
        predictor = TimeSeriesPredictor(
            model=model,
            preprocessor=preprocessor,
            residual_std=residual_std,
        )

        future_df = predictor.forecast_multistep(
            recent_df=df_enriched,
            horizon=forecast_horizon,
            confidence_level=confidence_lvl,
        )

        # Check for test evaluation CSV
        eval_csv_path = Path(config["paths"].get("outputs_dir", "outputs")) / f"{selected_symbol.upper()}_test_evaluation.csv"
        test_eval_df = None
        if eval_csv_path.exists():
            try:
                test_eval_df = pd.read_csv(eval_csv_path, parse_dates=["timestamp"]).set_index("timestamp")
            except Exception:
                test_eval_df = None

        st.markdown(f"##### 📈 Forward Projections: Next **{forecast_horizon} Trading Hours** (Confidence: **{int(confidence_lvl*100)}%**)")

        fig_pred = go.Figure()

        # Historical context
        hist_tail = df_enriched.tail(120)
        fig_pred.add_trace(
            go.Scatter(
                x=hist_tail.index,
                y=hist_tail["close"],
                name="Historical Bars",
                line=dict(color="#636366", width=1.5),
            )
        )

        # Test set actual vs predicted
        if test_eval_df is not None:
            fig_pred.add_trace(
                go.Scatter(
                    x=test_eval_df.index,
                    y=test_eval_df["actual_close"],
                    name="Test Actual",
                    line=dict(color="#2997ff", width=1.5),
                )
            )
            fig_pred.add_trace(
                go.Scatter(
                    x=test_eval_df.index,
                    y=test_eval_df["predicted_close"],
                    name="LSTM Fit",
                    line=dict(color="#ff9f0a", width=1.5, dash="dot"),
                )
            )

        # Future forecast
        fig_pred.add_trace(
            go.Scatter(
                x=future_df.index,
                y=future_df["forecast_close"],
                name=f"AI Forecast ({len(future_df)}h)",
                line=dict(color="#30d158", width=3),
                mode="lines+markers",
            )
        )

        # Confidence interval
        ci_pct = int(confidence_lvl * 100)
        fig_pred.add_trace(
            go.Scatter(
                x=future_df.index,
                y=future_df["upper_bound"],
                name=f"Upper Bound ({ci_pct}%)",
                line=dict(color="rgba(48, 209, 88, 0.2)", width=1),
                showlegend=False,
            )
        )
        fig_pred.add_trace(
            go.Scatter(
                x=future_df.index,
                y=future_df["lower_bound"],
                name=f"Lower Bound ({ci_pct}%)",
                line=dict(color="rgba(48, 209, 88, 0.2)", width=1),
                fill="tonexty",
                fillcolor="rgba(48, 209, 88, 0.08)",
                showlegend=True,
            )
        )

        fig_pred.update_layout(
            template="plotly_dark",
            paper_bgcolor="#000000",
            plot_bgcolor="#08080b",
            height=550,
            margin=dict(l=30, r=30, t=20, b=20),
            hovermode="x unified",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                bgcolor="rgba(12, 12, 16, 0.8)",
                font=dict(size=11),
            ),
        )
        fig_pred.update_yaxes(title_text="Price (NPR)", gridcolor="rgba(255,255,255,0.03)")
        fig_pred.update_xaxes(gridcolor="rgba(255,255,255,0.03)")

        st.plotly_chart(fig_pred, use_container_width=True)

        # Table & CSV Download
        st.markdown("##### 📋 Projected Forecast Schedule")
        t_col1, t_col2 = st.columns([3, 1])
        with t_col1:
            st.dataframe(
                future_df.style.format(
                    {"forecast_close": "Rs. {:.2f}", "lower_bound": "Rs. {:.2f}", "upper_bound": "Rs. {:.2f}"}
                ),
                use_container_width=True,
                height=240,
            )
        with t_col2:
            csv_data = future_df.to_csv().encode("utf-8")
            st.download_button(
                label="📥 Download CSV",
                data=csv_data,
                file_name=f"{selected_symbol.upper()}_forecast_{forecast_horizon}h.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ----------------------------------------------------
# TAB 4: MODEL PERFORMANCE & RESIDUALS
# ----------------------------------------------------
with tab_model:
    st.markdown('<div class="apple-section-header">Architecture Diagnostics & Goodness of Fit</div>', unsafe_allow_html=True)

    model, preprocessor, meta = load_pretrained_model(
        symbol=selected_symbol,
        models_dir=config["paths"].get("models_dir", "models"),
    )

    if model is None or not meta:
        st.info(f"Train **{selected_symbol.upper()}** on the backend to view diagnostic performance metrics.")
    else:
        metrics = meta.get("metrics", {})
        history = meta.get("training_history", {})
        duration = meta.get("training_duration_seconds", 0)

        # Metric Tiles
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f"""
                <div class="apple-card">
                    <div class="apple-card-label">RMSE <span>Root Mean Sq Error</span></div>
                    <div class="apple-card-value">Rs. {metrics.get('rmse', 0):.2f}</div>
                    <div class="apple-card-sub">Variance penalty metric</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="apple-card">
                    <div class="apple-card-label">MAE <span>Mean Absolute Error</span></div>
                    <div class="apple-card-value">Rs. {metrics.get('mae', 0):.2f}</div>
                    <div class="apple-card-sub">Average absolute deviation</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""
                <div class="apple-card">
                    <div class="apple-card-label">MAPE <span>Percentage Error</span></div>
                    <div class="apple-card-value">{metrics.get('mape', 0):.2f}%</div>
                    <div class="apple-card-sub">Normalized deviation percentage</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f"""
                <div class="apple-card">
                    <div class="apple-card-label">R² Score <span>Goodness of Fit</span></div>
                    <div class="apple-card-value">{metrics.get('r2', 0):.4f}</div>
                    <div class="apple-card-sub">Explained test variance</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        c_loss, c_res = st.columns(2)

        # Loss history
        if history and "train_loss" in history:
            with c_loss:
                st.markdown("**Huber Training & Validation Loss Progression**")
                fig_loss = go.Figure()
                epochs_range = list(range(1, len(history["train_loss"]) + 1))
                fig_loss.add_trace(
                    go.Scatter(x=epochs_range, y=history["train_loss"], name="Train Loss", line=dict(color="#2997ff", width=2))
                )
                fig_loss.add_trace(
                    go.Scatter(x=epochs_range, y=history["val_loss"], name="Val Loss", line=dict(color="#ff453a", width=2))
                )
                fig_loss.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#000000",
                    plot_bgcolor="#08080b",
                    height=320,
                    xaxis_title="Epoch",
                    yaxis_title="Huber Loss",
                    margin=dict(l=30, r=30, t=20, b=20),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                )
                st.plotly_chart(fig_loss, use_container_width=True)

        # Residuals
        eval_csv_path = Path(config["paths"].get("outputs_dir", "outputs")) / f"{selected_symbol.upper()}_test_evaluation.csv"
        if eval_csv_path.exists():
            test_eval_df = pd.read_csv(eval_csv_path, parse_dates=["timestamp"]).set_index("timestamp")
            with c_res:
                st.markdown("**Residual Deviation Curve (Actual - Fitted)**")
                fig_r = go.Figure()
                fig_r.add_trace(
                    go.Scatter(
                        x=test_eval_df.index,
                        y=test_eval_df["residual"],
                        mode="lines",
                        name="Residual",
                        line=dict(color="#ffd60a", width=1.5),
                    )
                )
                fig_r.add_hline(y=0, line_dash="dash", line_color="#86868b")
                fig_r.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#000000",
                    plot_bgcolor="#08080b",
                    height=320,
                    xaxis_title="Timestamp",
                    yaxis_title="Error (NPR)",
                    margin=dict(l=30, r=30, t=20, b=20),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                )
                st.plotly_chart(fig_r, use_container_width=True)

            st.markdown("**Residual Error Distribution**")
            fig_dist = px.histogram(
                test_eval_df,
                x="residual",
                nbins=50,
                marginal="box",
                color_discrete_sequence=["#2997ff"],
                template="plotly_dark",
            )
            fig_dist.update_layout(
                paper_bgcolor="#000000",
                plot_bgcolor="#08080b",
                height=280,
                margin=dict(l=30, r=30, t=20, b=20),
                yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
            )
            st.plotly_chart(fig_dist, use_container_width=True)


# ----------------------------------------------------
# TAB 5: MULTI-COMPANY COMPARISON
# ----------------------------------------------------
with tab_compare:
    st.markdown('<div class="apple-section-header">Cross-Asset Benchmarking & Correlation</div>', unsafe_allow_html=True)
    compare_syms = st.multiselect(
        "Select Assets",
        options=available_symbols,
        default=[selected_symbol, "NABIL", "CIT", "GBIME"] if all(s in available_symbols for s in ["NABIL", "CIT", "GBIME"]) else available_symbols[:4],
    )

    if len(compare_syms) < 2:
        st.info("Please select at least 2 companies for relative benchmarking.")
    else:
        comp_data = {}
        for s in compare_syms:
            try:
                sdf = load_symbol_data(s, clean_zero_vol=clean_zero_vol)
                comp_data[s] = sdf["close"]
            except Exception:
                pass

        if comp_data:
            comp_df = pd.DataFrame(comp_data).dropna()
            if not comp_df.empty:
                norm_df = (comp_df / comp_df.iloc[0]) * 100

                st.markdown("**Indexed Growth Comparison (Base 100)**")
                fig_comp = go.Figure()
                for col in norm_df.columns:
                    fig_comp.add_trace(go.Scatter(x=norm_df.index, y=norm_df[col], name=col, mode="lines"))
                fig_comp.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#000000",
                    plot_bgcolor="#08080b",
                    height=450,
                    yaxis_title="Indexed Growth",
                    margin=dict(l=30, r=30, t=20, b=20),
                    hovermode="x unified",
                    yaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.03)"),
                )
                st.plotly_chart(fig_comp, use_container_width=True)

                st.markdown("**Asset Return Correlation Matrix**")
                corr = comp_df.pct_change().dropna().corr()
                fig_corr = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="Viridis",
                    template="plotly_dark",
                )
                fig_corr.update_layout(
                    paper_bgcolor="#000000",
                    plot_bgcolor="#08080b",
                    height=380,
                    margin=dict(l=30, r=30, t=20, b=20),
                )
                st.plotly_chart(fig_corr, use_container_width=True)


# ----------------------------------------------------
# TAB 6: RAW DATASET & SUMMARY
# ----------------------------------------------------
with tab_data:
    st.markdown(f'<div class="apple-section-header">Raw Hourly Feed for {selected_symbol.upper()}</div>', unsafe_allow_html=True)
    st.dataframe(df_enriched.tail(100), use_container_width=True, height=350)

    st.markdown("##### 📊 Descriptive Statistical Summary")
    st.dataframe(df_enriched[["open", "high", "low", "close", "traded_quantity"]].describe(), use_container_width=True)

# ----------------------------------------------------
# FOOTER
# ----------------------------------------------------
st.markdown(
    """
    <div class="apple-footer">
        <div>NEPSE Institutional Terminal &bull; Apple-Inspired Black & Graphite Pro Edition</div>
        <div>PyTorch Stacked LSTM &bull; TradingView Engine &bull; Zero Frontend Latency</div>
    </div>
    """,
    unsafe_allow_html=True,
)
