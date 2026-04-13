"""
UrbanFlow: AI-Based Intelligent Traffic Monitoring and Adaptive Signal System
===============================================================================
Main Streamlit Application - Dark Crypto Dashboard Edition

A modern dark-themed dashboard interface inspired by premium crypto/staking
platforms. Features deep black backgrounds, teal/cyan accents, glassmorphic
panels, and clean minimal design.

Version: 5.0 - Dark Crypto Dashboard Edition
Author: UrbanFlow Team
"""

import os
from datetime import datetime

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Import UrbanFlow modules
from config import (
    VEHICLE_CONFIG, DENSITY_CONFIG, UI_CONFIG,
    ensure_directories, get_signal_timing, get_density_label
)
from processor import VideoProcessor

# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="UrbanFlow | AI Traffic Command",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# DARK CRYPTO DASHBOARD CSS THEME
# =============================================================================

st.markdown("""
<style>
    /* Import Modern Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* ==================== GLOBAL STYLES ==================== */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: #0B0E11;
        background-image: 
            radial-gradient(ellipse at top, rgba(0, 255, 200, 0.03) 0%, transparent 50%);
    }
    
    .main .block-container {
        padding: 1.5rem 2rem;
        max-width: 1600px;
    }
    
    /* ==================== HEADER / TOP BAR ==================== */
    .dashboard-header {
        background: linear-gradient(180deg, rgba(16, 20, 24, 0.95) 0%, rgba(11, 14, 17, 0.98) 100%);
        border-bottom: 1px solid rgba(0, 255, 200, 0.2);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        padding: 1.5rem 2rem;
        margin: -2rem -2rem 2rem -2rem;
        position: relative;
    }
    
    .dashboard-header::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, #00FFC8, #00D4AA, #00FFC8, transparent);
    }
    
    .header-title {
        font-family: 'Inter', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: 2px;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 400;
        color: #8B949E;
        text-align: center;
        letter-spacing: 1px;
    }
    
    .header-accent-line {
        width: 100px;
        height: 2px;
        background: linear-gradient(90deg, transparent, #00FFC8, #00D4AA, transparent);
        margin: 1rem auto 0;
    }
    
    /* ==================== GLASSMORPHIC PANELS ==================== */
    .cyber-panel {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.9) 0%, rgba(16, 20, 24, 0.95) 100%);
        border: 1px solid rgba(48, 54, 61, 0.6);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .cyber-panel::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 200, 0.3), transparent);
    }
    
    .cyber-panel:hover {
        border-color: rgba(0, 255, 200, 0.3);
        box-shadow: 0 6px 30px rgba(0, 255, 200, 0.08);
    }
    
    .panel-title {
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        font-weight: 600;
        color: #00FFC8;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(48, 54, 61, 0.6);
    }
    
    /* ==================== SIDEBAR STYLING ==================== */
    [data-testid="stSidebar"] {
        background: #0D1117 !important;
        border-right: 1px solid rgba(48, 54, 61, 0.4);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    
    .sidebar-header {
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 600;
        color: #C9D1D9;
        text-align: left;
        letter-spacing: 1px;
        padding-bottom: 0.75rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid rgba(48, 54, 61, 0.4);
    }
    
    .section-header {
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        font-weight: 500;
        color: #8B949E;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-top: 1.5rem;
        margin-bottom: 0.75rem;
        padding: 0;
        border: none;
    }
    
    /* ==================== SLIDER STYLING ==================== */
    [data-testid="stSidebar"] .stSlider > div[data-testid="stTickBar"] {
        background: #334155 !important;
        height: 4px !important;
        border-radius: 2px !important;
    }
    
    [data-testid="stSidebar"] .stSlider > div > div > div > div {
        background: #334155 !important;
    }
    
    [data-testid="stSidebar"] .stSlider [data-testid="stSliderThumb"] {
        background: #3B82F6 !important;
        border: 2px solid #60A5FA !important;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.4) !important;
    }
    
    [data-testid="stSidebar"] .stSlider [role="slider"] {
        background: #3B82F6 !important;
    }
    
    [data-testid="stSidebar"] .stSlider > div > div > div[style*="background"] {
        background: #475569 !important;
    }
    
    [data-testid="stSidebar"] .stSlider [data-testid="stThumbValue"] {
        background: transparent !important;
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        padding: 0 !important;
    }
    
    /* Global slider track styling */
    .stSlider > div[data-testid="stTickBar"] {
        background: #334155 !important;
        height: 4px !important;
        border-radius: 2px !important;
    }
    
    .stSlider [data-testid="stSliderThumb"] {
        background: #3B82F6 !important;
        border: 2px solid #60A5FA !important;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.4) !important;
    }
    
    .stSlider [data-testid="stThumbValue"] {
        background: transparent !important;
        color: #FFFFFF !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        padding: 0 !important;
    }
    
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background: rgba(22, 27, 34, 0.9) !important;
        border: none !important;
        border-radius: 8px !important;
        color: #C9D1D9 !important;
    }
    
    [data-testid="stSidebar"] .stFileUploader > div > div {
        background: rgba(22, 27, 34, 0.8) !important;
        border: none !important;
        border-radius: 10px !important;
    }
    
    /* ==================== BUTTONS ==================== */
    .stButton > button {
        background: linear-gradient(145deg, #00D4AA 0%, #00B894 100%) !important;
        color: #0B0E11 !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.75rem 1.5rem !important;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(0, 212, 170, 0.2) !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0, 212, 170, 0.3) !important;
    }
    
    .stDownloadButton > button {
        background: transparent !important;
        border: 1px solid #00D4AA !important;
        color: #00D4AA !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
    }
    
    .stDownloadButton > button:hover {
        background: rgba(0, 212, 170, 0.1) !important;
        box-shadow: 0 0 20px rgba(0, 212, 170, 0.2) !important;
    }
    
    /* ==================== METRIC CARDS ==================== */
    .metric-card {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.9) 0%, rgba(16, 20, 24, 0.95) 100%);
        border: 1px solid rgba(48, 54, 61, 0.4);
        border-radius: 10px;
        padding: 1.25rem;
        text-align: center;
        position: relative;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0, 255, 200, 0.4), transparent);
    }
    
    .metric-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.65rem;
        font-weight: 500;
        color: #8B949E;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.75rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    
    /* ==================== CIRCULAR GAUGE ==================== */
    .gauge-container {
        position: relative;
        width: 150px;
        height: 150px;
        margin: 0 auto;
    }
    
    .gauge-bg {
        fill: none;
        stroke: rgba(0, 255, 200, 0.1);
        stroke-width: 8;
    }
    
    .gauge-fill {
        fill: none;
        stroke: url(#gaugeGradient);
        stroke-width: 8;
        stroke-linecap: round;
        transition: stroke-dasharray 0.5s ease;
    }
    
    .gauge-text {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem;
        font-weight: 600;
        fill: #FFFFFF;
    }
    
    .gauge-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.65rem;
        fill: #8B949E;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* ==================== PROGRESS BAR ==================== */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #00FFC8, #00D4AA) !important;
        border-radius: 4px;
    }
    
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.9) 0%, rgba(16, 20, 24, 0.95) 100%);
        border: 1px solid rgba(48, 54, 61, 0.4);
        border-radius: 10px;
        padding: 1rem;
    }
    
    [data-testid="stMetric"] label {
        font-family: 'Inter', sans-serif;
        font-size: 0.65rem;
        color: #8B949E !important;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    
    [data-testid="stMetric"] div {
        color: #FFFFFF !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem !important;
        font-weight: 600 !important;
    }
    
    /* ==================== ALERTS ==================== */
    .stSuccess {
        background: rgba(0, 212, 170, 0.1) !important;
        border: 1px solid rgba(0, 212, 170, 0.3) !important;
        border-radius: 10px !important;
        color: #00D4AA !important;
        font-family: 'Inter', sans-serif;
    }
    
    .stError {
        background: rgba(248, 81, 73, 0.1) !important;
        border: 1px solid rgba(248, 81, 73, 0.3) !important;
        border-radius: 10px !important;
        color: #F85149 !important;
    }
    
    /* ==================== VIDEO CONTAINER ==================== */
    .video-display {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.95) 0%, rgba(16, 20, 24, 0.98) 100%);
        border: 1px solid rgba(48, 54, 61, 0.5);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    .video-overlay-metrics {
        position: absolute;
        top: 1rem;
        left: 1rem;
        background: rgba(11, 14, 17, 0.9);
        border: 1px solid rgba(0, 255, 200, 0.3);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-family: 'JetBrains Mono', monospace;
        color: #00FFC8;
        font-size: 0.85rem;
    }
    
    /* ==================== STEP CARDS ==================== */
    .steps-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin: 1.5rem 0;
    }
    
    .step-cyber {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.9) 0%, rgba(16, 20, 24, 0.95) 100%);
        border: 1px solid rgba(48, 54, 61, 0.4);
        border-radius: 10px;
        padding: 1.25rem;
        text-align: center;
        position: relative;
        transition: all 0.3s ease;
    }
    
    .step-cyber::before {
        content: attr(data-step);
        position: absolute;
        top: -10px;
        left: 50%;
        transform: translateX(-50%);
        width: 28px;
        height: 28px;
        background: linear-gradient(145deg, #00D4AA, #00B894);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 0.85rem;
        color: #0B0E11;
        box-shadow: 0 2px 10px rgba(0, 212, 170, 0.3);
    }
    
    .step-cyber:hover {
        border-color: rgba(0, 255, 200, 0.3);
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(0, 212, 170, 0.08);
    }
    
    .step-icon-cyber {
        font-size: 1.75rem;
        margin: 0.5rem 0 0.5rem 0;
        display: block;
    }
    
    .step-title-cyber {
        font-family: 'Inter', sans-serif;
        font-size: 0.75rem;
        color: #C9D1D9;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.25rem;
    }
    
    .step-desc-cyber {
        font-size: 0.7rem;
        color: #8B949E;
        line-height: 1.4;
    }
    
    /* ==================== FEATURE GRID ==================== */
    .features-cyber {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .feature-cyber {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.8) 0%, rgba(16, 20, 24, 0.9) 100%);
        border: 1px solid rgba(48, 54, 61, 0.3);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .feature-cyber:hover {
        border-color: rgba(0, 255, 200, 0.2);
        background: rgba(22, 27, 34, 0.9);
    }
    
    .feature-icon-cyber {
        font-size: 2rem;
        margin-bottom: 0.5rem;
        display: block;
    }
    
    .feature-title-cyber {
        font-family: 'Inter', sans-serif;
        font-size: 0.8rem;
        color: #C9D1D9;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.25rem;
    }
    
    .feature-desc-cyber {
        font-size: 0.65rem;
        color: #8B949E;
        line-height: 1.4;
    }
    
    /* ==================== STATUS INDICATOR ==================== */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0.75rem;
        background: rgba(0, 212, 170, 0.1);
        border: 1px solid rgba(0, 212, 170, 0.3);
        border-radius: 20px;
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        color: #00D4AA;
        letter-spacing: 0.5px;
    }
    
    .status-dot {
        width: 6px;
        height: 6px;
        background: #00D4AA;
        border-radius: 50%;
        animation: pulse-dot 2s ease-in-out infinite;
    }
    
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.6; transform: scale(1.2); }
    }
    
    /* ==================== FOOTER ==================== */
    .cyber-footer {
        background: linear-gradient(180deg, transparent 0%, rgba(0, 212, 170, 0.03) 100%);
        border-top: 1px solid rgba(48, 54, 61, 0.3);
        padding: 2rem;
        margin-top: 2rem;
        text-align: center;
    }
    
    .footer-cyber-text {
        font-family: 'Inter', sans-serif;
        font-size: 0.8rem;
        color: #6E7681;
        letter-spacing: 0.5px;
    }
    
    .footer-highlight {
        color: #00D4AA;
        font-weight: 500;
    }
    
    /* ==================== RESPONSIVE ==================== */
    @media (max-width: 1200px) {
        .steps-grid {
            grid-template-columns: repeat(2, 1fr);
        }
        .features-cyber {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    
    @media (max-width: 768px) {
        .header-title {
            font-size: 1.5rem;
            letter-spacing: 1px;
        }
        .steps-grid {
            grid-template-columns: 1fr;
        }
        .features-cyber {
            grid-template-columns: 1fr;
        }
    }
</style>

<!-- SVG Definitions for Gradient Gauges -->
<svg width="0" height="0" style="position: absolute;">
    <defs>
        <linearGradient id="gaugeGradient" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" style="stop-color:#00FFC8;stop-opacity:1" />
            <stop offset="100%" style="stop-color:#00D4AA;stop-opacity:1" />
        </linearGradient>
    </defs>
</svg>
""", unsafe_allow_html=True)

# =============================================================================
# Utility Functions
# =============================================================================

def save_uploaded_file(uploaded_file, save_dir="uploads"):
    """Save uploaded file."""
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def display_video_info_cyber(video_path):
    """Display video metadata in cyber metric cards."""
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        cols = st.columns(4)
        metrics = [
            ("RESOLUTION", f"{width}×{height}"),
            ("FRAME RATE", f"{fps} FPS"),
            ("DURATION", f"{duration:.1f}s"),
            ("FRAMES", f"{total_frames:,}")
        ]
        
        for col, (label, value) in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """, unsafe_allow_html=True)
        cap.release()


def create_gauge_chart(value, max_value, title, color="#00D4AA"):
    """Create a circular gauge using Plotly."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 14, 'color': '#8B949E', 'family': 'Inter'}},
        number={'font': {'size': 24, 'color': '#FFFFFF', 'family': 'JetBrains Mono'}},
        gauge={
            'axis': {'range': [None, max_value], 'tickwidth': 1, 'tickcolor': "#00D4AA"},
            'bar': {'color': color, 'thickness': 0.75},
            'bgcolor': "rgba(22, 27, 34, 0.8)",
            'borderwidth': 1,
            'bordercolor': "#30363D",
            'steps': [
                {'range': [0, max_value*0.33], 'color': "rgba(0, 255, 200, 0.05)"},
                {'range': [max_value*0.33, max_value*0.66], 'color': "rgba(0, 255, 200, 0.1)"},
                {'range': [max_value*0.66, max_value], 'color': "rgba(0, 255, 200, 0.15)"}
            ],
            'threshold': {
                'line': {'color': "#00FFC8", 'width': 2},
                'thickness': 0.75,
                'value': value
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        height=180,
        margin=dict(l=20, r=20, t=30, b=20),
        font={'color': "#FFFFFF", 'family': "Inter"}
    )
    
    return fig


# =============================================================================
# Main Application - Dark Crypto Dashboard
# =============================================================================

def main():
    """Main application with dark crypto dashboard UI."""
    
    # ==================== HEADER ====================
    st.markdown("""
    <div class="dashboard-header">
        <div class="header-title">🚦 UrbanFlow</div>
        <div class="header-subtitle">AI-Based Intelligent Traffic Monitoring and Adaptive Signal System</div>
        <div class="header-accent-line"></div>
    </div>
    """, unsafe_allow_html=True)
    
    # ==================== SIDEBAR (CONTROL PANEL) ====================
    with st.sidebar:
        st.markdown("<div class='sidebar-header'>CONTROL PANEL</div>", unsafe_allow_html=True)
        
        # System Status
        st.markdown("""
        <div style="text-align: center; margin: 1rem 0;">
            <span class="status-pill">
                <span class="status-dot"></span>
                SYSTEM ONLINE
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Model Configuration
        st.markdown("<div class='section-header'>AI Configuration</div>", unsafe_allow_html=True)
        
        model_options = {
            "⚡ YOLO11 NANO": "yolo11n.pt",
            "🚀 YOLO11 SMALL": "yolo11s.pt",
            "🔧 YOLOv8 NANO": "yolov8n.pt",
            "🎯 CUSTOM": "custom"
        }
        
        selected_model = st.selectbox("DETECTION MODEL", list(model_options.keys()), index=0)
        model_path = model_options[selected_model]
        
        if model_path == "custom":
            model_path = st.text_input("WEIGHTS PATH", "best.pt")
        
        confidence = st.slider("CONFIDENCE THRESHOLD", 0.1, 1.0, 
                            VEHICLE_CONFIG.confidence_threshold, 0.05)
        
        st.divider()
        
        # Processing Settings
        st.markdown("<div class='section-header'>Processing</div>", unsafe_allow_html=True)
        
        frame_skip = st.slider("FRAME SKIP", 1, 10, UI_CONFIG.default_frame_skip)
        rash_threshold = st.slider("RASH SPEED THRESH", 5.0, 50.0, 15.0, 1.0)
        
        st.divider()
        
        # Video Upload
        st.markdown("<div class='section-header'>Video Input</div>", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "UPLOAD TRAFFIC VIDEO",
            type=UI_CONFIG.supported_formats
        )
        
        if uploaded_file:
            file_size_mb = uploaded_file.size / 1024 / 1024
            st.markdown(f"""
            <div style="background: rgba(0, 212, 170, 0.05); border: 1px solid rgba(0, 212, 170, 0.2);
                        border-radius: 8px; padding: 0.75rem; margin: 0.75rem 0;">
                <div style="color: #00D4AA; font-family: 'JetBrains Mono', monospace; font-size: 0.85rem;">
                    ▶ {uploaded_file.name}
                </div>
                <div style="color: #6E7681; font-size: 0.75rem;">
                    {file_size_mb:.2f} MB
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        process_button = st.button("▶ INITIATE ANALYSIS", use_container_width=True)
    
    # ==================== MAIN DASHBOARD ====================
    if uploaded_file is not None:
        input_path = save_uploaded_file(uploaded_file)
        
        # Video Info Panel
        st.markdown("""
        <div class="cyber-panel">
            <div class="panel-title">📡 Video Telemetry</div>
        </div>
        """, unsafe_allow_html=True)
        
        display_video_info_cyber(input_path)
        
        # Main Display Area
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            <div class="video-display">
                <div style="font-family: 'Inter', sans-serif; color: #00FFC8; font-size: 0.7rem; 
                            letter-spacing: 1px; margin-bottom: 0.5rem; text-transform: uppercase;">▶ LIVE FEED PREVIEW</div>
            </div>
            """, unsafe_allow_html=True)
            
            cap = cv2.VideoCapture(input_path)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                st.image(frame_rgb, use_column_width=True)
            cap.release()
        
        with col2:
            st.markdown("""
            <div class="cyber-panel">
                <div class="panel-title">🔬 AI Pipeline</div>
                <div style="font-family: 'JetBrains Mono', monospace; color: #8B949E; 
                            font-size: 0.8rem; line-height: 1.8;">
                    <span style="color: #00FFC8;">[01]</span> Vehicle Detection<br>
                    <span style="color: #00FFC8;">[02]</span> Multi-Object Tracking<br>
                    <span style="color: #00FFC8;">[03]</span> Lane Detection<br>
                    <span style="color: #00FFC8;">[04]</span> Density Analysis<br>
                    <span style="color: #00FFC8;">[05]</span> Signal Control<br>
                    <span style="color: #00FFC8;">[06]</span> Violation Detection<br>
                    <span style="color: #00FFC8;">[07]</span> Report Generation
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Processing
        if process_button:
            st.markdown("""
            <div class="cyber-panel">
                <div class="panel-title">⚡ Processing Sequence</div>
            </div>
            """, unsafe_allow_html=True)
            
            col_status, col_progress = st.columns([1, 4])
            
            with col_status:
                st.markdown("""
                <div style="text-align: center; padding: 1rem 0;">
                    <span class="status-pill">
                        <span class="status-dot"></span>
                        ANALYZING
                    </span>
                </div>
                """, unsafe_allow_html=True)
            
            with col_progress:
                progress_bar = st.progress(0)
                status_text = st.empty()
                preview_frame = st.empty()
                
                # Adaptive Signal Timing panel
                st.markdown("""
                <div class="cyber-panel" style="margin-top: 1rem;">
                    <div class="panel-title">🚦 Adaptive Signal Timing</div>
                </div>
                """, unsafe_allow_html=True)
                
                signal_cols = st.columns(3)
                with signal_cols[0]:
                    vehicle_count_display = st.empty()
                with signal_cols[1]:
                    density_display = st.empty()
                with signal_cols[2]:
                    signal_time_display = st.empty()
            
            output_path = "outputs/urbanflow_output.mp4"
            os.makedirs("outputs", exist_ok=True)
            
            # Track current signal state for UI updates
            current_vehicle_count = 0
            current_density = "LOW"
            current_signal_time = 15
            
            def progress_callback(current, total, frame, density=None, signal_time=None, vehicle_count=None):
                nonlocal current_vehicle_count, current_density, current_signal_time
                
                # Update tracked values if provided
                if vehicle_count is not None:
                    current_vehicle_count = vehicle_count
                if density:
                    current_density = density
                if signal_time:
                    current_signal_time = signal_time
                
                pct = min(1.0, float(current) / total)
                progress_bar.progress(pct)
                status_text.markdown(f"""
                <div style="font-family: 'JetBrains Mono', monospace; color: #00D4AA; 
                            background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                            border-radius: 6px; padding: 0.5rem 1rem; font-size: 0.85rem;">
                    FRAME {current:,} / {total:,} | {pct*100:.1f}%
                </div>
                """, unsafe_allow_html=True)
                
                # Update Adaptive Signal Timing displays
                vehicle_count_display.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Vehicle Count</div>
                    <div class="metric-value" style="color: #FFFFFF;">{current_vehicle_count}</div>
                </div>
                """, unsafe_allow_html=True)
                
                density_color = "#00FF00" if current_density == "LOW" else "#FFA500" if current_density == "MEDIUM" else "#FF0000"
                density_display.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Traffic Density</div>
                    <div class="metric-value" style="color: {density_color};">{current_density}</div>
                </div>
                """, unsafe_allow_html=True)
                
                signal_time_display.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Green Signal Time</div>
                    <div class="metric-value" style="color: #00FFC8;">{current_signal_time} seconds</div>
                </div>
                """, unsafe_allow_html=True)
                
                if current % 10 == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preview_frame.image(frame_rgb, use_column_width=True)
            
            try:
                processor = VideoProcessor(
                    video_path=input_path,
                    output_path=output_path,
                    model_path=model_path,
                    frame_skip=frame_skip,
                    confidence_threshold=confidence
                )
                
                csv_path, video_path = processor.process_video(
                    progress_callback=progress_callback
                )
                
                progress_bar.empty()
                status_text.empty()
                
                st.success("✓ ANALYSIS COMPLETE")
                
                # Results Dashboard
                st.markdown("""
                <div class="cyber-panel">
                    <div class="panel-title">📊 Violation Analytics</div>
                </div>
                """, unsafe_allow_html=True)
                
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    
                    if not df.empty:
                        total_violations = len(df)
                        lane_violations = len(df[df["violation_type"] == "Lane Violation"])
                        rash_violations = len(df[df["violation_type"] == "Rash Driving"])
                        plate_issues = len(df[df["violation_type"] == "Plate Not Visible"])
                        
                        # Gauge Charts
                        col_g1, col_g2, col_g3 = st.columns(3)
                        
                        with col_g1:
                            fig1 = create_gauge_chart(total_violations, max(10, total_violations), "TOTAL VIOLATIONS")
                            st.plotly_chart(fig1, use_container_width=True)
                        
                        with col_g2:
                            density_val = 15  # Example value
                            fig2 = create_gauge_chart(density_val, 40, "TRAFFIC DENSITY")
                            st.plotly_chart(fig2, use_container_width=True)
                        
                        with col_g3:
                            signal_time = 25  # Example value
                            fig3 = create_gauge_chart(signal_time, 40, "SIGNAL TIMER (s)")
                            st.plotly_chart(fig3, use_container_width=True)
                        
                        # Violation Count Cards
                        cols = st.columns(4)
                        violation_data = [
                            ("TOTAL", total_violations, "#FFFFFF"),
                            ("LANE", lane_violations, "#C9D1D9"),
                            ("RASH", rash_violations, "#00FFC8"),
                            ("PLATE", plate_issues, "#8B949E")
                        ]
                        
                        for col, (label, value, color) in zip(cols, violation_data):
                            with col:
                                st.markdown(f"""
                                <div class="metric-card">
                                    <div class="metric-label">{label}</div>
                                    <div class="metric-value" style="color: {color};">{value}</div>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        # Chart
                        st.markdown("<div style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
                        violation_counts = df["violation_type"].value_counts()
                        st.bar_chart(violation_counts, use_container_width=True)
                        
                        # Detailed Log
                        with st.expander("🔍 View Detailed Log"):
                            st.dataframe(df, use_container_width=True)
                    else:
                        st.info("No violations detected")
                
                # Downloads
                st.markdown("""
                <div class="cyber-panel">
                    <div class="panel-title">💾 Download Assets</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Debug: Show file paths
                video_full_path = os.path.abspath(video_path) if video_path else None
                csv_full_path = os.path.abspath(csv_path) if csv_path else None
                video_exists = os.path.exists(video_path) if video_path else False
                csv_exists = os.path.exists(csv_path) if csv_path else False
                
                dl_col1, dl_col2 = st.columns(2)
                
                with dl_col1:
                    if video_exists and video_path:
                        try:
                            with open(video_path, "rb") as f:
                                video_bytes = f.read()
                            st.download_button("📹 PROCESSED VIDEO", 
                                            data=video_bytes, 
                                            file_name="urbanflow_output.mp4", 
                                            mime="video/mp4",
                                            use_container_width=True)
                        except Exception as e:
                            st.error(f"Video read error: {e}")
                    else:
                        st.warning("Video file not available")
                
                with dl_col2:
                    if csv_exists and csv_path:
                        try:
                            with open(csv_path, "rb") as f:
                                csv_bytes = f.read()
                            st.download_button("📊 VIOLATIONS CSV", 
                                            data=csv_bytes,
                                            file_name="violations.csv", 
                                            mime="text/csv",
                                            use_container_width=True)
                        except Exception as e:
                            st.error(f"CSV read error: {e}")
                    else:
                        st.warning("CSV file not available")
                
                # Output Video
                st.markdown("""
                <div class="cyber-panel">
                    <div class="panel-title">🎬 Processed Output</div>
                </div>
                """, unsafe_allow_html=True)
                
                if video_path and os.path.exists(video_path):
                    st.video(video_path)
                else:
                    st.warning("Processed video not available for playback")
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.exception(e)
    
    else:
        # ==================== WELCOME DASHBOARD ====================
        st.markdown("""
        <div class="cyber-panel" style="text-align: center;">
            <div style="font-family: 'Inter', sans-serif; color: #00FFC8; font-size: 1.3rem; 
                        letter-spacing: 1px; margin-bottom: 0.5rem; text-transform: uppercase; font-weight: 600;">WELCOME TO URBANFLOW</div>
            <p style="color: #8B949E; font-size: 0.95rem; max-width: 600px; margin: 0 auto;">
                Upload traffic surveillance footage to initiate AI-powered analysis. 
                Detect vehicles, monitor density, identify violations, and generate reports.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # 4 Steps
        st.markdown("""
        <div class="steps-grid">
            <div class="step-cyber" data-step="1">
                <span class="step-icon-cyber">📤</span>
                <div class="step-title-cyber">UPLOAD</div>
                <div class="step-desc-cyber">Select traffic video file</div>
            </div>
            <div class="step-cyber" data-step="2">
                <span class="step-icon-cyber">⚙️</span>
                <div class="step-title-cyber">CONFIGURE</div>
                <div class="step-desc-cyber">Adjust AI parameters</div>
            </div>
            <div class="step-cyber" data-step="3">
                <span class="step-icon-cyber">▶️</span>
                <div class="step-title-cyber">PROCESS</div>
                <div class="step-desc-cyber">Execute analysis pipeline</div>
            </div>
            <div class="step-cyber" data-step="4">
                <span class="step-icon-cyber">📊</span>
                <div class="step-title-cyber">ANALYZE</div>
                <div class="step-desc-cyber">Review violation reports</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Video Recommendations
        st.markdown("""
        <div class="cyber-panel">
            <div class="panel-title">📹 Recommended Video Types</div>
            <p style="color: #8B949E; font-size: 0.85rem; margin-bottom: 1rem;">
                For optimal analysis, use videos with these characteristics:
            </p>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.75rem;">
                <div class="feature-cyber">
                    <span class="feature-icon-cyber">🛣️</span>
                    <div class="feature-title-cyber">HIGHWAY</div>
                    <div class="feature-desc-cyber">Multi-lane high-speed traffic with clear markings</div>
                </div>
                <div class="feature-cyber">
                    <span class="feature-icon-cyber">🚦</span>
                    <div class="feature-title-cyber">JUNCTION</div>
                    <div class="feature-desc-cyber">Signal-controlled intersections</div>
                </div>
                <div class="feature-cyber">
                    <span class="feature-icon-cyber">🏙️</span>
                    <div class="feature-title-cyber">URBAN</div>
                    <div class="feature-desc-cyber">Mixed traffic: cars, bikes, autos</div>
                </div>
                <div class="feature-cyber">
                    <span class="feature-icon-cyber">🎥</span>
                    <div class="feature-title-cyber">CCTV</div>
                    <div class="feature-desc-cyber">Fixed camera surveillance footage</div>
                </div>
            </div>
            <div style="margin-top: 1.25rem; padding-top: 1rem; border-top: 1px solid rgba(48, 54, 61, 0.4);">
                <div style="font-family: 'Inter', sans-serif; color: #00FFC8; font-size: 0.75rem; 
                            letter-spacing: 0.5px; margin-bottom: 0.5rem; text-transform: uppercase;">SAMPLE SOURCES</div>
                <a href="https://www.youtube.com/results?search_query=indian+traffic+intersection+hd" 
                   target="_blank" style="color: #6E7681; text-decoration: none; font-size: 0.8rem; display: block; margin: 0.25rem 0;">▶ YouTube: Indian Traffic Intersection HD</a>
                <a href="https://www.youtube.com/results?search_query=highway+traffic+cctv+footage" 
                   target="_blank" style="color: #6E7681; text-decoration: none; font-size: 0.8rem; display: block; margin: 0.25rem 0;">▶ YouTube: Highway Traffic CCTV Footage</a>
                <a href="https://www.pexels.com/search/traffic/" 
                   target="_blank" style="color: #6E7681; text-decoration: none; font-size: 0.8rem; display: block; margin: 0.25rem 0;">▶ Pexels: Free Traffic Videos</a>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Features
        st.markdown("""
        <div class="cyber-panel">
            <div class="panel-title">🎯 System Capabilities</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="features-cyber">
            <div class="feature-cyber">
                <span class="feature-icon-cyber">🚗</span>
                <div class="feature-title-cyber">DETECTION</div>
                <div class="feature-desc-cyber">YOLO-based vehicle detection with tracking</div>
            </div>
            <div class="feature-cyber">
                <span class="feature-icon-cyber">📊</span>
                <div class="feature-title-cyber">DENSITY</div>
                <div class="feature-desc-cyber">AI traffic density classification</div>
            </div>
            <div class="feature-cyber">
                <span class="feature-icon-cyber">🚦</span>
                <div class="feature-title-cyber">SIGNALS</div>
                <div class="feature-desc-cyber">Adaptive signal timing control</div>
            </div>
            <div class="feature-cyber">
                <span class="feature-icon-cyber">🛣️</span>
                <div class="feature-title-cyber">LANES</div>
                <div class="feature-desc-cyber">OpenCV lane detection</div>
            </div>
            <div class="feature-cyber">
                <span class="feature-icon-cyber">⚠️</span>
                <div class="feature-title-cyber">VIOLATIONS</div>
                <div class="feature-desc-cyber">Automated violation detection</div>
            </div>
            <div class="feature-cyber">
                <span class="feature-icon-cyber">📹</span>
                <div class="feature-title-cyber">OUTPUT</div>
                <div class="feature-desc-cyber">Annotated video generation</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Tech Stack
        st.markdown("""
        <div class="cyber-panel" style="text-align: center;">
            <div style="font-family: 'Inter', sans-serif; color: #00FFC8; font-size: 0.9rem; 
                        letter-spacing: 1px; margin-bottom: 1rem; text-transform: uppercase;">POWERED BY</div>
            <div style="display: flex; justify-content: center; gap: 0.75rem; flex-wrap: wrap;">
                <span style="background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                            color: #00D4AA; padding: 0.4rem 0.8rem; border-radius: 4px;
                            font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;">YOLO11</span>
                <span style="background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                            color: #00D4AA; padding: 0.4rem 0.8rem; border-radius: 4px;
                            font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;">OPENCV</span>
                <span style="background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                            color: #00D4AA; padding: 0.4rem 0.8rem; border-radius: 4px;
                            font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;">PYTHON</span>
                <span style="background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                            color: #00D4AA; padding: 0.4rem 0.8rem; border-radius: 4px;
                            font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;">STREAMLIT</span>
                <span style="background: rgba(0, 212, 170, 0.1); border: 1px solid rgba(0, 212, 170, 0.3);
                            color: #00D4AA; padding: 0.4rem 0.8rem; border-radius: 4px;
                            font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;">PANDAS</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # ==================== FOOTER ====================
    st.markdown(f"""
    <div class="cyber-footer">
        <div class="footer-cyber-text">
            <span class="footer-highlight">BTech Major Project</span> • UrbanFlow AI • {datetime.now().year} • Chandigarh
        </div>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    ensure_directories()
    main()
