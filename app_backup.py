"""
UrbanFlow: AI-Based Intelligent Traffic Monitoring and Adaptive Signal System
===============================================================================
Main Streamlit Application

This is the main entry point for the UrbanFlow system with a beautiful,
interactive web interface for:
- Uploading traffic videos
- Processing with AI models
- Viewing real-time results
- Downloading processed videos and violation logs

Run with: streamlit run app.py

Author: UrbanFlow Team
Version: 1.0.0
"""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Import UrbanFlow modules
from config import (
    VEHICLE_CONFIG, DENSITY_CONFIG, UI_CONFIG,
    ensure_directories, get_signal_timing, get_density_label
)
from processor import VideoProcessor, process_video_file

# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title=UI_CONFIG.app_title,
    page_icon=UI_CONFIG.app_icon,
    layout=UI_CONFIG.page_layout,
    initial_sidebar_state="expanded"
)

# =============================================================================
# Hyper-Realistic Modern UI Styling
# =============================================================================

st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Animated Gradient Background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        background-attachment: fixed;
    }
    
    /* Glassmorphism Header */
    .main-header {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00f5ff 0%, #00d4ff 50%, #0099ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.5);
        animation: glow 3s ease-in-out infinite alternate;
    }
    
    @keyframes glow {
        from { filter: drop-shadow(0 0 20px rgba(0, 212, 255, 0.6)); }
        to { filter: drop-shadow(0 0 40px rgba(0, 212, 255, 0.9)); }
    }
    
    .sub-header {
        font-size: 1.3rem;
        color: #a0a0a0;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
        letter-spacing: 2px;
    }
    
    /* Glass Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(0, 212, 255, 0.3);
        transform: translateY(-2px);
        box-shadow: 0 12px 40px 0 rgba(0, 212, 255, 0.15);
    }
    
    /* Neon Accent Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00f5ff 0%, #0099ff 100%) !important;
        color: #000 !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2rem !important;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.4) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.02);
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.6) !important;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #ffffff;
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #00f5ff !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-size: 1rem;
    }
    
    /* Slider Styling */
    .stSlider > div > div {
        background: linear-gradient(90deg, #00f5ff, #0099ff) !important;
    }
    
    /* Select Box Styling */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 10px !important;
        color: white !important;
    }
    
    /* File Uploader */
    .stFileUploader > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 2px dashed rgba(0, 212, 255, 0.3) !important;
        border-radius: 15px !important;
        padding: 2rem !important;
    }
    
    .stFileUploader > div > div:hover {
        border-color: #00f5ff !important;
        background: rgba(0, 212, 255, 0.05) !important;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #00f5ff, #0099ff) !important;
        border-radius: 10px;
        box-shadow: 0 0 10px rgba(0, 212, 255, 0.5);
    }
    
    /* Metric Cards */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 1rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    
    [data-testid="stMetric"] label {
        color: #a0a0a0 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    [data-testid="stMetric"] div {
        color: #00f5ff !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    
    /* Dataframe Styling */
    .stDataFrame {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Info Box */
    .info-box {
        background: rgba(0, 212, 255, 0.1);
        border-left: 4px solid #00f5ff;
        border-radius: 0 10px 10px 0;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(5px);
    }
    
    /* Success/Error Messages */
    .stSuccess {
        background: rgba(0, 255, 100, 0.1) !important;
        border: 1px solid rgba(0, 255, 100, 0.3) !important;
        border-radius: 10px !important;
        color: #00ff64 !important;
    }
    
    .stError {
        background: rgba(255, 75, 75, 0.1) !important;
        border: 1px solid rgba(255, 75, 75, 0.3) !important;
        border-radius: 10px !important;
    }
    
    /* Info Message */
    .stInfo {
        background: rgba(0, 212, 255, 0.1) !important;
        border: 1px solid rgba(0, 212, 255, 0.3) !important;
        border-radius: 10px !important;
        color: #00f5ff !important;
    }
    
    /* Section Headers */
    h2 {
        color: #ffffff !important;
        font-weight: 600 !important;
        border-bottom: 2px solid rgba(0, 212, 255, 0.3);
        padding-bottom: 0.5rem;
        margin-top: 2rem !important;
    }
    
    h3 {
        color: #00d4ff !important;
        font-weight: 500 !important;
    }
    
    /* Animated Loading */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    .processing-status {
        animation: pulse 2s ease-in-out infinite;
        color: #00f5ff;
        font-weight: 500;
    }
    
    /* Feature Cards */
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1.5rem;
        margin-top: 2rem;
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        background: rgba(0, 212, 255, 0.05);
        border-color: rgba(0, 212, 255, 0.3);
        transform: translateY(-5px);
    }
    
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    
    .feature-title {
        color: #00f5ff;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .feature-desc {
        color: #a0a0a0;
        font-size: 0.9rem;
    }
    
    /* Violation Colors */
    .violation-high {
        color: #ff4b4b !important;
        text-shadow: 0 0 10px rgba(255, 75, 75, 0.5);
    }
    
    .violation-medium {
        color: #ffa500 !important;
        text-shadow: 0 0 10px rgba(255, 165, 0, 0.5);
    }
    
    .violation-low {
        color: #00ff64 !important;
        text-shadow: 0 0 10px rgba(0, 255, 100, 0.5);
    }
    
    /* Video Container */
    .video-container {
        border-radius: 20px;
        overflow: hidden;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0, 212, 255, 0.5), transparent);
        margin: 2rem 0;
    }
    
    /* Expander */
    .streamlit-expander {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 15px !important;
    }
    
    /* Chart Container */
    .element-container [data-testid="stBarChart"] {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 1rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# Utility Functions
# =============================================================================

def save_uploaded_file(uploaded_file, save_dir="uploads"):
    """
    Save uploaded file to disk.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        save_dir: Directory to save file
        
    Returns:
        Path to saved file
    """
    os.makedirs(save_dir, exist_ok=True)
    
    file_path = os.path.join(save_dir, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path


def display_video_info(video_path):
    """
    Display video metadata in the UI.
    
    Args:
        video_path: Path to video file
    """
    cap = cv2.VideoCapture(video_path)
    
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Resolution", f"{width}x{height}")
        with col2:
            st.metric("FPS", f"{fps}")
        with col3:
            st.metric("Duration", f"{duration:.1f}s")
        with col4:
            st.metric("Frames", f"{total_frames}")
        
        cap.release()


def get_density_color(density):
    """Get color for density display."""
    if density == "LOW":
        return "violation-low"
    elif density == "MEDIUM":
        return "violation-medium"
    else:
        return "violation-high"


# =============================================================================
# Main Application
# =============================================================================

def main():
    """Main application function."""
    
    # Header
    st.markdown('<div class="main-header">🚦 UrbanFlow</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">AI-Based Intelligent Traffic Monitoring and Adaptive Signal System</div>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("Model Settings")
        
        # Model selection
        model_options = {
            "YOLO11 Nano (Default - Fast)": "yolo11n.pt",
            "YOLO11 Small (Balanced)": "yolo11s.pt",
            "YOLOv8 Nano": "yolov8n.pt",
            "Custom Trained Model": "custom"
        }
        
        selected_model = st.selectbox(
            "Select YOLO Model",
            list(model_options.keys()),
            index=0
        )
        
        model_path = model_options[selected_model]
        
        if model_path == "custom":
            custom_model_path = st.text_input(
                "Path to custom model (.pt file)",
                value="best.pt",
                help="Enter the path to your trained model weights"
            )
            model_path = custom_model_path if custom_model_path else "yolo11n.pt"
        
        # Confidence threshold
        confidence = st.slider(
            "Detection Confidence Threshold",
            min_value=0.1,
            max_value=1.0,
            value=VEHICLE_CONFIG.confidence_threshold,
            step=0.05,
            help="Minimum confidence score for vehicle detection"
        )
        
        st.divider()
        
        st.subheader("Processing Settings")
        
        # Frame skip for CPU optimization
        frame_skip = st.slider(
            "Frame Skip (CPU Optimization)",
            min_value=1,
            max_value=UI_CONFIG.max_frame_skip,
            value=UI_CONFIG.default_frame_skip,
            step=1,
            help="Process every Nth frame. Higher = faster but less smooth"
        )
        
        # Rash driving threshold
        rash_threshold = st.slider(
            "Rash Driving Speed Threshold (px/frame)",
            min_value=5.0,
            max_value=50.0,
            value=15.0,
            step=1.0,
            help="Speed threshold for rash driving detection"
        )
        
        st.divider()
        
        st.subheader("📤 Upload Video")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload Traffic Video (MP4, AVI, MOV)",
            type=UI_CONFIG.supported_formats,
            help="Upload a pre-recorded traffic video for analysis"
        )
        
        # Processing button
        process_button = st.button(
            "🚀 Start Processing",
            type="primary",
            use_container_width=True
        )
    
    # Main content area
    if uploaded_file is not None:
        # Save uploaded file
        input_path = save_uploaded_file(uploaded_file)
        
        st.subheader("📹 Input Video Information")
        display_video_info(input_path)
        
        # Show preview of first frame
        col1, col2 = st.columns([2, 1])
        
        with col1:
            cap = cv2.VideoCapture(input_path)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                st.image(frame_rgb, caption="First Frame Preview", use_column_width=True)
            cap.release()
        
        with col2:
            st.markdown("""
            **Processing Steps:**
            1. Vehicle Detection (YOLO)
            2. Vehicle Tracking
            3. Lane Detection
            4. Traffic Density Analysis
            5. Adaptive Signal Control
            6. Violation Detection
            7. Generate Output Video
            """)
        
        # Processing
        if process_button:
            st.divider()
            st.subheader("🔄 Processing Video")
            
            # Progress containers
            progress_bar = st.progress(0)
            status_text = st.empty()
            preview_frame = st.empty()
            
            # Statistics containers
            stats_container = st.container()
            
            # Output paths
            output_path = "outputs/urbanflow_output.mp4"
            os.makedirs("outputs", exist_ok=True)
            
            # Callback for progress updates
            def progress_callback(current, total, frame):
                pct = min(1.0, float(current) / total)
                progress_bar.progress(pct)
                status_text.text(f"Processing Frame {current} of {total} ({pct*100:.1f}%)")
                
                # Update preview every 10 frames
                if current % 10 == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preview_frame.image(frame_rgb, caption="Live Processing Preview", use_column_width=True)
            
            try:
                # Initialize processor
                processor = VideoProcessor(
                    video_path=input_path,
                    output_path=output_path,
                    model_path=model_path,
                    frame_skip=frame_skip,
                    confidence_threshold=confidence
                )
                
                # Process video
                status_text.text("Initializing processor...")
                
                csv_path, video_path = processor.process_video(
                    progress_callback=progress_callback
                )
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
                # Success message
                st.success("✅ Video processing completed successfully!")
                
                # Results section
                st.divider()
                st.subheader("📊 Processing Results")
                
                # Load and display violations
                if os.path.exists(csv_path):
                    df = pd.read_csv(csv_path)
                    
                    if not df.empty:
                        # Violation summary
                        col1, col2, col3, col4 = st.columns(4)
                        
                        total_violations = len(df)
                        lane_violations = len(df[df["violation_type"] == "Lane Violation"])
                        rash_violations = len(df[df["violation_type"] == "Rash Driving"])
                        plate_issues = len(df[df["violation_type"] == "Plate Not Visible"])
                        
                        with col1:
                            st.metric("Total Violations", total_violations)
                        with col2:
                            st.metric("Lane Violations", lane_violations)
                        with col3:
                            st.metric("Rash Driving", rash_violations)
                        with col4:
                            st.metric("Plate Issues", plate_issues)
                        
                        # Violation breakdown chart
                        violation_counts = df["violation_type"].value_counts()
                        st.bar_chart(violation_counts)
                        
                        # Display violation table
                        with st.expander("View Detailed Violation Log"):
                            st.dataframe(df, use_container_width=True)
                    else:
                        st.info("No violations detected in this video.")
                
                # Download section
                st.divider()
                st.subheader("📥 Download Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if os.path.exists(video_path):
                        with open(video_path, "rb") as f:
                            st.download_button(
                                label="📹 Download Processed Video",
                                data=f,
                                file_name="urbanflow_output.mp4",
                                mime="video/mp4",
                                use_container_width=True
                            )
                
                with col2:
                    if os.path.exists(csv_path):
                        with open(csv_path, "rb") as f:
                            st.download_button(
                                label="📄 Download Violations CSV",
                                data=f,
                                file_name="violations.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                
                # Display output video
                st.divider()
                st.subheader("🎬 Output Video")
                
                if os.path.exists(video_path):
                    st.video(video_path)
                
            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
                st.exception(e)
    
    else:
        # Welcome/Instructions when no file uploaded - Modern Glass Card Design
        st.markdown("""
        <div class="glass-card" style="text-align: center; padding: 3rem;">
            <h1 style="color: #00f5ff; font-size: 2.5rem; margin-bottom: 1rem;">👋 Welcome to UrbanFlow</h1>
            <p style="color: #a0a0a0; font-size: 1.1rem; margin-bottom: 2rem;">
                Next-Gen AI Traffic Monitoring System with Real-time Violation Detection
            </p>
            <div style="display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; margin-top: 2rem;">
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📹</div>
                    <div style="color: #fff; font-weight: 500;">Upload Video</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">⚙️</div>
                    <div style="color: #fff; font-weight: 500;">Configure</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🚀</div>
                    <div style="color: #fff; font-weight: 500;">Process</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📊</div>
                    <div style="color: #fff; font-weight: 500;">Analyze</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Recommended Video Types - Info Box
        st.markdown("""
        <div class="info-box" style="margin-top: 2rem;">
            <h3 style="color: #00f5ff; margin-bottom: 1rem;">📋 Recommended Video Specifications</h3>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; color: #d0d0d0;">
                <div>✓ <strong>Format:</strong> MP4 (H.264 codec)</div>
                <div>✓ <strong>Resolution:</strong> 720p or higher</div>
                <div>✓ <strong>Angle:</strong> Fixed camera, eye-level/elevated</div>
                <div>✓ <strong>Stability:</strong> Minimal shake (tripod preferred)</div>
                <div>✓ <strong>Lighting:</strong> Daytime, well-lit conditions</div>
                <div>✓ <strong>Duration:</strong> 30 seconds to 5 minutes</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature showcase - Grid Layout
        st.markdown("""
        <h2 style="text-align: center; margin: 3rem 0 2rem 0;">🎯 UrbanFlow Features</h2>
        <div class="feature-grid">
            <div class="feature-card">
                <div class="feature-icon">🚗</div>
                <div class="feature-title">Vehicle Detection</div>
                <div class="feature-desc">YOLO-based AI detection for cars, buses, trucks, motorcycles with confidence scoring</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <div class="feature-title">Traffic Density</div>
                <div class="feature-desc">Real-time density estimation: LOW/MEDIUM/HIGH with adaptive signal timing</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">🚦</div>
                <div class="feature-title">Adaptive Signal</div>
                <div class="feature-desc">Dynamic green light timing: 10s/25s/40s based on traffic density</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">🛣️</div>
                <div class="feature-title">Lane Detection</div>
                <div class="feature-desc">OpenCV Canny edge + Hough transform for precise lane line detection</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">⚠️</div>
                <div class="feature-title">Violation Detection</div>
                <div class="feature-desc">Lane violations, rash driving, plate visibility - all auto-logged to CSV</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">🎥</div>
                <div class="feature-title">Output Video</div>
                <div class="feature-desc">Fully annotated output with overlays, bounding boxes, and violation markers</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Tech Stack
        st.markdown("""
        <div class="glass-card" style="margin-top: 3rem; text-align: center;">
            <h3 style="color: #00f5ff; margin-bottom: 1.5rem;">🛠️ Powered By</h3>
            <div style="display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; align-items: center;">
                <div style="background: rgba(255,255,255,0.1); padding: 0.5rem 1rem; border-radius: 20px; color: #fff;">YOLO11</div>
                <div style="background: rgba(255,255,255,0.1); padding: 0.5rem 1rem; border-radius: 20px; color: #fff;">OpenCV</div>
                <div style="background: rgba(255,255,255,0.1); padding: 0.5rem 1rem; border-radius: 20px; color: #fff;">Streamlit</div>
                <div style="background: rgba(255,255,255,0.1); padding: 0.5rem 1rem; border-radius: 20px; color: #fff;">Pandas</div>
                <div style="background: rgba(255,255,255,0.1); padding: 0.5rem 1rem; border-radius: 20px; color: #fff;">NumPy</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    # Ensure directories exist
    ensure_directories()
    
    # Run main application
    main()

