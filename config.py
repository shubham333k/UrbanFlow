"""
UrbanFlow Configuration Module
==============================
This module contains all configuration parameters for the UrbanFlow system.
All thresholds, paths, and display settings can be modified here.

Author: UrbanFlow Team
Version: 1.0.0
Date: 2024
"""

import os
from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class VehicleConfig:
    """
    Configuration for vehicle detection and classification.
    
    Attributes:
        classes_to_detect: List of vehicle classes to detect
        confidence_threshold: Minimum confidence for detection (0.0 - 1.0)
        model_path: Path to YOLO model weights
    """
    classes_to_detect: List[str] = None
    confidence_threshold: float = 0.45
    model_path: str = "yolo11n.pt"  # Default nano model for CPU optimization
    
    def __post_init__(self):
        if self.classes_to_detect is None:
            # Default vehicle classes as per project requirements
            self.classes_to_detect = ["car", "bus", "truck", "motorcycle"]


@dataclass
class TrafficDensityConfig:
    """
    Configuration for traffic density estimation and adaptive signal timing.
    
    Rules:
        - LOW: < 5 vehicles → 15 seconds green
        - MEDIUM: 5-25 vehicles → 30 seconds green
        - HIGH: > 25 vehicles → 45 seconds green
    """
    # Density thresholds
    low_threshold: int = 5
    medium_threshold: int = 25
    
    # Signal timing in seconds (as per requirements)
    low_green_time: int = 15
    medium_green_time: int = 30
    high_green_time: int = 45
    
    # Signal colors (BGR format for OpenCV)
    red_color: Tuple[int, int, int] = (0, 0, 255)
    yellow_color: Tuple[int, int, int] = (0, 255, 255)
    green_color: Tuple[int, int, int] = (0, 255, 0)


@dataclass
class LaneDetectionConfig:
    """
    Configuration for lane detection using OpenCV.
    
    Uses Canny Edge Detection + Hough Transform for lane line detection.
    """
    # Canny Edge Detection parameters
    canny_low_threshold: int = 50
    canny_high_threshold: int = 150
    
    # Region of Interest (ROI) - bottom portion of frame for lane detection
    # Format: (top-left, top-right, bottom-right, bottom-left) as ratios
    roi_vertices_ratio: List[Tuple[float, float]] = None
    
    # Hough Transform parameters
    hough_rho: float = 2
    hough_theta: float = 0.01745  # 1 degree in radians
    hough_threshold: int = 100
    hough_min_line_length: int = 40
    hough_max_line_gap: int = 20
    
    def __post_init__(self):
        if self.roi_vertices_ratio is None:
            # Default trapezoid ROI covering bottom-center of frame
            self.roi_vertices_ratio = [
                (0.1, 0.6),   # Top-left
                (0.9, 0.6),   # Top-right
                (1.0, 1.0),   # Bottom-right
                (0.0, 1.0),   # Bottom-left
            ]


@dataclass
class ViolationConfig:
    """
    Configuration for violation detection parameters.
    
    Includes thresholds for:
    - Rash driving detection (speed based on centroid movement)
    - Lane violation detection (virtual boundary crossing)
    - Number plate visibility detection
    """
    # Rash driving detection
    # Speed threshold in pixels per frame (adjust based on video resolution)
    rash_speed_threshold: float = 15.0
    rash_frames_threshold: int = 3  # Consecutive frames to confirm rash driving
    
    # Lane violation
    # Virtual lane boundaries (will be set dynamically based on frame size)
    lane_boundary_x_ratio: float = 0.5  # Center line for two-way roads
    
    # Number plate detection
    # Plate region is lower 30% of bounding box (as per requirements)
    plate_region_ratio: float = 0.30
    # Brightness threshold for plate visibility (0-255)
    plate_brightness_threshold: int = 50
    
    # Display settings for violations
    violation_color: Tuple[int, int, int] = (0, 0, 255)  # Red in BGR
    warning_color: Tuple[int, int, int] = (0, 165, 255)  # Orange in BGR


@dataclass
class TrackingConfig:
    """
    Configuration for vehicle tracking across frames.
    
    Uses centroid-based tracking for speed calculation and violation detection.
    """
    # Maximum distance for matching centroids between frames (pixels)
    max_tracking_distance: int = 50
    
    # Maximum frames to keep a track without detection
    max_disappeared: int = 5
    
    # Smoothing factor for speed calculation (moving average)
    speed_smoothing_frames: int = 5


@dataclass
class OutputConfig:
    """
    Configuration for output video and logging.
    """
    # Output video settings
    output_video_name: str = "urbanflow_output.mp4"
    output_fps: int = 30
    output_codec: str = "mp4v"
    
    # Violation logging
    violations_csv_name: str = "violations.csv"
    log_directory: str = "logs"
    
    # Display settings
    font_scale: float = 0.6
    font_thickness: int = 2
    box_thickness: int = 2
    
    # Colors for different vehicle classes (BGR format)
    class_colors: dict = None
    
    def __post_init__(self):
        if self.class_colors is None:
            self.class_colors = {
                "car": (0, 255, 0),        # Green
                "bus": (255, 0, 0),        # Blue
                "truck": (0, 0, 255),      # Red
                "motorcycle": (255, 255, 0),  # Cyan
                "default": (128, 128, 128) # Gray
            }


@dataclass
class UIConfig:
    """
    Configuration for Streamlit UI.
    """
    app_title: str = "🚦 UrbanFlow: AI Traffic Monitoring System"
    app_icon: str = "🚦"
    page_layout: str = "wide"
    
    # Processing options
    default_frame_skip: int = 2  # Process every Nth frame for CPU optimization
    max_frame_skip: int = 10
    
    # Video upload settings
    max_upload_size_mb: int = 500
    supported_formats: List[str] = None
    
    def __post_init__(self):
        if self.supported_formats is None:
            self.supported_formats = ["mp4", "avi", "mov", "mkv", "webm"]


# =============================================================================
# Global Configuration Instances
# =============================================================================

# Create configuration instances
VEHICLE_CONFIG = VehicleConfig()
DENSITY_CONFIG = TrafficDensityConfig()
LANE_CONFIG = LaneDetectionConfig()
VIOLATION_CONFIG = ViolationConfig()
TRACKING_CONFIG = TrackingConfig()
OUTPUT_CONFIG = OutputConfig()
UI_CONFIG = UIConfig()


def get_signal_timing(vehicle_count: int) -> int:
    """
    Get green signal timing based on traffic density.
    
    Args:
        vehicle_count: Number of vehicles detected in frame
        
    Returns:
        Green signal duration in seconds
    """
    if vehicle_count < DENSITY_CONFIG.low_threshold:
        return DENSITY_CONFIG.low_green_time
    elif vehicle_count <= DENSITY_CONFIG.medium_threshold:
        return DENSITY_CONFIG.medium_green_time
    else:
        return DENSITY_CONFIG.high_green_time


def get_density_label(vehicle_count: int) -> str:
    """
    Get traffic density label based on vehicle count.
    
    Args:
        vehicle_count: Number of vehicles detected in frame
        
    Returns:
        Density label: "LOW", "MEDIUM", or "HIGH"
    """
    if vehicle_count < DENSITY_CONFIG.low_threshold:
        return "LOW"
    elif vehicle_count <= DENSITY_CONFIG.medium_threshold:
        return "MEDIUM"
    else:
        return "HIGH"


def ensure_directories():
    """
    Create necessary directories for the application.
    """
    directories = [
        OUTPUT_CONFIG.log_directory,
        "models",
        "uploads",
        "outputs"
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


# Call this at startup
ensure_directories()
