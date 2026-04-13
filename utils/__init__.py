"""
UrbanFlow Utils Package
========================
This package contains utility modules for the UrbanFlow traffic monitoring system.

Modules:
- vehicle_detector: YOLO-based vehicle detection
- lane_detector: OpenCV-based lane detection
- tracker: Centroid-based vehicle tracking
- violation_logger: CSV violation logging system
"""

from .vehicle_detector import VehicleDetector, check_plate_visibility, draw_plate_region
from .lane_detector import LaneDetector, check_lane_violation, draw_violation_marker
from .tracker import VehicleTracker, draw_rash_driving_marker
from .violation_logger import ViolationLogger, create_violation_logger, ViolationRecord

__all__ = [
    # Vehicle detection
    "VehicleDetector",
    "check_plate_visibility",
    "draw_plate_region",
    
    # Lane detection
    "LaneDetector",
    "check_lane_violation",
    "draw_violation_marker",
    
    # Tracking
    "VehicleTracker",
    "draw_rash_driving_marker",
    
    # Violation logging
    "ViolationLogger",
    "create_violation_logger",
    "ViolationRecord",
]

__version__ = "1.0.0"
__author__ = "UrbanFlow Team"
