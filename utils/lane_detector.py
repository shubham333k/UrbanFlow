"""
UrbanFlow Lane Detection Module
===============================
This module implements improved lane detection for Indian roads:
- White color filtering using HSV color space
- Canny Edge Detection
- Probabilistic Hough Transform for dashed line detection
- ROI masking on lower 60% of frame
- Angle filtering for near-vertical lanes
- Lane line averaging for stability

Features:
- Detect white lane markings on Indian roads
- Draw clean white lane lines
- Support virtual lane boundaries for violation detection

Author: UrbanFlow Team
Version: 2.0.0
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2


class LaneDetector:
    """
    Improved Lane Detector for Indian roads using white color filtering.
    
    Pipeline:
    1. White color filtering using HSV
    2. Gaussian blur for noise reduction
    3. Canny edge detection
    4. ROI masking (lower 60% of frame)
    5. Probabilistic Hough Line Transform
    6. Angle filtering for near-vertical lanes
    7. Line averaging and extrapolation
    
    Attributes:
        canny_low: Lower threshold for Canny edge detection
        canny_high: Upper threshold for Canny edge detection
        roi_vertices: Region of interest vertices
        hough_params: Parameters for Hough Transform
    """
    
    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        hough_rho: float = 2,
        hough_theta: float = np.pi / 180,  # 1 degree in radians
        hough_threshold: int = 50,
        hough_min_line_length: int = 30,
        hough_max_line_gap: int = 50  # Increased for dashed lines
    ):
        """
        Initialize the Lane Detector.
        
        Args:
            canny_low: Lower threshold for Canny edge detector
            canny_high: Upper threshold for Canny edge detector
            hough_rho: Distance resolution of the accumulator in pixels
            hough_theta: Angle resolution of the accumulator in radians
            hough_threshold: Accumulator threshold (minimum votes)
            hough_min_line_length: Minimum line length in pixels
            hough_max_line_gap: Maximum allowed gap between line segments (for dashed lines)
        """
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_rho = hough_rho
        self.hough_theta = hough_theta
        self.hough_threshold = hough_threshold
        self.hough_min_line_length = hough_min_line_length
        self.hough_max_line_gap = hough_max_line_gap
        
        # ROI vertices (will be calculated based on frame dimensions)
        self.roi_vertices = None
        
        # Cached lane lines for smoothing
        self.left_lane_cache = None
        self.right_lane_cache = None
        self.cache_weight = 0.8  # Weight for averaging with cache
        
        # White color range in HSV
        self.lower_white = np.array([0, 0, 200])  # Low saturation, high value
        self.upper_white = np.array([180, 30, 255])
        
        # Store detected lane boundaries for violation detection
        self.left_lane_x = None
        self.right_lane_x = None
    
    def set_roi_vertices(self, frame_height: int, frame_width: int) -> None:
        """
        Set the Region of Interest vertices based on frame dimensions.
        
        Creates a polygon covering the bottom 60% of the frame
        where road lanes are typically visible.
        
        Args:
            frame_height: Height of the video frame
            frame_width: Width of the video frame
        """
        # Define trapezoid ROI on lower 60% of frame
        # Top width is 90% of frame, bottom is full width
        top_y = int(frame_height * 0.4)  # Start at 40% from top (60% from bottom)
        top_left = (int(frame_width * 0.05), top_y)
        top_right = (int(frame_width * 0.95), top_y)
        bottom_right = (frame_width, frame_height)
        bottom_left = (0, frame_height)
        
        self.roi_vertices = np.array([
            top_left,
            top_right,
            bottom_right,
            bottom_left
        ], dtype=np.int32)
    
    def _filter_white_color(self, frame: np.ndarray) -> np.ndarray:
        """
        Filter white lane markings using HSV color space.
        
        Args:
            frame: Input video frame (BGR format)
            
        Returns:
            Binary mask of white regions
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for white color
        white_mask = cv2.inRange(hsv, self.lower_white, self.upper_white)
        
        # Apply morphological operations to clean up
        kernel = np.ones((3, 3), np.uint8)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
        
        return white_mask

    def detect_lanes(self, frame: np.ndarray) -> Tuple[np.ndarray, List, Tuple[int, int]]:
        """
        Detect lane lines in the frame using white color filtering.
        
        Args:
            frame: Input video frame (BGR format)
            
        Returns:
            Tuple of:
            - Lane overlay image (blank image with lines drawn)
            - List of detected line coordinates [(x1, y1, x2, y2), ...]
            - Tuple of (left_lane_x, right_lane_x) for violation detection
        """
        height, width = frame.shape[:2]
        
        # Set ROI if not already set
        if self.roi_vertices is None:
            self.set_roi_vertices(height, width)
        
        # Step 1: White color filtering
        white_mask = self._filter_white_color(frame)
        
        # Step 2: Apply ROI mask to white regions
        roi_mask = np.zeros_like(white_mask)
        cv2.fillPoly(roi_mask, [self.roi_vertices], 255)
        roi_white = cv2.bitwise_and(white_mask, roi_mask)
        
        # Step 3: Gaussian Blur for noise reduction
        blur = cv2.GaussianBlur(roi_white, (5, 5), 0)
        
        # Step 4: Canny Edge Detection
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)
        
        # Step 5: Probabilistic Hough Line Transform
        lines = cv2.HoughLinesP(
            edges,
            self.hough_rho,
            self.hough_theta,
            self.hough_threshold,
            minLineLength=self.hough_min_line_length,
            maxLineGap=self.hough_max_line_gap
        )
        
        # OpenCV 4.x returns shape (N, 1, 4); OpenCV 5.x returns (N, 4).
        # Normalize so downstream code works with both.
        if lines is not None:
            lines = np.asarray(lines).reshape(-1, 1, 4)
        
        # Step 6: Process and average lane lines
        lane_overlay = np.zeros_like(frame)
        line_coords = []
        
        # Default lane boundaries (will be updated if lanes detected)
        left_boundary = int(width * 0.35)
        right_boundary = int(width * 0.65)
        
        if lines is not None and len(lines) > 0:
            # Separate left and right lanes based on slope and position
            left_lines, right_lines = self._separate_lanes(lines, width)
            
            # Average and extrapolate lane lines
            left_lane = self._average_and_extrapolate(left_lines, height)
            right_lane = self._average_and_extrapolate(right_lines, height)
            
            # Cache smoothing
            left_lane = self._smooth_with_cache(left_lane, "left")
            right_lane = self._smooth_with_cache(right_lane, "right")
            
            # Draw lanes on overlay (bright white, thickness 6)
            if left_lane is not None:
                x1, y1, x2, y2 = left_lane
                cv2.line(lane_overlay, (x1, y1), (x2, y2), (255, 255, 255), 6)
                line_coords.append((x1, y1, x2, y2))
                # Update boundary at bottom of frame
                left_boundary = x1
                self.left_lane_x = x1
            
            if right_lane is not None:
                x1, y1, x2, y2 = right_lane
                cv2.line(lane_overlay, (x1, y1), (x2, y2), (255, 255, 255), 6)
                line_coords.append((x1, y1, x2, y2))
                # Update boundary at bottom of frame
                right_boundary = x1
                self.right_lane_x = x1
        
        # Store lane boundaries for violation detection
        if self.left_lane_x is None:
            self.left_lane_x = left_boundary
        if self.right_lane_x is None:
            self.right_lane_x = right_boundary
            
        return lane_overlay, line_coords, (self.left_lane_x, self.right_lane_x)

    def _apply_roi_mask(self, edges: np.ndarray) -> np.ndarray:
        """
        Apply Region of Interest mask to edge image.
        
        Args:
            edges: Canny edge detection output
            
        Returns:
            Masked edge image
        """
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, [self.roi_vertices], 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        return masked_edges

    def _separate_lanes(self, lines: np.ndarray, frame_width: int) -> Tuple[List, List]:
        """
        Separate lines into left and right lanes based on slope and position.
        
        Left lane: negative slope, in left half of frame
        Right lane: positive slope, in right half of frame
        
        Args:
            lines: Array of detected lines from Hough Transform
            frame_width: Width of the frame for position filtering
            
        Returns:
            Tuple of (left_lines, right_lines)
        """
        left_lines = []
        right_lines = []
        
        center_x = frame_width // 2
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Avoid division by zero
            if x2 - x1 == 0:
                continue
            
            # Calculate slope
            slope = (y2 - y1) / (x2 - x1)
            
            # Calculate midpoint of line
            mid_x = (x1 + x2) / 2
            
            # Filter by angle (near-vertical lanes: slope > 0.5 or slope < -0.5)
            # and slope < 3.0 (not too steep)
            if abs(slope) < 0.4 or abs(slope) > 3.0:
                continue
            
            # Separate left (negative slope, left of center) and right (positive slope, right of center)
            if slope < 0 and mid_x < center_x:
                left_lines.append((x1, y1, x2, y2, slope))
            elif slope > 0 and mid_x > center_x:
                right_lines.append((x1, y1, x2, y2, slope))
        
        return left_lines, right_lines

    def _average_and_extrapolate(
        self,
        lines: List,
        frame_height: int
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Average multiple lane lines and extrapolate to frame boundaries.
        
        Args:
            lines: List of line tuples (x1, y1, x2, y2, slope)
            frame_height: Height of the video frame
            
        Returns:
            Averaged and extrapolated line as (x1, y1, x2, y2), or None
        """
        if not lines:
            return None
        
        # Calculate average slope and intercept
        slopes = [line[4] for line in lines]
        avg_slope = np.mean(slopes)
        
        # Calculate average intercept
        intercepts = []
        for x1, y1, x2, y2, slope in lines:
            # y = mx + b => b = y - mx
            intercept = y1 - slope * x1
            intercepts.append(intercept)
        
        avg_intercept = np.mean(intercepts)
        
        # Extrapolate line from bottom of frame to ROI top
        y1 = frame_height
        y2 = int(frame_height * 0.4)  # ROI top (60% from bottom)
        
        x1 = int((y1 - avg_intercept) / avg_slope)
        x2 = int((y2 - avg_intercept) / avg_slope)
        
        return (x1, y1, x2, y2)

    def _smooth_with_cache(
        self,
        lane: Optional[Tuple[int, int, int, int]],
        side: str
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Smooth lane detection using cached values.
        
        Args:
            lane: Current detected lane
            side: "left" or "right"
            
        Returns:
            Smoothed lane coordinates
        """
        cache_attr = f"{side}_lane_cache"
        cached = getattr(self, cache_attr)
        
        if lane is None:
            return cached
        
        if cached is None:
            setattr(self, cache_attr, lane)
            return lane
        
        # Weighted average with cache
        smoothed = tuple(
            int(self.cache_weight * c + (1 - self.cache_weight) * n)
            for c, n in zip(cached, lane)
        )
        
        setattr(self, cache_attr, smoothed)
        return smoothed

    def draw_lanes(
        self,
        frame: np.ndarray,
        lane_overlay: np.ndarray,
        alpha: float = 0.8
    ) -> np.ndarray:
        """
        Blend lane overlay with the original frame.
        
        Args:
            frame: Original video frame
            lane_overlay: Lane overlay image
            alpha: Opacity of lane overlay (0.0 - 1.0)
            
        Returns:
            Frame with lanes drawn
        """
        return cv2.addWeighted(frame, 1.0, lane_overlay, alpha, 0)

    def get_lane_boundaries(self, frame_width: int) -> Tuple[int, int]:
        """
        Get detected lane boundaries for violation detection.
        
        Args:
            frame_width: Width of the video frame
            
        Returns:
            Tuple of (left_boundary, right_boundary) in pixels
        """
        # Use detected lanes if available, otherwise use defaults
        if self.left_lane_x is None:
            left_boundary = int(frame_width * 0.35)
        else:
            left_boundary = self.left_lane_x
            
        if self.right_lane_x is None:
            right_boundary = int(frame_width * 0.65)
        else:
            right_boundary = self.right_lane_x
        
        return left_boundary, right_boundary

    def draw_lane_boundaries(
        self,
        frame: np.ndarray,
        left_boundary: int,
        right_boundary: int
    ) -> np.ndarray:
        """
        Draw virtual lane boundaries on the frame.
        
        Args:
            frame: Video frame
            left_boundary: X-coordinate of left boundary
            right_boundary: X-coordinate of right boundary
            
        Returns:
            Frame with boundaries drawn
        """
        height = frame.shape[0]
        
        # Draw dashed lines for boundaries (yellow color)
        color = (0, 255, 255)  # Yellow for virtual boundaries
        dash_length = 30
        gap_length = 20
        
        for y in range(int(height * 0.4), height, dash_length + gap_length):
            # Left boundary
            cv2.line(
                frame,
                (left_boundary, y),
                (left_boundary, min(y + dash_length, height)),
                color,
                2
            )
            
            # Right boundary
            cv2.line(
                frame,
                (right_boundary, y),
                (right_boundary, min(y + dash_length, height)),
                color,
                2
            )
        
        # Add labels
        cv2.putText(
            frame,
            "Lane Boundary",
            (left_boundary - 80, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )
        
        return frame


# =============================================================================
# Helper Functions
# =============================================================================

def check_lane_violation(
    vehicle_center_x: int,
    vehicle_center_y: int,
    left_boundary: int,
    right_boundary: int,
    tolerance: int = 15
) -> Tuple[bool, str]:
    """
    Check if a vehicle's centroid is violating lane boundaries.
    
    Args:
        vehicle_center_x: X-coordinate of vehicle centroid
        vehicle_center_y: Y-coordinate of vehicle centroid (for future use)
        left_boundary: X-coordinate of left lane boundary
        right_boundary: X-coordinate of right lane boundary
        tolerance: Pixel tolerance zone around boundaries (default 15px)
        
    Returns:
        Tuple of (is_violation, boundary_name)
        - is_violation: True if centroid clearly outside lane with tolerance
        - boundary_name: "left", "right", or ""
    """
    # Check if centroid is outside boundaries with tolerance
    if vehicle_center_x < (left_boundary - tolerance):
        return True, "left"
    elif vehicle_center_x > (right_boundary + tolerance):
        return True, "right"
    
    return False, ""


def draw_violation_marker(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    violation_text: str = "Lane Violation"
) -> np.ndarray:
    """
    Draw violation marker on a vehicle.
    
    Args:
        frame: Video frame
        bbox: Vehicle bounding box (x1, y1, x2, y2)
        violation_text: Text to display
        
    Returns:
        Frame with violation marker
    """
    x1, y1, x2, y2 = bbox
    
    # Draw red rectangle around vehicle
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
    
    # Add violation text with black outline for visibility
    cv2.putText(
        frame,
        violation_text,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),  # Black outline
        4
    )
    cv2.putText(
        frame,
        violation_text,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),  # Red text
        2
    )
    
    return frame
