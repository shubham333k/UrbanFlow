"""
UrbanFlow Vehicle Detection Module
==================================
This module handles vehicle detection using YOLOv8/YOLO11 from Ultralytics.
Supports both pre-trained models and custom trained models.

Features:
- Load pre-trained or custom YOLO models
- Detect vehicles: car, bus, truck, motorcycle
- Draw bounding boxes with labels and confidence scores
- Filter detections by confidence threshold

Author: UrbanFlow Team
Version: 1.0.0
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2
from ultralytics import YOLO


class VehicleDetector:
    """
    Vehicle Detector class using YOLO models.
    
    This class encapsulates all vehicle detection functionality including:
    - Model loading (pre-trained or custom)
    - Vehicle detection and classification
    - Bounding box visualization
    
    Attributes:
        model: YOLO model instance
        confidence_threshold: Minimum confidence for valid detections
        classes_to_detect: List of vehicle classes to detect
        class_names: Dictionary mapping class IDs to names
    """
    
    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.45,
        classes_to_detect: Optional[List[str]] = None
    ):
        """
        Initialize the Vehicle Detector.
        
        Args:
            model_path: Path to YOLO model weights (.pt file)
                       Default: "yolo11n.pt" (nano model optimized for CPU)
            confidence_threshold: Minimum confidence score (0.0 - 1.0)
            classes_to_detect: List of class names to detect
                               Default: ["car", "bus", "truck", "motorcycle"]
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.classes_to_detect = classes_to_detect or ["car", "bus", "truck", "motorcycle"]
        
        # Load the YOLO model
        self.model = None
        self.class_names = {}
        self._load_model()
    
    def _load_model(self) -> None:
        """
        Load the YOLO model from the specified path.
        Automatically downloads pre-trained models if not found locally.
        """
        try:
            print(f"[VehicleDetector] Loading model from: {self.model_path}")
            self.model = YOLO(self.model_path)
            
            # Get class names from model
            self.class_names = self.model.names
            print(f"[VehicleDetector] Model loaded successfully!")
            print(f"[VehicleDetector] Available classes: {list(self.class_names.values())}")
            
        except Exception as e:
            print(f"[VehicleDetector] Error loading model: {e}")
            raise RuntimeError(f"Failed to load YOLO model: {e}")
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect vehicles in a video frame.
        
        Args:
            frame: Input video frame (numpy array in BGR format)
            
        Returns:
            List of detection dictionaries, each containing:
            - bbox: (x1, y1, x2, y2) bounding box coordinates
            - class_id: Class ID number
            - class_name: Class name string
            - confidence: Detection confidence score
            - center: (cx, cy) centroid coordinates
        """
        detections = []
        
        if self.model is None:
            print("[VehicleDetector] Model not loaded!")
            return detections
        
        try:
            # Run inference
            results = self.model(frame, verbose=False)
            
            # Process detections
            for result in results:
                if result.boxes is None:
                    continue
                    
                boxes = result.boxes.cpu().numpy()
                
                for box in boxes:
                    # Extract detection info
                    x1, y1, x2, y2 = box.xyxy[0].astype(int)
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = self.class_names.get(class_id, "unknown")
                    
                    # Filter by confidence
                    if confidence < self.confidence_threshold:
                        continue
                    
                    # Filter by class (only detect specified vehicle types)
                    if class_name not in self.classes_to_detect:
                        continue
                    
                    # Calculate centroid
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    detection = {
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "center": (center_x, center_y)
                    }
                    detections.append(detection)
        
        except Exception as e:
            print(f"[VehicleDetector] Detection error: {e}")
        
        return detections
    
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        color_map: Optional[Dict[str, Tuple[int, int, int]]] = None
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on the frame.
        
        Args:
            frame: Input video frame
            detections: List of detection dictionaries from detect()
            color_map: Dictionary mapping class names to BGR colors
                      Default: Green for all
                      
        Returns:
            Frame with bounding boxes drawn
        """
        output_frame = frame.copy()
        
        # Default color map
        if color_map is None:
            color_map = {
                "car": (0, 255, 0),
                "bus": (255, 0, 0),
                "truck": (0, 0, 255),
                "motorcycle": (255, 255, 0),
                "default": (0, 255, 0)
            }
        
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            class_name = detection["class_name"]
            confidence = detection["confidence"]
            
            # Get color for this class
            color = color_map.get(class_name, color_map["default"])
            
            # Draw bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            label = f"{class_name}: {confidence:.2f}"
            
            # Calculate label background size
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                output_frame,
                (x1, y1 - label_height - 10),
                (x1 + label_width, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                output_frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),  # White text
                2
            )
        
        return output_frame
    
    def get_vehicle_count(self, detections: List[Dict]) -> Dict[str, int]:
        """
        Get count of vehicles by class.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Dictionary with class names as keys and counts as values
        """
        counts = {class_name: 0 for class_name in self.classes_to_detect}
        counts["total"] = 0
        
        for detection in detections:
            class_name = detection["class_name"]
            if class_name in counts:
                counts[class_name] += 1
            counts["total"] += 1
        
        return counts
    
    def get_plate_region(self, detection: Dict) -> Optional[Tuple[int, int, int, int]]:
        """
        Extract the number plate region from a vehicle bounding box.
        
        According to requirements: Take lower 30% of vehicle bounding box as plate region.
        
        Args:
            detection: Detection dictionary containing bbox
            
        Returns:
            Tuple of (x1, y1, x2, y2) for plate region, or None if invalid
        """
        x1, y1, x2, y2 = detection["bbox"]
        
        # Calculate plate region (lower 30% of bounding box)
        vehicle_height = y2 - y1
        plate_height = int(vehicle_height * 0.30)
        
        # Plate region: lower portion of the bounding box
        plate_y1 = y2 - plate_height
        plate_y2 = y2
        
        # Slightly narrower than vehicle width (80% centered)
        vehicle_width = x2 - x1
        plate_margin = int(vehicle_width * 0.10)
        plate_x1 = x1 + plate_margin
        plate_x2 = x2 - plate_margin
        
        # Ensure valid coordinates
        if plate_x2 > plate_x1 and plate_y2 > plate_y1:
            return (plate_x1, plate_y1, plate_x2, plate_y2)
        
        return None


# =============================================================================
# Helper Functions
# =============================================================================

def check_plate_visibility(
    frame: np.ndarray,
    plate_region: Tuple[int, int, int, int],
    brightness_threshold: int = 50
) -> Tuple[bool, float]:
    """
    Check if the number plate is visible/bright enough.
    
    Args:
        frame: Video frame
        plate_region: (x1, y1, x2, y2) coordinates
        brightness_threshold: Minimum average brightness (0-255)
        
    Returns:
        Tuple of (is_visible, brightness_value)
    """
    x1, y1, x2, y2 = plate_region
    
    # Extract plate region
    plate_roi = frame[y1:y2, x1:x2]
    
    if plate_roi.size == 0:
        return False, 0.0
    
    # Convert to grayscale and calculate brightness
    gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    
    is_visible = brightness > brightness_threshold
    
    return is_visible, brightness


def draw_plate_region(
    frame: np.ndarray,
    plate_region: Tuple[int, int, int, int],
    is_visible: bool
) -> np.ndarray:
    """
    Draw the number plate region on the frame.
    
    Args:
        frame: Input frame
        plate_region: (x1, y1, x2, y2) coordinates
        is_visible: Whether plate is clearly visible
        
    Returns:
        Frame with plate region highlighted
    """
    x1, y1, x2, y2 = plate_region
    
    # Color based on visibility
    color = (0, 255, 0) if is_visible else (0, 0, 255)  # Green or Red
    
    # Draw rectangle for plate region
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    
    # Add label
    label = "Plate OK" if is_visible else "Plate Not Visible"
    cv2.putText(
        frame,
        label,
        (x1, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1
    )
    
    return frame
