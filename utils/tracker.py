"""
UrbanFlow Vehicle Tracking Module
=================================
This module implements centroid-based vehicle tracking for:
- Speed calculation (pixel movement per frame)
- Rash driving detection
- Vehicle trajectory analysis

Uses simple but effective centroid tracking algorithm suitable for CPU processing.

Author: UrbanFlow Team
Version: 1.0.0
"""

from typing import Dict, List, Tuple, Optional
from collections import defaultdict, deque
import numpy as np
import cv2


class VehicleTracker:
    """
    Centroid-based vehicle tracker for speed calculation and rash driving detection.
    
    This tracker assigns unique IDs to vehicles and maintains their position history
    for calculating speed and detecting rash driving behavior.
    
    Attributes:
        max_distance: Maximum distance for matching centroids between frames
        max_disappeared: Maximum frames to keep a track without detection
        speed_smoothing: Number of frames for speed smoothing (moving average)
    """
    
    def __init__(
        self,
        max_distance: int = 50,
        max_disappeared: int = 5,
        speed_smoothing: int = 5
    ):
        """
        Initialize the Vehicle Tracker.
        
        Args:
            max_distance: Maximum pixel distance for centroid matching
            max_disappeared: Frames to wait before removing disappeared track
            speed_smoothing: Window size for speed moving average
        """
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.speed_smoothing = speed_smoothing
        
        # Next unique ID to assign
        self.next_id = 0
        
        # Active tracks: {id: track_info}
        self.tracks = {}
        
        # Track history for disappeared objects
        self.disappeared = defaultdict(int)
        
        # Speed history for each track (for smoothing)
        self.speed_history = defaultdict(lambda: deque(maxlen=speed_smoothing))
        
        # Rash driving detection state
        self.rash_driving_frames = defaultdict(int)
        self.rash_driving_confirmed = set()
    
    def update(self, detections: List[Dict]) -> Dict[int, Dict]:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of detection dictionaries with 'center' key
            
        Returns:
            Dictionary of active tracks: {track_id: track_info}
        """
        # Extract centroids from detections
        centroids = []
        for detection in detections:
            if "center" in detection:
                centroids.append({
                    "centroid": detection["center"],
                    "detection": detection
                })
        
        # If no existing tracks, register all as new
        if not self.tracks:
            for centroid_data in centroids:
                self._register(centroid_data)
            return self._get_active_tracks()
        
        # Match existing tracks with new centroids
        track_ids = list(self.tracks.keys())
        track_centroids = [self.tracks[tid]["centroid"] for tid in track_ids]
        new_centroids = [c["centroid"] for c in centroids]
        
        # Calculate distance matrix
        distances = self._calculate_distances(track_centroids, new_centroids)
        
        # Find matches using greedy assignment
        matched_indices = self._match_tracks(distances)
        
        # Update matched tracks
        matched_tracks = set()
        matched_detections = set()
        
        for track_idx, detection_idx in matched_indices:
            track_id = track_ids[track_idx]
            old_centroid = track_centroids[track_idx]
            new_centroid = new_centroids[detection_idx]
            
            # Calculate speed
            speed = self._calculate_speed(old_centroid, new_centroid)
            
            # Update track
            self.tracks[track_id] = {
                "centroid": new_centroid,
                "detection": centroids[detection_idx]["detection"],
                "speed": speed,
                "smoothed_speed": self._smooth_speed(track_id, speed)
            }
            
            self.disappeared[track_id] = 0
            matched_tracks.add(track_id)
            matched_detections.add(detection_idx)
        
        # Handle unmatched tracks (mark as disappeared)
        for i, track_id in enumerate(track_ids):
            if track_id not in matched_tracks:
                self.disappeared[track_id] += 1
                
                # Remove if disappeared for too long
                if self.disappeared[track_id] > self.max_disappeared:
                    self._deregister(track_id)
        
        # Register new detections
        for i, centroid_data in enumerate(centroids):
            if i not in matched_detections:
                self._register(centroid_data)
        
        return self._get_active_tracks()
    
    def _calculate_distances(
        self,
        track_centroids: List[Tuple[int, int]],
        new_centroids: List[Tuple[int, int]]
    ) -> np.ndarray:
        """
        Calculate Euclidean distances between all track and detection centroids.
        
        Args:
            track_centroids: List of existing track centroids
            new_centroids: List of new detection centroids
            
        Returns:
            Distance matrix
        """
        if not track_centroids or not new_centroids:
            return np.array([])
        
        track_array = np.array(track_centroids)
        new_array = np.array(new_centroids)
        
        # Calculate pairwise distances
        distances = np.zeros((len(track_centroids), len(new_centroids)))
        
        for i, track_centroid in enumerate(track_array):
            for j, new_centroid in enumerate(new_array):
                distances[i, j] = np.linalg.norm(track_centroid - new_centroid)
        
        return distances
    
    def _match_tracks(self, distances: np.ndarray) -> List[Tuple[int, int]]:
        """
        Match tracks to detections using greedy algorithm based on minimum distance.
        
        Args:
            distances: Distance matrix between tracks and detections
            
        Returns:
            List of (track_index, detection_index) matches
        """
        matches = []
        
        if distances.size == 0:
            return matches
        
        # Create copies to track which indices are used
        dist_copy = distances.copy()
        
        while True:
            # Find minimum distance
            min_val = np.min(dist_copy)
            
            # Stop if minimum distance exceeds threshold
            if min_val > self.max_distance:
                break
            
            # Find indices of minimum
            min_idx = np.unravel_index(np.argmin(dist_copy), dist_copy.shape)
            track_idx, detection_idx = min_idx
            
            matches.append((track_idx, detection_idx))
            
            # Mark as used by setting to infinity
            dist_copy[track_idx, :] = np.inf
            dist_copy[:, detection_idx] = np.inf
            
            # Check if all used
            if np.all(dist_copy == np.inf):
                break
        
        return matches
    
    def _register(self, centroid_data: Dict) -> None:
        """
        Register a new vehicle track.
        
        Args:
            centroid_data: Dictionary containing centroid and detection info
        """
        track_id = self.next_id
        self.next_id += 1
        
        self.tracks[track_id] = {
            "centroid": centroid_data["centroid"],
            "detection": centroid_data["detection"],
            "speed": 0.0,
            "smoothed_speed": 0.0
        }
        
        self.disappeared[track_id] = 0
        self.speed_history[track_id].clear()
        self.rash_driving_frames[track_id] = 0
    
    def _deregister(self, track_id: int) -> None:
        """
        Remove a track from tracking.
        
        Args:
            track_id: ID of track to remove
        """
        if track_id in self.tracks:
            del self.tracks[track_id]
        
        if track_id in self.disappeared:
            del self.disappeared[track_id]
        
        if track_id in self.speed_history:
            del self.speed_history[track_id]
        
        if track_id in self.rash_driving_frames:
            del self.rash_driving_frames[track_id]
        
        if track_id in self.rash_driving_confirmed:
            self.rash_driving_confirmed.remove(track_id)
    
    def _calculate_speed(
        self,
        old_centroid: Tuple[int, int],
        new_centroid: Tuple[int, int]
    ) -> float:
        """
        Calculate vehicle speed as pixel movement per frame.
        
        Args:
            old_centroid: Previous position (x, y)
            new_centroid: Current position (x, y)
            
        Returns:
            Speed in pixels per frame
        """
        dx = new_centroid[0] - old_centroid[0]
        dy = new_centroid[1] - old_centroid[1]
        
        # Euclidean distance
        speed = np.sqrt(dx**2 + dy**2)
        
        return float(speed)
    
    def _smooth_speed(self, track_id: int, speed: float) -> float:
        """
        Apply moving average smoothing to speed.
        
        Args:
            track_id: Vehicle track ID
            speed: Current speed value
            
        Returns:
            Smoothed speed
        """
        self.speed_history[track_id].append(speed)
        return np.mean(self.speed_history[track_id])
    
    def _get_active_tracks(self) -> Dict[int, Dict]:
        """
        Get all active tracks.
        
        Returns:
            Dictionary of track_id -> track_info
        """
        return self.tracks.copy()
    
    def check_rash_driving(
        self,
        track_id: int,
        speed_threshold: float = 15.0,
        consecutive_frames: int = 3
    ) -> bool:
        """
        Check if a vehicle is driving rashly based on speed.
        
        Args:
            track_id: Vehicle track ID
            speed_threshold: Speed threshold in pixels per frame
            consecutive_frames: Required consecutive frames above threshold
            
        Returns:
            True if rash driving detected
        """
        if track_id not in self.tracks:
            return False
        
        speed = self.tracks[track_id]["smoothed_speed"]
        
        if speed > speed_threshold:
            self.rash_driving_frames[track_id] += 1
            
            if self.rash_driving_frames[track_id] >= consecutive_frames:
                self.rash_driving_confirmed.add(track_id)
                return True
        else:
            # Reset counter if speed drops below threshold
            self.rash_driving_frames[track_id] = 0
            if track_id in self.rash_driving_confirmed:
                self.rash_driving_confirmed.remove(track_id)
        
        return track_id in self.rash_driving_confirmed
    
    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: Optional[Dict[int, Dict]] = None,
        show_id: bool = True,
        show_speed: bool = True
    ) -> np.ndarray:
        """
        Draw tracking information on the frame.
        
        Args:
            frame: Video frame
            tracks: Tracks to draw (defaults to all active tracks)
            show_id: Whether to show track IDs
            show_speed: Whether to show speed values
            
        Returns:
            Frame with tracking info drawn
        """
        output = frame.copy()
        
        if tracks is None:
            tracks = self.tracks
        
        for track_id, track_info in tracks.items():
            centroid = track_info["centroid"]
            speed = track_info["smoothed_speed"]
            
            # Draw centroid
            cv2.circle(output, centroid, 5, (0, 255, 255), -1)
            
            # Prepare text
            texts = []
            if show_id:
                texts.append(f"ID:{track_id}")
            if show_speed:
                texts.append(f"{speed:.1f}px/f")
            
            if texts:
                text = " ".join(texts)
                cv2.putText(
                    output,
                    text,
                    (centroid[0] + 10, centroid[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )
        
        return output
    
    def reset(self) -> None:
        """
        Reset all tracking state. Useful for processing new videos.
        """
        self.next_id = 0
        self.tracks.clear()
        self.disappeared.clear()
        self.speed_history.clear()
        self.rash_driving_frames.clear()
        self.rash_driving_confirmed.clear()


# =============================================================================
# Helper Functions
# =============================================================================

def draw_rash_driving_marker(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    text: str = "Rash Driving"
) -> np.ndarray:
    """
    Draw rash driving warning marker on a vehicle.
    
    Args:
        frame: Video frame
        bbox: Bounding box (x1, y1, x2, y2)
        text: Warning text to display
        
    Returns:
        Frame with marker drawn
    """
    x1, y1, x2, y2 = bbox
    
    # Draw thick red border
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
    
    # Draw warning background
    warning_text = f"⚠️ {text}"
    (text_width, text_height), _ = cv2.getTextSize(
        warning_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    )
    
    cv2.rectangle(
        frame,
        (x1, y1 - text_height - 10),
        (x1 + text_width, y1),
        (0, 0, 255),
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        warning_text,
        (x1, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )
    
    return frame
