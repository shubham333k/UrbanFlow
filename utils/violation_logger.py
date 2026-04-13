"""
UrbanFlow Violation Logging Module
==================================
This module handles logging of traffic violations to CSV files using pandas.

Features:
- Log lane violations with timestamp and frame number
- Log rash driving incidents
- Log number plate visibility issues
- Export to CSV format for analysis

Author: UrbanFlow Team
Version: 1.0.0
"""

import os
import csv
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import pandas as pd


@dataclass
class ViolationRecord:
    """
    Data class for storing a single violation record.
    
    Attributes:
        timestamp: ISO format timestamp when violation occurred
        frame_number: Frame number in the video
        violation_type: Type of violation (Lane Violation, Rash Driving, Plate Not Visible)
        vehicle_id: Tracker ID of the vehicle (if available)
        vehicle_class: Class of vehicle (car, bus, truck, motorcycle)
        confidence: Detection confidence score
        details: Additional details about the violation
        bbox: Bounding box coordinates as string "x1,y1,x2,y2"
    """
    timestamp: str
    frame_number: int
    violation_type: str
    vehicle_id: int
    vehicle_class: str
    confidence: float
    details: str
    bbox: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary."""
        return asdict(self)


class ViolationLogger:
    """
    Logger for traffic violations.
    
    This class manages violation records and exports them to CSV format.
    Supports multiple violation types with detailed information.
    
    Attributes:
        log_file: Path to the output CSV file
        records: List of violation records
    """
    
    def __init__(self, log_file: str = "violations.csv"):
        """
        Initialize the Violation Logger.
        
        Args:
            log_file: Path to the CSV file for saving violations
                     Default: "violations.csv" in current directory
        """
        self.log_file = log_file
        self.records: List[ViolationRecord] = []
        self.session_start = datetime.now()
        
        # Track logged violations to prevent duplicates in consecutive frames
        self.logged_ids = set()
        
        # Ensure log directory exists
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        print(f"[ViolationLogger] Initialized. Log file: {log_file}")
    
    def log_violation(
        self,
        frame_number: int,
        violation_type: str,
        vehicle_id: int = -1,
        vehicle_class: str = "unknown",
        confidence: float = 0.0,
        details: str = "",
        bbox: Optional[tuple] = None
    ) -> None:
        """
        Log a traffic violation.
        
        Args:
            frame_number: Frame number where violation occurred
            violation_type: Type of violation
                - "Lane Violation": Vehicle crossed lane boundary
                - "Rash Driving": Vehicle speed exceeded threshold
                - "Plate Not Visible": Number plate not clearly visible
            vehicle_id: Unique tracker ID of the vehicle (-1 if unavailable)
            vehicle_class: Vehicle class name (car, bus, truck, motorcycle)
            confidence: Detection confidence (0.0 - 1.0)
            details: Additional information about the violation
            bbox: Bounding box as (x1, y1, x2, y2) tuple
        """
        # Create unique key to prevent duplicate logging
        violation_key = f"{vehicle_id}_{violation_type}_{frame_number // 10}"  # Log once per ~10 frames
        
        if violation_key in self.logged_ids:
            return
        
        timestamp = datetime.now().isoformat()
        
        # Convert bbox to string
        bbox_str = ""
        if bbox is not None:
            bbox_str = ",".join(map(str, bbox))
        
        # Create record
        record = ViolationRecord(
            timestamp=timestamp,
            frame_number=frame_number,
            violation_type=violation_type,
            vehicle_id=vehicle_id,
            vehicle_class=vehicle_class,
            confidence=confidence,
            details=details,
            bbox=bbox_str
        )
        
        self.records.append(record)
        self.logged_ids.add(violation_key)
        
        # Print to console (as per requirements)
        print(f"[VIOLATION] Frame {frame_number}: {violation_type}")
        print(f"            Vehicle: {vehicle_class} (ID: {vehicle_id})")
        print(f"            Details: {details}")
    
    def log_lane_violation(
        self,
        frame_number: int,
        vehicle_id: int,
        vehicle_class: str,
        confidence: float,
        bbox: tuple,
        boundary_crossed: str = "unknown"
    ) -> None:
        """
        Log a lane violation incident.
        
        Args:
            frame_number: Frame number
            vehicle_id: Vehicle tracker ID
            vehicle_class: Vehicle class name
            confidence: Detection confidence
            bbox: Bounding box coordinates
            boundary_crossed: Which boundary was crossed ("left" or "right")
        """
        details = f"Crossed {boundary_crossed} lane boundary"
        
        self.log_violation(
            frame_number=frame_number,
            violation_type="Lane Violation",
            vehicle_id=vehicle_id,
            vehicle_class=vehicle_class,
            confidence=confidence,
            details=details,
            bbox=bbox
        )
    
    def log_rash_driving(
        self,
        frame_number: int,
        vehicle_id: int,
        vehicle_class: str,
        confidence: float,
        bbox: tuple,
        speed: float,
        speed_threshold: float
    ) -> None:
        """
        Log a rash driving incident.
        
        Args:
            frame_number: Frame number
            vehicle_id: Vehicle tracker ID
            vehicle_class: Vehicle class name
            confidence: Detection confidence
            bbox: Bounding box coordinates
            speed: Measured speed in pixels per frame
            speed_threshold: Threshold that was exceeded
        """
        details = f"Speed {speed:.1f}px/f exceeded threshold {speed_threshold:.1f}px/f"
        
        self.log_violation(
            frame_number=frame_number,
            violation_type="Rash Driving",
            vehicle_id=vehicle_id,
            vehicle_class=vehicle_class,
            confidence=confidence,
            details=details,
            bbox=bbox
        )
    
    def log_plate_not_visible(
        self,
        frame_number: int,
        vehicle_id: int,
        vehicle_class: str,
        confidence: float,
        bbox: tuple,
        brightness: float,
        brightness_threshold: float
    ) -> None:
        """
        Log a number plate visibility issue.
        
        Args:
            frame_number: Frame number
            vehicle_id: Vehicle tracker ID
            vehicle_class: Vehicle class name
            confidence: Detection confidence
            bbox: Bounding box coordinates
            brightness: Measured brightness value
            brightness_threshold: Minimum required brightness
        """
        details = f"Plate brightness {brightness:.1f} below threshold {brightness_threshold}"
        
        self.log_violation(
            frame_number=frame_number,
            violation_type="Plate Not Visible",
            vehicle_id=vehicle_id,
            vehicle_class=vehicle_class,
            confidence=confidence,
            details=details,
            bbox=bbox
        )
    
    def get_records_df(self) -> pd.DataFrame:
        """
        Get all records as a pandas DataFrame.
        
        Returns:
            DataFrame containing all violation records
        """
        if not self.records:
            # Return empty DataFrame with correct columns
            return pd.DataFrame(columns=[
                "timestamp", "frame_number", "violation_type",
                "vehicle_id", "vehicle_class", "confidence",
                "details", "bbox"
            ])
        
        data = [record.to_dict() for record in self.records]
        return pd.DataFrame(data)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of violations.
        
        Returns:
            Dictionary with violation counts by type
        """
        df = self.get_records_df()
        
        if df.empty:
            return {
                "total_violations": 0,
                "by_type": {},
                "by_vehicle_class": {},
                "session_duration": str(datetime.now() - self.session_start)
            }
        
        summary = {
            "total_violations": len(df),
            "by_type": df["violation_type"].value_counts().to_dict(),
            "by_vehicle_class": df["vehicle_class"].value_counts().to_dict(),
            "session_duration": str(datetime.now() - self.session_start)
        }
        
        return summary
    
    def save_to_csv(self, filepath: Optional[str] = None) -> str:
        """
        Save all violation records to CSV file.
        
        Args:
            filepath: Output file path (defaults to self.log_file)
            
        Returns:
            Path to saved CSV file
        """
        if filepath is None:
            filepath = self.log_file
        
        df = self.get_records_df()
        
        try:
            df.to_csv(filepath, index=False)
            print(f"[ViolationLogger] Saved {len(df)} records to: {filepath}")
            return filepath
        except Exception as e:
            print(f"[ViolationLogger] Error saving CSV: {e}")
            raise
    
    def print_summary(self) -> None:
        """
        Print a summary of violations to console.
        """
        summary = self.get_summary()
        
        print("\n" + "="*60)
        print("URBANFLOW VIOLATION SUMMARY")
        print("="*60)
        print(f"Session Duration: {summary['session_duration']}")
        print(f"Total Violations: {summary['total_violations']}")
        
        if summary['by_type']:
            print("\nBy Violation Type:")
            for vtype, count in summary['by_type'].items():
                print(f"  - {vtype}: {count}")
        
        if summary['by_vehicle_class']:
            print("\nBy Vehicle Class:")
            for vclass, count in summary['by_vehicle_class'].items():
                print(f"  - {vclass}: {count}")
        
        print("="*60 + "\n")
    
    def clear(self) -> None:
        """
        Clear all logged records.
        """
        self.records.clear()
        self.logged_ids.clear()
        print("[ViolationLogger] All records cleared")
    
    def get_unique_violations_by_frame(self) -> List[ViolationRecord]:
        """
        Get unique violations (deduplicated by frame and vehicle).
        
        Returns:
            List of unique violation records
        """
        seen = set()
        unique = []
        
        for record in self.records:
            key = (record.frame_number, record.vehicle_id, record.violation_type)
            if key not in seen:
                seen.add(key)
                unique.append(record)
        
        return unique


# =============================================================================
# Helper Functions
# =============================================================================

def create_violation_logger(log_directory: str = "logs") -> ViolationLogger:
    """
    Factory function to create a violation logger with timestamped filename.
    
    Args:
        log_directory: Directory to save log files
        
    Returns:
        Configured ViolationLogger instance
    """
    os.makedirs(log_directory, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_directory, f"violations_{timestamp}.csv")
    
    return ViolationLogger(log_file)


def merge_violation_logs(log_files: List[str], output_file: str) -> str:
    """
    Merge multiple violation log files into one.
    
    Args:
        log_files: List of CSV file paths to merge
        output_file: Output merged CSV file path
        
    Returns:
        Path to merged file
    """
    all_records = []
    
    for log_file in log_files:
        if os.path.exists(log_file):
            df = pd.read_csv(log_file)
            all_records.append(df)
    
    if all_records:
        merged = pd.concat(all_records, ignore_index=True)
        merged.to_csv(output_file, index=False)
        return output_file
    
    return None
