"""
UrbanFlow YOLO Training Script
==============================
This script trains YOLO models on custom traffic datasets.

Supports YOLOv8 and YOLO11 models with custom dataset configuration.
Expected dataset structure:
    dataset/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── data.yaml

Usage:
    python train.py --data data.yaml --model yolo11n.pt --epochs 50

Author: UrbanFlow Team
Version: 1.0.0
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


def parse_arguments():
    """
    Parse command line arguments for training.
    
    Returns:
        argparse.Namespace with parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="UrbanFlow YOLO Model Training Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train with default settings (YOLO11 nano, 50 epochs)
    python train.py --data data.yaml
    
    # Train custom model with specific settings
    python train.py --data data.yaml --model yolov8n.pt --epochs 100 --imgsz 640
    
    # Continue training from checkpoint
    python train.py --data data.yaml --model urbanflow_runs/custom_train/weights/last.pt --epochs 30
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to data.yaml file containing dataset configuration"
    )
    
    # Optional arguments
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Pre-trained model weights to start from (default: yolo11n.pt)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)"
    )
    
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image size for training (default: 640)"
    )
    
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size for training (default: 16, reduce for limited GPU memory)"
    )
    
    parser.add_argument(
        "--project",
        type=str,
        default="urbanflow_runs",
        help="Directory for saving training runs (default: urbanflow_runs)"
    )
    
    parser.add_argument(
        "--name",
        type=str,
        default="custom_train",
        help="Name of this training run (default: custom_train)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cpu, cuda, mps). Auto-detected if not specified."
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of data loading workers (default: 8)"
    )
    
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience in epochs (default: 10)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    return parser.parse_args()


def validate_dataset(data_yaml_path: str) -> bool:
    """
    Validate that the dataset structure is correct.
    
    Args:
        data_yaml_path: Path to data.yaml file
        
    Returns:
        True if valid, False otherwise
    """
    if not os.path.exists(data_yaml_path):
        print(f"[ERROR] data.yaml not found: {data_yaml_path}")
        return False
    
    # Check if train and valid directories exist
    data_dir = Path(data_yaml_path).parent
    
    required_dirs = [
        data_dir / "train" / "images",
        data_dir / "train" / "labels",
        data_dir / "valid" / "images",
        data_dir / "valid" / "labels"
    ]
    
    missing_dirs = [str(d) for d in required_dirs if not d.exists()]
    
    if missing_dirs:
        print("[WARNING] Missing directories:")
        for d in missing_dirs:
            print(f"  - {d}")
        print("\nExpected structure:")
        print("""
    dataset/
    ├── train/
    │   ├── images/     # Training images
    │   └── labels/     # YOLO format labels (.txt)
    ├── valid/
    │   ├── images/     # Validation images
    │   └── labels/     # Validation labels
    └── data.yaml       # Dataset configuration
        """)
        return False
    
    return True


def train_model(args):
    """
    Main training function.
    
    Args:
        args: Parsed command line arguments
    """
    print("="*60)
    print("URBANFLOW YOLO TRAINING")
    print("="*60)
    
    # Validate dataset
    if not validate_dataset(args.data):
        print("\n[ERROR] Dataset validation failed. Please check your data.yaml and folder structure.")
        return
    
    print(f"[INFO] Dataset: {args.data}")
    print(f"[INFO] Base model: {args.model}")
    print(f"[INFO] Epochs: {args.epochs}")
    print(f"[INFO] Image size: {args.imgsz}")
    print(f"[INFO] Batch size: {args.batch}")
    
    # Load model
    print(f"\n[INFO] Loading model: {args.model}")
    try:
        model = YOLO(args.model)
        print(f"[INFO] Model loaded successfully!")
        print(f"[INFO] Model classes: {model.names}")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return
    
    # Create output directory
    os.makedirs(args.project, exist_ok=True)
    
    # Training arguments
    train_args = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "workers": args.workers,
        "patience": args.patience,
        "seed": args.seed,
        "verbose": True,
        "save": True,
        "save_period": 10,  # Save checkpoint every 10 epochs
    }
    
    # Add device if specified
    if args.device:
        train_args["device"] = args.device
    
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    try:
        # Train the model
        results = model.train(**train_args)
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        # Output paths
        weights_dir = Path(args.project) / args.name / "weights"
        best_model = weights_dir / "best.pt"
        last_model = weights_dir / "last.pt"
        
        print(f"\n[INFO] Best model saved to: {best_model}")
        print(f"[INFO] Last checkpoint: {last_model}")
        
        # Validation results
        if hasattr(results, 'results_dict'):
            print("\n[INFO] Final metrics:")
            for key, value in results.results_dict.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
        
        print("\n" + "-"*60)
        print("To use your trained model in UrbanFlow:")
        print(f"  1. Copy {best_model} to the UrbanFlow directory")
        print("  2. In the Streamlit app, select 'Use custom model'")
        print("  3. Enter the path to your best.pt file")
        print("-"*60)
        
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        raise


def main():
    """Main entry point."""
    args = parse_arguments()
    train_model(args)


if __name__ == "__main__":
    main()

