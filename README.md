# UrbanFlow: AI-Based Intelligent Traffic Monitoring and Adaptive Signal System 🚦

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![YOLO](https://img.shields.io/badge/YOLO-v8%2F11-green.svg)](https://ultralytics.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A comprehensive, standalone computer vision pipeline for intelligent traffic monitoring, designed for **BTech Major Projects** and research applications. UrbanFlow uses state-of-the-art AI models optimized for CPU usage, making it accessible for academic and research environments.

![UrbanFlow Demo](assets/demo.gif)

## 🎯 Features

### 1. Vehicle Detection Module
- **YOLO11 Nano** (or YOLOv8) for fast, accurate vehicle detection
- Supports custom trained models via `best.pt`
- Detects: **Car, Bus, Truck, Motorcycle**
- Bounding boxes with class labels and confidence scores

### 2. Vehicle Counting Module
- Real-time vehicle counting per frame
- Class-wise breakdown (cars, buses, trucks, motorcycles)
- Count display on processed video

### 3. Traffic Density Estimation
| Density Level | Vehicle Count | Signal Duration |
|---------------|---------------|-----------------|
| **LOW** | < 5 vehicles | 10 seconds green |
| **MEDIUM** | 5-15 vehicles | 25 seconds green |
| **HIGH** | > 15 vehicles | 40 seconds green |

### 4. Adaptive Traffic Signal Module
- Rule-based adaptive signal timing
- Real-time countdown timer on video
- Console logging of signal states
- Dynamic adjustment based on traffic flow

### 5. Lane Detection Module
- **OpenCV Canny Edge Detection** for edge finding
- **Hough Transform** for lane line detection
- Draws lane lines on road surface
- Region of Interest (ROI) masking for focus area

### 6. Lane Violation Detection
- Virtual lane boundary creation
- Real-time violation detection
- Red bounding box and "Lane Violation" text overlay
- Automatic logging to CSV

### 7. Rash Driving Detection
- **Centroid-based tracking** across frames
- Speed calculation (pixel movement per frame)
- Speed threshold: 15 pixels/frame (configurable)
- Warning marker for rash driving vehicles

### 8. Number Plate Detection (Simulation)
- Extracts lower 30% of vehicle bounding box as plate region
- Brightness/visibility analysis
- "Plate Not Visible" warning for unclear plates

### 9. Violation Logging System
- Logs: Lane Violations, Rash Driving, Plate Visibility Issues
- **CSV export** with timestamp, frame number, vehicle info
- Pandas-based data management
- Summary statistics generation

### 10. Output Video Generation
- Fully processed video with all overlays
- Bounding boxes, labels, and confidence scores
- Traffic density display
- Signal timer countdown
- Violation markers
- Output: `urbanflow_output.mp4`

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python 3.10+ |
| Deep Learning | Ultralytics YOLOv8/YOLO11 |
| Computer Vision | OpenCV |
| Tracking | Custom Centroid Tracker |
| Data Processing | Pandas, NumPy |
| Web UI | Streamlit |
| Visualization | Matplotlib |

## 📁 Project Structure

```
UrbanFlow/
├── requirements.txt              # Python dependencies
├── config.py                     # Configuration parameters
├── processor.py                  # Main video processing pipeline
├── train.py                      # YOLO model training script
├── app.py                        # Streamlit web application
├── README.md                     # This file
├── utils/                        # Utility modules
│   ├── __init__.py
│   ├── vehicle_detector.py       # YOLO vehicle detection
│   ├── lane_detector.py          # OpenCV lane detection
│   ├── tracker.py                # Centroid-based tracking
│   └── violation_logger.py       # CSV logging system
├── uploads/                      # Uploaded videos (auto-created)
├── outputs/                      # Processed videos (auto-created)
├── logs/                         # Violation logs (auto-created)
└── models/                       # Model weights (auto-created)
```

## 🚀 Installation Guide

### Prerequisites
- Python 3.10 or higher
- pip package manager
- 4GB+ RAM (8GB recommended)
- Optional: NVIDIA GPU with CUDA (for faster processing)

### Step 1: Clone or Download
```bash
cd UrbanFlow
```

### Step 2: Create Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- `ultralytics` - YOLO models
- `opencv-python` - Computer vision
- `streamlit` - Web interface
- `pandas`, `numpy` - Data processing
- `supervision` - Tracking utilities
- `tqdm`, `matplotlib` - Progress bars and plotting

## 🖥️ Running the Application

### Method 1: Streamlit Web Interface (Recommended)

```bash
streamlit run app.py
```

The web interface will open in your browser at `http://localhost:8501`

**Features:**
- Upload videos via drag-and-drop
- Configure detection settings
- View live processing preview
- Download processed videos and CSV logs
- Violation statistics dashboard

### Method 2: Programmatic Usage

```python
from processor import VideoProcessor

# Initialize processor
processor = VideoProcessor(
    video_path="input.mp4",
    output_path="output.mp4",
    model_path="yolo11n.pt",
    frame_skip=2  # Process every 2nd frame for speed
)

# Process video
csv_path, video_path = processor.process_video()
print(f"Violations saved to: {csv_path}")
print(f"Output video saved to: {video_path}")
```

### Method 3: Command Line

```bash
python -c "from processor import process_video_file; process_video_file('input.mp4')"
```

## 📊 How to Use

### Quick Start

1. **Upload Video**: Use the sidebar in Streamlit to upload your traffic video (MP4, AVI, MOV)

2. **Configure Settings**:
   - Select YOLO model (Nano for CPU, Small for better accuracy)
   - Adjust confidence threshold (default: 0.45)
   - Set frame skip for CPU optimization (default: 2)
   - Configure rash driving threshold (default: 15 px/frame)

3. **Start Processing**: Click the "Start Processing" button

4. **Monitor Progress**: Watch the live preview and progress bar

5. **Download Results**:
   - Processed video: `urbanflow_output.mp4`
   - Violation log: `violations.csv`

### Understanding the Output

**Video Overlays:**
- 🟢 Green/🟠 Orange/🔴 Red boxes: Vehicle bounding boxes by class
- 🟡 Yellow dot: Vehicle centroid (tracking point)
- 🔴 Red border: Lane violation detected
- ⚠️ "Rash Driving" warning: Speed threshold exceeded
- 🚫 "Plate Not Visible" warning: Low brightness in plate region

**HUD Display (Top-Left):**
- Vehicle count
- Traffic density (LOW/MEDIUM/HIGH)
- Green light countdown timer
- Current frame number

## 📚 How to Train on Custom Dataset

UrbanFlow supports custom YOLO-format datasets for training specialized models.

### Dataset Structure

```
dataset/
├── train/
│   ├── images/          # Training images (.jpg, .png)
│   └── labels/          # YOLO format labels (.txt)
├── valid/
│   ├── images/          # Validation images
│   └── labels/          # Validation labels
└── data.yaml            # Dataset configuration
```

### data.yaml Format

```yaml
# Dataset paths
train: ./train/images
val: ./valid/images

# Number of classes
nc: 4

# Class names
names: ['car', 'bus', 'truck', 'motorcycle']
```

### YOLO Label Format

Each `.txt` file contains one line per object:
```
<class_id> <x_center> <y_center> <width> <height>
```

Example (`image001.txt`):
```
0 0.5 0.5 0.2 0.3
2 0.3 0.7 0.15 0.2
```

### Training Command

```bash
python train.py --data data.yaml --model yolo11n.pt --epochs 50 --imgsz 640
```

**Training Parameters:**
- `--data`: Path to data.yaml
- `--model`: Base model (yolo11n.pt, yolo11s.pt, yolov8n.pt)
- `--epochs`: Number of training epochs (default: 50)
- `--imgsz`: Input image size (default: 640)
- `--batch`: Batch size (default: 16)
- `--device`: Device (cpu, cuda, mps)

### Using Your Trained Model

1. Copy `urbanflow_runs/custom_train/weights/best.pt` to UrbanFlow directory
2. In Streamlit, select "Custom Trained Model"
3. Enter path: `best.pt`
4. Start processing

## 🎬 Recommended Test Videos

For best results, use videos with these characteristics:

| Feature | Recommendation |
|---------|---------------|
| **Angle** | Fixed camera, eye-level or elevated |
| **Stability** | Minimal camera shake (tripod preferred) |
| **Lighting** | Daytime, well-lit conditions |
| **Resolution** | 720p or higher |
| **Format** | MP4 (H.264 codec) |
| **Content** | Highway, intersection, or straight road |
| **Duration** | 30 seconds to 5 minutes |

### Video Sources
- Traffic surveillance cameras
- Dashcam footage
- YouTube traffic videos (with permission)
- Public datasets (e.g., UA-DETRAC, Cityscapes)

## ⚙️ Configuration

All parameters can be adjusted in `config.py`:

```python
# Vehicle detection
VEHICLE_CONFIG.confidence_threshold = 0.45
VEHICLE_CONFIG.classes_to_detect = ["car", "bus", "truck", "motorcycle"]

# Traffic density thresholds
DENSITY_CONFIG.low_threshold = 5
DENSITY_CONFIG.medium_threshold = 15
DENSITY_CONFIG.low_green_time = 10
DENSITY_CONFIG.medium_green_time = 25
DENSITY_CONFIG.high_green_time = 40

# Violation detection
VIOLATION_CONFIG.rash_speed_threshold = 15.0  # pixels per frame
VIOLATION_CONFIG.plate_brightness_threshold = 50

# Output settings
OUTPUT_CONFIG.output_video_name = "urbanflow_output.mp4"
```

## 🔧 Troubleshooting

### Common Issues

**1. "Cannot open video file"**
- Ensure the video file is not corrupted
- Check file permissions
- Try converting to MP4 format using ffmpeg

**2. Slow processing on CPU**
- Increase `frame_skip` value (try 3-5)
- Use YOLO11 Nano instead of larger models
- Reduce input video resolution

**3. CUDA out of memory**
- Use CPU mode: Set `device='cpu'` in config
- Reduce batch size for training
- Use smaller model (yolo11n.pt)

**4. No vehicles detected**
- Check confidence threshold (lower if needed)
- Ensure video quality is good
- Verify model file exists

**5. Import errors**
- Ensure virtual environment is activated
- Reinstall requirements: `pip install -r requirements.txt`

## 📖 API Reference

### VideoProcessor

```python
class VideoProcessor:
    def __init__(
        self,
        video_path: str,              # Input video path
        output_path: str,              # Output video path
        model_path: str = None,        # YOLO model path
        frame_skip: int = 1,          # Frame skip for speed
        confidence_threshold: float = None  # Detection threshold
    )
    
    def process_video(
        self,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[str, str]:           # Returns (csv_path, video_path)
```

### VehicleDetector

```python
class VehicleDetector:
    def detect(self, frame: np.ndarray) -> List[Dict]
    def draw_detections(self, frame, detections, color_map=None) -> np.ndarray
    def get_vehicle_count(self, detections) -> Dict[str, int]
```

### ViolationLogger

```python
class ViolationLogger:
    def log_violation(self, frame_number, violation_type, ...)
    def log_lane_violation(self, ...)
    def log_rash_driving(self, ...)
    def log_plate_not_visible(self, ...)
    def save_to_csv(self, filepath=None) -> str
    def get_summary(self) -> Dict
```

## 🤝 Contributing

This project is designed for educational purposes (BTech Major Project). Contributions are welcome!

### Ideas for Enhancement
- [ ] Integration with real traffic signal hardware
- [ ] Multi-camera support
- [ ] Cloud-based processing
- [ ] Mobile app interface
- [ ] Real-time streaming support
- [ ] Advanced plate recognition (OCR)
- [ ] Weather condition handling
- [ ] Night-time detection improvements

## 📄 License

This project is open-source and available for academic and educational use.

## 🙏 Acknowledgments

- **Ultralytics** for YOLO models
- **OpenCV** for computer vision tools
- **Streamlit** for the web interface
- Google Antigravity team for project guidance

## 📧 Support

For questions or issues:
1. Check the Troubleshooting section
2. Review the code comments (extensively documented)
3. Consult your project supervisor

---

**Developed for BTech Major Project in Computer Vision & AI**

*UrbanFlow: Making traffic monitoring intelligent and accessible*

