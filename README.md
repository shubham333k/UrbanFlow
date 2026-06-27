# UrbanFlow: AI-Powered Intelligent Traffic Monitoring & Adaptive Signal System 🚦

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)![YOLO](https://img.shields.io/badge/YOLO-v8%2Fv11-green?style=for-the-badge&logo=yolo&logoColor=white)![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit&logoColor=white)![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-orange?style=for-the-badge&logo=opencv&logoColor=white)![License](https://img.shields.io/github/license/shubham333k/UrbanFlow?style=for-the-badge)

UrbanFlow is a cutting-edge, AI-driven computer vision system designed for intelligent traffic monitoring and adaptive signal control. Developed as a **BTech Major Project**, it offers a comprehensive, standalone pipeline for real-time analysis of traffic flow, detection of violations, and dynamic adjustment of traffic signals. Optimized for CPU usage, UrbanFlow makes advanced AI traffic management accessible for academic research and practical deployment in smart city initiatives.

## ✨ Key Features

UrbanFlow integrates multiple advanced computer vision and AI techniques to provide a holistic traffic management solution:

### 1. **Advanced Vehicle Detection & Classification**

- Utilizes **YOLOv8/YOLOv11 Nano** models for high-speed and accurate detection of various vehicle types.

- Detects and classifies **Cars, Buses, Trucks, and Motorcycles** with bounding boxes and confidence scores.

- Supports custom-trained YOLO models for specialized detection needs.

### 2. **Real-time Vehicle Counting**

- Provides accurate, real-time counts of vehicles per frame.

- Offers class-wise breakdown, allowing for granular insights into traffic composition.

- Overlays counts directly onto the processed video feed for immediate visualization.

### 3. **Dynamic Traffic Density Estimation**

- Categorizes traffic into **LOW, MEDIUM, and HIGH** density levels based on real-time vehicle counts.

- This estimation forms the backbone of the adaptive signal control system.

| Density Level | Vehicle Count Threshold | Signal Duration (Green Light) |
| --- | --- | --- |
| **LOW** | < 5 vehicles | 15 seconds |
| **MEDIUM** | 5 - 25 vehicles | 30 seconds |
| **HIGH** | > 25 vehicles | 45 seconds |

### 4. **Adaptive Traffic Signal Control**

- Implements a rule-based system that dynamically adjusts traffic light timings based on detected traffic density.

- Features a real-time countdown timer displayed on the video output.

- Logs signal state changes to the console, providing transparency and auditability.

### 5. **Robust Lane Detection**

- Employs **OpenCV's Canny Edge Detection** and **Hough Transform** to accurately identify and draw lane lines.

- Utilizes a **Region of Interest (ROI) masking** to focus detection on relevant road areas, improving accuracy and performance.

### 6. **Automated Lane Violation Detection**

- Establishes virtual lane boundaries to monitor vehicle movement.

- Detects and flags real-time lane violations with a prominent red bounding box and"Lane Violation" overlay.

- Automatically logs all violations to a CSV file for further analysis.

### 7. **Intelligent Rash Driving Detection**

- Utilizes **centroid-based tracking** to monitor vehicle movement across frames.

- Calculates vehicle speed based on pixel movement and flags vehicles exceeding a configurable speed threshold (default: 15 pixels/frame).

- Displays a warning marker for rash driving incidents.

### 8. **Simulated Number Plate Visibility Check**

- Extracts the lower 30% of vehicle bounding boxes to simulate number plate regions.

- Analyzes brightness and visibility, issuing a "Plate Not Visible" warning for unclear plates.

### 9. **Comprehensive Violation Logging System**

- Records all detected violations, including Lane Violations, Rash Driving, and Plate Visibility Issues.

- Exports logs to a **CSV file** with detailed information such as timestamp, frame number, vehicle ID, class, confidence, bounding box, and specific violation parameters.

- Generates summary statistics for quick overview and reporting.

### 10. **Rich Output Video Generation**

- Produces a fully processed video (`urbanflow_output.mp4`) with all overlays, including:
  - Bounding boxes, class labels, and confidence scores.
  - Real-time vehicle counts and traffic density levels.
  - Adaptive signal countdown timer.
  - Violation markers for lane infractions, rash driving, and plate visibility.

## 🛠️ Tech Stack

UrbanFlow is built using a robust and modern tech stack, leveraging leading libraries for computer vision, deep learning, and web development:

| Component | Technology | Description |
| --- | --- | --- |
| **Programming Language** | Python 3.10+ | The core language for all modules. |
| **Deep Learning Framework** | Ultralytics YOLOv8/YOLOv11 | State-of-the-art models for object detection and classification. |
| **Computer Vision** | OpenCV | Essential library for image processing, lane detection, and video handling. |
| **Object Tracking** | Custom Centroid Tracker (Python) | Developed in-house for efficient vehicle tracking and speed estimation. |
| **Data Processing** | Pandas, NumPy | For efficient data manipulation, analysis, and CSV logging. |
| **Web User Interface** | Streamlit | For creating an interactive and user-friendly web application. |
| **Visualization** | Matplotlib, Plotly | For generating charts and visualizing data within the Streamlit app. |

## 📁 Project Structure

The repository is organized into a clear and modular structure to facilitate understanding and maintenance:

```
UrbanFlow/
├── requirements.txt              # Python dependencies for the project
├── config.py                     # Centralized configuration parameters for all modules
├── processor.py                  # Main video processing pipeline orchestrator
├── train.py                      # Script for training custom YOLO models
├── app.py                        # Streamlit web application entry point
├── README.md                     # This documentation file
├── utils/                        # Directory for utility modules
│   ├── __init__.py               # Initializes the utils package
│   ├── vehicle_detector.py       # Handles YOLO-based vehicle detection logic
│   ├── lane_detector.py          # Implements OpenCV-based lane detection
│   ├── tracker.py                # Manages centroid-based vehicle tracking
│   └── violation_logger.py       # Manages logging of all traffic violations
├── uploads/                      # Directory for user-uploaded videos (auto-created)
├── outputs/                      # Directory for processed output videos (auto-created)
├── logs/                         # Directory for violation log files (auto-created)
└── models/                       # Directory for storing YOLO model weights (auto-created)
```

## 🚀 Installation Guide

To get UrbanFlow up and running on your local machine, follow these steps:

### Prerequisites

- **Python 3.10 or higher**

- **`pip`** package manager

- Minimum **4GB RAM** (8GB recommended for smoother performance)

- **Optional:** NVIDIA GPU with CUDA for significantly faster processing (if available)

### Step 1: Clone the Repository

First, clone the UrbanFlow repository to your local machine:

```bash
git clone https://github.com/shubham333k/UrbanFlow.git
cd UrbanFlow
```

### Step 2: Create a Virtual Environment (Recommended )

It is highly recommended to create a virtual environment to manage project dependencies and avoid conflicts with other Python projects.

**On Windows:**

```bash
python -m venv venv
.\venv\Scripts\activate
```

**On Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

Install all required Python packages using `pip`:

```bash
pip install -r requirements.txt
```

This command will install the following key libraries:

- `ultralytics`: For YOLO models (YOLOv8/YOLOv11).

- `opencv-python`: The primary library for computer vision tasks.

- `streamlit`: To power the interactive web user interface.

- `pandas`, `numpy`: For efficient data handling and numerical operations.

- `supervision`: Utilities for object tracking and annotation.

- `Pillow`, `tqdm`, `pyyaml`: Additional utilities for image processing, progress bars, and configuration parsing.

## 🖥️ Running the Application

UrbanFlow offers multiple ways to run the application, with the Streamlit web interface being the most user-friendly.

### Method 1: Streamlit Web Interface (Recommended)

Launch the interactive web dashboard:

```bash
streamlit run app.py
```

This will open the UrbanFlow web interface in your default browser at `http://localhost:8501`.

**Key Features of the Web Interface:**

- **Intuitive Video Upload:** Easily upload traffic videos (MP4, AVI, MOV, etc. ) via drag-and-drop.

- **Configurable Settings:** Adjust YOLO model selection (Nano for CPU, Small for accuracy), confidence thresholds, frame skip rates, and rash driving parameters.

- **Live Processing Preview:** Monitor the video processing in real-time with all overlays.

- **Downloadable Results:** Download processed videos (`urbanflow_output.mp4`) and detailed violation logs (`violations.csv`).

- **Violation Statistics Dashboard:** View summary statistics and visualizations of detected violations.

### Method 2: Programmatic Usage

For integrating UrbanFlow into other Python projects or for custom scripting, you can use the `VideoProcessor` class directly:

```python
from processor import VideoProcessor

# Initialize the video processor
processor = VideoProcessor(
    video_path="path/to/your/input_video.mp4",
    output_path="path/to/your/output_video.mp4",
    model_path="yolo11n.pt",  # Or your custom model, e.g., "best.pt"
    frame_skip=2,             # Process every 2nd frame for speed
    confidence_threshold=0.45 # Adjust detection confidence
)

# Process the video and get results
csv_log_path, output_video_path = processor.process_video()
print(f"Violations logged to: {csv_log_path}")
print(f"Processed video saved to: {output_video_path}")
```

### Method 3: Command Line (Basic)

For a quick, basic run without the Streamlit interface:

```bash
python -c "from processor import process_video_file; process_video_file("path/to/your/input_video.mp4")"
```

## 📊 How to Use the Streamlit App

### Quick Start Workflow

1. **Upload Video:** In the Streamlit sidebar, use the file uploader to select your traffic video (supports MP4, AVI, MOV).

1. **Configure Settings:**
  - **YOLO Model:** Choose between `YOLOv11 Nano` (faster, CPU-optimized) or `YOLOv8 Small` (more accurate, may require GPU).
  - **Confidence Threshold:** Adjust the minimum confidence score for vehicle detections (default: 0.45).
  - **Frame Skip:** Increase this value (e.g., 3-5) to process fewer frames and speed up CPU-bound processing.
  - **Rash Driving Threshold:** Set the pixel movement per frame that defines rash driving (default: 15 px/frame).

1. **Start Processing:** Click the "Start Processing" button to begin the analysis.

1. **Monitor Progress:** Observe the live video preview and the progress bar. The dashboard will update with real-time metrics.

1. **Download Results:** Once processing is complete, download the `urbanflow_output.mp4` (processed video) and `violations.csv` (violation log).

### Understanding the Output Overlays

UrbanFlow provides rich visual feedback directly on the processed video:

- **Vehicle Bounding Boxes:**
  - 🟢 Green: Car
  - 🔵 Blue: Bus
  - 🔴 Red: Truck
  - 🟡 Cyan: Motorcycle

- **🟡 Yellow Dot:** Represents the centroid of a tracked vehicle.

- **🔴 Red Border:** Indicates a detected **Lane Violation**.

- **⚠️ "Rash Driving" Warning:** Appears when a vehicle exceeds the defined speed threshold.

- **🚫 "Plate Not Visible" Warning:** Displayed when a vehicle's number plate region is too dark or obscured.

**Heads-Up Display (HUD) - Top-Left Corner:**

- **Vehicle Count:** Total number of vehicles detected in the current frame.

- **Traffic Density:** Current traffic level (LOW, MEDIUM, HIGH).

- **Green Light Countdown:** Real-time countdown for the adaptive traffic signal.

- **Current Frame Number:** The frame being processed.

## 📚 How to Train on Custom Datasets

UrbanFlow is designed to be extensible, allowing users to train custom YOLO models for specific vehicle types or environments. The process follows standard YOLO dataset conventions.

### Dataset Structure

Organize your dataset in the following format:

```
dataset/
├── train/
│   ├── images/          # Training images (.jpg, .png, etc.)
│   └── labels/          # Corresponding YOLO format labels (.txt)
├── valid/
│   ├── images/          # Validation images
│   └── labels/          # Corresponding YOLO format labels
└── data.yaml            # Dataset configuration file
```

### `data.yaml` Format

Create a `data.yaml` file at the root of your `dataset/` directory, specifying the paths and class information:

```yaml
# Dataset paths
train: ./train/images
val: ./valid/images

# Number of classes
nc: 4

# Class names (must match the order in your labels)
names: ["car", "bus", "truck", "motorcycle"]
```

### YOLO Label Format

Each `.txt` file in the `labels/` directories should contain one line per object, with the format:

```
<class_id> <x_center> <y_center> <width> <height>
```

Example (`image001.txt`):

```
0 0.500 0.500 0.200 0.300  # Car
2 0.300 0.700 0.150 0.200  # Truck
```

### Training Command

Execute the `train.py` script with your dataset and desired parameters:

```bash
python train.py --data dataset/data.yaml --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16 --device cuda
```

**Key Training Parameters:**

- `--data`: Path to your `data.yaml` file.

- `--model`: Base YOLO model to use (e.g., `yolo11n.pt`, `yolo11s.pt`, `yolov8n.pt`).

- `--epochs`: Number of training epochs (default: 50).

- `--imgsz`: Input image size for training (default: 640).

- `--batch`: Batch size for training (default: 16).

- `--device`: Specify the device for training (`cpu`, `cuda` for NVIDIA GPUs, `mps` for Apple Silicon).

### Using Your Trained Model

After successful training, your custom model weights will be saved (e.g., `runs/detect/train/weights/best.pt`). To use it in UrbanFlow:

1. Copy the `best.pt` file to the root of your UrbanFlow directory (or any accessible path).

1. In the Streamlit web interface, select "Custom Trained Model" and provide the path to your `best.pt` file.

1. Start processing with your specialized model!

## 🎬 Recommended Test Videos

For optimal performance and accurate results, UrbanFlow works best with videos that meet certain characteristics:

| Feature | Recommendation |
| --- | --- |
| **Camera Angle** | Fixed camera position, ideally eye-level or elevated for a clear view. |
| **Stability** | Minimal camera shake; use a tripod or stable mounting. |
| **Lighting** | Well-lit, daytime conditions are preferred. Avoid extreme glares or shadows. |
| **Resolution** | 720p (HD) or higher for better detection accuracy. |
| **Format** | MP4 (H.264 codec) is recommended for broad compatibility. |
| **Content** | Videos featuring highways, intersections, or straight road segments. |
| **Duration** | 30 seconds to 5 minutes for efficient testing and demonstration. |

### Suggested Video Sources

- Traffic surveillance camera footage.
- Dashcam recordings.
- Publicly available traffic videos (ensure proper permissions/licenses).
- Academic traffic datasets (e.g., UA-DETRAC, Cityscapes).

## ⚙️ Configuration

UrbanFlow's behavior can be easily customized by modifying the `config.py` file. This centralized configuration allows fine-tuning various parameters without altering the core logic.

```python
# config.py example snippets

# Vehicle detection settings
VEHICLE_CONFIG.confidence_threshold = 0.45
VEHICLE_CONFIG.classes_to_detect = ["car", "bus", "truck", "motorcycle"]

# Traffic density and adaptive signal timing rules
DENSITY_CONFIG.low_threshold = 5        # Vehicles < 5 = LOW density
DENSITY_CONFIG.medium_threshold = 25    # Vehicles 5-25 = MEDIUM density
DENSITY_CONFIG.low_green_time = 15      # Green light for LOW density (seconds)
DENSITY_CONFIG.medium_green_time = 30   # Green light for MEDIUM density (seconds)
DENSITY_CONFIG.high_green_time = 45     # Green light for HIGH density (seconds)

# Violation detection thresholds
VIOLATION_CONFIG.rash_speed_threshold = 15.0  # Pixels per frame
VIOLATION_CONFIG.plate_brightness_threshold = 50 # Brightness (0-255)

# Output and logging settings
OUTPUT_CONFIG.output_video_name = "urbanflow_output.mp4"
OUTPUT_CONFIG.violations_csv_name = "violations.csv"
```

## 🔧 Troubleshooting

Encountering issues? Here are solutions to common problems:

### 1. "Cannot open video file"

- **Check File Integrity:** Ensure the video file is not corrupted.
- **Permissions:** Verify that UrbanFlow has read access to the video file.
- **Format:** Try converting the video to MP4 (H.264 codec) using tools like `ffmpeg`.

### 2. Slow processing on CPU

- **Increase `frame_skip`:** In the Streamlit app or `VideoProcessor` initialization, increase `frame_skip` (e.g., to 3-5) to process fewer frames.
- **Use YOLO Nano:** Ensure you are using `yolo11n.pt` or `yolov8n.pt` (Nano models) which are optimized for CPU.
- **Reduce Resolution:** Process a lower-resolution input video.

### 3. CUDA out of memory (GPU users)

- **Use CPU Mode:** Set `device='cpu'` in your training command or configuration if GPU memory is insufficient.
- **Reduce Batch Size:** For training, decrease the `--batch` parameter.
- **Smaller Model:** Use a smaller YOLO model (e.g., `yolo11n.pt`).

### 4. No vehicles detected

- **Adjust Confidence Threshold:** Lower the `confidence_threshold` in the Streamlit app or `config.py`.
- **Video Quality:** Ensure the input video quality is sufficient and vehicles are clearly visible.
- **Model Path:** Verify that the YOLO model file (`.pt`) exists and its path is correctly specified.

### 5. Import errors

- **Virtual Environment:** Confirm that your Python virtual environment is activated.
- **Reinstall Dependencies:** Run `pip install -r requirements.txt` again to ensure all packages are correctly installed.

## 📖 API Reference

For developers looking to integrate or extend UrbanFlow, here's a brief overview of key classes:

### `VideoProcessor` Class

Orchestrates the entire video analysis pipeline.

```python
class VideoProcessor:
    def __init__(
        self,
        video_path: str,              # Path to the input video file
        output_path: str = "urbanflow_output.mp4", # Path for the processed output video
        model_path: str = None,        # Path to YOLO model weights (e.g., "yolo11n.pt")
        frame_skip: int = 1,          # Process every Nth frame (1 for all frames)
        confidence_threshold: float = None # Detection confidence threshold (0.0-1.0)
    )

    def process_video(
        self,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[str, str]:
        """
        Processes the video frame by frame, applies all detection and tracking logic,
        and generates the output video and violation log.
        Returns a tuple: (csv_log_path, output_video_path).
        """
```

### `VehicleDetector` Class

Handles YOLO-based vehicle detection.

```python
class VehicleDetector:
    def __init__(
        self,
        model_path: str,              # Path to YOLO model weights
        confidence_threshold: float,  # Detection confidence threshold
        classes_to_detect: List[str]  # List of class names to detect
    )

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Performs vehicle detection on a single frame.
        Returns a list of dictionaries, each representing a detected vehicle.
        """

    def get_vehicle_count(self, detections: List[Dict]) -> Dict:
        """
        Counts vehicles by class from a list of detections.
        Returns a dictionary with class-wise and total counts.
        """

    def get_plate_region(self, detection: Dict) -> Optional[Tuple[int, int, int, int]]:
        """
        Extracts the simulated number plate region from a vehicle detection bounding box.
        """
```

### `LaneDetector` Class

Manages lane detection using OpenCV.

```python
class LaneDetector:
    def __init__(
        self,
        canny_low: int, canny_high: int, # Canny edge detection thresholds
        hough_rho: float, hough_theta: float, hough_threshold: int, # Hough Transform params
        hough_min_line_length: int, hough_max_line_gap: int
    )

    def set_roi_vertices(self, frame_height: int, frame_width: int):
        """
        Sets the Region of Interest (ROI) for lane detection based on frame dimensions.
        """

    def detect_lanes(self, frame: np.ndarray) -> Tuple[np.ndarray, List, Tuple]:
        """
        Detects lane lines and boundaries in a given frame.
        Returns an overlay image, detected lines, and lane boundaries.
        """

    def draw_lanes(self, frame: np.ndarray, lane_overlay: np.ndarray) -> np.ndarray:
        """
        Draws the detected lane lines onto the frame.
        """

    def draw_lane_boundaries(self, frame: np.ndarray, left_boundary: List, right_boundary: List) -> np.ndarray:
        """
        Draws the virtual lane boundaries on the frame.
        """
```

### `VehicleTracker` Class

Implements centroid-based object tracking.

```python
class VehicleTracker:
    def __init__(
        self,
        max_distance: int,    # Max distance between centroids for matching
        max_disappeared: int, # Max frames a track can be 'disappeared' before removal
        speed_smoothing: int  # Number of frames to smooth speed calculation
    )

    def update(self, detections: List[Dict]) -> Dict:
        """
        Updates the tracker with new detections.
        Returns a dictionary of tracked vehicles with their centroids, speeds, etc.
        """

    def check_rash_driving(self, object_id: int, speed_threshold: float, consecutive_frames: int) -> bool:
        """
        Checks if a tracked vehicle is exhibiting rash driving behavior.
        """

    def draw_tracks(self, frame: np.ndarray, tracks: Dict, show_id: bool = True, show_speed: bool = True) -> np.ndarray:
        """
        Draws tracking information (ID, speed) on the frame.
        """
```

### `ViolationLogger` Class

Manages logging of all traffic violations.

```python
class ViolationLogger:
    def __init__(self, log_file: str = "violations.csv"):
        """
        Initializes the logger with a specified CSV log file.
        """

    def log_lane_violation(self, **kwargs):
        """
        Logs a lane violation event.
        """

    def log_rash_driving(self, **kwargs):
        """
        Logs a rash driving event.
        """

    def log_plate_not_visible(self, **kwargs):
        """
        Logs a plate not visible event.
        """

    def save_to_csv(self) -> str:
        """
        Saves all accumulated violation logs to a CSV file.
        Returns the path to the saved CSV file.
        """

    def print_summary(self):
        """
        Prints a summary of all logged violations to the console.
        """
```

## 🤝 Contributing

We welcome contributions to UrbanFlow! If you have suggestions for improvements, new features, or bug fixes, please feel free to:

1. **Fork** the repository.

1. **Create a new branch** (`git checkout -b feature/YourFeature`).

1. **Make your changes** and ensure they adhere to the project's coding style.

1. **Commit your changes** (`git commit -m 'Add new feature'`).

1. **Push to the branch** (`git push origin feature/YourFeature`).

1. **Open a Pull Request** with a clear description of your changes.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Contact

For any questions or inquiries, please reach out to the project maintainer:

- **Shubham Kumar** - [GitHub Profile](https://github.com/shubham333k)

---

**UrbanFlow: Empowering Smarter Cities with AI.**
