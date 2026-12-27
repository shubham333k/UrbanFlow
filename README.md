<div align="center">

# UrbanFlow

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-11%20Nano-green?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-orange?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/github/license/shubham333k/UrbanFlow?style=for-the-badge)

### *CPU-Friendly Traffic Video Analysis System*

<p>
  <a href="https://urbanflow-nrymomj4g9edgwhexv9jer.streamlit.app/">
    <img src="https://img.shields.io/badge/🌐_Open_Live_Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Live Demo"/>
  </a>
</p>

</div>

---

## 🚀 Live Demo

<div align="center">

| Service | Status | Link |
|---------|--------|------|
| **Streamlit Dashboard** | ![Live](https://img.shields.io/badge/Live-00C853?style=flat-square) | [Open App](https://urbanflow-nrymomj4g9edgwhexv9jer.streamlit.app/) |

**Upload any traffic video** and see real-time vehicle detection, density analysis, adaptive signal timing, lane violation & rash driving detection.

</div>

---

## Project Overview

UrbanFlow is a CPU-friendly computer vision system for traffic video analysis. It detects and counts vehicles, estimates traffic density, drives a rule-based adaptive signal timer, and flags lane violations, rash driving and (simulated) number-plate visibility issues. Everything is available through a Streamlit dashboard. Built as a B.Tech Major Project.

## Key Features

1. **Vehicle detection and classification:** YOLO11 Nano (Ultralytics, COCO-pretrained) detects cars, buses, trucks and motorcycles with bounding boxes and confidence scores. Custom-trained YOLO weights can be supplied through the config (`train.py` is included for fine-tuning).
2. **Vehicle counting:** per-frame total and class-wise counts, overlaid on the output video.
3. **Traffic density estimation:** vehicle counts are mapped to LOW / MEDIUM / HIGH density levels.
4. **Adaptive signal timing:** a rule-based controller sets the green-light duration from the density level, with a countdown timer on the video and signal changes logged to the console.
5. **Lane detection:** white-lane filtering, ROI masking, Canny edge detection and Hough transform.
6. **Lane violation detection:** vehicles crossing the virtual lane boundaries are flagged on the video and logged.
7. **Rash driving detection:** a custom centroid tracker estimates speed in pixels per frame; vehicles above a configurable threshold (default 15 px/frame) are flagged.
8. **Number-plate visibility check (simulated):** the lower 30% of each vehicle box is analysed for brightness/visibility as a stand-in for the plate region. This is not ANPR or OCR.
9. **Violation logging:** violations are exported to CSV (timestamp, frame number, vehicle ID, class, confidence, bounding box, details) with summary statistics.
10. **Annotated output video:** boxes, labels, counts, density level, signal countdown and violation markers (`urbanflow_output.mp4`).

| Density Level | Vehicle Count | Green Light Duration |
| --- | --- | --- |
| **LOW** | < 5 vehicles | 15 seconds |
| **MEDIUM** | 5 - 25 vehicles | 30 seconds |
| **HIGH** | > 25 vehicles | 45 seconds |

## Benchmarks

Measured with `urbanflow_benchmark.py` (no GPU).

| Metric | Result |
| --- | --- |
| Model | `yolo11n.pt` (COCO-pretrained) |
| Machine | 4-core Intel CPU, Python 3.14 |
| Test video | 768x432 @ 12 fps, 113 frames (short clip, sparse traffic) |
| Processing speed (median per frame) | 13.6 FPS (74 ms: YOLO 67 ms, lane detection 4 ms, tracking 0.1 ms) |
| End-to-end speed (incl. video writing and CSV) | 8.4 FPS |
| Memory (RSS) | 0.45 GB |

At this resolution the pipeline keeps up with sources of roughly 13 FPS or lower. For higher frame-rate videos, use the **Frame Skip** slider in the dashboard (default: process every 2nd frame).

Run it yourself: `python urbanflow_benchmark.py --video path/to/traffic.mp4`

## Limitations

- The model is COCO-pretrained. No mAP or accuracy evaluation has been done on traffic datasets.
- Lane, rash-driving and plate checks are rule-based heuristics without ground-truth evaluation. The rash-driving threshold is in pixels per frame, so it depends on video resolution and frame rate and may need tuning per camera.
- The centroid tracker can reassign vehicle IDs when vehicles are occluded or briefly lost, so per-vehicle violation counts are approximate.
- Lane detection assumes a fixed camera and visible white lane markings.
- The benchmark clip was sparse (density stayed LOW), so the MEDIUM/HIGH signal timings were not exercised in that run.

## Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Object detection | Ultralytics YOLO11 (PyTorch) |
| Computer vision | OpenCV (4.x and 5.x supported) |
| Object tracking | Custom centroid tracker |
| Data processing | Pandas, NumPy |
| Web UI | Streamlit |
| Charts | Plotly |

## Project Structure

| File / Folder | Description |
| --- | --- |
| `app.py` | Streamlit dashboard: video upload, live preview, signal display and violation analytics. |
| `processor.py` | `VideoProcessor`: runs detection, tracking, lane detection and violation logging per frame. |
| `config.py` | Central configuration: detection settings, density thresholds, UI settings and signal timing. |
| `utils/` | `vehicle_detector.py`, `lane_detector.py`, `tracker.py` (centroid tracker), `violation_logger.py`. |
| `train.py` | Script for fine-tuning custom YOLO models. |
| `urbanflow_benchmark.py` | Benchmark script: FPS, per-stage latency, density and violation statistics. |
| `requirements.txt` | Python dependencies. |
| `app_backup.py` | Earlier version of the app, kept for reference. |

## Architecture

<img width="624" height="1456" alt="urbanflow Architecture" src="https://github.com/user-attachments/assets/8d630554-2b9c-48e3-953b-644075990021" />

## Installation and Usage

1. **Clone the repository**
```bash
git clone https://github.com/shubham333k/UrbanFlow.git
cd UrbanFlow
```

2. **Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the dashboard**
```bash
streamlit run app.py
```

5. Open `http://localhost:8501`, upload a traffic video from the sidebar and click **INITIATE ANALYSIS**. YOLO weights are downloaded automatically on the first run.

## Screenshots

<img width="770" height="603" alt="Urbanflow Dashboard Screenshot2" src="https://github.com/user-attachments/assets/2c0c1af4-9e59-49a6-93a9-a0137e27097c" />
<img width="1365" height="651" alt="Urbanflow Dashboard Screenshot" src="https://github.com/user-attachments/assets/0aa43cc9-c986-47db-83e8-7f8fb8a98a10" />

## Contributing

Contributions are welcome. Fork the repository, create a feature branch, commit your changes and open a pull request with a clear description.

## 🚀 Live Demo

👉 [Click here to try UrbanFlow Live](https://urbanflow-nrymomj4g9edgwhexv9jer.streamlit.app/)

Upload any traffic video and see real-time vehicle detection, density analysis, adaptive signal timing, lane violation & rash driving detection.


## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Contact

**Shubham Kumar** - [GitHub](https://github.com/shubham333k)
