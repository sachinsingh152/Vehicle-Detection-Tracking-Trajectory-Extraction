# Vehicle Detection, Tracking & Trajectory Extraction

Detects vehicles in a traffic video, assigns persistent tracking IDs, records full trajectories, and renders an annotated output video — using only pretrained models (no custom training).

---

## Model & Tracking Method

| Component | Choice | Detail |
|-----------|--------|--------|
| **Detector** | YOLOv8n (Ultralytics) | Pretrained on COCO — detects car, truck, bus, motorcycle, bicycle out-of-the-box |
| **Tracker** | ByteTrack | Two-stage IoU matching; robust to occlusion and brief disappearances |
| **Language** | Python 3.10 | OpenCV · Pandas · Matplotlib |

### Why ByteTrack?
Unlike trackers that only match high-confidence detections, ByteTrack uses **every** detection (including low-confidence ones) in a two-stage Hungarian matching process. This means a vehicle briefly hidden behind another car still gets re-identified correctly when it reappears.

### Detected Vehicle Classes (COCO IDs)
| Class | COCO ID |
|-------|---------|
| Bicycle | 1 |
| Car | 2 |
| Motorcycle | 3 |
| Bus | 5 |
| Truck | 7 |

---

## Project Structure

```
vehicle_tracking_project/
│
├── config.py          ← ALL user settings (video path, frame range, model, thresholds)
├── main.py            ← Command-line entry point
├── app.py             ← Streamlit web interface entry point
├── tracker.py         ← Detection + tracking loop, writes video + CSV
├── visualizer.py      ← Analysis plots and summary statistics
├── utils.py           ← Shared helpers (colors, drawing, video metadata)
├── notebook.ipynb     ← Jupyter notebook version (same logic, interactive)
├── requirements.txt   ← Python dependencies
└── README.md
```

---

## Output Format

### `output/annotated_output.mp4`
Frame-by-frame annotated video with:
- Colored bounding boxes (unique color per track ID)
- Label: `ID:<id> <class> <confidence>`
- Centroid dot
- Movement trail (last 40 centroids, thickens toward present)
- Frame counter and live vehicle count overlay

### `output/trajectories.csv`
One row per detected vehicle per frame.

| Column | Type | Description |
|--------|------|-------------|
| `frame` | int | Frame number (0-indexed from original video) |
| `track_id` | int | Persistent ID assigned by ByteTrack |
| `class_id` | int | COCO class integer |
| `class_name` | str | Human-readable class (car, truck, …) |
| `conf` | float | Detection confidence score (0–1) |
| `x1`, `y1` | float | Top-left bounding box corner (pixels) |
| `x2`, `y2` | float | Bottom-right bounding box corner (pixels) |
| `cx`, `cy` | float | Centroid of bounding box (pixels) |
| `bbox_w` | float | Bounding box width (pixels) |
| `bbox_h` | float | Bounding box height (pixels) |

### `output/trajectory_analysis.png`
4-panel analysis figure:
1. Vehicle count per frame (area chart)
2. Detections by class (bar chart)
3. Centroid trajectory map (top 30 longest tracks on dark background)
4. Track lifetime histogram (median and mean lines)

---

## Setup & Run

### Step 1 — Clone / copy the project
```
vehicle_tracking_project/
archive/
└── Vodra/
    └── North.mp4        ← your video goes here
```

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Configure
Open **`config.py`** and set:
```python
VIDEO_PATH  = "archive/Vodra/North.mp4"
START_FRAME = 0
END_FRAME   = 500    # -1 = process entire video
YOLO_MODEL  = "yolov8n.pt"
```

### Step 5 — Run
```bash
# Standard run (reads config.py)
python main.py

# Override config values from the command line
python main.py --start 100 --end 400 --model yolov8s.pt

# Run without opening a plot window (saves PNG only)
python main.py --no-plot-window
```

### Step 5 (alternative) — Streamlit Web Interface
Run the interactive web interface allowing you to upload videos and tweak parameters from the browser:
```bash
streamlit run app.py
```

### Step 5 (alternative) — Jupyter Notebook
```bash
pip install jupyter
jupyter notebook notebook.ipynb
```
Run all cells. Settings are in Cell 2.

---

## Command-Line Reference

```
python main.py [OPTIONS]

  --video   PATH    Path to input video (overrides config.py)
  --start   INT     START_FRAME
  --end     INT     END_FRAME (-1 = full video)
  --model   STR     YOLOv8 model: yolov8n.pt | yolov8s.pt | yolov8m.pt
  --conf    FLOAT   Confidence threshold
  --output  PATH    Output directory
  --no-plot-window  Save plot PNG but skip the GUI window
```

---

## Model Speed vs Accuracy

| Model | Approx CPU speed | mAP50-95 |
|-------|-----------------|----------|
| yolov8n.pt | ~15–20 FPS | 52.9 |
| yolov8s.pt | ~8–12 FPS | 57.7 |
| yolov8m.pt | ~4–6 FPS | 63.2 |
| yolov8l.pt | ~2–3 FPS | 67.2 |

For quick testing use `yolov8n.pt`. For best detection quality use `yolov8m.pt` or `yolov8l.pt`.

---

## Sample Usage After Getting the DataFrame

```python
import pandas as pd

df = pd.read_csv("output/trajectories.csv")

# All detections for a specific vehicle
vehicle_7 = df[df["track_id"] == 7]

# Only cars
cars = df[df["class_name"] == "car"]

# Peak congestion frame
peak_frame = df.groupby("frame")["track_id"].count().idxmax()

# Vehicles present in a specific frame range
clip = df[(df["frame"] >= 100) & (df["frame"] <= 200)]
```
