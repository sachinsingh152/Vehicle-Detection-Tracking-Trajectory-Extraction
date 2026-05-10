# config.py
# ══════════════════════════════════════════════════════════════
#  All user-facing settings live here.
#  Edit this file before running main.py or the notebook.
# ══════════════════════════════════════════════════════════════

# ── Input video ──────────────────────────────────────────────
VIDEO_PATH = "archive/Vodra/North.mp4"

# ── Frame range (0-indexed, inclusive) ───────────────────────
#    Set END_FRAME = -1 to process until the end of the video
START_FRAME = 0
END_FRAME   = 500

# ── Model ────────────────────────────────────────────────────
#    Options (trade speed for accuracy):
#      "yolov8n.pt"  — nano,   fastest,  ~52 mAP
#      "yolov8s.pt"  — small,  balanced, ~57 mAP
#      "yolov8m.pt"  — medium, accurate, ~63 mAP
#      "yolov8l.pt"  — large,  best,     ~67 mAP
YOLO_MODEL = "yolov8n.pt"

# ── Detection thresholds ─────────────────────────────────────
CONF_THRESHOLD = 0.35   # confidence  (lower → more detections, noisier)
IOU_THRESHOLD  = 0.45   # NMS overlap (lower → fewer merged boxes)

# ── Visual settings ───────────────────────────────────────────
TRAIL_LENGTH = 40       # frames of movement trail to draw behind each vehicle

# ── Output ────────────────────────────────────────────────────
OUTPUT_DIR = "output"   # all output files are written here

# ── COCO class IDs for vehicles ───────────────────────────────
#    Do not change unless you switch to a custom model.
VEHICLE_CLASSES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
