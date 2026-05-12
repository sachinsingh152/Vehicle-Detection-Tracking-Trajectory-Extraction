
VIDEO_PATH = "120678-721759752.mp4"

START_FRAME = 0
END_FRAME   = 100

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
