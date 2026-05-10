# utils.py
# ══════════════════════════════════════════════════════════════
#  Shared helper functions used by tracker.py and visualizer.py
# ══════════════════════════════════════════════════════════════

import cv2
import numpy as np
import matplotlib.cm as cm
from pathlib import Path


def id_to_color(track_id: int) -> tuple:
    """
    Map an integer track ID to a consistent BGR color.
    Uses matplotlib tab20 so up to 20 IDs get distinct colors,
    then cycles. Same ID always returns the same color.
    """
    cmap = cm.get_cmap("tab20", 20)
    rgba = cmap(int(track_id) % 20)
    return (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))  # BGR


def draw_annotations(frame, boxes, track_ids, class_ids, confs,
                     trail_dict, vehicle_classes, model_names):
    """
    Draw bounding boxes, labels, centroid dots, and movement trails
    onto a single video frame. Returns the annotated frame.

    Parameters
    ----------
    frame           : BGR numpy array (H, W, 3)
    boxes           : list of [x1,y1,x2,y2] arrays
    track_ids       : list of int track IDs
    class_ids       : list of int COCO class IDs
    confs           : list of float confidence scores
    trail_dict      : dict  track_id -> list of (cx, cy) tuples
    vehicle_classes : dict  cid -> class name string
    model_names     : YOLO model.names fallback dict
    """
    overlay = frame.copy()

    for box, tid, cid, conf in zip(boxes, track_ids, class_ids, confs):
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        color  = id_to_color(tid)
        label  = vehicle_classes.get(cid, model_names[cid])

        # ── Semi-transparent filled box ──────────────────────
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
        overlay = frame.copy()

        # ── Solid border ─────────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Label pill ───────────────────────────────────────
        txt = f"ID:{tid} {label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, txt, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Centroid dot ──────────────────────────────────────
        cv2.circle(frame, (cx, cy), 4, color, -1)

        # ── Movement trail ────────────────────────────────────
        trail = trail_dict.get(tid, [])
        for i in range(1, len(trail)):
            if trail[i - 1] is None or trail[i] is None:
                continue
            thickness = max(1, int(3 * i / len(trail)))
            cv2.line(frame, trail[i - 1], trail[i], color, thickness)

    return frame


def get_video_info(video_path: str) -> dict:
    """
    Open a video file and return its basic metadata as a dict.
    Raises FileNotFoundError if the path cannot be opened.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: '{video_path}'\n"
                                f"  Check the path and file format.")
    info = {
        "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps"         : cap.get(cv2.CAP_PROP_FPS),
        "width"       : int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height"      : int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration_s"] = info["total_frames"] / max(info["fps"], 1)
    cap.release()
    return info


def validate_frame_range(start: int, end: int, total: int) -> tuple:
    """
    Clamp and validate START_FRAME / END_FRAME against total frames.
    Returns (start, end) after clamping.
    """
    if end == -1 or end >= total:
        end = total - 1
    if start < 0:
        start = 0
    if start > end:
        raise ValueError(
            f"Invalid frame range: START_FRAME={start} > END_FRAME={end}"
        )
    return start, end
