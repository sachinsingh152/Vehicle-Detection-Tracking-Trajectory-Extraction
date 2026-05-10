# tracker.py
# ══════════════════════════════════════════════════════════════
#  Core detection + tracking loop.
#  Reads video frames, runs YOLOv8 + ByteTrack, writes the
#  annotated video, and returns raw detection records.
# ══════════════════════════════════════════════════════════════

import cv2
import pandas as pd
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

from utils import draw_annotations, get_video_info, validate_frame_range


def run_tracker(
    video_path      : str,
    start_frame     : int,
    end_frame       : int,
    conf_threshold  : float,
    iou_threshold   : float,
    yolo_model      : str,
    output_dir      : str,
    trail_length    : int,
    vehicle_classes : dict,
) -> pd.DataFrame:
    """
    Run YOLOv8 detection + ByteTrack on [start_frame, end_frame] of video_path.

    Writes
    ------
    <output_dir>/annotated_output.mp4   — frame-by-frame annotated video
    <output_dir>/trajectories.csv       — one row per detection per frame

    Returns
    -------
    pd.DataFrame with columns:
        frame, track_id, class_id, class_name, conf,
        x1, y1, x2, y2, cx, cy, bbox_w, bbox_h
    """
    out_dir   = Path(output_dir)
    out_video = str(out_dir / "annotated_output.mp4")
    out_csv   = str(out_dir / "trajectories.csv")

    # ── Video metadata ────────────────────────────────────────
    info = get_video_info(video_path)
    total_frames = info["total_frames"]
    fps          = info["fps"]
    W, H         = info["width"], info["height"]

    start_frame, end_frame = validate_frame_range(start_frame, end_frame, total_frames)
    n_frames = end_frame - start_frame + 1

    print("─" * 60)
    print(f"  Video       : {video_path}")
    print(f"  Resolution  : {W}×{H}  |  FPS: {fps:.2f}  |  Total: {total_frames} frames")
    print(f"  Processing  : frames {start_frame} → {end_frame}  ({n_frames} frames)")
    print(f"  Output dir  : {out_dir.resolve()}")
    print("─" * 60)

    # ── Load model ────────────────────────────────────────────
    print(f"\n[1/3] Loading {yolo_model} ...")
    model = YOLO(yolo_model)
    print(f"      Ready — {len(model.names)} COCO classes")

    # ── Open capture + writer ─────────────────────────────────
    print(f"\n[2/3] Processing frames ...")
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, fps, (W, H))

    records    = []
    trail_dict = defaultdict(list)   # track_id -> [(cx,cy), ...]
    frame_idx  = start_frame
    processed  = 0

    while cap.isOpened() and frame_idx <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Detect + track ────────────────────────────────────
        results = model.track(
            frame,
            persist  = True,               # keep ByteTrack state between frames
            tracker  = "bytetrack.yaml",
            conf     = conf_threshold,
            iou      = iou_threshold,
            classes  = list(vehicle_classes.keys()),
            verbose  = False,
        )

        res = results[0]
        boxes, track_ids, class_ids, confs = [], [], [], []

        if res.boxes is not None and res.boxes.id is not None:
            xyxy     = res.boxes.xyxy.cpu().numpy()
            ids      = res.boxes.id.cpu().numpy().astype(int)
            cls_arr  = res.boxes.cls.cpu().numpy().astype(int)
            conf_arr = res.boxes.conf.cpu().numpy()

            for box, tid, cid, conf in zip(xyxy, ids, cls_arr, conf_arr):
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                boxes.append(box)
                track_ids.append(tid)
                class_ids.append(cid)
                confs.append(conf)

                # Update trail (sliding window)
                trail_dict[tid].append((int(cx), int(cy)))
                if len(trail_dict[tid]) > trail_length:
                    trail_dict[tid].pop(0)

                # Append CSV record
                records.append({
                    "frame"     : frame_idx,
                    "track_id"  : int(tid),
                    "class_id"  : int(cid),
                    "class_name": vehicle_classes.get(cid, model.names[cid]),
                    "conf"      : round(float(conf), 4),
                    "x1"        : round(float(x1), 2),
                    "y1"        : round(float(y1), 2),
                    "x2"        : round(float(x2), 2),
                    "y2"        : round(float(y2), 2),
                    "cx"        : round(float(cx), 2),
                    "cy"        : round(float(cy), 2),
                    "bbox_w"    : round(float(x2 - x1), 2),
                    "bbox_h"    : round(float(y2 - y1), 2),
                })

        # ── Annotate frame ────────────────────────────────────
        annotated = draw_annotations(
            frame, boxes, track_ids, class_ids, confs,
            trail_dict, vehicle_classes, model.names
        )
        cv2.putText(
            annotated,
            f"Frame {frame_idx}  |  Vehicles: {len(boxes)}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA
        )
        writer.write(annotated)

        frame_idx += 1
        processed += 1

        if processed % 50 == 0:
            pct = processed / n_frames * 100
            print(f"      [{pct:5.1f}%]  frame {frame_idx-1}  |  detections: {len(records)}")

    cap.release()
    writer.release()
    print(f"      Done — {processed} frames, {len(records)} detections")
    print(f"      Video → {out_video}")

    # ── Save CSV ──────────────────────────────────────────────
    df = pd.DataFrame(records).sort_values(["frame", "track_id"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"      CSV   → {out_csv}  ({len(df):,} rows)")

    return df
