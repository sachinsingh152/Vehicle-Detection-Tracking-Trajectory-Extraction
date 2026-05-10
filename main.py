# main.py
# ══════════════════════════════════════════════════════════════
#  Entry point — reads config.py, runs tracker, saves plots.
#
#  Run:
#      python main.py
#
#  Or override any config value from the command line:
#      python main.py --video archive/Vodra/North.mp4 \
#                     --start 0 --end 300 --model yolov8s.pt
# ══════════════════════════════════════════════════════════════

import argparse
from pathlib import Path

import config
from tracker    import run_tracker
from visualizer import save_plots, print_summary
from utils      import get_video_info


def parse_args():
    p = argparse.ArgumentParser(
        description="Vehicle Detection, Tracking & Trajectory Extraction"
    )
    p.add_argument("--video",  type=str,   default=None, help="Override VIDEO_PATH in config.py")
    p.add_argument("--start",  type=int,   default=None, help="Override START_FRAME")
    p.add_argument("--end",    type=int,   default=None, help="Override END_FRAME (-1 = full video)")
    p.add_argument("--model",  type=str,   default=None, help="Override YOLO_MODEL")
    p.add_argument("--conf",   type=float, default=None, help="Override CONF_THRESHOLD")
    p.add_argument("--output", type=str,   default=None, help="Override OUTPUT_DIR")
    p.add_argument("--no-plot-window", action="store_true",
                   help="Save plot PNG but do not open a GUI window")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Resolve settings (CLI overrides config.py) ────────────
    video_path     = args.video  or config.VIDEO_PATH
    start_frame    = args.start  if args.start is not None else config.START_FRAME
    end_frame      = args.end    if args.end   is not None else config.END_FRAME
    yolo_model     = args.model  or config.YOLO_MODEL
    conf_threshold = args.conf   or config.CONF_THRESHOLD
    output_dir     = args.output or config.OUTPUT_DIR
    show_plot      = not args.no_plot_window

    # ── Create output directory ───────────────────────────────
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Run tracker ───────────────────────────────────────────
    df = run_tracker(
        video_path      = video_path,
        start_frame     = start_frame,
        end_frame       = end_frame,
        conf_threshold  = conf_threshold,
        iou_threshold   = config.IOU_THRESHOLD,
        yolo_model      = yolo_model,
        output_dir      = output_dir,
        trail_length    = config.TRAIL_LENGTH,
        vehicle_classes = config.VEHICLE_CLASSES,
    )

    # ── Plots ─────────────────────────────────────────────────
    info = get_video_info(video_path)
    save_plots(df, output_dir, info["width"], info["height"], show=show_plot)

    # ── Summary ───────────────────────────────────────────────
    print_summary(df)

    print(f"\n  All outputs saved to: {Path(output_dir).resolve()}\n")
    return df


if __name__ == "__main__":
    main()
