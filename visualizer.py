# visualizer.py
# ══════════════════════════════════════════════════════════════
#  All post-processing plots and summary statistics.
#  Takes the trajectory DataFrame and produces a 4-panel PNG.
# ══════════════════════════════════════════════════════════════

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path


def print_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of tracking results."""
    track_lengths = df.groupby("track_id")["frame"].count()

    print("\n[4/4] Summary")
    print("─" * 60)
    print(f"  Unique vehicles tracked : {df['track_id'].nunique()}")
    print(f"  Total detection rows    : {len(df):,}")
    print(f"  Frames with detections  : {df['frame'].nunique()}")
    print(f"  Track lifetime (frames) :")
    print(f"    min    = {track_lengths.min()}")
    print(f"    median = {track_lengths.median():.0f}")
    print(f"    mean   = {track_lengths.mean():.1f}")
    print(f"    max    = {track_lengths.max()}")
    print(f"\n  Detections per class:")
    class_counts = df.groupby("class_name")["track_id"].count().sort_values(ascending=False)
    for cls, cnt in class_counts.items():
        bar = "█" * int(cnt / max(class_counts) * 20)
        print(f"    {cls:<15} {bar} {cnt:,}")
    print("─" * 60)


def save_plots(df: pd.DataFrame, output_dir: str, W: int, H: int,
               show: bool = False) -> str:
    """
    Generate and save a 4-panel analysis figure.

    Panels
    ------
    1. Vehicle count per frame  (line/area chart)
    2. Detections by class      (bar chart)
    3. Centroid trajectory map  (top 30 longest tracks)
    4. Track lifetime histogram

    Parameters
    ----------
    df         : trajectory DataFrame from tracker.run_tracker()
    output_dir : folder to save the PNG
    W, H       : video width and height (for axis limits on trajectory map)
    show       : if True, open an interactive matplotlib window

    Returns
    -------
    str — absolute path to the saved PNG
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Vehicle Tracking — Analysis", fontsize=16, fontweight="bold", y=1.01)

    # ── 1. Vehicle count per frame ────────────────────────────
    ax1 = axes[0, 0]
    vpc = df.groupby("frame")["track_id"].count()
    ax1.fill_between(vpc.index, vpc.values, alpha=0.35, color="steelblue")
    ax1.plot(vpc.index, vpc.values, color="steelblue", linewidth=1.5)
    ax1.set_title("Vehicle Count per Frame")
    ax1.set_xlabel("Frame Number")
    ax1.set_ylabel("Vehicles Detected")
    ax1.grid(alpha=0.3)

    # ── 2. Detections per class ───────────────────────────────
    ax2 = axes[0, 1]
    palette = ["#4CAF50", "#2196F3", "#FF9800", "#E91E63", "#9C27B0"]
    class_counts = df.groupby("class_name")["track_id"].count().sort_values(ascending=False)
    class_counts.plot(kind="bar", ax=ax2,
                      color=palette[:len(class_counts)], edgecolor="white")
    ax2.set_title("Total Detections by Vehicle Class")
    ax2.set_xlabel("Class")
    ax2.set_ylabel("Total Detections")
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(axis="y", alpha=0.3)
    for bar in ax2.patches:
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f"{int(bar.get_height()):,}",
                 ha="center", va="bottom", fontsize=9)

    # ── 3. Centroid trajectory map ────────────────────────────
    ax3 = axes[1, 0]
    ax3.set_facecolor("#1a1a2e")
    cmap_t = cm.get_cmap("tab20", 20)
    track_lengths = df.groupby("track_id")["frame"].count()
    top_tracks = track_lengths.nlargest(30).index
    for i, tid in enumerate(top_tracks):
        tdf = df[df["track_id"] == tid].sort_values("frame")
        color = cmap_t(i % 20)
        ax3.plot(tdf["cx"], tdf["cy"], linewidth=1.3, color=color, alpha=0.8)
        # Start = white circle, End = star
        ax3.scatter(tdf["cx"].iloc[0],  tdf["cy"].iloc[0],
                    s=25, color="white", zorder=5)
        ax3.scatter(tdf["cx"].iloc[-1], tdf["cy"].iloc[-1],
                    s=35, marker="*", color=color, zorder=6)
    ax3.invert_yaxis()   # match image y-axis (0 at top)
    ax3.set_xlim(0, W)
    ax3.set_ylim(H, 0)
    ax3.set_title(f"Centroid Trajectories (top {len(top_tracks)} tracks by length)")
    ax3.set_xlabel("X (pixels)")
    ax3.set_ylabel("Y (pixels)")
    ax3.grid(alpha=0.12, color="white")

    # ── 4. Track lifetime histogram ───────────────────────────
    ax4 = axes[1, 1]
    ax4.hist(track_lengths.values, bins=30, color="#FF7043", edgecolor="white", alpha=0.85)
    ax4.axvline(track_lengths.median(), color="yellow", linestyle="--", linewidth=1.8,
                label=f"Median = {track_lengths.median():.0f} frames")
    ax4.axvline(track_lengths.mean(), color="cyan", linestyle=":", linewidth=1.5,
                label=f"Mean = {track_lengths.mean():.1f} frames")
    ax4.set_title("Track Lifetime Distribution")
    ax4.set_xlabel("Frames Tracked")
    ax4.set_ylabel("Number of Tracks")
    ax4.legend()
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = str(Path(output_dir) / "trajectory_analysis.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"\n[3/4] Plot  → {plot_path}")
    if show:
        plt.show()
    else:
        plt.close()
    return plot_path
