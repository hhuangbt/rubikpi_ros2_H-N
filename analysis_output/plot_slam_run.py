#!/usr/bin/env python3
"""
Plot one HW3 EKF-SLAM run: the estimated robot path (one colour per lap) and the estimated
landmark map with 95% covariance ellipses (last lap solid, earlier laps faded).

  python3 plot_slam_run.py hw2_trajectory_<stamp>.csv hw3_landmarks_<stamp>.csv \
      --square-ft 4 --arena-ft 8 --out slam_run.png

The square path starts at (0, 0) facing +x; the arena is drawn centred on it.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

FT = 0.3048
CHI2_95_2DOF = 5.991          # 95% of a 2D Gaussian lies inside this Mahalanobis distance squared
LAP_COLOURS = ["#2a6fdb", "#d9822b", "#2e9e5b", "#9b51e0", "#c0392b"]


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def covariance_ellipse(x, y, cov, colour, alpha):
    """95% confidence ellipse for a 2x2 covariance."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
    width, height = 2 * np.sqrt(CHI2_95_2DOF * eigvals[::-1])
    return Ellipse((x, y), width, height, angle=angle, fill=False, ec=colour, lw=1.2, alpha=alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory")
    ap.add_argument("landmarks")
    ap.add_argument("--square-ft", type=float, default=4.0)
    ap.add_argument("--arena-ft", type=float, default=8.0)
    ap.add_argument("--out", default="slam_run.png")
    args = ap.parse_args()

    path = read_rows(args.trajectory)
    marks = read_rows(args.landmarks)

    # lap boundaries = the times the landmark snapshots were written
    lap_ends = sorted({float(r["time"]) for r in marks})
    laps = sorted({int(r["lap"]) for r in marks})

    fig, ax = plt.subplots(figsize=(8, 8))

    # arena and planned square
    side = args.square_ft * FT
    arena = args.arena_ft * FT
    offset = (arena - side) / 2
    ax.add_patch(Rectangle((-offset, -offset), arena, arena, fill=False, ls=":", ec="0.55", lw=1.2,
                           label=f"{args.arena_ft:g} x {args.arena_ft:g} ft arena"))
    ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], "--", color="0.35", lw=1.2,
            label=f"planned {args.square_ft:g} x {args.square_ft:g} ft square")

    # estimated path, split into laps
    t = np.array([float(r["time"]) for r in path])
    x = np.array([float(r["x"]) for r in path])
    y = np.array([float(r["y"]) for r in path])
    start = 0.0
    for i, end in enumerate(lap_ends):
        sel = (t >= start) & (t <= end + 1e-6)
        ax.plot(x[sel], y[sel], "-", color=LAP_COLOURS[i % len(LAP_COLOURS)], lw=1.6,
                label=f"estimated path, lap {i + 1}")
        start = end
    ax.plot(x[0], y[0], "ko", ms=6, zorder=5, label="start")

    # landmarks: earlier laps faded, last lap solid with ID labels
    for lap in laps:
        last = lap == laps[-1]
        colour = LAP_COLOURS[(lap - 1) % len(LAP_COLOURS)]
        for r in (r for r in marks if int(r["lap"]) == lap):
            lx, ly = float(r["x"]), float(r["y"])
            cov = np.array([[float(r["var_x"]), float(r["cov_xy"])],
                            [float(r["cov_xy"]), float(r["var_y"])]])
            ax.add_patch(covariance_ellipse(lx, ly, cov, colour, 1.0 if last else 0.35))
            ax.plot(lx, ly, "s" if last else ".", color=colour, ms=6 if last else 5,
                    alpha=1.0 if last else 0.5, zorder=4)
            if last:
                ax.annotate(f"tag {r['tag_id']}", (lx, ly), xytext=(6, 6), textcoords="offset points",
                            fontsize=9, fontweight="bold")
    ax.plot([], [], "s", color="0.2", label="landmark (last lap), 95% ellipse")
    ax.plot([], [], ".", color="0.6", label="landmark (earlier laps)")

    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("EKF-SLAM: estimated path and landmark map")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.95)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()