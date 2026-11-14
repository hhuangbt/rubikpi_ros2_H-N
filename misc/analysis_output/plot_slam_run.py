#!/usr/bin/env python3
"""
Plot one HW3 EKF-SLAM run: the estimated robot path (one colour per lap), the estimated
landmark map with 95% covariance ellipses (last lap solid, earlier laps faded), and the
ground-truth tag positions with each tag's error.

  python3 plot_slam_run.py hw2_trajectory_<stamp>.csv hw3_landmarks_<stamp>.csv \
      --square-ft 4 --arena-ft 8 --out slam_run.png
  octagon (or any path): draw the planned path from its waypoint file (in ft) instead of the square
  python3 plot_slam_run.py ... --square-ft 4 --arena-ft 8 --waypoints hw3_octagon_4ft.txt

Frame: the map frame is the robot's start pose. Give where the robot centre actually started
(measured, in the ground-truth frame) with --start-x/--start-y (m) and --start-yaw (deg); the
estimated path and map are moved into the ground-truth frame with it. Default: exactly at the
square's (0, 0) corner facing +x. The arena is centred on the square.
Ground truth: two tags per corner of the square, on the arena wall straight out from it.
Also writes <out>_errors.csv: per-lap, per-tag error and the average.
"""
import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle

FT = 0.3048
CHI2_95_2DOF = 5.991          # 95% of a 2D Gaussian lies inside this Mahalanobis distance squared
LAP_COLOURS = ["#7f7f7f", "#1f5bd6", "#e8700a", "#1a9e4a", "#8e44c9", "#c0392b"]


def ground_truth(square, arena):
    """Tag positions (m): two per square corner, on the arena wall straight out from the corner."""
    out = (arena - square) / 2          # corner -> wall distance
    s = square
    return {
        3: (0.0, -out), 7: (-out, 0.0),          # start corner (0, 0)
        0: (s, -out), 8: (s + out, 0.0),         # corner (s, 0)
        4: (s + out, s), 1: (s, s + out),        # corner (s, s)
        5: (0.0, s + out), 2: (-out, s),         # corner (0, s)
    }


# tags on each wall, in order along the wall going round the arena counter-clockwise
WALLS = [("bottom", (3, 0)), ("right", (8, 4)), ("top", (1, 5)), ("left", (2, 7))]
TRUE_WALL_DIR = {"bottom": (1.0, 0.0), "right": (0.0, 1.0), "top": (-1.0, 0.0), "left": (0.0, -1.0)}


def estimated_arena(tags):
    """
    Arena outline from the estimated tags: each wall is the line through its two tags (or, with only
    one tag seen, through that tag parallel to the opposite wall). Corners = where neighbouring walls
    meet. tags: {tag_id: (x, y)}. Returns the 4 corners, or None if a wall has no tag at all.
    """
    lines = {}
    for name, (a, b) in WALLS:
        if a in tags and b in tags:
            d = np.subtract(tags[b], tags[a])
            lines[name] = (np.array(tags[a]), d / np.linalg.norm(d))
    for i, (name, (a, b)) in enumerate(WALLS):
        if name in lines:
            continue
        seen = [t for t in (a, b) if t in tags]
        if not seen:
            return None
        opposite = WALLS[(i + 2) % 4][0]
        d = -lines[opposite][1] if opposite in lines else np.array(TRUE_WALL_DIR[name])
        lines[name] = (np.array(tags[seen[0]]), d)

    corners = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[WALLS[i][0]], lines[WALLS[(i + 1) % 4][0]]
        t, _ = np.linalg.solve(np.column_stack([d1, -d2]), p2 - p1)     # p1 + t d1 = p2 + u d2
        corners.append(p1 + t * d1)
    return corners


def best_fit_start(est, true):
    """
    The start pose (x, y, yaw) that, used as the map-to-arena transform, puts the estimated tags as
    close as possible to the true ones (least squares rotation + shift). est, true: lists of (x, y).
    """
    E, T = np.array(est), np.array(true)
    me, mt = E.mean(0), T.mean(0)
    U, _, Vt = np.linalg.svd((E - me).T @ (T - mt))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    shift = mt - R @ me
    return shift[0], shift[1], math.atan2(R[1, 0], R[0, 0])


def to_truth_frame(x, y, start):
    """Map-frame point(s) -> ground-truth frame, given the measured start pose (x, y, yaw)."""
    sx, sy, syaw = start
    c, s = math.cos(syaw), math.sin(syaw)
    return sx + c * x - s * y, sy + s * x + c * y


def read_waypoints_ft(path):
    """(x, y) of each waypoint in a waypoint file written in feet, converted to metres."""
    pts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                x, y, _ = (float(v) for v in line.split(','))
                pts.append((x * FT, y * FT))
    return pts


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def last_snapshot_per_lap(marks):
    """{lap: {tag_id: row}} using the last snapshot written in each lap."""
    out = {}
    for lap in sorted({int(r["lap"]) for r in marks}):
        rows = [r for r in marks if int(r["lap"]) == lap]
        t_last = max(float(r["time"]) for r in rows)
        out[lap] = {int(r["tag_id"]): r for r in rows if float(r["time"]) == t_last}
    return out


def label_outside(ax, text, x, y, cov, centre, **kw):
    """
    Put a tag label just outside its 95% ellipse, on the side facing away from `centre` (the middle
    of the path), so it does not sit on the ellipse, the estimate or the true-position marker.
    """
    u = np.array([x - centre[0], y - centre[1]])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([0.0, 1.0])
    # distance from the centre to the ellipse edge along u: edge where u^T (k*cov)^-1 u * r^2 = 1
    r = 1.0 / math.sqrt(u @ np.linalg.inv(CHI2_95_2DOF * cov) @ u)
    px, py = x + u[0] * (r + 0.03), y + u[1] * (r + 0.03)
    ha = "left" if u[0] > 0.3 else "right" if u[0] < -0.3 else "center"
    va = "bottom" if u[1] > 0.3 else "top" if u[1] < -0.3 else "center"
    ax.text(px, py, text, ha=ha, va=va, zorder=8, **kw)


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
    ap.add_argument("--start-x", type=float, default=0.0)
    ap.add_argument("--start-y", type=float, default=0.0)
    ap.add_argument("--start-yaw", type=float, default=0.0)
    ap.add_argument("--waypoints", default=None, help="waypoint file in ft: drawn as the planned path")
    ap.add_argument("--error-align", choices=["bestfit", "start"], default="bestfit",
                    help="how the error table lines the map up with the ground truth. bestfit (default): "
                         "first apply the rotation + shift that best fits the last lap's tags to the true "
                         "tags. start: only the measured start pose. The plot itself always uses the "
                         "measured start pose.")
    ap.add_argument("--out", default="slam_run.png",
                    help="output image path, e.g. analysis_output/square_run.png (folders are created); "
                         "the errors CSV is written next to it as <name>_errors.csv")
    args = ap.parse_args()
    start = (args.start_x, args.start_y, math.radians(args.start_yaw))
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    path = read_rows(args.trajectory)
    laps = last_snapshot_per_lap(read_rows(args.landmarks))
    side, arena = args.square_ft * FT, args.arena_ft * FT
    truth = ground_truth(side, arena)
    for lap_rows in laps.values():
        for r in lap_rows.values():
            r["x"], r["y"] = to_truth_frame(float(r["x"]), float(r["y"]), start)
            cov = np.array([[float(r["var_x"]), float(r["cov_xy"])], [float(r["cov_xy"]), float(r["var_y"])]])
            c, s_ = math.cos(start[2]), math.sin(start[2])
            rot = np.array([[c, -s_], [s_, c]])
            cov = rot @ cov @ rot.T
            r["var_x"], r["cov_xy"], r["var_y"] = cov[0, 0], cov[0, 1], cov[1, 1]
    lap_ids = sorted(laps)
    lap_ends = [max(float(r["time"]) for r in laps[lap].values()) for lap in lap_ids]

    # ---- errors vs ground truth, per lap. Only the error table uses the best fit: one rotation +
    #      shift, from the last lap's tags, applied to every lap's tags before measuring.
    fit = (0.0, 0.0, 0.0)
    if args.error_align == "bestfit":
        last_tags = laps[lap_ids[-1]]
        used = [t for t in sorted(last_tags) if t in truth]
        fit = best_fit_start([(float(last_tags[t]["x"]), float(last_tags[t]["y"])) for t in used],
                             [truth[t] for t in used])
    err_rows, avg_by_lap = [], {}
    for lap in lap_ids:
        errs = []
        for tag_id, r in sorted(laps[lap].items()):
            if tag_id not in truth:
                continue
            ex, ey = to_truth_frame(float(r["x"]), float(r["y"]), fit)
            tx, ty = truth[tag_id]
            e = math.hypot(ex - tx, ey - ty)
            errs.append(e)
            err_rows.append([lap, tag_id, f"{ex:.4f}", f"{ey:.4f}", f"{tx:.4f}", f"{ty:.4f}", f"{e:.4f}"])
        avg_by_lap[lap] = sum(errs) / len(errs) if errs else float("nan")
    err_path = args.out.rsplit(".", 1)[0] + "_errors.csv"
    with open(err_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lap", "tag_id", "aligned_x", "aligned_y", "true_x", "true_y", "error_m"])
        w.writerows(err_rows)

    fig = plt.figure(figsize=(14, 9.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.15], wspace=0.04)
    ax = fig.add_subplot(grid[0])
    panel = fig.add_subplot(grid[1])
    panel.axis("off")
    arena_handles, path_handles, tag_handles = [], [], []

    # ---- arena and planned square
    offset = (arena - side) / 2
    ax.add_patch(Rectangle((-offset, -offset), arena, arena, fill=False, ls=":", ec="0.55", lw=1.4))
    arena_handles.append(Line2D([], [], ls=":", color="0.55", lw=1.4,
                                label=f"true {args.arena_ft:g} x {args.arena_ft:g} ft arena"))
    if args.waypoints:
        wx, wy = zip(*read_waypoints_ft(args.waypoints))
        ax.plot(wx, wy, "--", color="0.35", lw=1.3)
        path_handles.append(Line2D([], [], ls="--", color="0.35", lw=1.3, label="planned path"))
    else:
        ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], "--", color="0.35", lw=1.3)
        path_handles.append(Line2D([], [], ls="--", color="0.35", lw=1.3,
                                   label=f"planned {args.square_ft:g} x {args.square_ft:g} ft square"))

    # ---- estimated path, split into laps. Lap 0 is only the map snapshot taken after the start
    #      scan, not a lap: whatever the robot did before it is drawn as part of lap 1.
    t = np.array([float(r["time"]) for r in path])
    x, y = to_truth_frame(np.array([float(r["x"]) for r in path]),
                          np.array([float(r["y"]) for r in path]), start)
    lap_start = 0.0
    for lap, end in zip(lap_ids, lap_ends):
        if lap == 0:
            continue
        sel = (t >= lap_start) & (t <= end + 1e-6)
        if sel.any():
            colour = LAP_COLOURS[lap % len(LAP_COLOURS)]
            ax.plot(x[sel], y[sel], "-", color=colour, lw=2.0, alpha=0.9)
            path_handles.append(Line2D([], [], color=colour, lw=2.0, label=f"estimated path, lap {lap}"))
        lap_start = end
    ax.plot(x[0], y[0], "ko", ms=7, zorder=5)
    path_handles.append(Line2D([], [], marker="o", color="k", ls="", ms=7, label="start"))

    # ---- ground truth
    for tag_id, (gx, gy) in truth.items():
        ax.plot(gx, gy, "x", color="k", ms=9, mew=2, zorder=6)
    tag_handles.append(Line2D([], [], marker="x", color="k", ls="", ms=9, mew=2, label="true position"))

    # ---- landmarks: earlier laps faded, last lap solid with ID, error line to the truth
    last = lap_ids[-1]
    for lap in lap_ids:
        is_last = lap == last
        colour = LAP_COLOURS[lap % len(LAP_COLOURS)]
        for tag_id, r in laps[lap].items():
            lx, ly = float(r["x"]), float(r["y"])
            cov = np.array([[float(r["var_x"]), float(r["cov_xy"])],
                            [float(r["cov_xy"]), float(r["var_y"])]])
            if is_last:
                ax.add_patch(covariance_ellipse(lx, ly, cov, colour, 1.0))
                ax.plot(lx, ly, "s", color=colour, ms=6, zorder=5)
                if tag_id in truth:
                    gx, gy = truth[tag_id]
                    ax.plot([lx, gx], [ly, gy], "-", color="crimson", lw=1, zorder=3)
                    e = math.hypot(lx - gx, ly - gy)
                    label_outside(ax, f"tag {tag_id}", lx, ly, cov, (side / 2, side / 2),
                                  fontsize=9, fontweight="bold")
            else:
                ax.plot(lx, ly, "o", mfc="none", mec="k", mew=1.1, ms=5, zorder=4)   # under the square and X
    for tag_id, (gx, gy) in truth.items():
        if tag_id not in laps[last]:
            ax.annotate(f"tag {tag_id}", (gx, gy), xytext=(7, 4),
                        textcoords="offset points", fontsize=8.5, color="0.4")
    tag_handles += [
        Line2D([], [], marker="s", color=LAP_COLOURS[last % len(LAP_COLOURS)], ls="", ms=7,
               label=f"estimate after lap {last}, 95% ellipse"),
        Line2D([], [], marker="o", mfc="none", mec="k", mew=1.1, ls="", ms=5, label="estimates after earlier laps"),
        Line2D([], [], color="crimson", lw=1.2, label="error to true position"),
    ]

    arena_est = estimated_arena({t: (float(r["x"]), float(r["y"])) for t, r in laps[last].items()})
    arena_note = ""
    if arena_est is not None:
        cx, cy = zip(*(arena_est + arena_est[:1]))
        ax.plot(cx, cy, "-", color="purple", lw=1.4, alpha=0.8)
        arena_handles.append(Line2D([], [], color="purple", lw=1.4, alpha=0.8,
                                    label="estimated arena"))
        sides = [np.linalg.norm(arena_est[(i + 1) % 4] - arena_est[i]) / FT for i in range(4)]
        arena_note = ("\n\nestimated arena sides (ft)\n  " + ", ".join(f"{v:.1f}" for v in sides)
                      + f"\n  (true {args.arena_ft:g})")
        print("estimated arena sides (ft), bottom/right/top/left:", ", ".join(f"{v:.2f}" for v in sides))
    # per-tag error table: one row per tag, one column per lap (scan = after the start scan)
    errors = {(int(r[0]), int(r[1])): float(r[6]) for r in err_rows}
    table_laps = [lap for lap in lap_ids if lap != 0]          # lap 0 = map after the start scan, not a lap
    head = "".join(f"{f'lap {lap}':>7s}" for lap in table_laps)
    rows = [f"tag {tag_id}" + "".join(f"{errors[(lap, tag_id)] * 100:7.1f}" if (lap, tag_id) in errors else f"{'-':>7s}"
                                      for lap in table_laps)
            for tag_id in sorted(truth)]
    avg = "avg  " + "".join(f"{avg_by_lap[lap] * 100:7.1f}" for lap in table_laps)
    if args.error_align == "bestfit":
        align_note = (f"errors after best-fit alignment\nto the true tags (lap {lap_ids[-1]}):\n"
                      f"  rotation {math.degrees(fit[2]):+.1f} deg,\n  shift ({fit[0] * 100:+.0f}, {fit[1] * 100:+.0f}) cm\n\n")
    else:
        align_note = "errors with the start pose only\n\n"
    summary = ("tag error vs ground truth (cm)\n" + align_note + "     " + head + "\n" + "\n".join(rows)
               + "\n" + "-" * (5 + 7 * len(table_laps)) + "\n" + avg
               + "\n\n- = not seen yet" + arena_note)

    pad = 0.35
    ax.set_xlim(-offset - pad, arena - offset + pad)
    ax.set_ylim(-offset - pad - 0.12, arena - offset + pad + 0.12)     # room for labels outside the ellipses
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("EKF-SLAM: estimated path and landmark map vs ground truth")

    # legends grouped in the side panel, stacked top to bottom, then the summary under them
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y = 1.0
    for title, handles in (("Arena", arena_handles), ("Robot path", path_handles), ("Tags", tag_handles)):
        leg = panel.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(0.0, y),
                           fontsize=9.5, title_fontproperties={"weight": "bold", "size": 10},
                           alignment="left", frameon=False, borderaxespad=0.0)
        panel.add_artist(leg)
        fig.canvas.draw()
        y = leg.get_window_extent(renderer).transformed(panel.transAxes.inverted()).y0 - 0.03
    panel.text(0.0, y, summary, transform=panel.transAxes, fontsize=9.5, va="top", family="monospace",
               bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out} and {err_path}")
    for lap in lap_ids:
        print(f"{'start scan' if lap == 0 else f'lap {lap}'}: average tag error {avg_by_lap[lap] * 100:.1f} cm")


if __name__ == "__main__":
    main()