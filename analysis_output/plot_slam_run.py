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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Rectangle

FT = 0.3048
CHI2_95_2DOF = 5.991          # 95% of a 2D Gaussian lies inside this Mahalanobis distance squared
LAP_COLOURS = ["#7f7f7f", "#2a6fdb", "#d9822b", "#2e9e5b", "#9b51e0", "#c0392b"]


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


def to_truth_frame(x, y, start):
    """Map-frame point(s) -> ground-truth frame, given the measured start pose (x, y, yaw)."""
    sx, sy, syaw = start
    c, s = math.cos(syaw), math.sin(syaw)
    return sx + c * x - s * y, sy + s * x + c * y


def best_fit_shift(est, true):
    """Rigid transform (rotation + shift) that best lines the estimated tags up with the true ones.
    Returns (rotation deg, shift x, shift y, mean error left after it)."""
    E, T = np.array(est), np.array(true)
    me, mt = E.mean(0), T.mean(0)
    U, _, Vt = np.linalg.svd((E - me).T @ (T - mt))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1] *= -1
        R = Vt.T @ U.T
    shift = mt - R @ me
    left = np.hypot(*((R @ E.T).T + shift - T).T).mean()
    return math.degrees(math.atan2(R[1, 0], R[0, 0])), shift[0], shift[1], left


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
    ap.add_argument("--out", default="slam_run.png")
    args = ap.parse_args()
    start = (args.start_x, args.start_y, math.radians(args.start_yaw))

    path = read_rows(args.trajectory)
    laps = last_snapshot_per_lap(read_rows(args.landmarks))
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
    side, arena = args.square_ft * FT, args.arena_ft * FT
    truth = ground_truth(side, arena)

    # ---- errors vs ground truth, per lap
    err_rows, avg_by_lap = [], {}
    for lap in lap_ids:
        errs = []
        for tag_id, r in sorted(laps[lap].items()):
            if tag_id not in truth:
                continue
            tx, ty = truth[tag_id]
            e = math.hypot(float(r["x"]) - tx, float(r["y"]) - ty)
            errs.append(e)
            err_rows.append([lap, tag_id, f"{float(r['x']):.4f}", f"{float(r['y']):.4f}",
                             f"{tx:.4f}", f"{ty:.4f}", f"{e:.4f}"])
        avg_by_lap[lap] = sum(errs) / len(errs) if errs else float("nan")
    err_path = args.out.rsplit(".", 1)[0] + "_errors.csv"
    with open(err_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lap", "tag_id", "est_x", "est_y", "true_x", "true_y", "error_m"])
        w.writerows(err_rows)

    fig, ax = plt.subplots(figsize=(8, 8))

    # ---- arena and planned square
    offset = (arena - side) / 2
    ax.add_patch(Rectangle((-offset, -offset), arena, arena, fill=False, ls=":", ec="0.55", lw=1.2,
                           label=f"{args.arena_ft:g} x {args.arena_ft:g} ft arena"))
    if args.waypoints:
        wx, wy = zip(*read_waypoints_ft(args.waypoints))
        ax.plot(wx, wy, "--", color="0.35", lw=1.2, label="planned path")
    else:
        ax.plot([0, side, side, 0, 0], [0, 0, side, side, 0], "--", color="0.35", lw=1.2,
                label=f"planned {args.square_ft:g} x {args.square_ft:g} ft square")

    # ---- estimated path, split into laps (lap 0 = the scan at the start)
    t = np.array([float(r["time"]) for r in path])
    x, y = to_truth_frame(np.array([float(r["x"]) for r in path]),
                          np.array([float(r["y"]) for r in path]), start)
    start = 0.0
    for lap, end in zip(lap_ids, lap_ends):
        sel = (t >= start) & (t <= end + 1e-6)
        if sel.any() and np.ptp(x[sel]) + np.ptp(y[sel]) > 0.05:      # skip the stationary start scan
            ax.plot(x[sel], y[sel], "-", color=LAP_COLOURS[lap % len(LAP_COLOURS)], lw=1.5,
                    label=f"estimated path, lap {lap}")
        start = end
    ax.plot(x[0], y[0], "ko", ms=6, zorder=5, label="start")

    # ---- ground truth
    for tag_id, (gx, gy) in truth.items():
        ax.plot(gx, gy, "x", color="k", ms=9, mew=2, zorder=6)
    ax.plot([], [], "x", color="k", ms=9, mew=2, label="true tag position")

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
                ax.plot(lx, ly, "s", color=colour, ms=6, zorder=4)
                if tag_id in truth:
                    gx, gy = truth[tag_id]
                    ax.plot([lx, gx], [ly, gy], "-", color="crimson", lw=1, zorder=3)
                    e = math.hypot(lx - gx, ly - gy)
                    ax.annotate(f"tag {tag_id}\n{e * 100:.0f} cm", (lx, ly), xytext=(7, 4),
                                textcoords="offset points", fontsize=8.5, fontweight="bold")
            else:
                ax.plot(lx, ly, ".", color=colour, ms=5, alpha=0.6, zorder=4)
    for tag_id, (gx, gy) in truth.items():
        if tag_id not in laps[last]:
            ax.annotate(f"tag {tag_id}\n(not seen)", (gx, gy), xytext=(7, 4),
                        textcoords="offset points", fontsize=8.5, color="0.4")
    ax.plot([], [], "s", color=LAP_COLOURS[last % len(LAP_COLOURS)],
            label=f"estimated tag, lap {last}, 95% ellipse")
    ax.plot([], [], ".", color="0.5", label="estimated tag, earlier laps")
    ax.plot([], [], "-", color="crimson", label="error to true position")

    seen = [t for t in sorted(laps[last]) if t in truth]
    rot, shx, shy, left = best_fit_shift([(float(laps[last][t]["x"]), float(laps[last][t]["y"])) for t in seen],
                                         [truth[t] for t in seen])
    arena_est = estimated_arena({t: (float(r["x"]), float(r["y"])) for t, r in laps[last].items()})
    arena_note = ""
    if arena_est is not None:
        cx, cy = zip(*(arena_est + arena_est[:1]))
        ax.plot(cx, cy, "-", color="purple", lw=1.4, alpha=0.8, label=f"estimated arena (walls through tag pairs, lap {last})")
        sides = [np.linalg.norm(arena_est[(i + 1) % 4] - arena_est[i]) / FT for i in range(4)]
        arena_note = ("\n\nestimated arena sides (ft)\n  " + ", ".join(f"{v:.1f}" for v in sides)
                      + f"\n  (true {args.arena_ft:g})")
        print("estimated arena sides (ft), bottom/right/top/left:", ", ".join(f"{v:.2f}" for v in sides))
    summary = ("average tag error\n" + "\n".join(f"  lap {lap}: {avg_by_lap[lap] * 100:.1f} cm" for lap in lap_ids)
               + f"\n\nlap {last} map shape only\n(best rotation + shift\n removed): {left * 100:.1f} cm"
               + f"\nbest shift: ({shx * 100:+.0f}, {shy * 100:+.0f}) cm,\n            {rot:+.1f} deg" + arena_note)
    ax.text(1.03, 0.36, summary, transform=ax.transAxes, fontsize=9, va="top", family="monospace",
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    pad = 0.35
    ax.set_xlim(-offset - pad, arena - offset + pad + 0.25)
    ax.set_ylim(-offset - pad, arena - offset + pad)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("EKF-SLAM: estimated path and landmark map vs ground truth")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.95)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"saved {args.out} and {err_path}")
    for lap in lap_ids:
        print(f"lap {lap}: average tag error {avg_by_lap[lap] * 100:.1f} cm")
    print(f"lap {last}: after the best rotation {rot:+.1f} deg + shift ({shx * 100:+.0f}, {shy * 100:+.0f}) cm, "
          f"average error {left * 100:.1f} cm (= how much is map shape vs start-pose/frame offset)")


if __name__ == "__main__":
    main()