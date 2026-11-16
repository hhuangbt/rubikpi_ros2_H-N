#!/usr/bin/env python3
"""
Plot one HW3 EKF-SLAM run.

This version is intended for the case where the robot's physical start pose was placed
manually and therefore may be rotated/slightly offset relative to the measured ground-truth
arena.

Important behavior:
  - The estimated robot trajectory is transformed only by the measured start pose
    (--start-x, --start-y, --start-yaw). It is NOT additionally aligned.
  - The estimated landmark map is optionally "straightened" / aligned to the ground-truth
    landmark map using a best-fit 2D rigid transform.
  - Landmark covariance ellipses are rotated consistently with this map alignment.
  - Landmark errors are computed after this map alignment when --align-map is enabled.

Example:
  python3 plot_slam_run_aligned_map.py hw2_trajectory_<stamp>.csv hw3_landmarks_<stamp>.csv \
      --square-ft 4 --arena-ft 8 --start-x 0 --start-y 0 --start-yaw 0 --out slam_run.png

Octagon:
  python3 plot_slam_run_aligned_map.py hw2_trajectory_<stamp>.csv hw3_landmarks_<stamp>.csv \
      --square-ft 4 --arena-ft 8 --waypoints hw3_octagon_4ft.txt --out octagon_run.png

Disable automatic landmark-map alignment:
  python3 plot_slam_run_aligned_map.py ... --no-align-map

Frame:
  The original SLAM map frame is the robot's start pose. Use --start-x/--start-y in meters and
  --start-yaw in degrees to place the estimated trajectory into the measured world frame.
  After that, only the landmark map can be additionally aligned to ground truth.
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
CHI2_95_2DOF = 5.991
LAP_COLOURS = ["#7f7f7f", "#2a6fdb", "#d9822b", "#2e9e5b", "#9b51e0", "#c0392b"]


def ground_truth(square, arena):
    """
    Tag positions in meters.

    Two tags per corner of the planned square, placed on the arena wall straight outward
    from the corner.
    """
    out = (arena - square) / 2
    s = square
    return {
        3: (0.0, -out), 7: (-out, 0.0),
        0: (s, -out), 8: (s + out, 0.0),
        4: (s + out, s), 1: (s, s + out),
        5: (0.0, s + out), 2: (-out, s),
    }


WALLS = [
    ("bottom", (3, 0)),
    ("right", (8, 4)),
    ("top", (1, 5)),
    ("left", (2, 7)),
]

TRUE_WALL_DIR = {
    "bottom": (1.0, 0.0),
    "right": (0.0, 1.0),
    "top": (-1.0, 0.0),
    "left": (0.0, -1.0),
}


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def read_waypoints_ft(path):
    """
    Read waypoint file in feet.
    Each non-comment line is expected to be:
      x_ft, y_ft, yaw_or_other
    """
    pts = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                x, y, _ = (float(v) for v in line.split(","))
                pts.append((x * FT, y * FT))
    return pts


def to_truth_frame(x, y, start):
    """
    Transform point(s) from robot-start map frame into measured ground-truth/world frame.

    This uses only the measured physical start pose.
    """
    sx, sy, syaw = start
    c, s = math.cos(syaw), math.sin(syaw)
    return sx + c * x - s * y, sy + s * x + c * y


def start_rotation_matrix(start):
    syaw = start[2]
    c, s = math.cos(syaw), math.sin(syaw)
    return np.array([[c, -s], [s, c]])


def last_snapshot_per_lap(marks):
    """
    Return:
      {lap: {tag_id: row}}
    using the last landmark snapshot written in each lap.
    """
    out = {}
    lap_set = sorted({int(r["lap"]) for r in marks})
    for lap in lap_set:
        rows = [r for r in marks if int(r["lap"]) == lap]
        t_last = max(float(r["time"]) for r in rows)
        out[lap] = {
            int(r["tag_id"]): r
            for r in rows
            if float(r["time"]) == t_last
        }
    return out


def covariance_ellipse(x, y, cov, colour, alpha):
    """
    95% confidence ellipse for a 2x2 covariance matrix.
    """
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)

    # Largest eigenvector direction.
    angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))

    width, height = 2 * np.sqrt(CHI2_95_2DOF * eigvals[::-1])
    return Ellipse(
        (x, y),
        width,
        height,
        angle=angle,
        fill=False,
        ec=colour,
        lw=1.2,
        alpha=alpha,
    )


def best_fit_transform(est, true):
    """
    Compute rigid transform that best aligns estimated points to true points.

    Given corresponding points:
      est[i] -> true[i]

    Returns:
      R, shift, rotation_deg, mean_error

    where:
      aligned = R @ est + shift
    """
    E = np.array(est, dtype=float)
    T = np.array(true, dtype=float)

    if len(E) == 0:
        raise ValueError("Cannot align zero points.")
    if len(E) == 1:
        R = np.eye(2)
        shift = T[0] - E[0]
        err = np.linalg.norm(E[0] + shift - T[0])
        return R, shift, 0.0, err

    me = E.mean(axis=0)
    mt = T.mean(axis=0)

    U, _, Vt = np.linalg.svd((E - me).T @ (T - mt))
    R = Vt.T @ U.T

    # Avoid reflection.
    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T

    shift = mt - R @ me
    aligned = (R @ E.T).T + shift
    mean_error = np.linalg.norm(aligned - T, axis=1).mean()
    rot_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))

    return R, shift, rot_deg, mean_error


def apply_rigid_to_point(x, y, R, shift):
    p = R @ np.array([x, y], dtype=float) + shift
    return float(p[0]), float(p[1])


def apply_rigid_to_cov(cov, R):
    return R @ cov @ R.T


def estimated_arena(tags):
    """
    Estimate arena outline from estimated tags.

    Each wall is the line through its two tags. If only one tag on a wall is visible,
    use a line through that tag parallel to the opposite wall if available, otherwise
    use the nominal wall direction.

    tags:
      {tag_id: (x, y)}

    Returns:
      list of 4 corners, or None if impossible.
    """
    lines = {}

    for name, (a, b) in WALLS:
        if a in tags and b in tags:
            d = np.subtract(tags[b], tags[a])
            norm = np.linalg.norm(d)
            if norm < 1e-9:
                continue
            lines[name] = (np.array(tags[a], dtype=float), d / norm)

    for i, (name, (a, b)) in enumerate(WALLS):
        if name in lines:
            continue

        seen = [t for t in (a, b) if t in tags]
        if not seen:
            return None

        opposite = WALLS[(i + 2) % 4][0]
        if opposite in lines:
            d = -lines[opposite][1]
        else:
            d = np.array(TRUE_WALL_DIR[name], dtype=float)

        lines[name] = (np.array(tags[seen[0]], dtype=float), d)

    corners = []

    for i in range(4):
        wall1 = WALLS[i][0]
        wall2 = WALLS[(i + 1) % 4][0]

        p1, d1 = lines[wall1]
        p2, d2 = lines[wall2]

        A = np.column_stack([d1, -d2])
        b = p2 - p1

        try:
            t, _ = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None

        corners.append(p1 + t * d1)

    return corners


def transform_landmark_rows_to_start_frame(laps, start):
    """
    First transform all landmark means and covariances from SLAM map frame to world frame
    using measured start pose.
    """
    R_start = start_rotation_matrix(start)

    for lap_rows in laps.values():
        for r in lap_rows.values():
            x0, y0 = float(r["x"]), float(r["y"])
            xw, yw = to_truth_frame(x0, y0, start)
            r["x"], r["y"] = xw, yw

            cov = np.array([
                [float(r["var_x"]), float(r["cov_xy"])],
                [float(r["cov_xy"]), float(r["var_y"])],
            ])

            cov_w = R_start @ cov @ R_start.T

            r["var_x"] = cov_w[0, 0]
            r["cov_xy"] = cov_w[0, 1]
            r["var_y"] = cov_w[1, 1]


def align_landmark_map_only(laps, truth, align=True):
    """
    Align estimated landmark map to ground-truth map using the last lap only.

    The same alignment is then applied to all landmark snapshots from all laps, so the
    progression of landmark estimates remains visually comparable.

    The robot trajectory is intentionally NOT touched by this function.

    Returns:
      R_align, shift_align, rot_deg, mean_error_after_alignment, seen_ids
    """
    lap_ids = sorted(laps)
    last = lap_ids[-1]

    seen_ids = sorted([tag_id for tag_id in laps[last].keys() if tag_id in truth])

    if not align or len(seen_ids) == 0:
        R = np.eye(2)
        shift = np.zeros(2)
        rot_deg = 0.0

        if len(seen_ids) > 0:
            errs = []
            for tag_id in seen_ids:
                r = laps[last][tag_id]
                gx, gy = truth[tag_id]
                errs.append(math.hypot(float(r["x"]) - gx, float(r["y"]) - gy))
            mean_error = sum(errs) / len(errs)
        else:
            mean_error = float("nan")

        return R, shift, rot_deg, mean_error, seen_ids

    est_pts = [
        (float(laps[last][tag_id]["x"]), float(laps[last][tag_id]["y"]))
        for tag_id in seen_ids
    ]

    true_pts = [
        truth[tag_id]
        for tag_id in seen_ids
    ]

    R, shift, rot_deg, mean_error = best_fit_transform(est_pts, true_pts)

    for lap in lap_ids:
        for r in laps[lap].values():
            lx, ly = float(r["x"]), float(r["y"])
            lx2, ly2 = apply_rigid_to_point(lx, ly, R, shift)
            r["x"], r["y"] = lx2, ly2

            cov = np.array([
                [float(r["var_x"]), float(r["cov_xy"])],
                [float(r["cov_xy"]), float(r["var_y"])],
            ])
            cov2 = apply_rigid_to_cov(cov, R)

            r["var_x"] = cov2[0, 0]
            r["cov_xy"] = cov2[0, 1]
            r["var_y"] = cov2[1, 1]

    return R, shift, rot_deg, mean_error, seen_ids


def compute_errors_and_write_csv(laps, truth, out_path):
    """
    Compute landmark errors for each lap and write CSV.

    Assumes landmark positions in laps have already been transformed/aligned as desired.
    """
    err_rows = []
    avg_by_lap = {}

    for lap in sorted(laps):
        errs = []

        for tag_id, r in sorted(laps[lap].items()):
            if tag_id not in truth:
                continue

            lx, ly = float(r["x"]), float(r["y"])
            tx, ty = truth[tag_id]
            e = math.hypot(lx - tx, ly - ty)
            errs.append(e)

            err_rows.append([
                lap,
                tag_id,
                f"{lx:.4f}",
                f"{ly:.4f}",
                f"{tx:.4f}",
                f"{ty:.4f}",
                f"{e:.4f}",
            ])

        avg_by_lap[lap] = sum(errs) / len(errs) if errs else float("nan")

    err_path = out_path.rsplit(".", 1)[0] + "_errors.csv"

    with open(err_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lap", "tag_id", "est_x", "est_y", "true_x", "true_y", "error_m"])
        w.writerows(err_rows)

    return err_path, avg_by_lap


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("trajectory")
    ap.add_argument("landmarks")

    ap.add_argument("--square-ft", type=float, default=4.0)
    ap.add_argument("--arena-ft", type=float, default=8.0)

    ap.add_argument("--start-x", type=float, default=0.0, help="Measured robot start x in world frame, meters.")
    ap.add_argument("--start-y", type=float, default=0.0, help="Measured robot start y in world frame, meters.")
    ap.add_argument("--start-yaw", type=float, default=0.0, help="Measured robot start yaw in world frame, degrees.")

    ap.add_argument("--waypoints", default=None, help="Waypoint file in ft. Drawn as planned path.")
    ap.add_argument("--out", default="slam_run.png")

    ap.add_argument(
        "--align-map",
        dest="align_map",
        action="store_true",
        default=True,
        help="Align estimated landmark map to ground truth using a best-fit rigid transform. Default: enabled.",
    )
    ap.add_argument(
        "--no-align-map",
        dest="align_map",
        action="store_false",
        help="Disable landmark-map alignment.",
    )

    args = ap.parse_args()

    start_pose = (
        args.start_x,
        args.start_y,
        math.radians(args.start_yaw),
    )

    path = read_rows(args.trajectory)
    marks = read_rows(args.landmarks)
    laps = last_snapshot_per_lap(marks)

    lap_ids = sorted(laps)
    if len(lap_ids) == 0:
        raise RuntimeError("No landmark laps found.")

    # Ground truth map.
    side = args.square_ft * FT
    arena = args.arena_ft * FT
    truth = ground_truth(side, arena)

    # First, move landmark map using measured start pose.
    transform_landmark_rows_to_start_frame(laps, start_pose)

    # Then, optionally align only the landmark map to ground truth.
    R_align, shift_align, align_rot_deg, align_mean_error, align_seen_ids = align_landmark_map_only(
        laps,
        truth,
        align=args.align_map,
    )

    # Errors are computed after the landmark map alignment.
    err_path, avg_by_lap = compute_errors_and_write_csv(laps, truth, args.out)

    # Lap end times for splitting estimated trajectory.
    lap_ends = [
        max(float(r["time"]) for r in laps[lap].values())
        for lap in lap_ids
    ]

    fig, ax = plt.subplots(figsize=(8, 8))

    # Arena and planned path.
    offset = (arena - side) / 2

    ax.add_patch(Rectangle(
        (-offset, -offset),
        arena,
        arena,
        fill=False,
        ls=":",
        ec="0.55",
        lw=1.2,
        label=f"{args.arena_ft:g} x {args.arena_ft:g} ft arena",
    ))

    if args.waypoints:
        waypoints = read_waypoints_ft(args.waypoints)
        wx, wy = zip(*waypoints)
        ax.plot(
            wx,
            wy,
            "--",
            color="0.35",
            lw=1.2,
            label="planned path",
        )
    else:
        ax.plot(
            [0, side, side, 0, 0],
            [0, 0, side, side, 0],
            "--",
            color="0.35",
            lw=1.2,
            label=f"planned {args.square_ft:g} x {args.square_ft:g} ft square",
        )

    # Estimated trajectory.
    # Important: trajectory is NOT aligned using the best-fit landmark map transform.
    t = np.array([float(r["time"]) for r in path])
    raw_x = np.array([float(r["x"]) for r in path])
    raw_y = np.array([float(r["y"]) for r in path])
    x_path, y_path = to_truth_frame(raw_x, raw_y, start_pose)

    t_start = 0.0
    for lap, end in zip(lap_ids, lap_ends):
        sel = (t >= t_start) & (t <= end + 1e-6)

        if sel.any() and np.ptp(x_path[sel]) + np.ptp(y_path[sel]) > 0.05:
            ax.plot(
                x_path[sel],
                y_path[sel],
                "-",
                color=LAP_COLOURS[lap % len(LAP_COLOURS)],
                lw=1.5,
                label=f"estimated path, lap {lap} not map-aligned",
            )

        t_start = end

    ax.plot(
        x_path[0],
        y_path[0],
        "ko",
        ms=6,
        zorder=5,
        label="start",
    )

    # Ground truth landmark positions.
    for tag_id, (gx, gy) in truth.items():
        ax.plot(
            gx,
            gy,
            "x",
            color="k",
            ms=9,
            mew=2,
            zorder=6,
        )

    ax.plot(
        [],
        [],
        "x",
        color="k",
        ms=9,
        mew=2,
        label="true tag position",
    )

    # Estimated landmark positions.
    last = lap_ids[-1]

    for lap in lap_ids:
        is_last = lap == last
        colour = LAP_COLOURS[lap % len(LAP_COLOURS)]

        for tag_id, r in laps[lap].items():
            lx = float(r["x"])
            ly = float(r["y"])

            cov = np.array([
                [float(r["var_x"]), float(r["cov_xy"])],
                [float(r["cov_xy"]), float(r["var_y"])],
            ])

            if is_last:
                ax.add_patch(covariance_ellipse(lx, ly, cov, colour, 1.0))

                ax.plot(
                    lx,
                    ly,
                    "s",
                    color=colour,
                    ms=6,
                    zorder=4,
                )

                if tag_id in truth:
                    gx, gy = truth[tag_id]
                    ax.plot(
                        [lx, gx],
                        [ly, gy],
                        "-",
                        color="crimson",
                        lw=1,
                        zorder=3,
                    )

                    e = math.hypot(lx - gx, ly - gy)

                    ax.annotate(
                        f"tag {tag_id}\n{e * 100:.0f} cm",
                        (lx, ly),
                        xytext=(7, 4),
                        textcoords="offset points",
                        fontsize=8.5,
                        fontweight="bold",
                    )
                else:
                    ax.annotate(
                        f"tag {tag_id}",
                        (lx, ly),
                        xytext=(7, 4),
                        textcoords="offset points",
                        fontsize=8.5,
                        fontweight="bold",
                    )

            else:
                ax.plot(
                    lx,
                    ly,
                    ".",
                    color=colour,
                    ms=5,
                    alpha=0.6,
                    zorder=4,
                )

    for tag_id, (gx, gy) in truth.items():
        if tag_id not in laps[last]:
            ax.annotate(
                f"tag {tag_id}\n(not seen)",
                (gx, gy),
                xytext=(7, 4),
                textcoords="offset points",
                fontsize=8.5,
                color="0.4",
            )

    ax.plot(
        [],
        [],
        "s",
        color=LAP_COLOURS[last % len(LAP_COLOURS)],
        label=f"estimated tag, lap {last}, aligned map, 95% ellipse",
    )

    ax.plot(
        [],
        [],
        ".",
        color="0.5",
        label="estimated tag, earlier laps",
    )

    ax.plot(
        [],
        [],
        "-",
        color="crimson",
        label="error to true position",
    )

    # Estimated arena from aligned estimated tags.
    arena_est = estimated_arena({
        t_id: (float(r["x"]), float(r["y"]))
        for t_id, r in laps[last].items()
    })

    arena_note = ""

    if arena_est is not None:
        cx, cy = zip(*(arena_est + arena_est[:1]))
        ax.plot(
            cx,
            cy,
            "-",
            color="purple",
            lw=1.4,
            alpha=0.8,
            label=f"estimated arena from aligned tags, lap {last}",
        )

        sides = [
            np.linalg.norm(arena_est[(i + 1) % 4] - arena_est[i]) / FT
            for i in range(4)
        ]

        arena_note = (
            "\n\nestimated arena sides after alignment (ft)\n  "
            + ", ".join(f"{v:.1f}" for v in sides)
            + f"\n  true side: {args.arena_ft:g} ft"
        )

        print(
            "estimated arena sides after alignment (ft), bottom/right/top/left:",
            ", ".join(f"{v:.2f}" for v in sides),
        )

    if args.align_map:
        align_note = (
            "landmark map alignment enabled\n"
            f"  rotation: {align_rot_deg:+.1f} deg\n"
            f"  shift: ({shift_align[0] * 100:+.0f}, {shift_align[1] * 100:+.0f}) cm\n"
            f"  aligned using tags: {align_seen_ids}\n"
            "\ntrajectory was NOT best-fit aligned"
        )
    else:
        align_note = (
            "landmark map alignment disabled\n"
            "\ntrajectory was NOT best-fit aligned"
        )

    summary = (
        "average tag error\n"
        + "\n".join(
            f"  lap {lap}: {avg_by_lap[lap] * 100:.1f} cm"
            for lap in lap_ids
        )
        + "\n\n"
        + align_note
        + arena_note
    )

    ax.text(
        1.03,
        0.36,
        summary,
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round", fc="white", ec="0.7"),
    )

    pad = 0.35
    ax.set_xlim(-offset - pad, arena - offset + pad + 0.25)
    ax.set_ylim(-offset - pad, arena - offset + pad)

    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    if args.align_map:
        title_suffix = "landmark map aligned, trajectory not aligned"
    else:
        title_suffix = "no map alignment"

    ax.set_title(f"EKF-SLAM vs ground truth ({title_suffix})")

    ax.legend(
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        framealpha=0.95,
    )

    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")

    print(f"saved {args.out} and {err_path}")

    for lap in lap_ids:
        print(f"lap {lap}: average tag error {avg_by_lap[lap] * 100:.1f} cm")

    if args.align_map:
        print(
            f"landmark map alignment: rotation {align_rot_deg:+.2f} deg, "
            f"shift ({shift_align[0] * 100:+.1f}, {shift_align[1] * 100:+.1f}) cm, "
            f"last-lap aligned average error {align_mean_error * 100:.1f} cm"
        )
        print("Note: estimated trajectory was not best-fit aligned; only landmarks/covariances were aligned.")
    else:
        print("landmark map alignment disabled.")


if __name__ == "__main__":
    main()