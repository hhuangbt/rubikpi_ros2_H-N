# pip install numpy pandas matplotlib
# python src/waypoint_follower/analyze_trajectory.py nishanth_vid1.csv --meters-per-unit 1

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def save_fig(fig, name, out):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--meters-per-unit", type=float, required=True)
    parser.add_argument("--out", default="analysis_output")
    parser.add_argument("--start-xy", type=float, nargs=2, default=[0, 0])
    parser.add_argument("--arrival-times", type=float, nargs="+", default=None)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scale = args.meters_per_unit
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("meters-per-unit must be positive.")

    df = pd.read_csv(args.csv)
    df.columns = df.columns.str.strip()
    cols = ["time", "x", "y", "yaw", "target_x", "target_y", "target_yaw"]
    df[cols] = df[cols].apply(pd.to_numeric, errors="raise")

    if len(df) < 2 or not np.isfinite(df[cols].to_numpy()).all():
        raise ValueError("Invalid or insufficient data.")

    t = df["time"].to_numpy()
    if np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    elapsed = t - t[0]
    xy = df[["x", "y"]].to_numpy() * scale
    yaw = df["yaw"].to_numpy()  # radians
    targets = df[["target_x", "target_y"]].to_numpy() * scale
    target_yaw = df["target_yaw"].to_numpy()

    changed = (
        np.any(np.abs(np.diff(targets, axis=0)) > 1e-6 * scale, axis=1)
        | (np.abs(wrap_angle(np.diff(target_yaw))) > 1e-4)
    )
    starts = np.r_[0, np.flatnonzero(changed) + 1]
    ends = np.r_[starts[1:] - 1, len(df) - 1]
    goals = targets[starts]
    goal_yaws = target_yaw[starts]

    # 6: Estimated translation and absolute rotation, reported separately.
    cum_dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    cum_rot = np.r_[0, np.cumsum(np.abs(wrap_angle(np.diff(yaw))))]

    reference = np.vstack([np.asarray(args.start_xy) * scale, goals])
    ref_dist = np.linalg.norm(np.diff(reference, axis=0), axis=1).sum()

    pd.DataFrame([{
        "duration_s": elapsed[-1],
        "estimated_translation_m": cum_dist[-1],
        "cumulative_absolute_rotation_rad": cum_rot[-1],
        "cumulative_absolute_rotation_deg": np.degrees(cum_rot[-1]),
        "reference_translation_m": ref_dist,
        "difference_from_reference_percent":
            100 * (cum_dist[-1] / ref_dist - 1) if ref_dist > 0 else np.nan,
        "maximum_log_gap_s": np.diff(t).max(),
    }]).to_csv(out / "distance_summary.csv", index=False)

    pd.DataFrame({
        "time": t,
        "elapsed_s": elapsed,
        "cumulative_translation_m": cum_dist,
        "cumulative_rotation_rad": cum_rot,
        "cumulative_rotation_deg": np.degrees(cum_rot),
    }).to_csv(out / "cumulative_motion.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    axes[0].plot(elapsed, cum_dist)
    axes[0].set_ylabel("Translation (m)")
    axes[1].plot(elapsed, np.degrees(cum_rot))
    axes[1].set_ylabel("Absolute rotation (deg)")
    axes[1].set_xlabel("Elapsed time (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    save_fig(fig, "cumulative_motion", out)

    # 7: Estimated tracking errors, not ground-truth errors.
    # Default: pre-switch sample; final sample does not verify arrival.
    indices = ends.copy()
    methods = ["pre-switch proxy"] * (len(starts) - 1) + [
        "final sample; arrival unverified"
    ]

    if args.arrival_times is not None:
        arrivals = np.asarray(args.arrival_times)
        if (
            len(arrivals) != len(starts)
            or not np.isfinite(arrivals).all()
            or np.any(np.diff(arrivals) <= 0)
            or np.any(arrivals < t[0])
            or np.any(arrivals > t[-1])
        ):
            raise ValueError("Provide one valid increasing arrival time per target.")
        indices = np.array([np.argmin(abs(t - a)) for a in arrivals])
        for k, idx in enumerate(indices):
            upper = starts[k + 1] if k + 1 < len(starts) else len(df) - 1
            if not starts[k] <= idx <= upper:
                raise ValueError("Arrival time does not match target segment.")
        methods = ["nearest supplied arrival time"] * len(starts)

    position_errors = np.linalg.norm(xy[indices] - goals, axis=1)
    heading_errors = np.degrees(abs(wrap_angle(yaw[indices] - goal_yaws)))

    errors = pd.DataFrame({
        "waypoint": np.arange(1, len(starts) + 1),
        "evaluation_time": t[indices],
        "target_x_m": goals[:, 0],
        "target_y_m": goals[:, 1],
        "target_yaw_rad": goal_yaws,
        "estimated_x_m": xy[indices, 0],
        "estimated_y_m": xy[indices, 1],
        "estimated_yaw_rad": yaw[indices],
        "position_error_m": position_errors,
        "heading_error_deg": heading_errors,
        "evaluation_method": methods,
    })
    errors.to_csv(out / "waypoint_errors.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    labels = [f"W{k + 1}" for k in range(len(starts))]
    axes[0].bar(labels, position_errors, color="steelblue")
    axes[0].set_ylabel("Position error (m)")
    axes[1].bar(labels, heading_errors, color="darkorange")
    axes[1].set_ylabel("Heading error (deg)")
    for ax in axes:
        ax.set_xlabel("Waypoint evaluation sample")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle("Estimated waypoint tracking errors")
    save_fig(fig, "waypoint_errors", out)

    # 8: One interpolated pose per second; no extrapolation.
    ts = np.arange(int(np.floor(elapsed[-1])) + 1, dtype=float)
    xs = np.interp(ts, elapsed, xy[:, 0])
    ys = np.interp(ts, elapsed, xy[:, 1])
    yaws = wrap_angle(np.interp(ts, elapsed, np.unwrap(yaw)))

    pd.DataFrame({
        "time": ts + t[0],
        "elapsed_s": ts,
        "x_m": xs,
        "y_m": ys,
        "yaw_rad": yaws,
    }).to_csv(out / "pose_1sec.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        reference[:, 0], reference[:, 1], "--",
        color="gray", label="Waypoint reference",
    )
    ax.plot(
        xy[:, 0], xy[:, 1], color="steelblue",
        alpha=0.45, linewidth=1, label="Logged estimated trajectory",
    )
    ax.scatter(xs, ys, s=25, color="crimson", zorder=4,
               label="1-second interpolated positions")
    ax.scatter(
        goals[:, 0], goals[:, 1], marker="*", s=180,
        color="orange", edgecolors="black", zorder=5, label="Waypoints",
    )

    for k, goal in enumerate(goals):
        ax.annotate(f"W{k + 1}", goal, xytext=(8, 8),
                    textcoords="offset points")

    ax.scatter(*xy[0], marker="s", color="green", s=65,
               zorder=6, label="First logged pose")
    ax.scatter(*xy[-1], marker="x", color="black", s=70,
               zorder=6, label="Last logged pose")

    length = 0.06 * max(float(np.ptp(xy, axis=0).max()), 0.5)
    ax.quiver(
        xs[::3], ys[::3],
        length * np.cos(yaws[::3]), length * np.sin(yaws[::3]),
        angles="xy", scale_units="xy", scale=1,
        color="darkred", width=0.004, alpha=0.7,
    )
    ax.set(xlabel="x (m)", ylabel="y (m)",
           title="Estimated trajectory: 1-second pose dots")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    save_fig(fig, "trajectory_1sec", out)

    print(f"Saved to: {out.resolve()}")


if __name__ == "__main__":
    main()