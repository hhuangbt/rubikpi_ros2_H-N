#!/usr/bin/env python3
"""
Plot a coverage path: the map, the planned waypoints, and the area one pass of the robot covers
along them (a light highlight lane_width wide), in the same style as plot_plan.py.
Optionally overlays the driven trajectory and its covered area.

Input is the waypoint file written by plan_coverage():
    hw5_<filler>_<stamp>_waypoints.csv   x, y, theta

The arena, obstacles (if any) and tags come from world_map. Lane width and robot radius default to
config / world_map and can be overridden on the command line.

Run from the folder that contains waypoint_follower/:
    python3 plot_coverage.py --waypoints hw5_lawnmower_..._waypoints.csv
    python3 plot_coverage.py ... --traj hw2_trajectory_....csv --driven-area -o plots/lawnmower.png
    python3 plot_coverage.py ... --lane-width 0.2 --robot-radius 0.1 --units ft
"""
import argparse
import csv
import math
import os

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from waypoint_follower.core import world_map as wm

try:
    from waypoint_follower.core import config as cfg
    DEFAULT_LANE_WIDTH = getattr(cfg, "LANE_WIDTH", 0.20)
except ImportError:
    DEFAULT_LANE_WIDTH = 0.20
DEFAULT_ROBOT_RADIUS = getattr(wm, "ROBOT_RADIUS", 0.10)

FT = 0.3048
PLAN_COLOR = "#c0392b"
DRIVEN_COLOR = "#1a9e4a"
HEADING_COLOR = "#eca20f"
PLAN_AREA_COLOR = "#e8700a"     # highlight for the planned covered area
DRIVEN_AREA_COLOR = "#1a9e4a"   # highlight for the driven covered area
AREA_ALPHA = 0.25               # transparency of the covered-area highlights
DRIVEN_STYLE = (0, (10, 0))     # dash pattern for the driven path: (offset, (dash, gap)) in line widths
GRID_STEP = 0.01                # m, resolution of the coverage grid
MAX_TABLE_ROWS = 20             # waypoints listed in the summary before it is cut short


def read_csv_xy(path, theta=False):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    xs = [float(r["x"]) for r in rows]
    ys = [float(r["y"]) for r in rows]
    if theta:
        ths = [float(r["theta"]) for r in rows]
        return xs, ys, ths
    return xs, ys


def closed(poly):
    xs, ys = zip(*(list(poly) + [poly[0]]))
    return xs, ys


def rect(box):
    x_min, y_min, x_max, y_max = box
    return ([x_min, x_max, x_max, x_min, x_min],
            [y_min, y_min, y_max, y_max, y_min])


def scaled(xs_ys, k):
    """Multiply every coordinate in (xs, ys) by k (unit conversion for plotting)."""
    xs, ys = xs_ys
    return [x * k for x in xs], [y * k for y in ys]


def tags_m():
    """Tag id -> (x, y) in meters, from world_map (TAGS in m, or TAGS_FT in ft)."""
    if hasattr(wm, "TAGS"):
        return {t: (v[0], v[1]) for t, v in wm.TAGS.items()}
    if hasattr(wm, "TAGS_FT"):
        return {t: (v[0] * FT, v[1] * FT) for t, v in wm.TAGS_FT.items()}
    return {}


def coverage_grid(xs, ys, width, arena, step=GRID_STEP):
    """
    Boolean grid over the arena: True where a cell center is within width / 2 of the path
    (the strip one pass of the robot sweeps). Returns (covered, extent) for imshow.
    """
    x_min, y_min, x_max, y_max = arena
    gx = np.arange(x_min + step / 2, x_max, step)
    gy = np.arange(y_min + step / 2, y_max, step)
    X, Y = np.meshgrid(gx, gy)
    covered = np.zeros(X.shape, dtype=bool)
    half = width / 2

    for (ax_, ay_), (bx_, by_) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        dx, dy = bx_ - ax_, by_ - ay_
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1e-12:
            t = np.zeros_like(X)
        else:
            # project every cell onto the segment, clamp to its ends, measure to that closest point
            t = np.clip(((X - ax_) * dx + (Y - ay_) * dy) / seg_len2, 0.0, 1.0)
        dist = np.hypot(X - (ax_ + t * dx), Y - (ay_ + t * dy))
        covered |= dist <= half + 1e-6     # tolerance: cells exactly between two lanes count as covered

    extent = (x_min, x_max, y_min, y_max)
    return covered, extent


def draw_area(ax, covered, extent, color, k):
    """Draw the covered cells as one flat transparent layer (overlaps do not get darker)."""
    cmap = ListedColormap([(0, 0, 0, 0), color])
    ext = tuple(v * k for v in extent)
    ax.imshow(covered.astype(int), origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=1,
              alpha=AREA_ALPHA, interpolation="nearest", zorder=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waypoints", required=True, help="*_waypoints.csv from plan_coverage")
    ap.add_argument("--traj", help="optional trajectory CSV from the run, to overlay the driven path")
    ap.add_argument("--driven-area", action="store_true", help="also highlight the area the driven path covered")
    ap.add_argument("--lane-width", type=float, default=DEFAULT_LANE_WIDTH,
                    help=f"m, width one pass covers (default {DEFAULT_LANE_WIDTH})")
    ap.add_argument("--robot-radius", type=float, default=DEFAULT_ROBOT_RADIUS,
                    help=f"m, robot radius for the configuration space limit (default {DEFAULT_ROBOT_RADIUS})")
    ap.add_argument("--title", help="plot title (default: from the file name)")
    ap.add_argument("-o", "--out", help="save to this file instead of showing")
    ap.add_argument("--units", choices=["m", "ft"], default="m", help="units to plot in (default m)")
    args = ap.parse_args()

    # everything is computed in meters; k converts to the plotting unit
    k = 1.0 if args.units == "m" else 1.0 / FT
    unit = args.units
    small_unit, small_k = ("cm", 100.0) if unit == "m" else ("in", 1.0 / FT * 12.0)
    if args.out:
        matplotlib.use("Agg")

    wx, wy, wth = read_csv_xy(args.waypoints, theta=True)  # type: ignore
    length = sum(math.dist((wx[i], wy[i]), (wx[i + 1], wy[i + 1])) for i in range(len(wx) - 1))

    x_min, y_min, x_max, y_max = wm.ARENA
    r = args.robot_radius
    free_arena = (x_min + r, y_min + r, x_max - r, y_max - r)
    center = ((x_min + x_max) / 2, (y_min + y_max) / 2)

    # ---- coverage: fraction of the arena, and of the free area the robot center can reach
    plan_cov, extent = coverage_grid(wx, wy, args.lane_width, wm.ARENA)
    arena_cells = plan_cov.size
    plan_pct = 100.0 * plan_cov.sum() / arena_cells

    driven = None
    if args.traj:
        tx, ty = read_csv_xy(args.traj)  # type: ignore
        drive_cov, _ = coverage_grid(tx, ty, args.lane_width, wm.ARENA)
        driven = (tx, ty, drive_cov, 100.0 * drive_cov.sum() / arena_cells,
                  sum(math.dist((tx[i], ty[i]), (tx[i + 1], ty[i + 1])) for i in range(len(tx) - 1)))

    fig = plt.figure(figsize=(12.5, 8.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.15], wspace=0.04)
    ax = fig.add_subplot(grid[0])
    panel = fig.add_subplot(grid[1])
    panel.axis("off")
    map_handles, area_handles, path_handles = [], [], []

    # ---- map: arena, free-space boundary, obstacles (if any)
    ax.plot(*scaled(rect(wm.ARENA), k), ":", color="0.55", lw=1.4)
    map_handles.append(Line2D([], [], ls=":", color="0.55", lw=1.4, label="arena"))
    ax.plot(*scaled(rect(free_arena), k), "--", color="0.6", lw=1.0)
    map_handles.append(Line2D([], [], ls="--", color="0.6", lw=1.0,
                              label=f"configuration space limit\n(robot radius {r * small_k:.0f} {small_unit})"))
    obstacles = getattr(wm, "OBSTACLES", [])
    for poly in obstacles:
        ax.fill(*scaled(closed(poly), k), color="0.35", zorder=2)
    if obstacles:
        map_handles.append(Patch(color="0.35", label="obstacle"))

    tags = tags_m()
    for tag_id, (gx, gy) in tags.items():
        ux, uy = gx - center[0], gy - center[1]
        ax.plot(gx * k, gy * k, "x", color="k", ms=8, mew=2, zorder=6)
        ax.annotate(f"{tag_id}", (gx * k, gy * k), xytext=(9 * math.copysign(1, ux) if abs(ux) > 0.05 else 0,
                                                    9 * math.copysign(1, uy) if abs(uy) > 0.05 else 0),
                    textcoords="offset points", ha="center", va="center", fontsize=8, color="0.3", zorder=6)
    if tags:
        map_handles.append(Line2D([], [], marker="x", color="k", ls="", ms=8, mew=2, label="tag (known position)"))

    # ---- covered areas: light transparent highlights under the paths
    draw_area(ax, plan_cov, extent, PLAN_AREA_COLOR, k)
    area_handles.append(Patch(color=PLAN_AREA_COLOR, alpha=AREA_ALPHA,
                              label=f"planned coverage ({plan_pct:.1f}% of arena)"))
    if driven and args.driven_area:
        draw_area(ax, driven[2], extent, DRIVEN_AREA_COLOR, k)
        area_handles.append(Patch(color=DRIVEN_AREA_COLOR, alpha=AREA_ALPHA,
                                  label=f"driven coverage ({driven[3]:.1f}% of arena)"))
    area_handles.append(Line2D([], [], ls="", label=f"lane width {args.lane_width * small_k:.0f} {small_unit}"))

    # ---- driven path (estimated pose from the run)
    if driven:
        ax.plot(*scaled((driven[0], driven[1]), k), ls=DRIVEN_STYLE, color=DRIVEN_COLOR, lw=1.8, alpha=0.9, zorder=4)
        path_handles.append(Line2D([], [], ls=DRIVEN_STYLE, color=DRIVEN_COLOR, lw=1.8,
                                   label="driven (robot's estimate)"))

    # ---- planned path: legs, waypoints with heading ticks, start / end
    px, py = scaled((wx, wy), k)
    ax.plot(px, py, ls="-", color=PLAN_COLOR, lw=1.3, zorder=5)
    ax.plot(px[1:-1], py[1:-1], "o", mfc="white", mec=PLAN_COLOR, mew=1.5, ms=6, zorder=6)
    arrow = 0.11 * k
    for x, y, th in zip(px, py, wth):
        ax.annotate("", xy=(x + arrow * math.cos(th), y + arrow * math.sin(th)), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=HEADING_COLOR, lw=1.4, mutation_scale=10), zorder=8)
    # waypoint numbers: black with a white halo, drawn on top of everything, pushed away from the arena center
    halo = [pe.withStroke(linewidth=3, foreground="white")]
    for n_wp, (x, y) in enumerate(zip(wx, wy)):
        if n_wp in (0, len(wx) - 1):
            continue
        ux, uy = x - center[0], y - center[1]
        n = math.hypot(ux, uy) or 1.0
        ax.annotate(f"{n_wp}", (x * k, y * k), xytext=(12 * ux / n, 12 * uy / n), textcoords="offset points",
                    ha="center", va="center", fontsize=9, fontweight="bold", color="black",
                    path_effects=halo, zorder=20)
    path_handles.append(Line2D([], [], ls="-", color=PLAN_COLOR, lw=1.3,
                               marker="o", mfc="white",
                               mec=PLAN_COLOR, ms=6, label="planned path, waypoints"))
    path_handles.append(Line2D([], [], color=HEADING_COLOR, marker=r"$\rightarrow$", ls="", ms=10,
                               label="waypoint heading"))

    ax.plot(px[0], py[0], "ko", ms=8, zorder=7)
    ax.plot(px[-1], py[-1], "*", color="k", ms=14, zorder=7)
    path_handles.append(Line2D([], [], marker="o", color="k", ls="", ms=8, label="start"))
    path_handles.append(Line2D([], [], marker="*", color="k", ls="", ms=13, label="end"))

    # ---- summary
    rows = [(f"WP{n_wp}", f"({x * k:.2f}, {y * k:.2f})", f"{math.degrees(th):6.0f}")
            for n_wp, (x, y, th) in enumerate(zip(wx, wy, wth))]
    shown = rows if len(rows) <= MAX_TABLE_ROWS else rows[:MAX_TABLE_ROWS - 1]
    table = "\n".join(f"{a:<5s}{b:<14s}{c}" for a, b, c in shown)
    if len(rows) > len(shown):
        table += f"\n... {len(rows) - len(shown)} more"
    summary = (f"path length        {length * k:.2f} {unit}\n"
               f"waypoints          {len(wx)}\n"
               f"planned coverage   {plan_pct:.1f} %\n")
    if driven:
        summary += (f"driven length      {driven[4] * k:.2f} {unit}\n"
                    f"driven coverage    {driven[3]:.1f} %\n")
    summary += (f"  (% of arena within lane\n   width / 2 of the path)\n\n"
                f"{'':<5s}{f'x, y ({unit})':<14s}{'θ (deg)'}\n{table}")

    pad = 0.15
    ax.set_xlim((x_min - pad) * k, (x_max + pad) * k)
    ax.set_ylim((y_min - pad) * k, (y_max + pad) * k)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(args.title or os.path.basename(args.waypoints).replace("_waypoints.csv", ""))

    # legends grouped in the side panel, stacked top to bottom, then the summary under them
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore
    y = 1.0
    for title, handles in (("Map", map_handles), ("Coverage", area_handles), ("Path", path_handles)):
        leg = panel.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(0.0, y),
                           fontsize=9.5, title_fontproperties={"weight": "bold", "size": 10},
                           alignment="left", frameon=False, borderaxespad=0.0)
        panel.add_artist(leg)
        fig.canvas.draw()
        y = leg.get_window_extent(renderer).transformed(panel.transAxes.inverted()).y0 - 0.03
    panel.text(0.0, y, summary, transform=panel.transAxes, fontsize=9.5, va="top", family="monospace",
               bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()