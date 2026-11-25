#!/usr/bin/env python3
"""
Plot a planned path: the representation graph (nodes + edges), the map, and the waypoints,
in the same style as plot_slam_run.py (map on the left, grouped legends + summary on the right).

Inputs are the files written by plan_waypoints():
    hw4_<rep>_<stamp>_graph.json      {"nodes": [[x, y], ...], "edges": [[a, b], ...]}
    hw4_<rep>_<stamp>_waypoints.csv   x, y, theta

The arena, obstacles, tags and robot radius come from world_map, and the grown obstacles /
shrunk arena from Representation (same code the planner used).

Run from the folder that contains waypoint_follower/:
    python3 plot_plan.py --graph hw4_voronoi_..._graph.json --waypoints hw4_voronoi_..._waypoints.csv
    python3 plot_plan.py ... --traj hw4_voronoi_trajectory_....csv -o plots/voronoi.png
    python3 plot_plan.py ... --units ft          (plot in feet; default m)
"""
import argparse
import csv
import json
import math
import os

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from waypoint_follower.core import world_map as wm
from waypoint_follower.path_planning.representation import Representation

FT = 0.3048
PLAN_COLOR = "#c0392b"
DRIVEN_COLOR = "#1a9e4a"
GRAPH_COLOR = "#5b8fd6"
HEADING_COLOR = "#eca20f"
DRIVEN_STYLE = (0, (10, 0))     # dash pattern for the driven path: (offset, (dash, gap)) in line widths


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


def dist_to_segment(p, a, b):
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.dist(p, (ax + t * dx, ay + t * dy))


def min_clearance(wx, wy, step=0.01):
    """Closest the robot center gets to an obstacle edge or wall along the waypoint legs (m)."""
    x_min, y_min, x_max, y_max = wm.ARENA
    edges = [(poly[k], poly[(k + 1) % len(poly)]) for poly in wm.OBSTACLES for k in range(len(poly))]
    best = math.inf
    for k in range(len(wx) - 1):
        a, b = (wx[k], wy[k]), (wx[k + 1], wy[k + 1])
        n = max(1, math.ceil(math.dist(a, b) / step))
        for i in range(n + 1):
            t = i / n
            p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            walls = min(p[0] - x_min, x_max - p[0], p[1] - y_min, y_max - p[1])
            obst = min((dist_to_segment(p, e0, e1) for e0, e1 in edges), default=math.inf)
            best = min(best, walls, obst)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, help="*_graph.json from plan_waypoints")
    ap.add_argument("--waypoints", required=True, help="*_waypoints.csv from plan_waypoints")
    ap.add_argument("--traj", help="optional trajectory CSV from the run, to overlay the driven path")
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

    with open(args.graph) as f:
        graph = json.load(f)
    nodes = graph["nodes"]
    edges = graph["edges"]

    wx, wy, wth = read_csv_xy(args.waypoints, theta=True)  # type: ignore
    length = sum(math.dist((wx[k], wy[k]), (wx[k + 1], wy[k + 1])) for k in range(len(wx) - 1))
    clearance = min_clearance(wx, wy)

    rep = Representation()  # only for the grown obstacles / shrunk arena, no build
    x_min, y_min, x_max, y_max = wm.ARENA
    center = ((x_min + x_max) / 2, (y_min + y_max) / 2)

    fig = plt.figure(figsize=(12.5, 8.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.15], wspace=0.04)
    ax = fig.add_subplot(grid[0])
    panel = fig.add_subplot(grid[1])
    panel.axis("off")
    map_handles, graph_handles, path_handles = [], [], []

    # ---- map: arena, free-space boundary, obstacles and their grown (C-space) outlines
    ax.plot(*scaled(rect(wm.ARENA), k), ":", color="0.55", lw=1.4)
    map_handles.append(Line2D([], [], ls=":", color="0.55", lw=1.4, label="arena"))
    ax.plot(*scaled(rect(rep.free_arena), k), "--", color="0.6", lw=1.0)
    for poly in rep.grown:
        ax.plot(*scaled(closed(poly), k), "--", color="0.6", lw=1.0)
    map_handles.append(Line2D([], [], ls="--", color="0.6", lw=1.0,
                              label=f"configuration space limit\n(robot radius {rep.robot_radius * small_k:.0f} {small_unit})"))
    for poly in wm.OBSTACLES:
        ax.fill(*scaled(closed(poly), k), color="0.35", zorder=2)
    map_handles.append(Patch(color="0.35", label="obstacle"))

    tags = tags_m()
    centroids = [(sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)) for poly in wm.OBSTACLES]
    for tag_id, (gx, gy) in tags.items():
        on_wall = min(abs(gx - x_min), abs(gx - x_max), abs(gy - y_min), abs(gy - y_max)) < 1e-6
        if on_wall:
            # wall tag: black, label outside the arena
            color, ux, uy = "k", gx - center[0], gy - center[1]
        else:
            # obstacle tag: white so it shows on the obstacle, label toward the obstacle's middle
            cx, cy = min(centroids, key=lambda c: math.dist(c, (gx, gy)))
            color, ux, uy = "white", cx - gx, cy - gy
        ax.plot(gx * k, gy * k, "x", color=color, ms=8, mew=2, zorder=6)
        ax.annotate(f"{tag_id}", (gx * k, gy * k), xytext=(9 * math.copysign(1, ux) if abs(ux) > 0.05 else 0,
                                                    9 * math.copysign(1, uy) if abs(uy) > 0.05 else 0),
                    textcoords="offset points", ha="center", va="center", fontsize=8,
                    color="0.3" if on_wall else "white", zorder=6)
    if tags:
        map_handles.append(Line2D([], [], marker="x", color="k", ls="", ms=8, mew=2, label="tag (known position)"))

    # ---- representation graph: thin edges carry the shape, tiny nodes on top
    for a, b in edges:
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        ax.plot([x1 * k, x2 * k], [y1 * k, y2 * k], "-", color=GRAPH_COLOR, lw=1.0, alpha=0.6, zorder=1)
    ax.scatter([p[0] * k for p in nodes], [p[1] * k for p in nodes], s=2, color=GRAPH_COLOR, zorder=1)
    graph_handles.append(Line2D([], [], color=GRAPH_COLOR, lw=1.0, alpha=0.8, marker="o", ms=2,
                                label=f"{len(nodes)} nodes, {len(edges)} edges"))

    # ---- driven path (estimated pose from the run)
    if args.traj:
        tx, ty = read_csv_xy(args.traj)  # type: ignore
        ax.plot(*scaled((tx, ty), k), ls=DRIVEN_STYLE, color=DRIVEN_COLOR, lw=1.8, alpha=0.9, zorder=4)
        path_handles.append(Line2D([], [], ls=DRIVEN_STYLE, color=DRIVEN_COLOR, lw=1.8,
                                   label="driven (robot's estimate)"))

    # ---- planned path: legs, waypoints with heading ticks, start / goal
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
    path_handles.append(Line2D([], [], marker="*", color="k", ls="", ms=13, label="goal"))

    # ---- summary
    rows = [(f"WP{n_wp}", f"({x * k:.2f}, {y * k:.2f})", f"{math.degrees(th):6.0f}")
            for n_wp, (x, y, th) in enumerate(zip(wx, wy, wth))]
    table = "\n".join(f"{a:<5s}{b:<14s}{c}" for a, b, c in rows)
    summary = (f"path length        {length * k:.2f} {unit}\n"
               f"waypoints          {len(wx)}\n"
               f"min clearance      {clearance * small_k:.1f} {small_unit}\n"
               f"  (robot center to nearest\n   obstacle / wall)\n\n"
               f"{'':<5s}{f'x, y ({unit})':<14s}{'θ (deg)'}\n{table}")

    pad = 0.15
    ax.set_xlim((x_min - pad) * k, (x_max + pad) * k)
    ax.set_ylim((y_min - pad) * k, (y_max + pad) * k)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(args.title or os.path.basename(args.graph).replace("_graph.json", ""))

    # legends grouped in the side panel, stacked top to bottom, then the summary under them
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer() # type: ignore
    y = 1.0
    for title, handles in (("Map", map_handles), ("Graph", graph_handles), ("Path", path_handles)):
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