#!/usr/bin/env python3
"""
Plot a planned path: the representation graph (nodes + edges), the map, and the waypoints.

Inputs are the files written by plan_waypoints():
    hw4_<rep>_<stamp>_graph.json      {"nodes": [[x, y], ...], "edges": [[a, b], ...]}
    hw4_<rep>_<stamp>_waypoints.csv   x, y, theta

The arena, obstacles and robot radius come from world_map, and the grown obstacles /
shrunk arena from Representation (same code the planner used).

Run from the folder that contains waypoint_follower/:
    python3 plot_plan.py --graph hw4_voronoi_..._graph.json --waypoints hw4_voronoi_..._waypoints.csv
    python3 plot_plan.py ... --traj hw4_voronoi_trajectory_....csv --out plots/voronoi.png
"""
import argparse
import csv
import json
import math
import os

import matplotlib.pyplot as plt

from waypoint_follower.core import world_map as wm
from waypoint_follower.path_planning.representation import Representation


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, help="*_graph.json from plan_waypoints")
    ap.add_argument("--waypoints", required=True, help="*_waypoints.csv from plan_waypoints")
    ap.add_argument("--traj", help="optional trajectory CSV from the run, to overlay the driven path")
    ap.add_argument("--title", help="plot title (default: from the file name)")
    ap.add_argument("-o", "--out", help="save to this file instead of showing")
    args = ap.parse_args()

    with open(args.graph) as f:
        graph = json.load(f)
    nodes = graph["nodes"]
    edges = graph["edges"]

    wx, wy, wth = read_csv_xy(args.waypoints, theta=True)
    length = sum(math.dist((wx[k], wy[k]), (wx[k + 1], wy[k + 1])) for k in range(len(wx) - 1))

    rep = Representation()  # only for the grown obstacles / shrunk arena, no build

    fig, ax = plt.subplots(figsize=(7, 7))

    # map
    ax.plot(*rect(wm.ARENA), color="black", lw=2, label="arena")
    ax.plot(*rect(rep.free_arena), color="0.5", lw=1, ls="--", label="free space boundary (grown by robot radius)")
    for k, poly in enumerate(wm.OBSTACLES):
        ax.fill(*closed(poly), color="0.3", label="obstacle" if k == 0 else None)
    for k, poly in enumerate(rep.grown):
        ax.plot(*closed(poly), color="0.5", lw=1, ls="--")

    # representation graph
    for a, b in edges:
        (x1, y1), (x2, y2) = nodes[a], nodes[b]
        ax.plot([x1, x2], [y1, y2], color="tab:blue", lw=0.6, alpha=0.35)
    ax.scatter([p[0] for p in nodes], [p[1] for p in nodes], s=4, color="tab:blue",
               label=f"graph ({len(nodes)} nodes, {len(edges)} edges)")

    # driven path
    if args.traj:
        tx, ty = read_csv_xy(args.traj)
        ax.plot(tx, ty, color="tab:green", lw=1.5, label="driven (estimated)")

    # planned path + headings
    ax.plot(wx, wy, color="tab:red", lw=2.5, marker="o", ms=5, label=f"planned path ({length:.2f} m)")
    arrow = 0.12
    for x, y, th in zip(wx, wy, wth):
        ax.arrow(x, y, arrow * math.cos(th), arrow * math.sin(th),
                 head_width=0.04, color="tab:red", length_includes_head=True)
    for k, (x, y) in enumerate(zip(wx, wy)):
        ax.annotate(f"WP{k}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)

    ax.plot(wx[0], wy[0], marker="s", ms=10, color="tab:orange", ls="none", label="start")
    ax.plot(wx[-1], wy[-1], marker="*", ms=14, color="tab:purple", ls="none", label="goal")

    title = args.title or os.path.basename(args.graph).replace("_graph.json", "")
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.tight_layout()

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()