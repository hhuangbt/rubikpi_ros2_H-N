import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Data
# ---------------------------------------------------------------
TAG_MAP = {
    0: (1.6, 0.0, math.pi),
    1: (1.0, 2.6, -0.5 * math.pi),
    2: (0.0, -0.45, 0.5 * math.pi),
    3: (0.0, 2.0, 0.0),
    4: (-0.39, 0.03, 0.25 * math.pi),
}
WAYPOINTS = [(0, 0, 0), (1, 0, 0), (1, 2, math.pi), (0, 0, 0)]

# ---------------------------------------------------------------
# Style
# ---------------------------------------------------------------
PATH_COLOR = "#777"
WP_COLOR = "#1f4e9c"
TAG_COLOR = "#d9480f"

WP_LABELS = {0: "WP0 / WP3\n(0, 0, 0)", 1: "WP1\n(1, 0, 0)", 2: "WP2\n(1, 2, π)"}
WP_LABEL_OFFSETS = {0: (12, -30), 1: (10, -30), 2: (12, 6)}             # points
TAG_LABEL_OFFSETS = {0: (10, 8), 1: (14, -4), 2: (28, -16), 3: (-8, 12), 4: (-8, -30)}

TAG_HALF_WIDTH = 0.12    # m, half the drawn tag plate
TAG_ARROW_LEN = 0.30     # m
WP_ARROW_LEN = 0.22      # m
PATH_ARROW_LEN = 0.08    # m


def draw_arrow(ax, x0, y0, x1, y1, color, lw, zorder=3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=zorder)


def draw_path(ax):
    xs = [x for x, _, _ in WAYPOINTS]
    ys = [y for _, y, _ in WAYPOINTS]
    ax.plot(xs, ys, "--", color=PATH_COLOR, lw=1.6, zorder=1, label="planned path")

    # small direction arrow at the middle of each leg
    for (x0, y0, _), (x1, y1, _) in zip(WAYPOINTS, WAYPOINTS[1:]):
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        d = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        draw_arrow(ax, mx, my, mx + PATH_ARROW_LEN * ux, my + PATH_ARROW_LEN * uy, PATH_COLOR, 1.4)


def draw_waypoints(ax):
    for i, (x, y, theta) in enumerate(WAYPOINTS[:3]):     # WP3 is the same point as WP0
        ax.plot(x, y, "o", color=WP_COLOR, ms=9, zorder=5)
        draw_arrow(ax, x, y,
                   x + WP_ARROW_LEN * math.cos(theta), y + WP_ARROW_LEN * math.sin(theta),
                   WP_COLOR, 2, zorder=6)
        ax.annotate(WP_LABELS[i], (x, y), textcoords="offset points",
                    xytext=WP_LABEL_OFFSETS[i], fontsize=9, color=WP_COLOR)


def draw_tags(ax):
    for k, (x, y, theta) in TAG_MAP.items():
        nx, ny = math.cos(theta), math.sin(theta)     # direction the tag faces
        px, py = -ny, nx                              # along the tag plate

        ax.plot([x - TAG_HALF_WIDTH * px, x + TAG_HALF_WIDTH * px],
                [y - TAG_HALF_WIDTH * py, y + TAG_HALF_WIDTH * py],
                color=TAG_COLOR, lw=6, solid_capstyle="butt", zorder=4)
        draw_arrow(ax, x, y, x + TAG_ARROW_LEN * nx, y + TAG_ARROW_LEN * ny, TAG_COLOR, 1.6, zorder=4)
        ax.annotate(f"Tag {k}\n({x:g}, {y:g})", (x, y), textcoords="offset points",
                    xytext=TAG_LABEL_OFFSETS[k], fontsize=9, color=TAG_COLOR,
                    ha="right" if k in (3, 4) else "left")


def main():
    fig, ax = plt.subplots(figsize=(6.2, 7))

    draw_path(ax)
    draw_waypoints(ax)
    draw_tags(ax)

    # legend entries for the tags and waypoints (drawn without labels above)
    ax.plot([], [], color=TAG_COLOR, lw=6, label="AprilTag (arrow = facing)")
    ax.plot([], [], "o", color=WP_COLOR, label="waypoint (arrow = heading)")

    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 2.1)
    ax.set_ylim(-0.8, 2.95)
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Landmark Locations")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)

    plt.tight_layout()
    plt.savefig("arena_report.png", dpi=200)


if __name__ == "__main__":
    main()