import math
import random

from waypoint_follower.core import config as cfg, world_map as wm
from waypoint_follower.path_planning.search import Search


class Filler:
    def __init__(self, arena=wm.ARENA, robot_radius=wm.ROBOT_RADIUS, lane_width=cfg.LANE_WIDTH):
        # arena: (x_min, y_min, x_max, y_max), m
        # robot_radius: m, config space of robot
        # lane_width: m, how far apart each lane is
        self.arena = arena
        self.robot_radius = robot_radius
        self.lane_width = lane_width
        self.free_area = self.shrunk_arena()

    def shrunk_arena(self):
        # adjust for robot radius at edges of arena
        x_min, y_min, x_max, y_max = self.arena
        return (x_min + self.robot_radius, 
                y_min + self.robot_radius, 
                x_max - self.robot_radius, 
                y_max - self.robot_radius)

    def points(self, start):
        """
        Ordered (x, y) points to drive through, beginning at start (x, y).
        Each subclass implements this.
        """
        raise NotImplementedError

    def waypoints(self, start):
        """start (x, y, theta) -> waypoints [(x, y, theta)] for the follower."""
        pts = self.points(start[:2])
        # headings: start keeps its real heading, every other waypoint faces its next leg;
        # no smoothing (is_free=None), the corners of a coverage path are deliberate
        return Search.path_to_waypoints(pts, start[2], final_theta=None, is_free=None)


class Lawnmower(Filler):

    def points(self, start):
        # 1. lane positions: first lane at the free area's edge nearest the start, then every
        #    lane_width across, last lane on the far edge (so the far strip is not missed)
        # 2. for each lane, add its two end points, flipping direction every lane
        # 3. begin with a leg from start to the first lane's first end point
        x_min, y_min, x_max, y_max = self.free_area

        if x_min > x_max or y_min > y_max:
            return [start]

        if self.lane_width <= 0:
            return [start]

        # Decide whether to sweep upward from bottom edge or downward from top edge.
        # We choose the horizontal edge closest to the robot's start.
        start_x, start_y = start
        dist_to_bottom = abs(start_y - y_min)
        dist_to_top = abs(start_y - y_max)

        # Spread the lanes evenly between the two edges: enough gaps that none is wider than
        # lane_width, all the same size, first lane on one edge and last lane on the other.
        span = y_max - y_min
        gaps = max(1, math.ceil(span / self.lane_width - 1e-9))
        spacing = span / gaps
        lanes = [y_min + i * spacing for i in range(gaps + 1)]

        # Sweep downward from the top edge instead if the start is closer to it.
        if dist_to_bottom > dist_to_top:
            lanes.reverse()

        # Start by driving from the real start to the first lane endpoint.
        # Pick the left/right endpoint closest to the start.
        first_y = lanes[0]
        left_first = (x_min, first_y)
        right_first = (x_max, first_y)

        if math.dist(start, left_first) <= math.dist(start, right_first):
            go_left_to_right_first = True
        else:
            go_left_to_right_first = False

        pts = [start]

        for i, y in enumerate(lanes):
            left = (x_min, y)
            right = (x_max, y)

            # Flip direction every lane.
            if i % 2 == 0:
                if go_left_to_right_first:
                    pts.append(left)
                    pts.append(right)
                else:
                    pts.append(right)
                    pts.append(left)
            else:
                if go_left_to_right_first:
                    pts.append(right)
                    pts.append(left)
                else:
                    pts.append(left)
                    pts.append(right)

        return pts


class Spiral(Filler):
    """
    Rectangular spiral inward: drive a side, turn left, repeat; after the first three sides,
    every second side is one lane_width shorter, so each lap steps in by one lane.
    """
    min_leg = 0.10      # m, legs shorter than this are merged into the next waypoint

    def points(self, start):
        x_min, y_min, x_max, y_max = self.free_area
        width, height = x_max - x_min, y_max - y_min

        # corners counter-clockwise, and the direction of the side leaving each one
        corners = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]

        # start at the corner nearest the robot
        d = min(range(4), key=lambda i: math.dist(start, corners[i]))
        x, y = corners[d]
        pts = [start, (x, y)]

        leg = 0
        while True:
            # legs 0, 1, 2 are full length; from then on every second leg is one lane shorter
            side = width if d % 2 == 0 else height
            length = side - self.lane_width * max(0, (leg - 1) // 2)
            if length <= 0:
                break

            dx, dy = directions[d]
            x, y = x + dx * length, y + dy * length

                        # a very short leg: replace the previous waypoint instead of adding one,
            # so the robot goes straight to the latest point (never replaces the start)
            if len(pts) > 1 and math.dist(pts[-1], (x, y)) < self.min_leg:
                pts[-1] = (x, y)
            else:
                pts.append((x, y))
            # pts.append((x, y))

            d = (d + 1) % 4     # turn left
            leg += 1

        return pts


class Trilobite(Filler):
    """
    Edge first, then random bouncing: one lap around the edge of the free area (wall mapping),
    then drive straight until hitting the edge of the free area (a virtual wall), turn to a random
    heading pointing back into the area, and repeat.
    """

    bounces = 40                        # straight runs after the edge lap
    max_deviation = math.radians(75)    # new heading is within this of the wall's inward normal
    seed = None                         # set an int for a repeatable path

    def points(self, start):
        x_min, y_min, x_max, y_max = self.free_area

        if x_min > x_max or y_min > y_max:
            return [start]

        corners = [
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        ]

        start_idx = min(
            range(len(corners)),
            key=lambda i: math.dist(start, corners[i])
        )

        ordered_corners = corners[start_idx:] + corners[:start_idx]

        pts = [start]
        pts.extend(ordered_corners)

        # Close the edge lap by returning to the first edge corner.
        pts.append(ordered_corners[0])

        # inward normal angle of each wall of the free area
        inward = {"left": 0.0, "right": math.pi, "bottom": math.pi / 2, "top": -math.pi / 2}

        rng = random.Random(self.seed)
        x, y = pts[-1]
        # leave the corner pointing into the area, between its two walls
        heading = math.atan2((y_min + y_max) / 2 - y, (x_min + x_max) / 2 - x) \
            + rng.uniform(-math.pi / 4, math.pi / 4)

        for _ in range(self.bounces):
            # drive straight until the first wall: smallest positive distance to any of the 4 lines
            c, s = math.cos(heading), math.sin(heading)
            hits = []
            if c > 1e-9:
                hits.append(((x_max - x) / c, "right"))
            if c < -1e-9:
                hits.append(((x_min - x) / c, "left"))
            if s > 1e-9:
                hits.append(((y_max - y) / s, "top"))
            if s < -1e-9:
                hits.append(((y_min - y) / s, "bottom"))
            dist, wall = min(hits)

            x, y = x + dist * c, y + dist * s
            pts.append((x, y))

            # bounce: random new heading pointing back into the area
            heading = inward[wall] + rng.uniform(-self.max_deviation, self.max_deviation)

        return pts


FILLERS = {
    "lawnmower": Lawnmower,
    "spiral": Spiral,
    "trilobite": Trilobite,
}


def make_filler(name):
    if name not in FILLERS:
        raise ValueError(f"Unknown filler '{name}'. Options: {sorted(FILLERS)}")
    return FILLERS[name]()