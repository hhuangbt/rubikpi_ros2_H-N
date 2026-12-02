import math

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

        lanes = []

        if dist_to_bottom <= dist_to_top:
            y = y_min
            while y < y_max:
                lanes.append(y)
                y += self.lane_width

            # Always include the far edge.
            if not lanes or abs(lanes[-1] - y_max) > 1e-9:
                lanes.append(y_max)
        else:
            y = y_max
            while y > y_min:
                lanes.append(y)
                y -= self.lane_width

            # Always include the far edge.
            if not lanes or abs(lanes[-1] - y_min) > 1e-9:
                lanes.append(y_min)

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

    def points(self, start):
        # TODO
        # 1. ring k is the free area shrunk by k * lane_width; stop once it has no area left
        # 2. walk each ring's corners in the same turning direction (e.g. counter-clockwise),
        #    and step in to the next ring at the end of each lap
        # 3. begin at the ring corner nearest the start
        x_min, y_min, x_max, y_max = self.free_area

        if x_min > x_max or y_min > y_max:
            return [start]

        if self.lane_width <= 0:
            return [start]

        # Corners in counter-clockwise order:
        # bottom-left -> bottom-right -> top-right -> top-left
        def ring_corners(a, b, c, d):
            return [
                (a, b),
                (c, b),
                (c, d),
                (a, d),
            ]

        outer = ring_corners(x_min, y_min, x_max, y_max)

        # Start at the outer-ring corner closest to the current robot start.
        start_idx = min(
            range(len(outer)),
            key=lambda i: math.dist(start, outer[i])
        )

        pts = [start]

        shrink = 0.0

        while True:
            left = x_min + shrink
            bottom = y_min + shrink
            right = x_max - shrink
            top = y_max - shrink

            if left > right or bottom > top:
                break

            corners = ring_corners(left, bottom, right, top)

            # If the remaining area has collapsed into a point.
            if abs(left - right) < 1e-9 and abs(bottom - top) < 1e-9:
                pts.append((left, bottom))
                break

            # If the remaining area has collapsed into a vertical line.
            if abs(left - right) < 1e-9:
                pts.append((left, bottom))
                pts.append((left, top))
                break

            # If the remaining area has collapsed into a horizontal line.
            if abs(bottom - top) < 1e-9:
                pts.append((left, bottom))
                pts.append((right, bottom))
                break

            # Keep the same counter-clockwise turning direction.
            # Rotating the corner list makes the first ring begin at the nearest corner.
            ordered = corners[start_idx:] + corners[:start_idx]

            for p in ordered:
                pts.append(p)

            shrink += self.lane_width

        return pts


class Trilobite(Filler):
    """
    Edge first, then the interior
    """

    def __init__(self, interior="lawnmower", **kwargs):
        super().__init__(**kwargs)
        self.interior = interior    # which filler covers the inside after the edge lap

    def points(self, start):
        # TODO
        # 1. edge lap: the free area's 4 corners, starting from the one nearest the start
        # 2. interior: the free area shrunk by one more lane_width, covered by the interior filler:
        #    FILLERS[self.interior](arena=inner, robot_radius=0.0, lane_width=self.lane_width),
        #    then append its points (robot_radius=0 since inner is already in robot-center space)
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

        # Shrink by one lane width for the interior.
        inner = (
            x_min + self.lane_width,
            y_min + self.lane_width,
            x_max - self.lane_width,
            y_max - self.lane_width,
        )

        ix_min, iy_min, ix_max, iy_max = inner

        # If no interior remains, edge lap is enough.
        if ix_min > ix_max or iy_min > iy_max:
            return pts

        if self.interior not in FILLERS:
            raise ValueError(f"Unknown interior filler '{self.interior}'. Options: {sorted(FILLERS)}")

        # Avoid Trilobite recursively calling Trilobite forever unless explicitly handled.
        if self.interior == "trilobite":
            raise ValueError("Trilobite interior cannot be 'trilobite' because that causes recursion.")

        interior_filler = FILLERS[self.interior](
            arena=inner,
            robot_radius=0.0,
            lane_width=self.lane_width,
        )

        # Start the interior path from where the edge lap ended.
        interior_start = pts[-1]
        interior_pts = interior_filler.points(interior_start)

        # interior_pts begins with interior_start. Since pts already ends there,
        # skip the duplicate first point.
        if interior_pts:
            pts.extend(interior_pts[1:])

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