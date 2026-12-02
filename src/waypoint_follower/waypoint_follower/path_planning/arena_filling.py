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
        # TODO
        # 1. lane positions: first lane at the free area's edge nearest the start, then every
        #    lane_width across, last lane on the far edge (so the far strip is not missed)
        # 2. for each lane, add its two end points, flipping direction every lane
        # 3. begin with a leg from start to the first lane's first end point
        raise NotImplementedError


class Spiral(Filler):

    def points(self, start):
        # TODO
        # 1. ring k is the free area shrunk by k * lane_width; stop once it has no area left
        # 2. walk each ring's corners in the same turning direction (e.g. counter-clockwise),
        #    and step in to the next ring at the end of each lap
        # 3. begin at the ring corner nearest the start
        raise NotImplementedError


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
        raise NotImplementedError


FILLERS = {
    "lawnmower": Lawnmower,
    "spiral": Spiral,
    "trilobite": Trilobite,
}


def make_filler(name):
    if name not in FILLERS:
        raise ValueError(f"Unknown filler '{name}'. Options: {sorted(FILLERS)}")
    return FILLERS[name]()