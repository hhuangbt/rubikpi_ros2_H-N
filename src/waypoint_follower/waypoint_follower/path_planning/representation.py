"""
World representations for path planning, turn the known map (arena + obstacles) into a graph

Every representation produces a graph of nodes (x, y) and edges (w/ lengths)
"""
import math

import core.world_map as map

EPS = 1e-9


class Representation:
    def __init__(self, arena=map.ARENA, obstacles=map.OBSTACLES, robot_radius=map.ROBOT_RADIUS):
        # arena: (x_min, y_min, x_max, y_max)

        # obstacles: list of polygons, each a list of (x, y) corners in order

        # robot_radius: m, robot size + safety margin; obstacles grow by this, the arena shrinks by it

        self.arena = arena
        self.obstacles = obstacles
        self.robot_radius = robot_radius

        self.nodes = [] # [(x, y)], index = node id
        self.edges = {} # node id -> [(neighbour id, length)]

    #  graph
    def add_node(self, point):
        point = (float(point[0]), float(point[1]))
        self.nodes.append(point)
        self.edges[len(self.nodes) - 1] = []
        return len(self.nodes) - 1

    def add_edge(self, a, b):
        if a == b:
            return

        for n, _ in self.edges.get(a, []):
            if n == b:
                return

        length = math.dist(self.nodes[a], self.nodes[b])

        self.edges[a].append((b, length))
        self.edges[b].append((a, length))

    def build(self):
        """Create the representation's nodes and edges. Each subclass implements this."""
        raise NotImplementedError

    def connect_start_goal(self, start, goal):
        start_xy = (start[0], start[1])
        goal_xy = (goal[0], goal[1])

        if not self.point_is_free(start_xy):
            raise ValueError(f"Start point is not in free space: {start_xy}")

        if not self.point_is_free(goal_xy):
            raise ValueError(f"Goal point is not in free space: {goal_xy}")

        existing_nodes = list(range(len(self.nodes)))

        start_id = self.add_node(start_xy)
        goal_id = self.add_node(goal_xy)

        def visible(a, b):
            if hasattr(self, "_visibility_segment_is_free"):
                return self._visibility_segment_is_free(a, b)
            return self.segment_is_free(a, b)

        if visible(start_xy, goal_xy):
            self.add_edge(start_id, goal_id)

        for node_id in existing_nodes:
            p = self.nodes[node_id]

            if visible(start_xy, p):
                self.add_edge(start_id, node_id)

            if visible(goal_xy, p):
                self.add_edge(goal_id, node_id)

        return start_id, goal_id

    #  geometry
    def grown_obstacles(self):
        """The obstacles grown by robot_radius (the configuration-space obstacles)."""
        # TODO
        grown = []
        r = self.robot_radius

        for poly in self.obstacles:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]

            xmin = min(xs) - r
            xmax = max(xs) + r
            ymin = min(ys) - r
            ymax = max(ys) + r

            grown.append([
                (xmin, ymin),
                (xmax, ymin),
                (xmax, ymax),
                (xmin, ymax),
            ])

        return grown

    def shrunk_arena(self):
        """The arena shrunk by robot_radius: the robot centre must stay inside it."""
        # TODO
        x_min, y_min, x_max, y_max = self.arena
        r = self.robot_radius

        return (
            x_min + r,
            y_min + r,
            x_max - r,
            y_max - r,
        )

    def point_is_free(self, point):
        """True if the robot centre can be at point: inside the shrunk arena, outside every grown obstacle."""
        # TODO
        x, y = point
        x_min, y_min, x_max, y_max = self.shrunk_arena()

        if x < x_min - EPS or x > x_max + EPS:
            return False

        if y < y_min - EPS or y > y_max + EPS:
            return False

        for obs in self.grown_obstacles():
            if self._point_in_or_on_polygon(point, obs):
                return False

        return True

    def segment_is_free(self, p, q):
        """True if the straight line p -> q never enters a grown obstacle or leaves the shrunk arena."""
        # TODO
        if not self.point_is_free(p):
            return False

        if not self.point_is_free(q):
            return False

        for obs in self.grown_obstacles():
            if self._segment_intersects_polygon(p, q, obs):
                return False

        return True

    # low-level geometry

    @staticmethod
    def _orientation(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    @staticmethod
    def _point_on_segment(p, a, b):
        cross = Representation._orientation(a, b, p)

        if abs(cross) > EPS:
            return False

        return (
            min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS
        )

    @staticmethod
    def _segments_intersect(a, b, c, d):
        o1 = Representation._orientation(a, b, c)
        o2 = Representation._orientation(a, b, d)
        o3 = Representation._orientation(c, d, a)
        o4 = Representation._orientation(c, d, b)

        if o1 * o2 < -EPS and o3 * o4 < -EPS:
            return True

        if abs(o1) <= EPS and Representation._point_on_segment(c, a, b):
            return True
        if abs(o2) <= EPS and Representation._point_on_segment(d, a, b):
            return True
        if abs(o3) <= EPS and Representation._point_on_segment(a, c, d):
            return True
        if abs(o4) <= EPS and Representation._point_on_segment(b, c, d):
            return True

        return False

    @staticmethod
    def _point_in_or_on_polygon(point, poly):
        x, y = point

        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]

            if Representation._point_on_segment(point, a, b):
                return True

        inside = False
        j = len(poly) - 1

        for i in range(len(poly)):
            xi, yi = poly[i]
            xj, yj = poly[j]

            if (yi > y) != (yj > y):
                x_cross = (xj - xi) * (y - yi) / ((yj - yi) + EPS) + xi
                if x < x_cross:
                    inside = not inside

            j = i

        return inside

    @staticmethod
    def _point_strictly_inside_polygon(point, poly):
        if not Representation._point_in_or_on_polygon(point, poly):
            return False

        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]

            if Representation._point_on_segment(point, a, b):
                return False

        return True

    @staticmethod
    def _segment_intersects_polygon(p, q, poly):
        if Representation._point_in_or_on_polygon(p, poly):
            return True

        if Representation._point_in_or_on_polygon(q, poly):
            return True

        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]

            if Representation._segments_intersect(p, q, a, b):
                return True

        return False

    @staticmethod
    def _segment_intersects_polygon_interior(p, q, poly):
        """
        True if segment enters polygon interior.
        Boundary touching is allowed. Used by VisibilityGraph.
        """
        samples = 80

        for k in range(1, samples):
            t = k / samples
            point = (
                p[0] + t * (q[0] - p[0]),
                p[1] + t * (q[1] - p[1]),
            )

            if Representation._point_strictly_inside_polygon(point, poly):
                return True

        return False



class VisibilityGraph(Representation):
    def build(self):
        self.nodes = []
        self.edges = {}

        for poly in self.grown_obstacles():
            for corner in poly:
                self.add_node(corner)

        n = len(self.nodes)

        for i in range(n):
            for j in range(i + 1, n):
                if self._visibility_segment_is_free(self.nodes[i], self.nodes[j]):
                    self.add_edge(i, j)

        return self

    def _point_inside_shrunk_arena(self, point):
        x, y = point
        x_min, y_min, x_max, y_max = self.shrunk_arena()

        return (
            x_min - EPS <= x <= x_max + EPS and
            y_min - EPS <= y <= y_max + EPS
        )

    def _visibility_segment_is_free(self, p, q):
        """
        VisibilityGraph allows endpoints on grown-obstacle boundaries,
        but the segment cannot pass through obstacle interior.
        """
        if not self._point_inside_shrunk_arena(p):
            return False

        if not self._point_inside_shrunk_arena(q):
            return False

        for obs in self.grown_obstacles():
            if self._segment_intersects_polygon_interior(p, q, obs):
                return False

        return True


class VoronoiGraph(Representation):
    def build(self):
        # TODO: sample points along the obstacle and arena edges, compute their Voronoi diagram,
        #       keep the vertices and edges that lie in free space
        self.nodes = []
        self.edges = {}

        x_min, y_min, x_max, y_max = self.shrunk_arena()

        # Grid resolution in meters.
        # Smaller = better graph but more nodes.
        resolution = 0.10

        # Boundary sampling resolution in meters.
        sample_step = 0.08

        # A point is considered near Voronoi if the nearest two boundary
        # samples have similar distances.
        distance_tolerance = 0.035

        boundary_samples = self._boundary_samples(sample_step=sample_step)

        grid_to_node = {}

        nx = int(math.floor((x_max - x_min) / resolution)) + 1
        ny = int(math.floor((y_max - y_min) / resolution)) + 1

        for ix in range(nx + 1):
            x = x_min + ix * resolution

            if x > x_max:
                x = x_max

            for iy in range(ny + 1):
                y = y_min + iy * resolution

                if y > y_max:
                    y = y_max

                p = (x, y)

                if not self.point_is_free(p):
                    continue

                if self._is_approx_voronoi_point(p, boundary_samples, distance_tolerance):
                    node_id = self.add_node(p)
                    grid_to_node[(ix, iy)] = node_id

        # Connect neighboring Voronoi grid nodes.
        # 8-connected grid.
        neighbor_offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

        for cell, node_id in grid_to_node.items():
            ix, iy = cell

            for dx, dy in neighbor_offsets:
                neighbor_cell = (ix + dx, iy + dy)

                if neighbor_cell not in grid_to_node:
                    continue

                neighbor_id = grid_to_node[neighbor_cell]

                if neighbor_id <= node_id:
                    continue

                p = self.nodes[node_id]
                q = self.nodes[neighbor_id]

                if self.segment_is_free(p, q):
                    self.add_edge(node_id, neighbor_id)

        # If the grid produced too few nodes, fall back to a coarse centerline graph.
        # This makes the class robust for very simple maps.
        if len(self.nodes) == 0:
            self._build_fallback_center_graph()

        return self

    def _boundary_samples(self, sample_step=0.08):
        """
        Sample points on the shrunk arena boundary and grown obstacle boundaries.
        These samples act as the sites for approximate Voronoi extraction.
        """
        samples = []

        x_min, y_min, x_max, y_max = self.shrunk_arena()

        arena_poly = [
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        ]

        samples.extend(self._sample_polygon_edges(arena_poly, sample_step))

        for obs in self.grown_obstacles():
            samples.extend(self._sample_polygon_edges(obs, sample_step))

        return samples

    @staticmethod
    def _sample_polygon_edges(poly, sample_step):
        samples = []

        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]

            length = math.dist(a, b)
            count = max(1, int(math.ceil(length / sample_step)))

            for k in range(count + 1):
                t = k / count
                x = a[0] + t * (b[0] - a[0])
                y = a[1] + t * (b[1] - a[1])
                samples.append((x, y))

        return samples

    @staticmethod
    def _nearest_two_distances(point, samples):
        """
        Return nearest and second-nearest Euclidean distances
        from point to a list of samples.
        """
        best1 = math.inf
        best2 = math.inf

        px, py = point

        for sx, sy in samples:
            d = math.hypot(px - sx, py - sy)

            if d < best1:
                best2 = best1
                best1 = d
            elif d < best2:
                best2 = d

        return best1, best2

    def _is_approx_voronoi_point(self, point, samples, tolerance):
        """
        A point is near the Voronoi graph if it is approximately equidistant
        to the nearest two boundary samples.
        """
        d1, d2 = self._nearest_two_distances(point, samples)

        if not math.isfinite(d1) or not math.isfinite(d2):
            return False

        # Avoid keeping points too close to boundaries.
        # They are not useful as safe medial-axis nodes.
        if d1 < self.robot_radius * 0.5:
            return False

        return abs(d2 - d1) <= tolerance

    def _build_fallback_center_graph(self):
        """
        Very simple fallback graph:
        place a cross around the arena center if points are free.
        """
        x_min, y_min, x_max, y_max = self.shrunk_arena()

        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)

        candidates = [
            (cx, y_min),
            (cx, cy),
            (cx, y_max),
            (x_min, cy),
            (x_max, cy),
        ]

        ids = []

        for p in candidates:
            if self.point_is_free(p):
                ids.append(self.add_node(p))

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if self.segment_is_free(self.nodes[ids[i]], self.nodes[ids[j]]):
                    self.add_edge(ids[i], ids[j])