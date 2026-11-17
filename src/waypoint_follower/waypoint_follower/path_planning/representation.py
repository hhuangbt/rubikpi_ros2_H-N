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

        self.arena = self.shrunk_arena()
        self.obstacles = self.grown_obstacles()
        self.robot_radius = robot_radius

        self.free_arena = self.shrunk_arena()
        self.grown = self.grown_obstacles()

        self.start_goal_links = None

        self.nodes = [] # [(x, y)], index = node id
        self.edges = {} # node id -> [(neighbour id, length)]

        self.SEGMENT_STEP = 0.01 # m, how finely to check for intersecting lines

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
        """
        Add start and goal as nodes and connect each to every node it can reach in a straight line.
        Returns (start id, goal id).
        """

        for point in (start, goal):
            if not self.point_is_free(point):
                raise ValueError(f"{point} is inside a grown obstacle or too close to a wall")

        ids = []
        for point in (start, goal):
            new_id = self.add_node(point)

            # reachable nodes, nearest first (start can link to goal when the goal is added)
            reachable = []
            for node_idx in range(new_id):
                if self.segment_is_free(point, self.nodes[node_idx]):
                    reachable.append(node_idx)
            # sort by smallest distances
            sorted(reachable, key=lambda x: math.dist(point, x))

            # add an edge to the closest nodes under links
            for other in reachable[:self.start_goal_links]:
                self.add_edge(new_id, other)

            ids.append(new_id)
        return tuple(ids)

    #  geometry
    def grown_obstacles(self):
        def unit_normal(edge):
            p1, p2 = edge
            x, y = p1
            nx, ny = p2

            dx, dy = (nx - x, ny - y)
            length = math.sqrt(dx**2 + dy**2)

            return (-dy / length, dx / length)

        # The obstacles grown by robot_radius (the configuration-space obstacles).
        # assuming that the polygons are listed in clockwise order for building
        
        grown = []
        for obstacle in self.obstacles:
            edges = list(zip(obstacle, obstacle[1:] + obstacle[:1]))
            corners = []
            # new corners are at the intersection of edge lines after being normaled out
            # each corner is shared by the edge coming into it and the edge leaving it
            for edge_in, edge_out in zip(edges, edges[1:] + edges[:1]):
                corner_x, corner_y = edge_in[1]
                n1x, n1y = unit_normal(edge_in)
                n2x, n2y = unit_normal(edge_out)

                # push the corner out halfway between the two normals
                bisector_x, bisector_y = n1x + n2x, n1y + n2y

                # dot product of two unit vectors = cos of the angle between them
                # (1 for a straight edge, 0 for a square corner, near -1 for a very sharp one)
                cos_between = n1x * n2x + n1y * n2y

                # moving `scale` along the bisector takes the corner this far from each edge line:
                #   scale * (bisector . n1) = scale * (n1.n1 + n2.n1) = scale * (1 + cos_between)
                # and we need that to be exactly robot_radius
                scale = self.robot_radius / (1 + cos_between)

                corners.append((corner_x + scale * bisector_x, corner_y + scale * bisector_y))
            grown.append(corners)
        return grown


    def shrunk_arena(self):
        # adjust for robot radius at edges of arena
        x_min, y_min, x_max, y_max = self.arena
        return (x_min + self.robot_radius, 
                y_min + self.robot_radius, 
                x_max - self.robot_radius, 
                y_max - self.robot_radius)

    def point_is_free(self, point: tuple):
        # return true if robot can be at point 
        # i.e. not in obstacle or close to wall

        eps = 1e-9
        x, y = point

        # check arena bounds
        x_min, y_min, x_max, y_max = self.free_arena
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            return False

        # check obstacles bounds
        # just shoot a ray from the point to the right and count the edges it crosses;
        # if no obstacles, will not hit any edge
        # if inside obstacle, will hit 1 edge
        # if outside, and obstacle is to the right, will hit 2 edges
        # repeat -> is inside obstacle on map only if it hits an odd number of edges
        for obstacle in self.grown:
            crossings = 0
            on_outline = False
            
            # check if point is on an edge for a given point, or on the interior of an obstacle
            for (x1, y1), (x2, y2) in zip(obstacle, obstacle[1:] + obstacle[:1]):
                # vectors from the edge's start to its end, and to the point
                edge_x, edge_y = x2 - x1, y2 - y1
                to_point_x, to_point_y = x - x1, y - y1

                # cross product is 0 when the point lies on the edge's (infinite) line
                cross = edge_x * to_point_y - edge_y * to_point_x
                on_line = abs(cross) < eps

                # and it must also lie between the edge's ends
                within_x = min(x1, x2) - eps <= x <= max(x1, x2) + eps
                within_y = min(y1, y2) - eps <= y <= max(y1, y2) + eps

                if on_line and within_x and within_y:
                    on_outline = True
                    break

                # count edges the ray (going right from the point) crosses
                if (y1 > y) != (y2 > y):
                    x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    if x_cross > x:
                        crossings += 1

            # odd number of crossings: the point is inside this obstacle
            if not on_outline and crossings % 2 == 1:
                return False

        return True

    def segment_is_free(self, p: tuple, q: tuple):
        # does the segment go through or hit an obstacle
        segments = math.ceil(math.dist(p, q) / self.SEGMENT_STEP)
        steps = max(1, segments)
        
        # check for each point on the line segment
        # if any are inside 
        px, py = p
        qx, qy = q
        dx = qx - px
        dy = qy - py
        for i in range(steps + 1):
            t = i / steps       # fraction up line segment
            x = px + t * dx 
            y = py + t * dy
            if not self.point_is_free((x, y)):
                return False
        return True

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
        raise NotImplementedError