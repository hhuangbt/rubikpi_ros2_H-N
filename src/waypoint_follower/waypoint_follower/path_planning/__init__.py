"""
World representations for path planning, turn the known map (arena + obstacles) into a graph.

Every representation is a graph of nodes (x, y) and edges (w/ lengths)
"""
import math


class Representation:
    """
    Base class: holds the graph and the shared geometry helpers.
    Subclasses only decide which nodes and edges to create, in build().
    """

    def __init__(self, arena, obstacles, robot_radius):
        # arena: (x_min, y_min, x_max, y_max)
        # obstacles: list of polygons, each a list of (x, y) corners in order
        # robot_radius: m, robot size + safety margin; obstacles grow by this, the arena shrinks by it
        self.arena = arena
        self.obstacles = obstacles
        self.robot_radius = robot_radius

        self.nodes = []        # [(x, y)], index = node id
        self.edges = {}        # node id -> [(neighbour id, length)]

    # ------------------------------------------------ graph
    def add_node(self, point):
        """Add a node at point (x, y); returns its id."""
        self.nodes.append(point)
        self.edges[len(self.nodes) - 1] = []
        return len(self.nodes) - 1

    def add_edge(self, a, b):
        """Connect nodes a and b both ways, with their straight-line length."""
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
        # TODO: add both nodes; for each, add_edge to every other node where segment_is_free
        raise NotImplementedError

    # ------------------------------------------------ geometry
    def grown_obstacles(self):
        """The obstacles grown by robot_radius (the configuration-space obstacles)."""
        # TODO
        raise NotImplementedError

    def shrunk_arena(self):
        """The arena shrunk by robot_radius: the robot centre must stay inside it."""
        # TODO
        raise NotImplementedError

    def point_is_free(self, point):
        """True if the robot centre can be at point: inside the shrunk arena, outside every grown obstacle."""
        # TODO
        raise NotImplementedError

    def segment_is_free(self, p, q):
        """True if the straight line p -> q never enters a grown obstacle or leaves the shrunk arena."""
        # TODO
        raise NotImplementedError


class VisibilityGraph(Representation):
    """
    Shortest paths. Nodes: the outward-pointing corners of the grown obstacles.
    Edges: every pair of nodes that can see each other (segment_is_free).
    """

    def build(self):
        # TODO: one node per grown obstacle corner; add_edge for each visible pair
        raise NotImplementedError


class VoronoiGraph(Representation):
    """
    Safest paths. Nodes and edges: the Voronoi diagram of the free space, i.e. the lines that stay
    as far as possible from the obstacles and the arena walls.
    """

    def build(self):
        # TODO: sample points along the obstacle and arena edges, compute their Voronoi diagram,
        #       keep the vertices and edges that lie in free space
        raise NotImplementedError