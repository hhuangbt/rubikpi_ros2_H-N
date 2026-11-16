"""
Search over a representation graph, and turning the result into waypoints for the follower
"""
import math

from representation import Representation

class Search:

    def search(self, representation: Representation, start, goal):
        raise NotImplementedError

    @staticmethod
    def path_to_waypoints(points, merge_angle=math.radians(10), final_theta=None):
        """
        Turn any path [(x, y)] from any search into waypoints [(x, y, theta)] for the waypoint follower.
        """
        # TODO
        raise NotImplementedError


class AStar(Search):
    def heuristic(self, representation: Representation, node, goal):
        """Estimated remaining cost from node to goal."""
        return math.dist(representation.nodes[node], representation.nodes[goal])

    def search(self, representation: Representation, start, goal):
        # TODO
        raise NotImplementedError


SEARCHES = {
    "astar": AStar,
}

def make_search(name):
    if name not in SEARCHES:
        raise ValueError(f"Unknown search '{name}'. Options: {sorted(SEARCHES)}")
    return SEARCHES[name]()