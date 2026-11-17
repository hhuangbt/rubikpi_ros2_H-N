"""
Search over a representation graph, and turning the result into waypoints for the follower
"""
import math

from .representation import Representation
import core.world_map as map

class Search:

    def search(self, representation: Representation, start, goal):
        raise NotImplementedError

    @staticmethod
    def path_to_waypoints(points, merge_angle=math.radians(10), final_theta=None):
        """
        Turn any path [(x, y)] from any search into waypoints [(x, y, theta)] for the waypoint follower.
        """
        # TODO
        if points is None:
            return []

        if len(points) == 0:
            return []

        if len(points) == 1:
            theta = final_theta if final_theta is not None else 0.0
            return [(points[0][0], points[0][1], theta)]

        simplified = Search._merge_collinear(points, merge_angle=merge_angle)

        waypoints = []

        for i in range(len(simplified)):
            x, y = simplified[i]

            if i < len(simplified) - 1:
                nx, ny = simplified[i + 1]
                theta = math.atan2(ny - y, nx - x)
            else:
                if final_theta is not None:
                    theta = final_theta
                else:
                    px, py = simplified[i - 1]
                    theta = math.atan2(y - py, x - px)

            waypoints.append((x, y, Search._wrap_angle(theta)))

        return waypoints


    @staticmethod
    def _merge_collinear(points, merge_angle=math.radians(10)):
        """
        Remove intermediate points where the direction change is smaller than merge_angle.
        """
        if len(points) <= 2:
            return list(points)

        merged = [points[0]]

        for i in range(1, len(points) - 1):
            prev_pt = merged[-1]
            curr_pt = points[i]
            next_pt = points[i + 1]

            a1 = math.atan2(curr_pt[1] - prev_pt[1], curr_pt[0] - prev_pt[0])
            a2 = math.atan2(next_pt[1] - curr_pt[1], next_pt[0] - curr_pt[0])

            diff = abs(Search._angle_diff(a2, a1))

            if diff >= merge_angle:
                merged.append(curr_pt)

        merged.append(points[-1])

        return merged

    @staticmethod
    def _angle_diff(a, b):
        """Smallest signed difference a - b."""
        return math.atan2(math.sin(a - b), math.cos(a - b))

    @staticmethod
    def _wrap_angle(theta):
        """Wrap angle to [-pi, pi]."""
        return math.atan2(math.sin(theta), math.cos(theta))


class AStar(Search):
    def heuristic(self, representation: Representation, node, goal):
        """Estimated remaining cost from node to goal."""
        return math.dist(representation.nodes[node], representation.nodes[goal])

    def search(self, representation: Representation, start=map.START, goal=map.GOAL):
        # TODO
        if len(representation.nodes) == 0:
            representation.build()

        start_id, goal_id = representation.connect_start_goal(start, goal)

        open_heap = []
        heapq.heappush(open_heap, (0.0, start_id))

        came_from = {}

        g_score = {
            node_id: math.inf
            for node_id in range(len(representation.nodes))
        }
        g_score[start_id] = 0.0

        f_score = {
            node_id: math.inf
            for node_id in range(len(representation.nodes))
        }
        f_score[start_id] = self.heuristic(representation, start_id, goal_id)

        closed = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            if current == goal_id:
                path_points = self._reconstruct_path(representation, came_from, current)

                final_theta = None
                if len(goal) >= 3:
                    final_theta = goal[2]

                return self.path_to_waypoints(path_points, final_theta=final_theta)

            closed.add(current)

            for neighbor, cost in representation.edges.get(current, []):
                if neighbor in closed:
                    continue

                tentative_g = g_score[current] + cost

                if tentative_g < g_score.get(neighbor, math.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    f = tentative_g + self.heuristic(representation, neighbor, goal_id)
                    f_score[neighbor] = f

                    heapq.heappush(open_heap, (f, neighbor))

        raise RuntimeError("A* failed to find a path from start to goal.")


    def _reconstruct_path(representation, came_from, current):
        node_ids = [current]

        while current in came_from:
            current = came_from[current]
            node_ids.append(current)

        node_ids.reverse()

        return [representation.nodes[node_id] for node_id in node_ids]



SEARCHES = {
    "astar": AStar,
}

def make_search(name):
    if name not in SEARCHES:
        raise ValueError(f"Unknown search '{name}'. Options: {sorted(SEARCHES)}")
    return SEARCHES[name]()