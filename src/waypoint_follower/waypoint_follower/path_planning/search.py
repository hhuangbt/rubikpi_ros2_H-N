"""
Search over a representation graph, and turning the result into waypoints for the follower
"""
import math

from .representation import Representation
import heapq

class Search:
    SMOOTH_TOLERANCE = 0.05 #m

    def search(self, representation: Representation, start_id, goal_id):
        raise NotImplementedError

    @staticmethod
    def path_to_waypoints(points, start_theta, final_theta=None, is_free=None):
        """
        Turn any path [(x, y)] from any search into waypoints [(x, y, theta)] for the waypoint follower.
        """
        # no path
        if points is None or len(points) == 0:
            return []

        # just one point
        if len(points) == 1:
            theta = final_theta if final_theta is not None else start_theta
            return [(points[0][0], points[0][1], theta)]

        # smooth out points that travel in basically the same direction that are close together
        simplified = Search._smooth_on_Line(points, is_free) if is_free else list(points)

        waypoints = []

        for i in range(len(simplified)):
            x, y = simplified[i]

            if i == 0:
                theta = start_theta
            elif i < len(simplified) - 1:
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
    def _smooth_LOS(points, is_free):
        """
        Line-of-sight smoothing: from the last kept point, jump to the furthest later point
        that is directly reachable (is_free), keep it, repeat.
        """
        kept = [points[0]]
        i = 0

        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not is_free(points[i], points[j]):
                j -= 1
            kept.append(points[j])
            i = j

        return kept

    @staticmethod
    def _smooth_on_Line(points, is_free, tolerance=SMOOTH_TOLERANCE):
        def point_line_max_dist(start, end, tolerance):
            # line between 1 or 2 points is always < tolerance
            # end == start -> 1 point
            # end - start = 1, only 2 points in line
            if end - start <= 1:
                return True

            x1, y1 = points[start]
            x2, y2 = points[end]

            dx = x2 - x1
            dy = y2 - y1

            line_len = math.sqrt(dx**2 + dy**2)

            # check for all points in between that perpendicular dist is within tolerance
            for idx in range(start + 1, end):
                x, y = points[idx]
                # project onto the segment, clamp to its ends, measure to that closest point
                t = ((x - x1) * dx + (y - y1) * dy) / line_len**2
                t = max(0.0, min(1.0, t))

                perp_dist = math.dist((x, y), (x1 + t * dx, y1 + t * dy))
                if perp_dist > tolerance:
                    return False

            return True

        n = len(points)
        culled_points = [points[0]]

        # greedy straight lining
        i = 0
        while i < n - 1:
            forward_look = 0
            while (
                ((i + forward_look) < n) 
                and point_line_max_dist(i, i + forward_look, tolerance) 
                and is_free(points[i], points[i + forward_look])
            ):
                forward_look += 1

            # should end with index = n, or index 1 plus forward, regardless subtract 1 to get last val index
            i += forward_look - 1 # gets assigned on the next loop around
            culled_points.append(points[i])

        return culled_points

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

    def search(self, representation: Representation, start_id, goal_id):
        open_heap = []
        heapq.heappush(open_heap, (0.0, start_id))

        came_from = {}

        g_score = {
            node_id: math.inf
            for node_id in range(len(representation.nodes))
        }
        g_score[start_id] = 0.0

        # f_score = {
        #     node_id: math.inf
        #     for node_id in range(len(representation.nodes))
        # }
        # f_score[start_id] = self.heuristic(representation, start_id, goal_id)

        closed = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            if current == goal_id:
                return self._reconstruct_path(came_from, current)

            closed.add(current)

            for neighbor, cost in representation.edges.get(current, []):
                if neighbor in closed:
                    continue

                tentative_g = g_score[current] + cost

                if tentative_g < g_score.get(neighbor, math.inf):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    f = tentative_g + self.heuristic(representation, neighbor, goal_id)

                    heapq.heappush(open_heap, (f, neighbor))

        return None

    @staticmethod
    def _reconstruct_path(came_from, current):
        node_ids = [current]

        while current in came_from:
            current = came_from[current]
            node_ids.append(current)

        node_ids.reverse()

        return node_ids



SEARCHES = {
    "astar": AStar,
}

def make_search(name):
    if name not in SEARCHES:
        raise ValueError(f"Unknown search '{name}'. Options: {sorted(SEARCHES)}")
    return SEARCHES[name]()