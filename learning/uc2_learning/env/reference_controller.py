"""External reference controller labeled 'Python approximation' (Step 9).

Strictly isolated from WarehouseEnv observations and action path.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from uc2_learning.env.geometry import (
    RADIUS,
    SCAN_RANGE_MAX,
    SCAN_RANGE_MIN,
    advance,
    rect_distance,
    scan_points,
)
from uc2_learning.limits import MAX_VEL_THETA, MAX_VEL_X, MIN_VEL_X


def astar_path(occ_map, start_xy, goal_xy, inflation_radius=RADIUS):
    """8-connected A* path in world coordinates [(x, y), ...] or [] if blocked."""
    sx, sy = occ_map.world_to_cell(start_xy[0], start_xy[1])
    gx, gy = occ_map.world_to_cell(goal_xy[0], goal_xy[1])
    if not occ_map.in_bounds(sx, sy) or not occ_map.in_bounds(gx, gy):
        return []
    blocked = occ_map.inflated_obstacles(inflation_radius)
    if blocked[sy, sx] or blocked[gy, gx]:
        return []

    res = occ_map.resolution
    diag = res * math.sqrt(2.0)
    neighbors = (
        (-1, 0, res),
        (1, 0, res),
        (0, -1, res),
        (0, 1, res),
        (-1, -1, diag),
        (1, -1, diag),
        (-1, 1, diag),
        (1, 1, diag),
    )

    def h_fn(x, y):
        return math.hypot(x - gx, y - gy) * res

    open_heap = [(h_fn(sx, sy), 0.0, sx, sy)]
    g_score = {(sx, sy): 0.0}
    came_from = {}
    w, h = occ_map.width, occ_map.height

    while open_heap:
        _, g, cx, cy = heapq.heappop(open_heap)
        if (cx, cy) == (gx, gy):
            cells = [(cx, cy)]
            while (cx, cy) in came_from:
                cx, cy = came_from[(cx, cy)]
                cells.append((cx, cy))
            cells.reverse()
            return [occ_map.cell_to_world(ix, iy) for ix, iy in cells]
        if g > g_score.get((cx, cy), float("inf")):
            continue
        for dx, dy, step_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx]:
                if dx and dy and (blocked[cy, nx] or blocked[ny, cx]):
                    continue
                ng = g + step_cost
                if ng < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = (cx, cy)
                    heapq.heappush(open_heap, (ng + h_fn(nx, ny), ng, nx, ny))
    return []


class PythonApproxController:
    """Hosted reference baseline: A* route + 2 s velocity-pair arc sampler."""

    label = "Python approximation"

    def __init__(
        self,
        max_vel_x=MAX_VEL_X,
        min_vel_x=MIN_VEL_X,
        max_vel_theta=MAX_VEL_THETA,
        robot_radius=RADIUS,
        sim_time=2.0,
        sim_step=0.2,
    ):
        self.max_vel_x = float(max_vel_x)
        self.min_vel_x = float(min_vel_x)
        self.max_vel_theta = float(max_vel_theta)
        self.robot_radius = float(robot_radius)
        self.sim_time = float(sim_time)
        self.sim_step = float(sim_step)

    def _waypoint(self, path, rx, ry, lookahead=1.0):
        if not path:
            return None
        best_i = min(range(len(path)), key=lambda i: math.hypot(path[i][0] - rx, path[i][1] - ry))
        acc = 0.0
        for i in range(best_i, len(path) - 1):
            acc += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
            if acc >= lookahead:
                return path[i + 1]
        return path[-1]

    def command(
        self,
        occ_map,
        robot_pose,
        goal_xy,
        scan_ranges,
        tracks_base=(),
        angle_min=0.0,
        angle_increment=math.radians(1),
        range_min=SCAN_RANGE_MIN,
        range_max=SCAN_RANGE_MAX,
    ):
        """Return (v, w) nominal command; returns (0.0, 0.0) if all arcs are blocked."""
        rx, ry, ryaw = robot_pose
        dist_goal = math.hypot(goal_xy[0] - rx, goal_xy[1] - ry)
        if dist_goal <= 0.25:
            return 0.0, 0.0

        path = astar_path(occ_map, (rx, ry), goal_xy, inflation_radius=self.robot_radius)
        if not path:
            return 0.0, 0.0
        target = self._waypoint(path, rx, ry) or goal_xy

        pts = scan_points(scan_ranges, angle_min, angle_increment, range_min, range_max)
        # Filter points within local planning radius (~4 m) for speed
        if len(pts):
            pts = pts[np.hypot(pts[:, 0], pts[:, 1]) <= 4.0]

        v_samples = np.linspace(0.0, self.max_vel_x, 6)
        w_samples = np.linspace(-self.max_vel_theta, self.max_vel_theta, 11)
        steps = int(round(self.sim_time / self.sim_step))
        ts = np.arange(1, steps + 1, dtype=np.float64) * self.sim_step

        best_score = float("inf")
        best_vw = None

        for v in v_samples:
            for w in w_samples:
                if abs(v) < 1e-4 and abs(w) < 1e-4:
                    continue
                if abs(w) < 1e-6:
                    lx = v * ts
                    ly = np.zeros_like(ts)
                    lyaw = np.zeros_like(ts)
                else:
                    lyaw = w * ts
                    lx = (v / w) * np.sin(lyaw)
                    ly = (v / w) * (1.0 - np.cos(lyaw))

                c, s = math.cos(ryaw), math.sin(ryaw)
                wx = rx + c * lx - s * ly
                wy = ry + s * lx + c * ly

                # Check static scan clearance along arc
                min_clear = 99.0
                if len(pts):
                    dists = np.hypot(pts[:, 0][None, :] - lx[:, None], pts[:, 1][None, :] - ly[:, None])
                    min_clear = float(np.min(dists))
                    if min_clear <= self.robot_radius:
                        continue

                # Check predicted moving track clearance
                mover_hit = False
                for k, t_val in enumerate(ts):
                    for tr in tracks_base:
                        ahead = advance(tr, t_val)
                        d_m = rect_distance(float(lx[k]), float(ly[k]), ahead)
                        if d_m <= self.robot_radius:
                            mover_hit = True
                            break
                        min_clear = min(min_clear, d_m)
                    if mover_hit:
                        break
                if mover_hit:
                    continue

                end_dist = math.hypot(target[0] - float(wx[-1]), target[1] - float(wy[-1]))
                heading_err = abs(
                    (math.atan2(target[1] - float(wy[-1]), target[0] - float(wx[-1])) - (ryaw + float(lyaw[-1])) + math.pi)
                    % (2.0 * math.pi)
                    - math.pi
                )
                clear_cost = max(0.0, 0.5 - min_clear) * 2.0
                score = end_dist + 0.35 * heading_err + clear_cost - 0.1 * v
                if score < best_score:
                    best_score = score
                    best_vw = (float(v), float(w))

        return best_vw if best_vw is not None else (0.0, 0.0)
