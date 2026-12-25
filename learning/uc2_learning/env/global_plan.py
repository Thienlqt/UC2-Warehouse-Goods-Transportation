"""Shared A* and pure-lidar Radial Predictive A* global-path helper for PPO and Unity ROS."""

from __future__ import annotations

import heapq
import math

import numpy as np

from uc2_learning.env.geometry import RADIUS
from uc2_learning.env.reference_controller import astar_path

PLAN_LOOKAHEAD_M = 2.0
PLAN_INFLATION_M = 0.35
TIGHT_INFLATION_M = 0.255
DETOUR_RATIO_LIMIT = 1.35


def path_length(path_xy):
    if not path_xy or len(path_xy) < 2:
        return 0.0
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(path_xy, path_xy[1:])
    )


def compute_astar_plan(occ_map, start_xy, goal_xy, inflation_radius=PLAN_INFLATION_M):
    """Compute an 8-connected A* path [(x, y), ...] with smart tight-gap fallback.

    Plans with comfortable clearance (`inflation_radius`) and with tight clearance
    (`TIGHT_INFLATION_M` / `RADIUS`). Uses the tight path whenever the wider inflation
    either fails or forces an absurd detour (> 1.35x longer, e.g. backing out of a tight aisle).
    """
    if occ_map is None:
        return []
    safe_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=inflation_radius)
    if inflation_radius <= RADIUS:
        return safe_path

    tight_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=TIGHT_INFLATION_M)
    if not tight_path:
        tight_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=RADIUS)
    if not tight_path and not safe_path:
        # Tight-bay escape fallback (matches WarehouseEnv smooth_progress 0.15 m footprint)
        tight_path = astar_path(occ_map, start_xy, goal_xy, inflation_radius=0.15)

    if not safe_path:
        return tight_path
    if tight_path:
        safe_len = path_length(safe_path)
        tight_len = path_length(tight_path)
        if tight_len > 0.0 and safe_len > DETOUR_RATIO_LIMIT * tight_len:
            return tight_path
    return safe_path


def _weighted_astar(occ_map, start_xy, goal_xy, blocked, soft_cost, max_expansions=12000):
    """8-connected A* over precomputed static `blocked` mask with additive `soft_cost` field."""
    sx, sy = occ_map.world_to_cell(start_xy[0], start_xy[1])
    gx, gy = occ_map.world_to_cell(goal_xy[0], goal_xy[1])
    if not occ_map.in_bounds(sx, sy) or not occ_map.in_bounds(gx, gy):
        return []
    if blocked[sy, sx] or blocked[gy, gx]:
        return []

    res = occ_map.resolution
    diag = res * math.sqrt(2.0)
    nbrs = (
        (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
        (-1, -1, diag), (1, -1, diag), (-1, 1, diag), (1, 1, diag),
    )
    w, h = occ_map.width, occ_map.height
    open_heap = [(math.hypot(sx - gx, sy - gy) * res, 0.0, sx, sy)]
    g_score = {(sx, sy): 0.0}
    came = {}
    expansions = 0

    while open_heap:
        _, g, cx, cy = heapq.heappop(open_heap)
        if (cx, cy) == (gx, gy):
            cells = [(cx, cy)]
            while (cx, cy) in came:
                cx, cy = came[(cx, cy)]
                cells.append((cx, cy))
            cells.reverse()
            return [occ_map.cell_to_world(ix, iy) for ix, iy in cells]
        if g > g_score.get((cx, cy), float("inf")):
            continue
        expansions += 1
        if expansions > max_expansions:
            return []
        for dx, dy, step_cost in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx]:
                if dx and dy and (blocked[cy, nx] or blocked[ny, cx]):
                    continue
                ng = g + step_cost * (1.0 + float(soft_cost[ny, nx]))
                if ng < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = ng
                    came[(nx, ny)] = (cx, cy)
                    heapq.heappush(open_heap, (ng + math.hypot(nx - gx, ny - gy) * res, ng, nx, ny))
    return []


class RadialPredictivePlanner:
    """Pure-lidar dynamic cluster tracker + smooth radial soft-cost A* planner.

    Uses only the static occupancy map (`/map`) and 2D laser scans (`/scan`) — zero
    privileged ground-truth state. Moving scan clusters project a smooth radial cost
    corridor so weighted A* bends proactively around oncoming, crossing, sweeping, and
    overtaking obstacles without deadlocking when the robot starts inside a mover's lane.
    """

    def __init__(
        self,
        scan_offset_x=-0.064,
        max_scan_range=6.5,
        cluster_radius=0.55,
        static_hit_rad=0.75,
        static_hit_peak=55.0,
        mover_rad=1.15,
        mover_peak=90.0,
        horizon_s=4.5,
    ):
        self.scan_offset_x = float(scan_offset_x)
        self.max_scan_range = float(max_scan_range)
        self.cluster_radius = float(cluster_radius)
        self.static_hit_rad = float(static_hit_rad)
        self.static_hit_peak = float(static_hit_peak)
        self.mover_rad = float(mover_rad)
        self.mover_peak = float(mover_peak)
        self.horizon_s = float(horizon_s)
        self._prev_tracks = []
        self._cache_key = None
        self._masks = None

    def reset(self):
        self._prev_tracks = []
        self._cache_key = None
        self._masks = None

    def _get_mask(self, occ_map, radius):
        key = (id(occ_map), occ_map.grid.shape, occ_map.origin_x, occ_map.origin_y, int(occ_map.grid.sum()))
        if self._cache_key != key:
            self._masks = {}
            self._cache_key = key
        if radius not in self._masks:
            self._masks[radius] = occ_map.inflated_obstacles(radius)
        return self._masks[radius]

    @staticmethod
    def _crop_map(occ_map, pose_xy, goal_xy, pad_m=6.0):
        """Crop oversized SLAM maps around [pose, goal] so A* stays fast (<10 ms)."""
        if occ_map.width <= 220 and occ_map.height <= 220:
            return occ_map
        from uc2_learning.env.maps import OccupancyMap
        xmin = min(pose_xy[0], goal_xy[0]) - pad_m
        xmax = max(pose_xy[0], goal_xy[0]) + pad_m
        ymin = min(pose_xy[1], goal_xy[1]) - pad_m
        ymax = max(pose_xy[1], goal_xy[1]) + pad_m
        ix0 = max(0, int(math.floor((xmin - occ_map.origin_x) / occ_map.resolution)))
        iy0 = max(0, int(math.floor((ymin - occ_map.origin_y) / occ_map.resolution)))
        ix1 = min(occ_map.width, int(math.ceil((xmax - occ_map.origin_x) / occ_map.resolution)) + 1)
        iy1 = min(occ_map.height, int(math.ceil((ymax - occ_map.origin_y) / occ_map.resolution)) + 1)
        if ix1 - ix0 < 10 or iy1 - iy0 < 10:
            return occ_map
        sub = OccupancyMap(
            occ_map.origin_x + ix0 * occ_map.resolution,
            occ_map.origin_y + iy0 * occ_map.resolution,
            ix1 - ix0,
            iy1 - iy0,
            resolution=occ_map.resolution,
        )
        sub.grid = occ_map.grid[iy0:iy1, ix0:ix1]
        return sub

    def _extract_dynamic_clusters(self, occ_map, static_blk, pose, scan_ranges,
                                  angle_min=0.0, angle_increment=math.radians(1.0)):
        rx, ry, ryaw = pose
        sx = rx + self.scan_offset_x * math.cos(ryaw)
        sy = ry + self.scan_offset_x * math.sin(ryaw)
        ranges = np.asarray(scan_ranges, dtype=np.float64)
        valid = np.isfinite(ranges) & (ranges > 0.15) & (ranges < self.max_scan_range)
        idxs = np.flatnonzero(valid)
        if idxs.size == 0:
            return []
        angles = ryaw + angle_min + idxs * angle_increment
        hx = sx + ranges[idxs] * np.cos(angles)
        hy = sy + ranges[idxs] * np.sin(angles)
        ix = np.floor((hx - occ_map.origin_x) / occ_map.resolution).astype(np.int64)
        iy = np.floor((hy - occ_map.origin_y) / occ_map.resolution).astype(np.int64)
        in_b = (ix >= 0) & (ix < occ_map.width) & (iy >= 0) & (iy < occ_map.height)
        if not np.any(in_b):
            return []
        hx, hy, ix, iy = hx[in_b], hy[in_b], ix[in_b], iy[in_b]
        dyn = ~static_blk[iy, ix]
        if not np.any(dyn):
            return []
        pts_x, pts_y = hx[dyn], hy[dyn]
        clusters = []
        r_sq = self.cluster_radius * self.cluster_radius
        for x, y in zip(pts_x.tolist(), pts_y.tolist()):
            placed = False
            for c in clusters:
                dx, dy = x - c[0], y - c[1]
                if dx * dx + dy * dy < r_sq:
                    c[2].append((x, y))
                    n = len(c[2])
                    c[0] += (x - c[0]) / n
                    c[1] += (y - c[1]) / n
                    placed = True
                    break
            if not placed:
                clusters.append([x, y, [(x, y)]])
        return [(c[0], c[1], c[2]) for c in clusters if len(c[2]) >= 2]

    def plan(
        self,
        occ_map,
        pose,
        goal_xy,
        scan_ranges,
        t_now,
        angle_min=0.0,
        angle_increment=math.radians(1.0),
    ):
        """Plan a smooth radial-cost A* path around static walls and tracked moving scan clusters."""
        if occ_map is None:
            return []
        occ_map = self._crop_map(occ_map, pose[:2], goal_xy)
        static_blk = self._get_mask(occ_map, 0.18)
        safe_blk = self._get_mask(occ_map, PLAN_INFLATION_M)
        h, w = occ_map.height, occ_map.width
        res = occ_map.resolution
        soft = np.zeros((h, w), dtype=np.float32)

        def stamp_radial(cx, cy, rad, peak):
            ix0, iy0 = occ_map.world_to_cell(cx, cy)
            rc = int(math.ceil(rad / res))
            y0, y1 = max(0, iy0 - rc), min(h, iy0 + rc + 1)
            x0, x1 = max(0, ix0 - rc), min(w, ix0 + rc + 1)
            if y0 >= y1 or x0 >= x1:
                return
            ys = (np.arange(y0, y1, dtype=np.float32) - iy0) * res
            xs = (np.arange(x0, x1, dtype=np.float32) - ix0) * res
            dist = np.hypot(xs[None, :], ys[:, None])
            mask = dist < rad
            if np.any(mask):
                vals = np.where(mask, peak * np.power(np.maximum(0.0, 1.0 - dist / rad), 1.5), 0.0)
                np.maximum(soft[y0:y1, x0:x1], vals, out=soft[y0:y1, x0:x1])

        clusters = self._extract_dynamic_clusters(
            occ_map, static_blk, pose, scan_ranges, angle_min=angle_min, angle_increment=angle_increment
        )
        tracked = []
        for cx, cy, cpts in clusters:
            # Subsample points if cluster is dense for fast stamping
            stride = max(1, len(cpts) // 8)
            for hx, hy in cpts[::stride]:
                stamp_radial(hx, hy, self.static_hit_rad, self.static_hit_peak)
            best, best_d = None, 0.65
            for px, py, pvx, pvy, pt in self._prev_tracks:
                dt = t_now - pt
                if 0.05 <= dt <= 0.65:
                    d = math.hypot(cx - (px + pvx * dt), cy - (py + pvy * dt))
                    if d < best_d:
                        best_d = d
                        best = (px, py, pvx, pvy, dt)
            if best is not None:
                px, py, pvx, pvy, dt = best
                vx = 0.5 * pvx + 0.5 * ((cx - px) / dt)
                vy = 0.5 * pvy + 0.5 * ((cy - py) / dt)
            else:
                vx, vy = 0.0, 0.0
            tracked.append((cx, cy, vx, vy, t_now))
            if math.hypot(vx, vy) > 0.12:
                for tau in np.linspace(0.0, self.horizon_s, 22):
                    stamp_radial(cx + vx * tau, cy + vy * tau, self.mover_rad, self.mover_peak)
        self._prev_tracks = tracked

        p_safe = _weighted_astar(occ_map, pose[:2], goal_xy, safe_blk, soft)
        straight_d = math.hypot(goal_xy[0] - pose[0], goal_xy[1] - pose[1])
        need_tight = (not p_safe) or (straight_d > 0.5 and path_length(p_safe) > DETOUR_RATIO_LIMIT * straight_d)
        if not need_tight:
            return p_safe
        tight_blk = self._get_mask(occ_map, TIGHT_INFLATION_M)
        p_tight = _weighted_astar(occ_map, pose[:2], goal_xy, tight_blk, soft)
        if not p_tight:
            p_tight = _weighted_astar(occ_map, pose[:2], goal_xy, self._get_mask(occ_map, RADIUS), soft)
        if not p_safe and not p_tight:
            return _weighted_astar(occ_map, pose[:2], goal_xy, self._get_mask(occ_map, 0.15), soft)
        if not p_safe:
            return p_tight
        if p_tight:
            safe_len = path_length(p_safe)
            tight_len = path_length(p_tight)
            if tight_len > 0.0 and safe_len > DETOUR_RATIO_LIMIT * tight_len:
                return p_tight
        return p_safe


def path_is_blocked(occ_map, path_xy, pose_xy, inflation_radius=RADIUS, horizon_m=3.0):
    """True when any cell along the upcoming `horizon_m` of `path_xy` is now occupied."""
    if occ_map is None or not path_xy:
        return False
    blocked = occ_map.inflated_obstacles(inflation_radius)
    rx, ry = pose_xy
    best_i = min(range(len(path_xy)), key=lambda i: math.hypot(path_xy[i][0] - rx, path_xy[i][1] - ry))
    acc = 0.0
    for i in range(best_i, len(path_xy)):
        if i > best_i:
            acc += math.hypot(path_xy[i][0] - path_xy[i - 1][0], path_xy[i][1] - path_xy[i - 1][1])
            if acc > horizon_m:
                break
        ix, iy = occ_map.world_to_cell(path_xy[i][0], path_xy[i][1])
        if occ_map.in_bounds(ix, iy) and blocked[iy, ix]:
            return True
    return False


def plan_lookahead_pose(path_xy, robot_pose, goal_pose, lookahead=PLAN_LOOKAHEAD_M):
    """Return a moving (wx, wy, wyaw) carrot `lookahead` m ahead along `path_xy`, or `goal_pose`."""
    rx, ry, _ryaw = robot_pose
    gx, gy, gyaw = goal_pose
    if not path_xy or math.hypot(gx - rx, gy - ry) <= lookahead:
        return (float(gx), float(gy), float(gyaw))

    best_i = min(range(len(path_xy)), key=lambda i: math.hypot(path_xy[i][0] - rx, path_xy[i][1] - ry))
    acc = 0.0
    for i in range(best_i, len(path_xy) - 1):
        x0, y0 = path_xy[i]
        x1, y1 = path_xy[i + 1]
        acc += math.hypot(x1 - x0, y1 - y0)
        if acc >= lookahead:
            nx, ny = path_xy[min(i + 2, len(path_xy) - 1)]
            dx, dy = (nx - x1, ny - y1) if math.hypot(nx - x1, ny - y1) > 1e-6 else (x1 - rx, y1 - ry)
            wyaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else gyaw
            return (float(x1), float(y1), float(wyaw))
    return (float(gx), float(gy), float(gyaw))


def min_distance_to_path(path_xy, xy):
    if not path_xy:
        return float("inf")
    rx, ry = xy
    return min(math.hypot(px - rx, py - ry) for px, py in path_xy)
