"""Observable occupancy grid, visit history, geodesic reward field, and goal sampler (Step 9)."""

from __future__ import annotations

import heapq
import math

import numpy as np

from uc2_learning.env.geometry import RADIUS, SCAN_RANGE_MAX, SCAN_RANGE_MIN


class OccupancyMap:
    """2D occupancy grid (-1 unknown, 0 free, 100 occupied) in world/map coordinates."""

    def __init__(self, origin_x, origin_y, width, height, resolution=0.1, initial_value=-1):
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.grid = np.full((self.height, self.width), int(initial_value), dtype=np.int8)

    @classmethod
    def from_bounds(cls, bounds, resolution=0.1, initial_value=-1):
        xmin, ymin, xmax, ymax = [float(v) for v in bounds]
        ox = math.floor(xmin / resolution) * resolution
        oy = math.floor(ymin / resolution) * resolution
        width = max(1, int(math.ceil((xmax - ox) / resolution)))
        height = max(1, int(math.ceil((ymax - oy) / resolution)))
        return cls(ox, oy, width, height, resolution=resolution, initial_value=initial_value)

    @classmethod
    def from_boxes(cls, boxes, bounds, resolution=0.1):
        """Build a known static occupancy map from axis-aligned (cx, cy, hx, hy) boxes."""
        occ = cls.from_bounds(bounds, resolution=resolution, initial_value=0)
        for box in boxes:
            cx, cy, hx, hy = box[:4]
            ix0 = max(0, int(math.floor((cx - hx - occ.origin_x) / resolution)))
            ix1 = min(occ.width - 1, int(math.floor((cx + hx - occ.origin_x) / resolution)))
            iy0 = max(0, int(math.floor((cy - hy - occ.origin_y) / resolution)))
            iy1 = min(occ.height - 1, int(math.floor((cy + hy - occ.origin_y) / resolution)))
            if ix0 <= ix1 and iy0 <= iy1:
                occ.grid[iy0 : iy1 + 1, ix0 : ix1 + 1] = 100
        return occ

    def copy(self):
        out = OccupancyMap(
            self.origin_x, self.origin_y, self.width, self.height, self.resolution, initial_value=-1
        )
        out.grid = self.grid.copy()
        return out

    def in_bounds(self, ix, iy):
        return 0 <= ix < self.width and 0 <= iy < self.height

    def world_to_cell(self, x, y):
        ix = int(math.floor((x - self.origin_x) / self.resolution))
        iy = int(math.floor((y - self.origin_y) / self.resolution))
        return ix, iy

    def cell_to_world(self, ix, iy):
        return (
            self.origin_x + (ix + 0.5) * self.resolution,
            self.origin_y + (iy + 0.5) * self.resolution,
        )

    def update_from_scan(
        self,
        robot_x,
        robot_y,
        robot_yaw,
        ranges,
        angle_min=0.0,
        angle_increment=math.radians(1),
        range_min=SCAN_RANGE_MIN,
        range_max=SCAN_RANGE_MAX,
        max_ray_range=6.0,
    ):
        """Clear visible scan wedges to 0 with a conservative inverse sensor model and mark hits as 100."""
        r = np.asarray(ranges, dtype=np.float64)
        n = len(r)
        if n == 0:
            return
        angles = robot_yaw + angle_min + angle_increment * np.arange(n, dtype=np.float64)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        is_hit = np.isfinite(r) & (r >= range_min) & (r <= min(range_max, max_ray_range))
        is_clear = (np.isinf(r) & (r > 0.0)) | (np.isfinite(r) & (r > max_ray_range))
        usable = is_hit | is_clear
        if not np.any(usable):
            return

        eff_r = np.where(is_hit, r, np.where(is_clear, float(max_ray_range), 0.0))

        ix0 = max(0, int(math.floor((robot_x - max_ray_range - self.origin_x) / self.resolution)))
        ix1 = min(self.width - 1, int(math.floor((robot_x + max_ray_range - self.origin_x) / self.resolution)))
        iy0 = max(0, int(math.floor((robot_y - max_ray_range - self.origin_y) / self.resolution)))
        iy1 = min(self.height - 1, int(math.floor((robot_y + max_ray_range - self.origin_y) / self.resolution)))
        if ix0 <= ix1 and iy0 <= iy1 and angle_increment > 0.0:
            xs = self.origin_x + (np.arange(ix0, ix1 + 1, dtype=np.float64) + 0.5) * self.resolution - robot_x
            ys = self.origin_y + (np.arange(iy0, iy1 + 1, dtype=np.float64) + 0.5) * self.resolution - robot_y
            dx = xs[None, :]
            dy = ys[:, None]
            dist = np.hypot(dx, dy)
            rel_ang = (np.arctan2(dy, dx) - robot_yaw - angle_min) % (2.0 * math.pi)
            pos = rel_ang / angle_increment
            i0 = np.floor(pos).astype(np.int64)
            if abs(n * angle_increment - 2.0 * math.pi) <= 1.5 * angle_increment:
                i0 = i0 % n
                i1 = (i0 + 1) % n
                in_fov = True
            else:
                in_fov = (pos >= 0.0) & (pos <= n - 1)
                i0 = np.clip(i0, 0, n - 1)
                i1 = np.clip(i0 + 1, 0, n - 1)
            min_r = np.minimum(eff_r[i0], eff_r[i1])
            either_hit = is_hit[i0] | is_hit[i1]
            both_usable = usable[i0] & usable[i1]
            clear_limit = np.where(either_hit, np.maximum(0.0, min_r - 0.5 * self.resolution), min_r)
            sub = self.grid[iy0 : iy1 + 1, ix0 : ix1 + 1]
            sub[in_fov & both_usable & (dist <= clear_limit) & (dist <= max_ray_range)] = 0

        if np.any(is_hit):
            hx = robot_x + cos_a[is_hit] * r[is_hit]
            hy = robot_y + sin_a[is_hit] * r[is_hit]
            hix = np.floor((hx - self.origin_x) / self.resolution).astype(np.int64)
            hiy = np.floor((hy - self.origin_y) / self.resolution).astype(np.int64)
            h_valid = (hix >= 0) & (hix < self.width) & (hiy >= 0) & (hiy < self.height)
            self.grid[hiy[h_valid], hix[h_valid]] = 100

    def inflated_obstacles(self, inflation_radius=RADIUS):
        """Return bool[height, width] marking cells within inflation_radius of occupied cells."""
        occ = self.grid >= 50
        if inflation_radius <= 0.0 or not np.any(occ):
            return occ
        rad_cells = int(math.ceil(inflation_radius / self.resolution))
        inflated = occ.copy()
        r2 = (inflation_radius / self.resolution) ** 2 + 1e-9
        h, w = occ.shape
        for dy in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                if dx * dx + dy * dy > r2:
                    continue
                src_y0 = max(0, -dy)
                src_y1 = min(h, h - dy)
                dst_y0 = max(0, dy)
                dst_y1 = min(h, h + dy)
                src_x0 = max(0, -dx)
                src_x1 = min(w, w - dx)
                dst_x0 = max(0, dx)
                dst_x1 = min(w, w + dx)
                if src_y0 < src_y1 and src_x0 < src_x1:
                    inflated[dst_y0:dst_y1, dst_x0:dst_x1] |= occ[src_y0:src_y1, src_x0:src_x1]
        return inflated

    def compute_distance_field(self, goal_xy, inflation_radius=RADIUS):
        """8-connected Dijkstra distance-to-goal in metres (np.inf on blocked/unreachable)."""
        # Heap entries and distances must have equal precision. Rounding a
        # shorter path down to float32 can make its own heap entry look stale.
        dist = np.full((self.height, self.width), np.inf, dtype=np.float64)
        gx, gy = self.world_to_cell(goal_xy[0], goal_xy[1])
        if not self.in_bounds(gx, gy):
            return dist
        blocked = self.inflated_obstacles(inflation_radius)
        if blocked[gy, gx]:
            return dist

        res = self.resolution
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
        dist[gy, gx] = 0.0
        heap = [(0.0, gx, gy)]
        w, h = self.width, self.height
        while heap:
            d, cx, cy = heapq.heappop(heap)
            if d > dist[cy, cx]:
                continue
            for dx, dy, step_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx]:
                    if dx and dy and (blocked[cy, nx] or blocked[ny, cx]):
                        continue
                    nd = d + step_cost
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        heapq.heappush(heap, (nd, nx, ny))
        return dist

    def sample_distance(self, dist_field, x, y):
        """Sample geodesic distance (or np.inf if out-of-bounds/blocked)."""
        ix, iy = self.world_to_cell(x, y)
        if not self.in_bounds(ix, iy):
            return float("inf")
        return float(dist_field[iy, ix])

    def sample_distance_smooth(self, dist_field, x, y):
        """Interpolate finite neighbors on an inflated static distance field."""
        gx = (x - self.origin_x) / self.resolution - .5
        gy = (y - self.origin_y) / self.resolution - .5
        ix, iy = math.floor(gx), math.floor(gy)
        dx, dy = gx - ix, gy - iy
        total = weight = 0.
        for j, wy in enumerate((1. - dy, dy)):
            for i, wx in enumerate((1. - dx, dx)):
                cx, cy = ix + i, iy + j
                if self.in_bounds(cx, cy):
                    distance = float(dist_field[cy, cx])
                    if math.isfinite(distance):
                        ws = wx * wy
                        total += ws * distance
                        weight += ws
        return total / weight if weight > 1e-6 else math.inf


class VisitMap:
    """Tracks recent robot visits on the same grid geometry as OccupancyMap."""

    def __init__(self, origin_x, origin_y, width, height, resolution=0.1):
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.grid = np.zeros((self.height, self.width), dtype=np.uint8)

    @classmethod
    def matching(cls, occ_map):
        return cls(occ_map.origin_x, occ_map.origin_y, occ_map.width, occ_map.height, occ_map.resolution)

    def reset(self):
        self.grid.fill(0)

    def mark(self, x, y, increment=15):
        ix = int(math.floor((x - self.origin_x) / self.resolution))
        iy = int(math.floor((y - self.origin_y) / self.resolution))
        if 0 <= ix < self.width and 0 <= iy < self.height:
            val = int(self.grid[iy, ix]) + int(increment)
            self.grid[iy, ix] = min(255, val)


class GoalSampler:
    """Sample (start_pose, goal_pose) with configurable difficulty modes (Step 9)."""

    MODES = ("fixed", "behind", "across_shelf", "random", "blocked")

    @staticmethod
    def sample(mode, scene, occ_map=None, rng=None, movers=(), extent_m=None):
        """Return ((sx, sy, syaw), (gx, gy, gyaw)) for the requested mode."""
        if mode not in GoalSampler.MODES:
            raise ValueError(f"Unknown goal_mode {mode!r}; expected one of {GoalSampler.MODES}")

        sx, sy, syaw = scene.get("start", (0.0, 0.0, 0.0))
        goal_raw = scene["goal"]
        gx, gy = float(goal_raw[0]), float(goal_raw[1])
        gyaw = float(goal_raw[2]) if len(goal_raw) >= 3 else 0.0

        if mode == "fixed":
            return (float(sx), float(sy), float(syaw)), (gx, gy, gyaw)

        def reachable(p1, p2):
            if extent_m is not None and math.dist(p1, p2) >= extent_m / 2:
                return False
            field = occ_map.compute_distance_field(p2, RADIUS)
            return math.isfinite(occ_map.sample_distance(field, *p1))

        if mode == "behind":
            # Keep goal ahead if start yaw rotated by pi places goal behind robot's initial nose
            if occ_map is not None:
                cand_x, cand_y = sx - 2.5 * math.cos(syaw), sy - 2.5 * math.sin(syaw)
                blocked = occ_map.inflated_obstacles(RADIUS)
                ix, iy = occ_map.world_to_cell(cand_x, cand_y)
                if occ_map.in_bounds(ix, iy) and not blocked[iy, ix] and reachable((sx, sy), (cand_x, cand_y)):
                    return (float(sx), float(sy), float(syaw)), (float(cand_x), float(cand_y), math.pi)
            return (float(sx), float(sy), float(syaw + math.pi)), (gx, gy, gyaw)

        if mode == "blocked":
            boxes = scene.get("boxes", [])
            if boxes:
                bx, by, hx, hy = boxes[0][:4]
                return (float(sx), float(sy), float(syaw)), (float(bx), float(by), 0.0)
            return (float(sx), float(sy), float(syaw)), (gx, gy, gyaw)

        if occ_map is None:
            return (float(sx), float(sy), float(syaw)), (gx, gy, gyaw)

        blocked = occ_map.inflated_obstacles(RADIUS)
        free_ys, free_xs = np.nonzero((occ_map.grid == 0) & (~blocked))
        # Exclude map padding beyond the scene walls and initial cart footprints.
        xs = occ_map.origin_x + (free_xs + 0.5) * occ_map.resolution
        ys = occ_map.origin_y + (free_ys + 0.5) * occ_map.resolution
        valid = np.ones(len(xs), dtype=bool)
        bounds = scene.get("sampling_bounds")
        if bounds:
            xmin, ymin, xmax, ymax = bounds
            valid &= (xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)
        for cx, cy, hx, hy in movers:
            valid &= (np.abs(xs - cx) > hx + RADIUS) | (np.abs(ys - cy) > hy + RADIUS)
        free_xs, free_ys = free_xs[valid], free_ys[valid]
        if len(free_xs) < 2:
            return (float(sx), float(sy), float(syaw)), (gx, gy, gyaw)

        def _rand_float(lo, hi):
            if rng is None:
                return float(np.random.uniform(lo, hi))
            return float(rng.uniform(lo, hi)) if hasattr(rng, "uniform") else float(np.random.uniform(lo, hi))

        def _rand_int(n):
            if rng is None:
                return int(np.random.randint(0, n))
            if hasattr(rng, "randrange"):
                return int(rng.randrange(n))
            return int(rng.integers(0, n))

        if mode == "across_shelf":
            boxes = scene.get("boxes", [])
            if boxes:
                # Pick largest static obstacle as divider
                divider = max(boxes, key=lambda b: b[2] * b[3])
                dcx, dcy = divider[0], divider[1]
                # Try separating across Y first, then X
                side_a = [
                    i for i in range(len(free_xs)) if occ_map.cell_to_world(int(free_xs[i]), int(free_ys[i]))[1] < dcy - 0.5
                ]
                side_b = [
                    i for i in range(len(free_xs)) if occ_map.cell_to_world(int(free_xs[i]), int(free_ys[i]))[1] > dcy + 0.5
                ]
                if not side_a or not side_b:
                    side_a = [
                        i for i in range(len(free_xs)) if occ_map.cell_to_world(int(free_xs[i]), int(free_ys[i]))[0] < dcx - 0.5
                    ]
                    side_b = [
                        i for i in range(len(free_xs)) if occ_map.cell_to_world(int(free_xs[i]), int(free_ys[i]))[0] > dcx + 0.5
                    ]
                if side_a and side_b:
                    for _ in range(30):
                        ia = side_a[_rand_int(len(side_a))]
                        ib = side_b[_rand_int(len(side_b))]
                        p1 = occ_map.cell_to_world(int(free_xs[ia]), int(free_ys[ia]))
                        p2 = occ_map.cell_to_world(int(free_xs[ib]), int(free_ys[ib]))
                        if reachable(p1, p2):
                            return (p1[0], p1[1], _rand_float(-math.pi, math.pi)), (
                                p2[0],
                                p2[1],
                                _rand_float(-math.pi, math.pi),
                            )

        # mode == "random" or fallback
        for _ in range(50):
            i1 = _rand_int(len(free_xs))
            i2 = _rand_int(len(free_xs))
            p1 = occ_map.cell_to_world(int(free_xs[i1]), int(free_ys[i1]))
            p2 = occ_map.cell_to_world(int(free_xs[i2]), int(free_ys[i2]))
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 2.0:
                continue
            if reachable(p1, p2):
                return (p1[0], p1[1], _rand_float(-math.pi, math.pi)), (
                    p2[0],
                    p2[1],
                    _rand_float(-math.pi, math.pi),
                )

        return (float(sx), float(sy), float(syaw)), (gx, gy, gyaw)
