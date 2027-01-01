"""Seeded busy-warehouse traffic and scene definitions (pure Python, no ROS)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

AISLE_X = (2.0, 8.0, 14.0)
AISLE_Y = (-4.0, 0.0, 4.0)
WALL = 0.05  # half-thickness (m)
BUSY_BOXES = [(cx, cy, 1.5, 0.5) for cx in (5.0, 11.0) for cy in (-2.0, 2.0)] + [
    (8.0, -5.5, 9.0, WALL),
    (8.0, 5.5, 9.0, WALL),
    (-1.0, 0.0, WALL, 5.5),
    (17.0, 0.0, WALL, 5.5),
]
BUSY_GOAL = (16.2, 0.0)
NODES = [(x, y) for x in AISLE_X for y in AISLE_Y]
WALLS = [(5.0, 1.5, 9.0, 0.05), (5.0, -1.5, 9.0, 0.05)]


def neighbours(node):
    """Crossings one aisle segment away."""
    i, j = AISLE_X.index(node[0]), AISLE_Y.index(node[1])
    return [
        (AISLE_X[a], AISLE_Y[b])
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
        if 0 <= a < len(AISLE_X) and 0 <= b < len(AISLE_Y)
    ]


def overlap(a, b):
    """Axis-aligned boxes (cx, cy, hx, hy) overlap."""
    return abs(a[0] - b[0]) < a[2] + b[2] and abs(a[1] - b[1]) < a[3] + b[3]


def touches_circle(box, xy, radius):
    cx, cy, hx, hy = box
    return math.hypot(max(abs(xy[0] - cx) - hx, 0.0), max(abs(xy[1] - cy) - hy, 0.0)) < radius


@dataclass
class Cart:
    start: tuple  # crossing it comes from
    end: tuple    # crossing it drives to
    progress: float = 0.0
    paused: float = 0.0
    blocked: float = 0.0


class Traffic:
    def __init__(
        self,
        seed,
        carts=10,
        speed=0.8,
        half_length=0.8,
        half_width=0.3,
        lane=0.5,
        gap=0.8,
        stops_per_minute=1.0,
        stop_seconds=3.0,
        patience=5.0,
        start_clearance=3.0,
        berth=0.3,
        yield_to_robot=True,
    ):
        self.rng = random.Random(seed)
        self.speed, self.lane, self.gap, self.berth = speed, lane, gap, berth
        self.half_length, self.half_width = half_length, half_width
        self.stop_rate, self.stop_seconds, self.patience = (
            stops_per_minute / 60.0,
            stop_seconds,
            patience,
        )
        self.yield_to_robot = bool(yield_to_robot)
        self.carts = []
        for _ in range(1000):
            if len(self.carts) == carts:
                break
            start = self.rng.choice(NODES)
            cart = Cart(start, self.rng.choice(neighbours(start)), self.rng.random())
            box = self.box(cart)
            if math.hypot(box[0], box[1]) >= start_clearance and not any(
                overlap(self.grown(box, 0.2), self.box(c)) for c in self.carts
            ):
                self.carts.append(cart)

    def box(self, cart):
        """(cx, cy, hx, hy) of a cart: long along its travel, `lane` m right of centre line."""
        (px, py), (qx, qy) = cart.start, cart.end
        length = math.hypot(qx - px, qy - py)
        dx, dy = (qx - px) / length, (qy - py) / length
        x = px + (qx - px) * cart.progress + dy * self.lane
        y = py + (qy - py) * cart.progress - dx * self.lane
        along_x = abs(dx) > 0.5
        return (
            x,
            y,
            self.half_length if along_x else self.half_width,
            self.half_width if along_x else self.half_length,
        )

    @staticmethod
    def grown(box, margin):
        return (box[0], box[1], box[2] + margin, box[3] + margin)

    def strip_ahead(self, cart, box):
        """The `gap`-long strip in front of a cart, as wide as the cart."""
        (px, py), (qx, qy) = cart.start, cart.end
        dx = math.copysign(1.0, qx - px) if qx != px else 0.0
        dy = math.copysign(1.0, qy - py) if qy != py else 0.0
        if dx:
            return (box[0] + dx * (box[2] + self.gap / 2), box[1], self.gap / 2, box[3])
        return (box[0], box[1] + dy * (box[3] + self.gap / 2), box[2], self.gap / 2)

    def free(self, cart, box, robot_xy, robot_radius):
        if self.yield_to_robot and touches_circle(box, robot_xy, robot_radius + self.berth):
            return False
        return not any(overlap(box, self.box(c)) for c in self.carts if c is not cart)

    def step(self, dt, robot_xy, robot_radius=0.25):
        for cart in self.carts:
            roll = self.rng.random()
            if cart.paused > 0.0:
                cart.paused = max(0.0, cart.paused - dt)
                continue
            if roll < self.stop_rate * dt:
                cart.paused = self.stop_seconds
                continue
            if cart.blocked >= self.patience:
                back = Cart(cart.end, cart.start, 1.0 - cart.progress)
                if self.free(cart, self.box(back), robot_xy, robot_radius):
                    cart.start, cart.end, cart.progress, cart.blocked = (
                        back.start,
                        back.end,
                        back.progress,
                        0.0,
                    )
                    continue
            if cart.progress >= 1.0:
                options = [n for n in neighbours(cart.end) if n != cart.start] or [cart.start]
                turn = Cart(cart.end, self.rng.choice(options))
                if self.free(cart, self.box(turn), robot_xy, robot_radius):
                    cart.start, cart.end, cart.progress = turn.start, turn.end, 0.0
                else:
                    cart.blocked += dt
                continue
            box = self.box(cart)
            if not self.free(cart, self.strip_ahead(cart, box), robot_xy, robot_radius):
                cart.blocked += dt
                continue
            cart.blocked = 0.0
            (px, py), (qx, qy) = cart.start, cart.end
            cart.progress = min(1.0, cart.progress + self.speed * dt / math.hypot(qx - px, qy - py))

    def boxes(self):
        return [self.box(c) for c in self.carts]

    def velocities(self):
        """Approximate instantaneous (vx, vy) per cart (0 when paused or blocked)."""
        out = []
        for cart in self.carts:
            if cart.paused > 0.0 or cart.blocked > 0.0 or cart.progress >= 1.0:
                out.append((0.0, 0.0))
                continue
            (px, py), (qx, qy) = cart.start, cart.end
            length = math.hypot(qx - px, qy - py)
            if length <= 0.0:
                out.append((0.0, 0.0))
            else:
                out.append((self.speed * (qx - px) / length, self.speed * (qy - py) / length))
        return out


SCENES = {
    "empty_aisle": dict(goal=(7.0, 0.0), boxes=WALLS, sampling_bounds=(-4, -1.5, 14, 1.5), limit=100.0),
    "shelf_end": dict(goal=(4.2, 0.5), boxes=[(2.5, 1.0, 0.5, 2.5)], limit=100.0),
    "rack_end": dict(
        goal=(4.2, 0.5),
        boxes=[(2.6, 1.0, 0.4, 2.5)]
        + [(2.1, y, 0.05, 0.05) for y in (-1.5, -0.5, 0.5, 1.5, 2.5, 3.5)],
        limit=100.0,
    ),
    "open_box": dict(goal=(7.0, 0.0), boxes=[(3.5, 0.0, 0.25, 0.25)], limit=100.0),
    "goal_at_box": dict(goal=(3.6, 0.0), boxes=[(4.0, 0.0, 0.25, 0.25)], limit=100.0),
    "post": dict(goal=(7.0, 0.0), boxes=[(3.5, 0.3, 0.025, 0.025)], limit=100.0),
    "aisle_narrow": dict(
        goal=(7.0, 0.0),
        boxes=[(3.5, 0.3, 0.25, 0.25), (3.5, 1.2, 6.0, 0.05), (3.5, -1.2, 6.0, 0.05)],
        limit=100.0,
    ),
    "aisle_tight": dict(
        goal=(7.0, 0.0),
        boxes=[(3.5, 0.0, 0.25, 0.25), (3.5, 1.0, 6.0, 0.05), (3.5, -1.0, 6.0, 0.05)],
        limit=100.0,
    ),
    "cross": dict(
        goal=(8.0, 0.0),
        movers=[(4.0, -3.0, 0.25, 0.25, 0.0, 0.4, 4.0, 10.0)],
        limit=100.0,
    ),
    "cross_fast": dict(
        goal=(8.0, 0.0),
        movers=[(4.0, -3.0, 0.25, 0.25, 0.0, 0.8, 6.0, 10.0)],
        limit=100.0,
    ),
    "headon": dict(
        goal=(8.0, 0.0),
        boxes=WALLS,
        sampling_bounds=(-4, -1.5, 14, 1.5),
        movers=[(9.0, 0.1, 0.25, 0.25, -0.3, 0.0, 0.0, 9.0)],
        limit=100.0,
    ),
    "overtaken": dict(
        goal=(8.0, 0.0),
        boxes=WALLS,
        sampling_bounds=(-4, -1.5, 14, 1.5),
        movers=[(-2.0, 0.0, 0.25, 0.25, 0.5, 0.0, 2.0, 12.0)],
        limit=100.0,
    ),
    "sweeper": dict(
        goal=(8.0, 0.0),
        boxes=WALLS,
        sampling_bounds=(-4, -1.5, 14, 1.5),
        movers=[(4.0, -1.2, 0.15, 0.15, 0.0, 0.5, 5.0, 2.4)],
        limit=100.0,
    ),
    "busy": dict(goal=BUSY_GOAL, boxes=BUSY_BOXES, sampling_bounds=(-1, -5.5, 17, 5.5), traffic=dict(carts=10, yield_to_robot=False), limit=240.0),
    # Full-control escape & detour scenes:
    "dead_end": dict(
        start=(0.0, 0.0, 0.0),
        goal=(-2.5, 2.5, math.pi / 2),
        boxes=[
            (1.2, 0.0, 0.1, 0.9),   # back wall ahead of robot at x=+1.2
            (0.0, 0.9, 1.2, 0.1),   # left bay wall
            (0.0, -0.9, 1.2, 0.1),  # right bay wall
        ],
        limit=120.0,
    ),
    "blocked_aisle": dict(
        start=(0.0, 0.0, 0.0),
        goal=(8.0, 0.0, 0.0),
        boxes=[
            (4.0, 0.0, 0.4, 0.7),   # blocks direct center lane
            (4.0, 2.2, 2.5, 0.4),   # upper shelf
            (4.0, -2.2, 2.5, 0.4),  # lower shelf
            (4.0, 4.2, 6.0, 0.05),
            (4.0, -4.2, 6.0, 0.05),
        ],
        limit=120.0,
    ),
}


def scene_bounds(scene, pad=2.0):
    """Compute (xmin, ymin, xmax, ymax) covering start, goal, and all boxes."""
    sx, sy, _ = scene.get("start", (0.0, 0.0, 0.0))
    gx, gy = scene["goal"][:2]
    xs = [sx, gx]
    ys = [sy, gy]
    for cx, cy, hx, hy in scene.get("boxes", []):
        xs.extend([cx - hx, cx + hx])
        ys.extend([cy - hy, cy + hy])
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
