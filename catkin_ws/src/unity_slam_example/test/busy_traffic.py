"""A busy warehouse for test/scenarios.py: shelves, aisles and seeded roaming carts. No ROS.

The aisles are 3 m wide, along x at y = -4, 0, 4 and across at x = 2, 8, 14, between 1 m deep
shelves. The robot starts at the origin facing +x; GOAL is past the last cross aisle.
"""

from dataclasses import dataclass
import math
import random

AISLE_X = (2.0, 8.0, 14.0)
AISLE_Y = (-4.0, 0.0, 4.0)
WALL = 0.05                                              # half-thickness (m)
BOXES = [(cx, cy, 1.5, 0.5) for cx in (5.0, 11.0) for cy in (-2.0, 2.0)] + [
    (8.0, -5.5, 9.0, WALL), (8.0, 5.5, 9.0, WALL),       # long walls
    (-1.0, 0.0, WALL, 5.5), (17.0, 0.0, WALL, 5.5)]      # end walls
GOAL = (16.2, 0.0)
NODES = [(x, y) for x in AISLE_X for y in AISLE_Y]

# (name, speed m/s, half_length m, half_width m, priority - lower goes first)
VEHICLE_PROFILES = (
    ("amr",      1.0, 0.40, 0.30, 1),
    ("cart",     0.8, 0.80, 0.30, 2),
    ("forklift", 0.5, 0.90, 0.45, 0),
)


def neighbours(node):
    """Crossings one aisle segment away."""
    i, j = AISLE_X.index(node[0]), AISLE_Y.index(node[1])
    return [(AISLE_X[a], AISLE_Y[b]) for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if 0 <= a < len(AISLE_X) and 0 <= b < len(AISLE_Y)]


def overlap(a, b):
    """Axis-aligned boxes (cx, cy, hx, hy) overlap."""
    return abs(a[0] - b[0]) < a[2] + b[2] and abs(a[1] - b[1]) < a[3] + b[3]


def touches_circle(box, xy, radius):
    cx, cy, hx, hy = box
    return math.hypot(max(abs(xy[0] - cx) - hx, 0.0), max(abs(xy[1] - cy) - hy, 0.0)) < radius


@dataclass
class Cart:
    start: tuple                 # crossing it comes from
    end: tuple                   # crossing it drives to
    progress: float = 0.0        # 0 at start, 1 at end
    paused: float = 0.0          # seconds of random stop left
    blocked: float = 0.0         # seconds held back so far
    lane_offset: float = 0.0     # extra lateral shift when passing (m)
    kind: str = "cart"
    speed: float = 0.8
    half_length: float = 0.8
    half_width: float = 0.3
    priority: int = 2
    u_turns: int = 0


class Traffic:
    def __init__(self, seed, carts=10, speed=0.8, half_length=0.8, half_width=0.3, lane=0.5,
                 gap=0.8, stops_per_minute=1.0, stop_seconds=3.0, patience=5.0,
                 start_clearance=3.0, berth=0.3, mixed_types=False):
        self.rng = random.Random(seed)
        self.speed, self.lane, self.gap, self.berth = speed, lane, gap, berth
        self.half_length, self.half_width = half_length, half_width
        self.stop_rate, self.stop_seconds, self.patience = stops_per_minute / 60.0, stop_seconds, \
            patience
        self.mixed_types = mixed_types
        self.carts = []

        # Metrics tracked across the whole run
        self.total_ticks = 0
        self.blocked_ticks = 0
        self.max_blocked_s = 0.0
        self.collisions = 0
        self.u_turns = 0

        for _ in range(1000):
            if len(self.carts) == carts:
                break
            start = self.rng.choice(NODES)
            if mixed_types:
                kind, v_speed, v_hl, v_hw, prio = self.rng.choice(VEHICLE_PROFILES)
            else:
                kind, v_speed, v_hl, v_hw, prio = "cart", speed, half_length, half_width, 2
            cart = Cart(
                start=start,
                end=self.rng.choice(neighbours(start)),
                progress=self.rng.random(),
                kind=kind,
                speed=v_speed,
                half_length=v_hl,
                half_width=v_hw,
                priority=prio,
            )
            box = self.box(cart)
            if math.hypot(box[0], box[1]) >= start_clearance and not any(
                    overlap(self.grown(box, 0.2), self.box(c)) for c in self.carts):
                self.carts.append(cart)

    def box(self, cart, lane_override=None):
        """(cx, cy, hx, hy) of a cart: long along its travel, shifted right by lane + offset."""
        (px, py), (qx, qy) = cart.start, cart.end
        length = math.hypot(qx - px, qy - py)
        dx, dy = (qx - px) / length, (qy - py) / length
        eff_lane = self.lane + (cart.lane_offset if lane_override is None else lane_override)
        # Keep the vehicle safely inside the 3 m aisle (half width 1.5 m)
        max_shift = max(0.0, 1.4 - cart.half_width)
        eff_lane = max(-max_shift, min(max_shift, eff_lane))
        x = px + (qx - px) * cart.progress + dy * eff_lane
        y = py + (qy - py) * cart.progress - dx * eff_lane
        along_x = abs(dx) > 0.5
        return (x, y, cart.half_length if along_x else cart.half_width,
                cart.half_width if along_x else cart.half_length)

    @staticmethod
    def grown(box, margin):
        return (box[0], box[1], box[2] + margin, box[3] + margin)

    def strip_ahead(self, cart, box):
        """The `gap`-long strip in front of a cart, as wide as the cart."""
        (px, py), (qx, qy) = cart.start, cart.end
        dx, dy = math.copysign(1.0, qx - px) if qx != px else 0.0, \
            math.copysign(1.0, qy - py) if qy != py else 0.0
        if dx:
            return (box[0] + dx * (box[2] + self.gap / 2), box[1], self.gap / 2, box[3])
        return (box[0], box[1] + dy * (box[3] + self.gap / 2), box[2], self.gap / 2)

    def free(self, cart, box, robot_xy, robot_radius):
        return not touches_circle(box, robot_xy, robot_radius + self.berth) and not any(
            overlap(box, self.box(c)) for c in self.carts if c is not cart)

    def _try_lane_shift(self, cart, robot_xy, robot_radius):
        """Shift slightly within the vehicle's own half of the 3 m aisle (avoid oncoming lane)."""
        # eff_lane = 0.5 + offset -> keep eff_lane in [0.25, 1.0] (right half of aisle)
        candidates = (0.35, 0.5, -0.25, 0.0) if cart.lane_offset <= 0.0 else (0.0, -0.25, 0.5, 0.35)
        for offset in candidates:
            if abs(offset - cart.lane_offset) < 0.05:
                continue
            cand_box = self.box(cart, lane_override=offset)
            if self.free(cart, cand_box, robot_xy, robot_radius) and self.free(
                    cart, self.strip_ahead(cart, cand_box), robot_xy, robot_radius):
                cart.lane_offset = offset
                return True
        return False

    def step(self, dt, robot_xy, robot_radius=0.25):
        # Process higher-priority vehicles first (lower priority number, then closer to exit)
        order = sorted(
            range(len(self.carts)),
            key=lambda i: (self.carts[i].priority, -self.carts[i].progress, i),
        )
        for idx in order:
            cart = self.carts[idx]
            self.total_ticks += 1
            roll = self.rng.random()         # one draw per cart and step keeps runs repeatable
            if cart.paused > 0.0:
                cart.paused = max(0.0, cart.paused - dt)
                continue
            if roll < self.stop_rate * dt:
                cart.paused = self.stop_seconds
                continue
            if cart.blocked >= self.patience:
                back = Cart(
                    cart.end, cart.start, 1.0 - cart.progress,
                    kind=cart.kind, speed=cart.speed,
                    half_length=cart.half_length, half_width=cart.half_width,
                    priority=cart.priority,
                )
                if self.free(cart, self.box(back), robot_xy, robot_radius):
                    cart.start, cart.end, cart.progress = back.start, back.end, back.progress
                    cart.lane_offset = 0.0
                    cart.blocked = 0.0
                    cart.u_turns += 1
                    self.u_turns += 1
                    continue
                # Fallback: reverse slightly in the same lane to unlock intersection gridlock
                if cart.progress > 0.05:
                    rev_dist = cart.speed * dt * 0.5
                    seg_len = math.hypot(cart.end[0] - cart.start[0], cart.end[1] - cart.start[1])
                    old_prog = cart.progress
                    cart.progress = max(0.0, cart.progress - rev_dist / seg_len)
                    if not self.free(cart, self.box(cart), robot_xy, robot_radius):
                        cart.progress = old_prog
            if cart.progress >= 1.0:
                # Prefer outgoing branches with fewer carts currently on them
                options = [n for n in neighbours(cart.end) if n != cart.start] or [cart.start]

                def branch_load(nxt):
                    return sum(
                        1 for c in self.carts if c is not cart and (
                            (c.start == cart.end and c.end == nxt) or
                            (c.start == nxt and c.end == cart.end)
                        )
                    )

                self.rng.shuffle(options)
                options.sort(key=branch_load)
                moved = False
                for nxt in options:
                    turn = Cart(
                        cart.end, nxt, 0.0,
                        kind=cart.kind, speed=cart.speed,
                        half_length=cart.half_length, half_width=cart.half_width,
                        priority=cart.priority,
                    )
                    if self.free(cart, self.box(turn), robot_xy, robot_radius):
                        cart.start, cart.end, cart.progress = turn.start, turn.end, 0.0
                        cart.lane_offset = 0.0
                        cart.blocked = 0.0
                        moved = True
                        break
                if not moved:
                    cart.blocked += dt
                    self.blocked_ticks += 1
                    self.max_blocked_s = max(self.max_blocked_s, cart.blocked)
                continue

            # Slowly return to default right lane when clear
            if cart.lane_offset != 0.0:
                center_box = self.box(cart, lane_override=0.0)
                if self.free(cart, center_box, robot_xy, robot_radius) and self.free(
                        cart, self.strip_ahead(cart, center_box), robot_xy, robot_radius):
                    cart.lane_offset = 0.0

            box = self.box(cart)
            if not self.free(cart, self.strip_ahead(cart, box), robot_xy, robot_radius):
                if cart.progress >= 0.70 or not self._try_lane_shift(cart, robot_xy, robot_radius):
                    cart.blocked += dt
                    self.blocked_ticks += 1
                    self.max_blocked_s = max(self.max_blocked_s, cart.blocked)
                    continue
                step_speed = cart.speed * 0.8
            else:
                step_speed = cart.speed

            cart.blocked = 0.0
            (px, py), (qx, qy) = cart.start, cart.end
            cart.progress = min(1.0, cart.progress + step_speed * dt / math.hypot(qx - px, qy - py))

        # Check inter-cart collisions after all moves
        boxes = self.boxes()
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if overlap(boxes[i], boxes[j]):
                    self.collisions += 1

    def boxes(self):
        return [self.box(c) for c in self.carts]

    def summary(self):
        pct = 100.0 * self.blocked_ticks / self.total_ticks if self.total_ticks else 0.0
        return {
            "blocked_ticks": self.blocked_ticks,
            "blocked_pct": round(pct, 2),
            "max_blocked_s": round(self.max_blocked_s, 2),
            "u_turns": self.u_turns,
            "collisions": self.collisions,
        }