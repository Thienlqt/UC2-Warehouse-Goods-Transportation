"""Pure Python + NumPy geometry, ray casting, clearance, and guard math (no ROS/Gym/Torch)."""

from __future__ import annotations

from collections import namedtuple
import math

import numpy as np

RADIUS = 0.25
BODY = [(-0.197, -0.133, 0.069, 0.133), (-0.033, -0.153, 0.033, 0.153)]
GOAL_TOLERANCE = 0.25
STALL_SPEED = 0.02
LAG = 0.3
NOISE = 0.01
DT_PHYSICS = 0.02
DT_DECISION = 0.1
PHYSICS_TICKS = 5
SCAN_RAYS = 360
SCAN_RANGE_MIN = 0.12
SCAN_RANGE_MAX = 100.0

Track = namedtuple("Track", "x y yaw length width vx vy label score")


def box_range(x, y, angle, box):
    """Distance along a ray from (x, y) to an axis-aligned box, or None."""
    cx, cy, hx, hy = box[:4]
    near, far = 0.0, float("inf")
    for origin, d, lo, hi in (
        (x, math.cos(angle), cx - hx, cx + hx),
        (y, math.sin(angle), cy - hy, cy + hy),
    ):
        if abs(d) < 1e-12:
            if not lo <= origin <= hi:
                return None
            continue
        t1, t2 = (lo - origin) / d, (hi - origin) / d
        near, far = max(near, min(t1, t2)), min(far, max(t1, t2))
    return near if 0.0 < near <= far else None


def cast_scan(
    x,
    y,
    yaw,
    boxes,
    rng=None,
    noise=NOISE,
    n_rays=SCAN_RAYS,
    range_min=SCAN_RANGE_MIN,
    range_max=SCAN_RANGE_MAX,
):
    """Vectorized 2D ray casting from (x, y, yaw) against axis-aligned boxes."""
    angles = yaw + np.deg2rad(np.arange(n_rays, dtype=np.float64)) * (360.0 / n_rays)
    ranges = np.full(n_rays, np.inf, dtype=np.float64)
    if not boxes:
        return ranges

    b = np.asarray([bx[:4] for bx in boxes], dtype=np.float64)  # (M, 4)
    cx, cy, hx, hy = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x_lo = cx - hx  # (M,)
    x_hi = cx + hx
    y_lo = cy - hy
    y_hi = cy + hy

    dx = np.cos(angles)[:, None]  # (N, 1)
    dy = np.sin(angles)[:, None]  # (N, 1)

    near = np.zeros((n_rays, len(b)), dtype=np.float64)
    far = np.full((n_rays, len(b)), np.inf, dtype=np.float64)
    valid = np.ones((n_rays, len(b)), dtype=bool)

    for origin, d, lo, hi in ((x, dx, x_lo, x_hi), (y, dy, y_lo, y_hi)):
        par = np.abs(d) < 1e-12
        inside = (lo[None, :] <= origin) & (origin <= hi[None, :])
        valid &= np.where(par, inside, True)
        safe_d = np.where(par, 1.0, d)
        t1 = (lo[None, :] - origin) / safe_d
        t2 = (hi[None, :] - origin) / safe_d
        t_min = np.minimum(t1, t2)
        t_max = np.maximum(t1, t2)
        near = np.where(par, near, np.maximum(near, t_min))
        far = np.where(par, far, np.minimum(far, t_max))

    hit_mask = valid & (near > 0.0) & (near <= far)
    dists = np.where(hit_mask, near, np.inf)
    ranges = np.min(dists, axis=1)

    if noise and noise > 0.0:
        finite_idx = np.flatnonzero(np.isfinite(ranges))
        if rng is None:
            ranges[finite_idx] += np.random.normal(0.0, noise, size=len(finite_idx))
        elif hasattr(rng, "gauss"):
            for i in finite_idx:
                ranges[i] += rng.gauss(0.0, noise)
        else:
            ranges[finite_idx] += rng.normal(0.0, noise, size=len(finite_idx))

    return ranges


def box_clearance(x, y, box):
    """Distance from a point to the box's surface (0 inside)."""
    cx, cy, hx, hy = box[:4]
    return math.hypot(max(abs(x - cx) - hx, 0.0), max(abs(y - cy) - hy, 0.0))


def body_outline(x, y, yaw, spacing=0.02):
    """Points along the robot's collider outlines at pose (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    points = []
    for x0, y0, x1, y1 in BODY:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        for (ax, ay), (bx, by) in zip(corners, corners[1:]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / spacing))
            for k in range(n):
                px, py = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
                points.append((x + c * px - s * py, y + s * px + c * py))
    return points


def body_clearance(x, y, yaw, boxes):
    """Closest distance between the robot's colliders and any box (0: touching or inside)."""
    # Check both sets of face normals before measuring corner-to-edge
    # distances. Sampling the perimeter misses thin and fully enclosed boxes.
    c, s = math.cos(yaw), math.sin(yaw)
    ac, abs_s = abs(c), abs(s)
    best = 99.0
    for x0, y0, x1, y1 in BODY:
        hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
        cx = x + c * (x0 + hx) - s * (y0 + hy)
        cy = y + s * (x0 + hx) + c * (y0 + hy)
        for bx, by, bw, bh in boxes:
            dx, dy = bx - cx, by - cy
            u, v = c * dx + s * dy, -s * dx + c * dy
            gap = max(abs(dx) - bw - ac * hx - abs_s * hy,
                      abs(dy) - bh - abs_s * hx - ac * hy,
                      abs(u) - hx - ac * bw - abs_s * bh,
                      abs(v) - hy - abs_s * bw - ac * bh)
            if gap <= 1e-12:
                return 0.0
            if gap >= best:
                continue
            for i, j in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                # Robot corners in world axes and obstacle corners in robot axes.
                wx = c * i * hx - s * j * hy - dx
                wy = s * i * hx + c * j * hy - dy
                rx = u + c * i * bw + s * j * bh
                ry = v - s * i * bw + c * j * bh
                best = min(best, math.hypot(max(abs(wx) - bw, 0), max(abs(wy) - bh, 0)),
                           math.hypot(max(abs(rx) - hx, 0), max(abs(ry) - hy, 0)))
    return best


def box_points(box, spacing=0.1):
    """Points along the perimeter of an axis-aligned box (cx, cy, hx, hy)."""
    cx, cy, hx, hy = box[:4]
    corners = [(cx - hx, cy - hy), (cx + hx, cy - hy), (cx + hx, cy + hy), (cx - hx, cy + hy)]
    points = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / spacing)))
        points += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n)]
    return points


def traffic_blocking(x, y, yaw, outlines, distance=1.5, cone_deg=45.0, radius=RADIUS):
    """True when a mover's outline is within `distance` of the robot and `cone_deg` of its nose."""
    cone = math.radians(cone_deg)
    for outline in outlines:
        for px, py in outline:
            dx, dy = px - x, py - y
            off = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
            if math.hypot(dx, dy) - radius <= distance and abs(off) <= cone:
                return True
    return False


def stall_report(trace, goal, tolerance=GOAL_TOLERANCE, speed=STALL_SPEED):
    """Stalls and traffic waits in a trace of (t, x, y, v, waiting) samples."""
    start = next((i for i, s in enumerate(trace) if abs(s[3]) >= speed), len(trace))
    end = next(
        (i for i, s in enumerate(trace) if math.hypot(s[1] - goal[0], s[2] - goal[1]) <= tolerance),
        len(trace),
    )
    stalls, waits = [], []
    run, kind = None, None
    for i in range(start, max(start, end)):
        t, _, _, v, waiting = trace[i]
        now = "wait" if waiting and abs(v) < speed else "stall" if abs(v) < speed else None
        if now != kind and run is not None:
            (stalls if kind == "stall" else waits).append(t - run)
            run = None
        if now is not None and run is None:
            run = t
        kind = now
    if run is not None:
        last = trace[end][0] if end < len(trace) else trace[-1][0]
        (stalls if kind == "stall" else waits).append(last - run)
    return {
        "longest_stall": round(max(stalls, default=0.0), 2),
        "stalls_over_3s": sum(s > 3.0 for s in stalls),
        "wait_longest": round(max(waits, default=0.0), 2),
        "wait_total": round(sum(waits), 2),
        "waits": len(waits),
    }


def movers_at(scene, elapsed):
    """The scene's back-and-forth movers at `elapsed` seconds after the goal was sent."""
    out = []
    for cx, cy, hx, hy, vx, vy, start, travel in scene.get("movers", []):
        spd = math.hypot(vx, vy)
        if spd <= 0.0:
            out.append((cx, cy, hx, hy))
            continue
        d = max(0.0, elapsed - start) * spd % (2 * travel)
        d = d if d <= travel else 2 * travel - d
        out.append((cx + vx / spd * d, cy + vy / spd * d, hx, hy))
    return out


def mover_velocities_at(scene, elapsed):
    """Instantaneous (vx, vy) for each scripted back-and-forth mover at `elapsed`."""
    out = []
    for _cx, _cy, _hx, _hy, vx, vy, start, travel in scene.get("movers", []):
        spd = math.hypot(vx, vy)
        if elapsed < start or spd <= 0.0:
            out.append((0.0, 0.0))
        else:
            phase = ((elapsed - start) * spd) % (2 * travel)
            sign = 1.0 if phase <= travel else -1.0
            out.append((sign * vx, sign * vy))
    return out


def boxes_at(scene, elapsed):
    """Static boxes plus movers at `elapsed` seconds after the goal was sent."""
    return list(scene.get("boxes", [])) + movers_at(scene, elapsed)


def track_speed(track):
    return math.hypot(track.vx, track.vy)


def advance(track, t):
    """The track moved on by t seconds at constant velocity."""
    return track._replace(x=track.x + track.vx * t, y=track.y + track.vy * t)


def inverse_pose(x, y, yaw):
    """Inverse of a planar pose: if (x, y, yaw) is B in A, return A in B."""
    c, s = math.cos(yaw), math.sin(yaw)
    return -c * x - s * y, s * x - c * y, -yaw


def track_to_frame(track, tx, ty, yaw):
    """Transform a track by a planar pose; the velocity is rotated, not translated."""
    c, s = math.cos(yaw), math.sin(yaw)
    return track._replace(
        x=tx + c * track.x - s * track.y,
        y=ty + s * track.x + c * track.y,
        yaw=track.yaw + yaw,
        vx=c * track.vx - s * track.vy,
        vy=s * track.vx + c * track.vy,
    )


def rect_distance(px, py, track):
    """Distance from a point to the track's box (0 inside it)."""
    dx, dy = px - track.x, py - track.y
    c, s = math.cos(track.yaw), math.sin(track.yaw)
    along, across = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(
        max(abs(along) - track.length / 2, 0.0),
        max(abs(across) - track.width / 2, 0.0),
    )


def scan_points(ranges, angle_min, angle_increment, range_min, range_max, x=0.0, y=0.0, yaw=0.0):
    """Valid scan returns as an (N, 2) array in the base frame; the laser sits at (x, y, yaw)."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    r, a = r[ok], a[ok] + yaw
    return np.column_stack((x + r * np.cos(a), y + r * np.sin(a)))


def position_after(v, w, t):
    """Base position after driving (v, w) for t seconds from the origin (unicycle model)."""
    if abs(w) < 1e-9:
        return v * t, 0.0
    return v / w * math.sin(w * t), v / w * (1.0 - math.cos(w * t))


def safe_time(points, v, w, radius, horizon, step, min_points, movers=()):
    """Seconds the twist can run before `min_points` points enter the footprint, or None."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) > radius]
    if len(pts) < min_points:
        pts = pts[:0]
    if not len(pts) and not movers:
        return None
    for k in range(1, int(round(horizon / step)) + 1):
        t = k * step
        x, y = position_after(v, w, t)
        if (
            len(pts)
            and np.count_nonzero(np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= radius) >= min_points
        ):
            return (k - 1) * step
        for m in movers:
            ahead = advance(m, t)
            moving = rect_distance(x, y, ahead)
            if moving > radius:
                continue
            standing = rect_distance(0.0, 0.0, ahead)
            if standing > radius or moving < standing - 0.01:
                return (k - 1) * step
    return None


def guard_twist(v, w, points, radius=0.22, horizon=1.2, step=0.1, min_points=6, movers=()):
    """Return (v, w) scaled by safe time / horizon, or unchanged if no contact is predicted."""
    t = safe_time(points, v, w, radius, horizon, step, min_points, movers)
    if t is None:
        return v, w
    scale = t / horizon
    return v * scale, w * scale
