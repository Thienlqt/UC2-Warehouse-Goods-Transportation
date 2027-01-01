"""Bounded feasibility search. An empty result is inconclusive, never proof of impossibility."""
import math

from uc2_learning.env.control import scale_action
from uc2_learning.env.geometry import (
    DT_DECISION, DT_PHYSICS, GOAL_TOLERANCE, PHYSICS_TICKS, RADIUS,
    body_clearance, movers_at,
)
from uc2_learning.env.physics import step_unicycle
from uc2_learning.env.traffic import Traffic


def _routes(layout):
    x, y, _ = layout["start"]
    gx, gy = goal = layout["goal"][:2]
    yield [goal]
    if "traffic" in layout:
        for lane in (0., 1.12, -1.12, 4.98, -4.98):
            yield [(x, lane), (15.55, lane), goal]
        return
    # Scripted scenes may be mirrored and rotated in 90 degree increments.
    dx, dy = gx - x, gy - y
    if abs(dx) >= abs(dy):
        def point(a, b):
            return x + math.copysign(a, dx), y + b
        length, lateral = abs(dx), dy
    else:
        def point(a, b):
            return x + b, y + math.copysign(a, dy)
        length, lateral = abs(dy), dx
    if len(layout["boxes"]) >= 8:
        yield [point(0., math.copysign(3., lateral)), point(length, math.copysign(3., lateral)), goal]
        for offset in (0., .68, -.68):
            yield [point(1.4, offset), point(max(9.1, length), offset), goal]
    else:
        for offset in (.85, -.85):
            yield [point(1.2, offset), point(length - .9, offset), goal]


def _hit(pose, boxes):
    x, y, yaw = pose
    # The entire chassis is inside RADIUS. Only nearby boxes need exact SAT.
    for box in boxes:
        if abs(x - box[0]) <= box[2] + RADIUS and abs(y - box[1]) <= box[3] + RADIUS:
            if body_clearance(x, y, yaw, [box]) <= 0.:
                return True
    return False


def witness(layout, start_clearance=.30):
    """Return normalized actions that reach the goal without contact at any physics tick."""
    traffic = None
    if "traffic" in layout:
        if layout["traffic"].get("yield_to_robot", True) or "scene_seed" not in layout:
            return []
        traffic = Traffic(layout["scene_seed"], **layout["traffic"])
    start, goal = layout["start"], layout["goal"][:2]
    static, motor = layout["boxes"], layout.get("motor_response", {})
    initial = traffic.boxes() if traffic else movers_at(layout, 0.)
    if _hit(start, static) or body_clearance(*start, initial) <= start_clearance:
        return []
    history = [initial]

    def moving(tick):
        index = tick // PHYSICS_TICKS if traffic else tick
        while len(history) <= index:
            if traffic:
                traffic.step(DT_DECISION, start[:2], RADIUS)
                history.append(traffic.boxes())
            else:
                history.append(movers_at(layout, round(len(history) * DT_PHYSICS, 6)))
        return history[index]

    def attempt(route, delay):
        state = (*start, 0., 0.)
        actions = []
        target = 0
        for step in range(math.ceil(layout["limit"] / DT_DECISION - 1e-9)):
            x, y, yaw, _, w = state
            if target + 1 < len(route) and math.dist((x, y), route[target]) < .18:
                target += 1
            tx, ty = route[target]
            error = (math.atan2(ty - y, tx - x) - yaw + math.pi) % (2 * math.pi) - math.pi
            turn = 2.4 * error - 2. * motor.get("angular_lag", .3) * w
            action = (max(0., min(1., 1.4 - abs(error) * 2.)), max(-1., min(1., turn)))
            if step < delay:
                action = (0., 0.)
            actions.append(action)
            v_cmd, w_cmd, _ = scale_action(action)
            for tick in range(1, PHYSICS_TICKS + 1):
                state = step_unicycle(*state, v_cmd, w_cmd, dt=DT_PHYSICS, **motor)
                if _hit(state[:3], static) or _hit(state[:3], moving(step * PHYSICS_TICKS + tick)):
                    return []
            if math.dist(state[:2], goal) <= GOAL_TOLERANCE:
                return actions
        return []

    for delay in (0, 25, 60, 110):
        for route in _routes(layout):
            actions = attempt(route, delay)
            if actions:
                return actions
    return []
