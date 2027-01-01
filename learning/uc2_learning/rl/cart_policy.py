"""Cart encounters from the predictive planner's lidar tracks, in goal-aligned axes."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Encounter:
    kind: str
    along: float
    side: float
    forward: float
    lateral: float
    heading: float
    ttc: float


def observe(pose, goal, tracks, now):
    x, y, _ = pose
    heading = math.atan2(goal[1] - y, goal[0] - x)
    c, s = math.cos(heading), math.sin(heading)
    closest = None
    for px, py, vx, vy, stamp in tracks:
        age = now - stamp
        if not 0. <= age <= .5 or not .14 < math.hypot(vx, vy) <= 1.25:
            continue
        dx, dy = px + age * vx - x, py + age * vy - y
        along, side = c * dx + s * dy, c * dy - s * dx
        forward, lateral = c * vx + s * vy, c * vy - s * vx
        rel = forward - .32
        ttc = -(along * rel + side * lateral) / max(.001, rel**2 + lateral**2)
        if ttc < 0. or ttc > 5. or math.hypot(along + ttc * rel, side + ttc * lateral) > .85:
            continue
        kind = "cross" if abs(lateral) > abs(forward) else "lane"
        if closest is None or ttc < closest.ttc:
            closest = Encounter(kind, along, side, forward, lateral, heading, ttc)
    return closest


def passes(result):
    carts, static = (result["groups"][k] for k in ("carts", "static"))
    if carts["n"] != 750 or static["n"] != 750:
        return False
    n, z = static["n"], 1.6448536269514722
    p = static["newly_failed"] / n
    upper = (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    return (carts["net_gain"] >= 38 and carts["p_value"] < .05 and upper < .02
            and all(result["families"][k]["newly_failed"] == 0
                    for k in ("open", "box", "racks", "bay_narrow")))


OPTIONS = ("ppo", "wait", "side")


class Control:
    """Monte Carlo action values for temporally extended actions."""

    def __init__(self):
        self.values = {k: {a: [0, 0.] for a in OPTIONS} for k in ("lane", "cross")}

    def greedy(self, kind):
        def mean(option):
            count, total = self.values[kind][option]
            return total / count if count else -math.inf
        return max(OPTIONS, key=mean)

    def learn(self, trajectory):
        future = 0.
        for kind, option, reward in reversed(trajectory):
            future += reward
            stats = self.values[kind][option]
            stats[0] += 1
            stats[1] += future

    def decisions(self):
        return {k: self.greedy(k) for k in self.values}


class Driver:
    def __init__(self, policy, explore=None):
        self.policy = policy
        self.explore = explore
        self.trajectory = []
        self.until = 0.
        self.option = "ppo"

    def reward(self, value):
        if self.trajectory:
            self.trajectory[-1][2] += value

    def act(self, base, pose, goal, tracks, now):
        if now >= self.until:
            event = observe(pose, goal, tracks, now)
            if event is None:
                return base
            kind = event.kind
            self.option = self.explore or self.policy.greedy(kind)
            self.explore = None
            self.trajectory.append([kind, self.option, 0.])
            self.until = now + max(2., event.ttc + 1.6)
            if self.option == "side":
                self.origin = pose[:2]
                self.axis = event.heading
                side = event.side + event.lateral * event.ttc
                self.offset = -math.copysign(.85, side)
                self.until = now + max(4., event.ttc + 2.)
            elif self.option == "wait":
                self.until = now + 3.5
        if self.option == "ppo":
            return base
        if self.option == "wait":
            return (0., 0.)
        x, y, yaw = pose
        across = (y - self.origin[1]) * math.cos(self.axis) - (x - self.origin[0]) * math.sin(self.axis)
        desired = self.axis + math.atan2(self.offset - across, .52)
        error = (desired - yaw + math.pi) % (2. * math.pi) - math.pi
        return (1., max(-1., min(1., 2.5 * error)))
