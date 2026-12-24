"""Training layouts and a static-map demonstration controller for obstacle practice."""

import math

import numpy as np

from uc2_learning.env.reference_controller import astar_path


def short_detour(rng, index=None):
    """Start near a box and vary which side has the shorter detour."""
    radius = float(rng.uniform(2.6, 3.5))
    side = (-1 if rng.random() < .5 else 1) if index is None else (-1 if index % 2 else 1)
    x = float(rng.uniform(1.1, 1.6))
    y = side * float(rng.uniform(.06, .23))
    goal = (radius, 0., float(rng.uniform(-.8, .8)))
    return dict(scene="open_box", map_mode="known", time_limit=30., goal_pose=goal,
                layout=dict(goal=goal[:2], boxes=[(x, y, .25, .25)]))


def clear_segment(grid, blocked, start, end):
    length = math.dist(start, end)
    segments = max(1, math.ceil(length / (grid.resolution / 2)))
    for i in range(segments + 1):
        t = i / segments
        x, y = grid.world_to_cell(*(a + (b-a)*t for a, b in zip(start, end)))
        if not grid.in_bounds(x, y) or blocked[y, x]:
            return False
    return True


class DetourTeacher:
    """Follow an inflated A* path. Ground truth is used only for demonstration labels."""

    def __init__(self, env):
        grid = env._known_map
        self.goal = env.get_goal_pose()
        start = env.get_robot_pose()[:2]
        clearance_radius = .44
        cells = astar_path(grid, start, self.goal[:2], inflation_radius=clearance_radius)
        self.waypoints = []
        self.index = 0
        if not cells:
            return
        blocked = grid.inflated_obstacles(clearance_radius)
        points = [start, *cells, self.goal[:2]]
        current = 0
        while current < len(points) - 1:
            candidate = len(points) - 1
            while candidate > current + 1 and not clear_segment(grid, blocked, points[current], points[candidate]):
                candidate -= 1
            self.waypoints.append(points[candidate])
            current = candidate

    def action(self, pose):
        x, y, heading = pose
        gx, gy, yaw = self.goal
        if math.hypot(gx-x, gy-y) <= .20:
            delta = yaw - heading
            return np.array([0., np.clip(3.2 * math.atan2(math.sin(delta), math.cos(delta)), -.95, .95)],
                            dtype=np.float32)
        if not self.waypoints:
            return np.zeros(2, dtype=np.float32)
        while self.index < len(self.waypoints)-1 and math.dist(pose[:2], self.waypoints[self.index]) < .26:
            self.index += 1
        wx, wy = self.waypoints[self.index]
        distance = math.hypot(wx-x, wy-y)
        bearing = math.atan2(wy-y, wx-x) - heading
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        drive = min(.95, 7. * max(0., distance - .17)) * max(0., (math.cos(bearing) - .85) / .15)
        return np.array([drive, np.clip(3.2 * bearing, -.95, .95)], dtype=np.float32)


def compare_controllers(ppo, direct):
    """Rank paired suites by safety, arrivals, and travel time in that order."""
    ppo_cases = {case["seed"]: case for case in ppo["cases"]}
    direct_cases = {case["seed"]: case for case in direct["cases"]}
    if (ppo["suite"] != direct["suite"] or ppo_cases.keys() != direct_cases.keys()
            or len(ppo_cases) != len(ppo["cases"]) or len(direct_cases) != len(direct["cases"])):
        raise ValueError("Comparisons require the same suite and unique, identical case seeds")
    ppo_arrived = {k for k, case in ppo_cases.items() if case["reason"] == "goal_reached"}
    direct_arrived = {k for k, case in direct_cases.items() if case["reason"] == "goal_reached"}
    paired = ppo_arrived & direct_arrived
    ppo_time = None if not paired else sum(ppo_cases[k]["elapsed_s"] for k in paired) / len(paired)
    direct_time = None if not paired else sum(direct_cases[k]["elapsed_s"] for k in paired) / len(paired)
    ppo_rank = (-ppo["contacts"], len(ppo_arrived))
    direct_rank = (-direct["contacts"], len(direct_arrived))
    if ppo_rank != direct_rank:
        winner = "ppo" if ppo_rank > direct_rank else "direct"
    elif ppo_arrived == direct_arrived and paired and not math.isclose(ppo_time, direct_time, abs_tol=.1):
        winner = "ppo" if ppo_time < direct_time else "direct"
    else:
        winner = "tie"
    return dict(suite=ppo["suite"], cases=len(ppo_cases), winner=winner,
                ppo_arrivals=len(ppo_arrived), direct_arrivals=len(direct_arrived),
                ppo_contacts=ppo["contacts"], direct_contacts=direct["contacts"],
                paired_arrivals=len(paired), ppo_paired_seconds=ppo_time,
                direct_paired_seconds=direct_time)
