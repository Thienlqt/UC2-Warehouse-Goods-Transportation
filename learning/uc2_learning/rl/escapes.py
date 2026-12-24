"""Dead-end practice layouts and a simulator-only escape teacher."""

import math

import numpy as np

from uc2_learning.env.traffic import SCENES
from uc2_learning.rl.detours import DetourTeacher


def escape_layout(rng, index=None, *, short):
    """Vary starting depth and destination side while keeping a clear rear exit."""
    layout = dict(SCENES["dead_end"])
    side = (-1 if rng.random() < .5 else 1) if index is None else (-1 if index % 2 else 1)
    start_x = float(rng.uniform(-.75, -.43) if short else rng.uniform(-.15, .25))
    start = (start_x, float(rng.uniform(-.10, .10)), float(rng.uniform(-.12, .12)))
    goal = (float(rng.uniform(-2.65, -2.2)),
            side * float(rng.uniform(1.35, 1.9) if short else rng.uniform(2.2, 2.8)),
            float(rng.uniform(-math.pi, math.pi)))
    if not short:
        # Keep the full validation bay fixed. Vary the width of training bays.
        wall_y = float(rng.uniform(.84, .98))
        layout["boxes"] = [(1.2, 0., .1, wall_y),
                           (0., wall_y, 1.2, .1), (0., -wall_y, 1.2, .1)]
    return dict(scene="dead_end", layout=layout, start_pose=start, goal_pose=goal,
                map_mode="known" if index is None or index % 2 else "scan_built",
                time_limit=55. if short else 120.)


class EscapeTeacher:
    """Reverse out of the bay, then demonstrate a collision-free route to the goal."""

    def __init__(self, env):
        self.env = env
        self.route = None
        self.exit_x = min(x - hx for x, _y, hx, _hy in env._static_boxes) - .52

    def action(self, pose):
        x, y, yaw = pose
        if self.route is None and x <= self.exit_x:
            self.route = DetourTeacher(self.env)
        if self.route is not None:
            return self.route.action(pose)
        # The desired heading points into the bay so the reverse command moves out.
        heading = math.atan2(y, max(x - self.exit_x, .35))
        error = math.atan2(math.sin(heading-yaw), math.cos(heading-yaw))
        reverse = -.98 * max(0., (math.cos(error) - .88) / .12)
        return np.array([reverse, np.clip(2.8 * error, -.8, .8)], dtype=np.float32)
