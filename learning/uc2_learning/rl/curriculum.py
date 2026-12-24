"""Seeded training cases and fixed validation cases. No held-out sampling."""
import math
import numpy as np
from uc2_learning.env.traffic import SCENES
from uc2_learning.env.warehouse_env import WarehouseEnv
from uc2_learning.rl.detours import short_detour
from uc2_learning.rl.escapes import escape_layout

LEVELS = (
    ("empty_aisle",),
    ("open_box", "post", "rack_end", "aisle_narrow"),
    ("dead_end",),
    ("blocked_aisle", "shelf_end", "busy"),
    ("cross", "cross_fast", "headon", "overtaken"),
    ("busy",),
)


def scenario(level, rng, index=None):
    scenes = LEVELS[level-1]
    i = int(rng.integers(10000)) if index is None else index
    name = scenes[i % len(scenes)]
    layout = dict(SCENES[name])
    opts = dict(scene=name, layout=layout, map_mode="known" if (i // len(scenes)) % 2 else "scan_built")
    if level == 1 and index is None and rng.random() < 0.5:
        # Practice braking and settling frequently while retaining all-angle cases.
        angle = float(rng.uniform(-.35, .35))
        radius = float(rng.uniform(.30, .65))
        opts.update(goal_pose=(radius*math.cos(angle), radius*math.sin(angle),
                              float(rng.uniform(-.25, .25))), time_limit=12.)
    elif level == 1:
        angle = float(rng.uniform(-math.pi, math.pi)) if index is None else i * math.pi / 5
        radius = float(rng.uniform(.45, 1.05))
        opts.update(goal_pose=(radius*math.cos(angle), radius*math.sin(angle),
                              float(rng.uniform(-math.pi, math.pi))), time_limit=24.)
    else:
        opts["goal_pose"] = (*layout["goal"][:2], float(rng.uniform(-math.pi, math.pi)))
        if name == "busy":
            opts["traffic_carts"] = (2, 5, 10)[i % 3] if level == 6 else 0
            if level == 6 and i % 6 >= 3:
                opts.update(goal_pose=(2., 4., 0.), remaining_goals=[opts["goal_pose"], (0., 0., math.pi)],
                            time_limit=420.)
        elif layout.get("boxes") and level != 3:
            # Shift interior obstacles only. Keep perimeter walls and the start fixed.
            dx = float(rng.uniform(-.15, .15))
            layout["boxes"] = [(x + (dx if hx < 2 else 0), y, hx, hy)
                               for x, y, hx, hy in layout["boxes"]]
        if layout.get("movers"):
            layout["movers"] = [
                (x, y, hx, hy, vx, vy, max(0., t + float(rng.uniform(-.5, .8))), distance)
                for x, y, hx, hy, vx, vy, t, distance in layout["movers"]]
    return opts


STAGES = ("1A", "1B", "1C", "1D", "1E", "1F", "1G")


def practice(stage, rng, index=None):
    """Use the same dynamics and arrival rule even during approach practice."""
    if stage == "2A":
        return short_detour(rng, index)
    if stage == "3A":
        return escape_layout(rng, index, short=True)
    opts = scenario(1, rng, index)
    if stage == "1G":
        return opts
    low, high, angle_limit, yaw_limit = {
        "1A": (.35, .55, 0., 0.),
        "1B": (.35, .85, 0., 0.),
        "1C": (.45, .85, .35, 0.),
        "1D": (.45, 1.05, math.pi/2, 0.),
        "1E": (.45, 1.05, math.pi, 0.),
        "1F": (.45, 1.05, math.pi/2, math.pi),
    }[stage]
    radius = float(rng.uniform(low, high))
    angle = float(rng.uniform(-angle_limit, angle_limit)) if index is None else angle_limit*(2*index/9-1)
    yaw = float(rng.uniform(-yaw_limit, yaw_limit)) if yaw_limit else angle
    opts.update(goal_pose=(radius*math.cos(angle), radius*math.sin(angle), yaw),
                time_limit=12. if stage in ("1A", "1B", "1C") else 24.)
    return opts


def advance(state, validation, *, retention=True):
    """Only complete ten-case promotion rounds count toward a streak."""
    if len(validation["cases"]) != 10:
        return
    stage = state.get("stage")
    rate = validation["entered"] if stage == "1A" else validation["success"]
    passed = rate >= .9 and validation["contacts"] == 0 and retention
    state["streak"] = state["streak"] + 1 if passed else 0
    if state["streak"] >= 2 and state["level"] < len(LEVELS):
        if stage in ("2A", "3A"):
            state["stage"] = None
        elif stage and stage != "1G":
            state["stage"] = STAGES[STAGES.index(stage)+1]
        else:
            state["level"] += 1
            state["stage"] = None
        state["streak"] = 0


def potential(distance, yaw, v, w):
    # Bounded differences make repeated approach / retreat cycles cancel.
    near = max(0., 1. - distance/.45)
    aligned = (1. + math.cos(yaw)) / 2
    slow = max(0., 1. - abs(v)/.12 - abs(w)/.3)
    return near * aligned * (6. + 2. * slow)


class PilotEnv(WarehouseEnv):
    """Use smooth progress on obstacle-free goals and retain geodesics elsewhere."""
    def __init__(self, *args, reward_version=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_version = reward_version

    def reset(self, **kwargs):
        self.idle_ticks = 0
        result = super().reset(**kwargs)
        self.progress_mark = math.dist(self.get_robot_pose()[:2], self.get_goal_pose()[:2])
        self.turn_total = 0.
        return result

    def step(self, action):
        gx, gy, yaw = self.get_goal_pose()
        x, y, heading = self.get_robot_pose()
        before = math.hypot(gx-x, gy-y)
        v, w = self._v, self._w
        obs, reward, done, timeout, info = super().step(action)
        parts = info["reward_components"]
        # The old change penalty made constant clipped actions cheaper than exploration.
        parts["action_change"] *= .05
        if self._scene_name == "empty_aisle":
            after = info["pos_error"]
            parts["progress"] = 20. * (before - after)
            # A stationary robot and an orbit both pay for remaining far from the goal.
            parts["stall"] = 0.
            parts["distance"] = -.04 * min(after, 2.)
            parts["rotation"] = -.02 * abs(self._w)
            # A continuous potential prevents repeated boundary crossings earning yaw credit.
            def alignment(distance, error):
                return 2. * max(0., 1. - distance/.45) * (1. + math.cos(error))
            parts["alignment"] = alignment(after, info["yaw_error"]) - alignment(before, yaw-heading)
            if self.reward_version == 3:
                err = info["yaw_error"]
                parts["progress"] = 28. * (before - after)
                parts["alignment"] = (potential(after, err, self._v, self._w)
                                      - potential(before, yaw-heading, v, w))
                # Require new ground so jitter and revisiting old positions cannot
                # repeatedly reset the inactivity clock. Allow purposeful turns.
                bearing = math.atan2(gy-y, gx-x) if before > .25 else yaw
                turning = math.cos(bearing-self._yaw) > math.cos(bearing-heading)
                if turning:
                    parts["rotation"] *= .5
                self.turn_total += abs(self._yaw - heading)
                # A single unobstructed approach and final turn need at most
                # one full revolution. Charge excess spin in either direction.
                excess = min(abs(self._yaw-heading), max(0., self.turn_total - math.tau))
                parts["rotation"] -= .8 * excess
                if after <= self.progress_mark - .01:
                    self.progress_mark = after
                    self.idle_ticks = 0
                elif after > .25:
                    self.idle_ticks += 1
                else:
                    self.idle_ticks = 0
                useful_turn = turning and abs(self._w) > .1
                parts["stall"] = -.006 if self.idle_ticks > 10 and not useful_turn else 0.
        return obs, float(sum(parts.values())), done, timeout, info


class TrainingEnv(PilotEnv):
    def __init__(self, mode, seed, level, stage=None, reward_version=2, *, velocity_limits=None,
                 escape_curriculum=False):
        super().__init__(obs_mode=mode, traffic_split="train", reward_version=reward_version,
                         velocity_limits=velocity_limits)
        self.stage = stage
        self.stream = np.random.default_rng(seed)
        self.level = level
        self.escape_curriculum = escape_curriculum

    def set_difficulty(self, level, stage):
        self.level = level
        self.stage = stage

    def restore_stream(self, state):
        self.stream.bit_generator.state = state

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.stream = np.random.default_rng(seed)
        rng = self.stream
        level = int(rng.integers(1, self.level)) if self.level > 1 and rng.random() < .2 else self.level
        self.motor_response = {"lag": float(rng.uniform(.24, .36))}
        self.track_vel_noise = float(rng.uniform(0, .04))
        self._tracker.vel_noise = self.track_vel_noise
        self.case_level = level
        reset_seed = int(rng.integers(2**32))
        if level == 3 and self.stage == "3A" and rng.random() < .75:
            opts = escape_layout(rng, short=True)
            self.difficulty = "short_escape"
        elif level == 3 and self.escape_curriculum:
            opts = escape_layout(rng, short=False) if rng.random() < .5 else scenario(3, rng)
            self.difficulty = "dead_end"
        elif level == 2 and self.stage == "2A" and rng.random() < .75:
            opts = short_detour(rng)
            self.difficulty = "short_box"
        elif level == 1 and self.stage in STAGES:
            stage = self.stage
            if stage != "1A" and rng.random() < .2:
                stage = STAGES[int(rng.integers(STAGES.index(stage)))]
            opts = practice(stage, rng)
            self.difficulty = stage
        else:
            opts = scenario(level, rng)
            self.difficulty = opts["scene"]
        if level == 1 and (not self.stage or self.difficulty == "1G"):
            self.difficulty = "forward" if opts["time_limit"] == 12. else "all_angle"
        return super().reset(seed=reset_seed, options=opts)

    def step(self, action):
        result = super().step(action)
        result[-1]["difficulty"] = self.difficulty
        result[-1]["case_level"] = self.case_level
        return result
