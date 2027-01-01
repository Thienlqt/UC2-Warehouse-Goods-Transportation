"""Fixed training distribution and split-specific warehouse layouts for scratch PPO."""
import math
from dataclasses import replace

import gymnasium as gym
import numpy as np

from uc2_learning.env.global_plan import (
    PLAN_LOOKAHEAD_M,
    RadialPredictivePlanner,
    compute_astar_plan,
    min_distance_to_path,
    plan_lookahead_pose,
)
from uc2_learning.env.observations import ObservationHistory, wrap_angle
from uc2_learning.env.rewards import RewardConfig
from uc2_learning.env.scratch_inputs import MAP_EXTENT_M, SCAN_OFFSET_X
from uc2_learning.env.traffic import BUSY_BOXES
from uc2_learning.env.warehouse_env import WarehouseEnv
from uc2_learning.rl import SCRATCH_REWARD_VERSION

GENERATOR_VERSION = 3
FAMILIES = ("open", "box", "aisle", "bay", "crossing", "racks")
WEIGHTS = (.30, .20, .13, .12, .15, .10)
PLANNER_FAMILIES = ("open", "box", "aisle", "bay", "crossing", "racks", "warehouse")
PLANNER_WEIGHTS = (.18, .15, .14, .12, .16, .10, .15)
PREDICTIVE_FAMILIES = ("open", "box", "aisle", "bay", "crossing", "racks", "aisle_traffic", "warehouse")
PREDICTIVE_WEIGHTS = (.10, .10, .12, .10, .12, .16, .18, .12)
SPLIT_KEYS = {"train": 0, "validation": 1, "test": 2}


def case(split, seed, family=None, *, docking_starts=False, opposing_crossings=False,
         include_warehouse=False, predictive_ft=False):
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPLIT_KEYS[split], GENERATOR_VERSION]))
    families = PREDICTIVE_FAMILIES if predictive_ft else (PLANNER_FAMILIES if include_warehouse else FAMILIES)
    weights = PREDICTIVE_WEIGHTS if predictive_ft else (PLANNER_WEIGHTS if include_warehouse else WEIGHTS)
    if family is None:
        family = str(rng.choice(families, p=weights))
    if family not in PREDICTIVE_FAMILIES:
        raise ValueError(f"Unknown layout family {family}")
    # Build in an axis-aligned frame, then place either mirror image at any right angle.
    u = rng.uniform
    variant = SPLIT_KEYS[split]
    gx, gy, yaw = u(2.4, 3.7), u(-.25, .25), u(-.55, .55)
    syaw = u(-.65, .65)
    boxes, movers = [], []
    if family == "open":
        gx, gy, yaw = u(.55, 3), u(-.9, .9), u(-1.2, 1.2)
        if variant:
            gy += .55 * variant
            yaw += .45 * variant
        if rng.random() < .30:
            syaw = u(-math.pi, math.pi)
    if family == "box":
        boxes = [(gx * u(.42, .60), u(-.16, .16), u(.22, .37), u(.22, .40))]
        if variant == 2:
            boxes.append((gx * .72, .98, .22, .32))
    if family == "aisle":
        if predictive_ft and rng.random() < 0.35:
            # Tight squeeze aisle (0.66-0.88 m side gaps, like aisle_tight)
            gx = u(4.8, 7.2)
            half = u(.98, 1.15)
            boxes = [(gx / 2, side * half, gx / 2 + .85, .05) for side in (-1, 1)]
            boxes.append((gx * u(.45, .55), u(-.12, .12), .25, u(.20, .26)))
        else:
            half = u(.95, 1.28) - variant * .06
            boxes = [(gx / 2, side * half, gx / 2 + .65, .10) for side in (-1, 1)]
            boxes.append((gx * .50, u(-.03, .25) + variant * .07, .22, .16))
    if family == "bay":
        depth = u(.55, .92) + variant * .12
        tight = rng.random() < .55 if split == "train" else (seed // len(FAMILIES)) % 2 == 0
        # In tight bays the chassis fits lengthwise but its rear corners hit
        # a wall during a turn. Backing past the wall ends frees it to rotate.
        half = u(.274, .297) if tight else u(.60, .79)
        if tight:
            syaw = u(-.035, .035)
        boxes = [(depth, 0, .10, half + .10),
                 (0, -half, depth, .10), (0, half, depth, .10)]
        gx, gy, yaw = -u(1.45, 2.50), u(-.38, .38), math.pi + yaw
    if family == "crossing":
        if predictive_ft:
            gx = u(5.2, 8.0)
            speed = u(.32, .88)
            movers = [(gx * u(.42, .58), -u(1.8, 3.0), .24, .24, 0., speed, u(1.0, 5.5), u(4.5, 9.0))]
            if rng.random() < 0.45:
                movers.append((gx * u(.68, .84), u(1.6, 2.6), .20, .20, 0., -u(.28, .65), u(1.0, 4.5), u(4.0, 7.0)))
        else:
            speed = u(.20, .38) + variant * .05
            movers = [(gx * u(.42, .58), -1.2, .22, .23, 0., speed, u(0., 3.), 2.4)]
            if variant == 2:
                movers.append((gx * .81, 1.35, .18, .19, 0., -.24, 2., 2.7))
            elif split == "train" and opposing_crossings and rng.random() < .5:
                movers.append((gx * u(.73, .87), u(1.1, 1.5), .18, .19,
                               0., -u(.18, .38), u(.5, 3.5), u(2.3, 2.9)))
    if family == "racks":
        if predictive_ft and rng.random() < 0.55:
            # Blocked multi-lane corridor (center blocker + parallel shelves, like blocked_aisle)
            gx = u(6.4, 8.4)
            gy = u(-.35, .35)
            mid = gx * 0.5
            boxes = [
                (mid, u(-.15, .15), u(.30, .45), u(.55, .80)),
                (mid, u(2.05, 2.45), u(1.9, 2.6), .40),
                (mid, -u(2.05, 2.45), u(1.9, 2.6), .40),
                (mid, 4.2, gx * 0.75, .05),
                (mid, -4.2, gx * 0.75, .05),
            ]
        else:
            gx = u(3.6, 4.5)
            boxes = [(gx * .32, -.74, .28, .80),
                     (gx * .65, .74, .32, .77)]
            if variant == 2:
                boxes[-1] = (gx * .67, .66, .33, .89)
                gy += .35
    if family == "aisle_traffic":
        # Dynamic aisle stress tests: overtaken from behind, oscillating sweeper, head-on, combo
        gx = u(6.4, 8.4)
        gy = u(-.25, .25)
        half = u(1.38, 1.62)
        boxes = [(gx / 2 + 1.0, half, gx / 2 + 4.5, .05),
                 (gx / 2 + 1.0, -half, gx / 2 + 4.5, .05)]
        sub = int(rng.choice((0, 1, 2, 3), p=(0.50, 0.25, 0.15, 0.10)))
        if sub == 0:
            # Faster cart overtaking from behind (forces active lateral yield!)
            movers = [(-u(1.7, 2.6), u(-.15, .15), .25, .25, u(.42, .64), 0., u(.8, 2.5), 12.5)]
        elif sub == 1:
            # Oscillating sweeper patrolling across the aisle
            span = 2.0 * (half - 0.32)
            movers = [(gx * u(.42, .58), -(half - 0.32), .15, .15, 0., u(.38, .62), u(1.5, 5.0), span)]
        elif sub == 2:
            # Oncoming head-on cart down the aisle
            movers = [(gx + u(.4, 1.6), u(-.20, .20), .25, .25, -u(.28, .50), 0., 0., gx + 2.0)]
        else:
            # Combined head-on + sweeper
            span = 2.0 * (half - 0.32)
            movers = [
                (gx + u(.8, 1.8), u(-.25, .25), .25, .25, -u(.26, .42), 0., 0., gx + 2.0),
                (gx * u(.38, .52), -(half - 0.32), .15, .15, 0., u(.35, .52), u(2.0, 5.0), span),
            ]
    use_busy_traffic = False
    if family == "warehouse":
        if predictive_ft and rng.random() < 0.50:
            use_busy_traffic = True
        else:
            # Multi-aisle 4-rack warehouse (~12 x 8 m) with goal across racks + moving carts.
            gx = u(8.6, 10.2)
            gy = float(rng.choice((-1., 1.))) * u(2.2, 3.0)
            yaw = u(-math.pi, math.pi)
            syaw = u(-1.2, 1.2)
            boxes = [
                (3.2, -1.5, 1.1, .45), (3.2, 1.5, 1.1, .45),
                (7.4, -1.5, 1.1, .45), (7.4, 1.5, 1.1, .45),
                (5.3, -4.1, 6.6, .08), (5.3, 4.1, 6.6, .08),
                (-1.3, 0., .08, 4.1), (11.9, 0., .08, 4.1),
            ]
            # 2 to 5 moving carts patrolling cross-aisles and center lane
            n_carts = 3 + variant if variant else int(rng.integers(3, 6) if predictive_ft else rng.integers(2, 5))
            v_hi = .52 if predictive_ft else .38
            cart_specs = [
                (5.3, -2.6, .22, .22, 0., u(.24, v_hi), u(0., 2.), 5.2),
                (1.1, 2.6, .22, .22, 0., -u(.22, v_hi), u(.5, 3.), 5.2),
                (9.4, -2.4, .22, .22, 0., u(.22, v_hi), u(1., 3.5), 4.8),
                (9.2, 0.0, .25, .20, -u(.22, v_hi * .85), 0., u(1., 4.), 7.5),
                (1.5, 2.8, .25, .20, u(.24, v_hi * .85), 0., u(.5, 3.), 7.2),
            ]
            movers = cart_specs[:n_carts]
    if use_busy_traffic:
        # Dense multi-cart warehouse using the Traffic engine (6-12 roaming carts, varied start/goal)
        start_pose = (u(-.2, .5), u(-.8, .8), u(-.7, .7))
        goal_y = float(rng.choice((0.0, u(-3.5, -2.5), u(2.5, 3.5))))
        goal_pose = (u(14.6, 16.3), goal_y, u(-math.pi, math.pi))
        n_carts = int(rng.integers(6, 13))
        layout = dict(
            start=start_pose,
            goal=goal_pose,
            boxes=list(BUSY_BOXES),
            movers=[],
            traffic=dict(carts=n_carts, yield_to_robot=False),
            limit=180.0,
        )
    else:
        quarter = int(rng.integers(4))
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[quarter]
        mirror = int(rng.choice((-1, 1)))
        ox, oy = u(-1., 1.), u(-1., 1.)

        def vector(x, y):
            return c*x - s*mirror*y, s*x + c*mirror*y

        def point(x, y):
            dx, dy = vector(x, y)
            return ox + dx, oy + dy

        def box(cx, cy, hx, hy):
            return (*point(cx, cy), hx, hy) if c else (*point(cx, cy), hy, hx)

        def heading(angle):
            return quarter * math.pi / 2 + mirror * angle

        layout = dict(start=(ox, oy, heading(syaw)), goal=(*point(gx, gy), heading(yaw)),
                      boxes=[box(*item) for item in boxes],
                      movers=[(*box(cx, cy, hx, hy), *vector(vx, vy), delay, travel)
                              for cx, cy, hx, hy, vx, vy, delay, travel in movers],
                      limit=80. if family == "warehouse" else (
                          65. if family in ("aisle", "bay", "racks", "aisle_traffic") else 40.))
    # Cover the calibrated Unity prefab and the snappier nominal Python response.
    motor = dict(lag=u(.065, .34), angular_lag=u(.26, 1.35) + variant*.04,
                 linear_gain=u(.87, 1.00), angular_gain=u(.75, 1.02))
    scene_seed, noise = int(rng.integers(2**31)), u(.002, .018) + variant*.004
    if docking_starts and split == "train" and family == "open":
        # Draw from the same start mixture throughout training. These starts
        # require a short approach or a heading correction before settling.
        draw = rng.random()
        if draw < .45:
            x, y, heading = layout["goal"]
            distance = u(.10, .20) if draw < .15 else u(.27, .60)
            bearing = heading + u(-.22, .22)
            yaw_error = mirror * (u(.26, .43) if draw < .15 else u(-.24, .24))
            layout["start"] = (x - distance*math.cos(bearing), y - distance*math.sin(bearing),
                               heading + yaw_error)
    if predictive_ft and (layout["movers"] or "traffic" in layout):
        layout.update(scene_seed=scene_seed, motor_response=motor)
    return family, scene_seed, layout, motor, noise


def fixed_suite(split, *, include_warehouse=False, predictive_ft=False):
    replicates = {"validation": 2, "test": 3}[split]
    first = 800 if split == "validation" else 900
    families = PREDICTIVE_FAMILIES if predictive_ft else (PLANNER_FAMILIES if include_warehouse else FAMILIES)
    return [(family, first + i*len(families) + j)
            for i in range(replicates) for j, family in enumerate(families)]


class MixedWarehouse(gym.Wrapper):
    """A reset draws a fresh layout from the same mixture at every training step."""

    def __init__(self, mode, seed, fixed=None, *, reward_version=SCRATCH_REWARD_VERSION,
                 attacks=None, attack_fraction=0.0):
        if reward_version not in (4, 5, 6, 7, 8, 9, 10, 11, 13):
            raise ValueError(f"Unsupported scratch reward V{reward_version}")
        reward = RewardConfig(arrival=30., contact=-30., progress_per_m=2., alignment_per_rad=1.2,
                              time_per_s=-.07, clearance_per_s=-.15, stall_per_s=0.,
                              action_change=-.002, guard_per_s=0., alignment_radius_m=.8)
        if reward_version >= 5:
            reward = replace(reward, stall_per_s=-.45, stall_window_s=2., stall_progress_min_m=.04,
                             stall_turn_budget_rad=math.pi+.35, stall_near_wall_scale=.25)
        if reward_version >= 6:
            reward = replace(reward, progress_per_m=4., near_progress_per_m=4., alignment_per_rad=4., stall_per_s=-.18,
                             approach_weight=2., braking_weight=2.)
        if reward_version >= 7:
            reward = replace(reward, progress_per_m=6., braking_weight=5.,
                             alignment_per_rad=5., turn_bias=.35)
        if reward_version >= 8:
            reward = replace(reward, arrival=50., contact=-15., time_per_s=-.15,
                             progress_per_m=8., near_progress_per_m=0., alignment_per_rad=0.,
                             braking_weight=0., turn_bias=1., stall_per_s=-.8,
                             stall_near_wall_scale=1.)
        if reward_version == 9:
            reward = replace(reward, contact=-40., clearance_per_s=-1.5, clearance_margin_m=.25)
        if reward_version in (11, 13):
            # Global-planner + PPO local controller: stronger safety from step 0, no straight-line
            # approach term fighting curved A* paths around warehouse corners.
            # V13 keeps V11's exact reward scale (so V11's critic transfers cleanly with zero shock)
            # while adding RadialPredictivePlanner + open-space reverse-creep penalty in step().
            reward = replace(reward, contact=-35., clearance_per_s=-1.0, clearance_margin_m=.25,
                             approach_weight=0.)
        super().__init__(WarehouseEnv(
            obs_mode=mode, map_mode="scan_built", map_extent_m=MAP_EXTENT_M,
            scan_offset_x=SCAN_OFFSET_X, guard_enabled=False, scan_only=True,
            progress_metric="geodesic" if reward_version >= 8 else "euclidean",
            smooth_progress=reward_version >= 8, position_only_arrival=reward_version >= 8,
            reward_config=reward,
        ))
        self.stream = np.random.default_rng(seed)
        self.fixed = fixed
        self.attacks, self.attack_fraction = attacks, attack_fraction
        self.reward_version = reward_version
        self.global_planner = reward_version in (11, 13)
        self.predictive_ft = reward_version == 13
        # V8+ succeeds on position alone. Use the original open starts so a
        # reset inside the docking radius cannot earn an automatic arrival.
        self.docking_starts = reward_version in (6, 7)
        self.opposing_crossings = reward_version >= 9
        self._plan_path = []
        self._plan_history = ObservationHistory()
        self._steps_since_plan = 0
        self._predictive_planner = RadialPredictivePlanner(scan_offset_x=SCAN_OFFSET_X) if self.predictive_ft else None

    def restore_stream(self, state):
        self.stream.bit_generator.state = state

    def _apply_plan_goal(self, obs, *, reset_history=False):
        if not self.global_planner:
            return obs
        pose = self.env.get_robot_pose()
        goal = self.env.get_goal_pose()
        if self.predictive_ft:
            if reset_history:
                self._predictive_planner.reset()
            if reset_history or not self._plan_path or self._steps_since_plan >= 5:
                new_p = self._predictive_planner.plan(
                    self.env._known_map, pose, goal[:2], self.env._last_scan, self.env._elapsed_s
                )
                if new_p:
                    self._plan_path = new_p
                self._steps_since_plan = 0
        else:
            if (reset_history or not self._plan_path
                    or (self._steps_since_plan >= 20 and min_distance_to_path(self._plan_path, pose[:2]) > 1.2)):
                self._plan_path = compute_astar_plan(self.env._known_map, pose[:2], goal[:2])
                self._steps_since_plan = 0
        wp = plan_lookahead_pose(self._plan_path, pose, goal, lookahead=PLAN_LOOKAHEAD_M)
        rx, ry, ryaw = pose
        dx, dy = wp[0] - rx, wp[1] - ry
        c, s = math.cos(ryaw), math.sin(ryaw)
        gx_rel = c * dx + s * dy
        gy_rel = -s * dx + c * dy
        yaw_err = wrap_angle(wp[2] - ryaw)

        if reset_history:
            self._plan_history.reset()
        vec_obs = obs["vector"] if isinstance(obs, dict) else obs
        latest = vec_obs[-1].copy()
        latest[74:78] = [gx_rel, gy_rel, math.sin(yaw_err), math.cos(yaw_err)]
        stacked = self._plan_history.push(latest)
        if isinstance(obs, dict):
            return {"vector": stacked, "map": obs["map"]}
        return stacked

    def reset(self, *, seed=None, options=None):
        record = (options or {}).get("case")  # a ready-made case() tuple
        difficulty = layout_seed = None
        if record is None and self.fixed is None and self.attacks and self.stream.random() < self.attack_fraction:
            from uc2_learning.rl.attack import stored_case  # attack imports this module

            found = stored_case(self.attacks, self.stream)
            if found:
                attack, record = found
                difficulty, layout_seed = "attack_" + record[0], attack["seed"]
        if record is None:
            split, family, layout_seed = self.fixed or ("train", None, int(self.stream.integers(2**32)))
            record = case(
                split, layout_seed, family, docking_starts=self.docking_starts,
                opposing_crossings=self.opposing_crossings,
                include_warehouse=self.global_planner,
                predictive_ft=self.predictive_ft)
        self.family, scene_seed, self.layout, motor, noise = record
        self.family = difficulty or self.family
        self.env.motor_response = motor
        self.env.scan_noise = noise
        self.start_distance = math.dist(self.layout["start"][:2], self.layout["goal"][:2])
        self._plan_path = []
        self._steps_since_plan = 0
        obs, info = self.env.reset(seed=scene_seed, options={"layout": self.layout})
        obs = self._apply_plan_goal(obs, reset_history=True)
        return obs, dict(info, difficulty=self.family, layout_seed=layout_seed)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps_since_plan += 1
        if self.predictive_ft and self.env._v < -0.01 and info.get("clearance", 0.0) > 0.55:
            # Discourage open-space reverse-creeping (still free inside tight dead-end bays)
            reward -= 0.12
        obs = self._apply_plan_goal(obs, reset_history=False)
        return obs, reward, terminated, truncated, dict(info, difficulty=self.family, case_level=None,
                                                       start_distance_m=self.start_distance)
