"""Headless Gymnasium warehouse navigation environment (Steps 8–12)."""

from __future__ import annotations

import math
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from uc2_learning.env.control import apply_guard, safe_scale_action
from uc2_learning.limits import VELOCITY_LIMITS
from uc2_learning.env.geometry import (
    DT_DECISION,
    DT_PHYSICS,
    NOISE,
    PHYSICS_TICKS,
    RADIUS,
    SCAN_RANGE_MAX,
    SCAN_RANGE_MIN,
    SCAN_RAYS,
    body_clearance,
    box_points,
    cast_scan,
    inverse_pose,
    mover_velocities_at,
    movers_at,
    track_to_frame,
    traffic_blocking,
)
from uc2_learning.env.maps import GoalSampler, OccupancyMap, VisitMap
from uc2_learning.env.observations import (
    DEFAULT_MAP_EXTENT_M,
    FRAME_STACK,
    MAP_CHANNELS,
    MAP_SIZE,
    VECTOR_DIM,
    ObservationHistory,
    encode_ego_map_4x64x64,
    encode_frame_128,
    wrap_angle,
)
from uc2_learning.env.physics import SyntheticTracker, step_unicycle
from uc2_learning.env.rewards import ArrivalChecker, RewardCalculator, RewardConfig
from uc2_learning.env.traffic import SCENES, Traffic, scene_bounds


class WarehouseEnv(gym.Env):
    """Headless 10 Hz warehouse navigation Gymnasium environment (render_mode=None)."""

    metadata = {"render_modes": [None]}

    def __init__(
        self,
        scene="empty_aisle",
        obs_mode="full",
        map_mode="known",
        goal_mode="fixed",
        time_limit=None,
        map_extent_m=DEFAULT_MAP_EXTENT_M,
        map_resolution=0.1,
        guard_enabled=True,
        traffic_carts=None,
        scan_noise=NOISE,
        track_vel_noise=0.0,
        deadband=0.0,
        reward_config=None,
        render_mode=None,
        traffic_split=None,
        motor_response=None,
        scan_offset_x=0.0,
        velocity_limits=None,
        progress_metric="geodesic",
        scan_only=False,
        smooth_progress=False,
        position_only_arrival=False,
    ):
        super().__init__()
        if render_mode is not None:
            raise ValueError(f"WarehouseEnv is headless-only (render_mode=None), got {render_mode!r}")
        if obs_mode not in ("full", "vector"):
            raise ValueError(f"obs_mode must be 'full' or 'vector', got {obs_mode!r}")
        if map_mode not in ("known", "scan_built"):
            raise ValueError(f"map_mode must be 'known' or 'scan_built', got {map_mode!r}")
        if scene not in SCENES:
            raise ValueError(f"Unknown scene {scene!r}; available: {sorted(SCENES.keys())}")

        self.render_mode = None
        self.default_scene = scene
        self.obs_mode = obs_mode
        self.map_mode = map_mode
        self.goal_mode = goal_mode
        self.default_time_limit = time_limit
        self.map_extent_m = float(map_extent_m)
        self.map_resolution = float(map_resolution)
        self.guard_enabled = bool(guard_enabled)
        if progress_metric not in ("geodesic", "euclidean"):
            raise ValueError("Unknown progress metric")
        self.progress_metric = progress_metric
        self.scan_only = bool(scan_only)
        self.smooth_progress = smooth_progress
        self.position_only_arrival = position_only_arrival
        self.default_traffic_carts = traffic_carts
        self.motor_response = dict(motor_response or {})
        for key, val in self.motor_response.items():
            if key not in {"lag", "angular_lag", "linear_gain", "angular_gain"} or not math.isfinite(val) or val <= 0:
                raise ValueError(f"Invalid motor response {key}={val}")
        self.traffic_split = traffic_split
        self._traffic_bounds = None
        if traffic_split is not None:
            from uc2_learning.data.splits import load_split_config
            partitions = load_split_config()["traffic_seed_partitions"]
            if traffic_split not in partitions:
                raise ValueError(f"Unknown traffic split {traffic_split!r}")
            bounds = partitions[traffic_split]
            self._traffic_bounds = (bounds["start"], bounds["end"])
        self.scan_offset_x = float(scan_offset_x)
        self.scan_noise = float(scan_noise)
        self.track_vel_noise = float(track_vel_noise)
        self.deadband = float(deadband)
        self.velocity_limits = dict(VELOCITY_LIMITS if velocity_limits is None else velocity_limits)
        if self.velocity_limits.keys() != VELOCITY_LIMITS.keys() or not all(
            math.isfinite(value) for value in self.velocity_limits.values()
        ):
            raise ValueError("Invalid velocity limits")
        if not (self.velocity_limits["max_vel_x"] > 0 and self.velocity_limits["min_vel_x"] <= 0
                and self.velocity_limits["max_vel_theta"] > 0):
            raise ValueError("Invalid velocity limit signs")

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        if self.obs_mode == "full":
            self.observation_space = spaces.Dict(
                {
                    "vector": spaces.Box(
                        low=-np.inf, high=np.inf, shape=(FRAME_STACK, VECTOR_DIM), dtype=np.float32
                    ),
                    "map": spaces.Box(
                        low=0, high=255, shape=(MAP_CHANNELS, MAP_SIZE, MAP_SIZE), dtype=np.uint8
                    ),
                }
            )
        else:
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(FRAME_STACK, VECTOR_DIM), dtype=np.float32
            )

        self._history = ObservationHistory(FRAME_STACK, VECTOR_DIM)
        self._tracker = SyntheticTracker(vel_noise=self.track_vel_noise)
        self._rewards = RewardCalculator(config=reward_config or RewardConfig())
        self._arrival = ArrivalChecker(pos_tol=self._rewards.cfg.pos_tol_m)

        self._scene_name = scene
        self._scene = SCENES[scene]
        self._static_boxes = []
        self._traffic = None
        self._movers = []
        self._mover_vels = []
        self._scan_rng = random.Random(0)
        self._goal_rng = random.Random(0)
        self._track_rng = random.Random(0)

        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._v = 0.0
        self._w = 0.0
        self._goal = (0.0, 0.0, 0.0)
        self._prev_guarded = (0.0, 0.0)
        self._elapsed_s = 0.0
        self._time_limit = 100.0
        self._step_count = 0

        self._known_map = None
        self._obs_map = None
        self._visit_map = None
        self._dist_field = None
        self._last_scan = np.full(SCAN_RAYS, np.inf, dtype=np.float64)
        self._last_tracks_odom = []

    def _movers_and_vels(self, elapsed_s):
        if self._traffic is not None:
            return self._movers, self._mover_vels
        return movers_at(self._scene, elapsed_s), mover_velocities_at(self._scene, elapsed_s)

    def _build_obs(self):
        vec = encode_frame_128(
            scan_ranges=self._last_scan,
            odom_vx=self._v,
            odom_wz=self._w,
            robot_pose_map=(self._x, self._y, self._yaw),
            goal_pose_map=self._goal,
            tracks_odom=() if self.scan_only else self._last_tracks_odom,
            robot_pose_odom=(self._x, self._y, self._yaw),
            prev_guarded_cmd=self._prev_guarded,
        )
        stacked = self._history.push(vec)
        if self.obs_mode == "vector":
            return stacked
        ego_map = encode_ego_map_4x64x64(
            occ_grid=self._obs_map.grid,
            occ_origin_xy=(self._obs_map.origin_x, self._obs_map.origin_y),
            occ_resolution=self._obs_map.resolution,
            visit_grid=self._visit_map.grid,
            robot_pose_map=(self._x, self._y, self._yaw),
            goal_xy_map=(self._goal[0], self._goal[1]),
            extent_m=self.map_extent_m,
            size=MAP_SIZE,
        )
        return {"vector": stacked, "map": ego_map}

    def _privileged_labels(self):
        return {
            "sim_robot_pose": {
                "x": float(self._x),
                "y": float(self._y),
                "yaw": float(self._yaw),
                "vx": float(self._v),
                "wz": float(self._w),
            },
            "actors": [
                {
                    "actor_id": f"mover_{idx}",
                    "x": float(b[0]),
                    "y": float(b[1]),
                    "hx": float(b[2]),
                    "hy": float(b[3]),
                    "vx": float(v[0]),
                    "vy": float(v[1]),
                }
                for idx, (b, v) in enumerate(zip(self._movers, self._mover_vels))
            ],
        }

    def get_observable_map(self):
        """Return a copy of the current observable OccupancyMap (without privileged state)."""
        return self._obs_map.copy()

    def get_robot_pose(self):
        """Return current (x, y, yaw) pose."""
        return (self._x, self._y, self._yaw)

    def get_goal_pose(self):
        """Return current (gx, gy, gyaw) goal pose."""
        return self._goal

    def get_tracks_base(self):
        """Return current tracked obstacles in base_link frame."""
        to_base = inverse_pose(self._x, self._y, self._yaw)
        return [track_to_frame(tr, *to_base) for _tid, tr in self._last_tracks_odom]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        opts = dict(options or {})
        # Gymnasium seeds once. Auto-resets must advance the same reproducible stream.
        base_seed = int(self.np_random.integers(2**32)) if seed is None else int(seed)
        traffic_seed = int(opts.get("traffic_seed", base_seed))
        if self._traffic_bounds is not None:
            low, high = self._traffic_bounds
            if "traffic_seed" not in opts:
                traffic_seed = int(self.np_random.integers(low, high + 1))
            if not low <= traffic_seed <= high:
                raise ValueError(f"Traffic seed {traffic_seed} outside {self.traffic_split} split")
        scan_seed = int(opts.get("scan_seed", base_seed + 100003))
        goal_seed = int(opts.get("goal_seed", base_seed + 200003))
        track_seed = int(opts.get("track_seed", base_seed + 300007))

        self._scan_rng = random.Random(scan_seed)
        self._goal_rng = random.Random(goal_seed)
        self._track_rng = random.Random(track_seed)

        self._scene_name = str(opts.get("scene", self.default_scene))
        if self._scene_name not in SCENES:
            raise ValueError(f"Unknown scene {self._scene_name!r}")
        self._scene = opts.get("layout", SCENES[self._scene_name])
        self._static_boxes = list(self._scene.get("boxes", []))

        limit = opts.get("time_limit", self.default_time_limit)
        self._time_limit = float(self._scene.get("limit", 100.0) if limit is None else limit)

        traffic_cfg = self._scene.get("traffic")
        if traffic_cfg is not None:
            t_kwargs = dict(traffic_cfg)
            carts_override = opts.get("traffic_carts", self.default_traffic_carts)
            if carts_override is not None:
                t_kwargs["carts"] = int(carts_override)
            self._traffic = Traffic(traffic_seed, **t_kwargs)
            self._movers = self._traffic.boxes()
            self._mover_vels = self._traffic.velocities()
        else:
            self._traffic = None
            self._movers = movers_at(self._scene, 0.0)
            self._mover_vels = mover_velocities_at(self._scene, 0.0)

        bounds = scene_bounds(self._scene, pad=4.0)
        self._known_map = OccupancyMap.from_boxes(
            self._static_boxes, bounds=bounds, resolution=self.map_resolution
        )
        map_mode = str(opts.get("map_mode", self.map_mode))
        if map_mode not in ("known", "scan_built"):
            raise ValueError(f"Unknown episode map_mode {map_mode!r}")
        if self.scan_only and map_mode != "scan_built":
            raise ValueError("Scan-only observations require a scan-built map")
        self._episode_map_mode = map_mode
        if map_mode == "known":
            self._obs_map = self._known_map.copy()
        else:
            self._obs_map = OccupancyMap.from_bounds(
                bounds=bounds, resolution=self.map_resolution, initial_value=-1
            )
        self._visit_map = VisitMap.matching(self._known_map)

        goal_mode = str(opts.get("goal_mode", self.goal_mode))
        start_pose, goal_pose = GoalSampler.sample(
            goal_mode, self._scene, occ_map=self._known_map, rng=self._goal_rng,
            movers=self._movers, extent_m=self.map_extent_m,
        )
        if "start_pose" in opts:
            start_pose = tuple(float(v) for v in opts["start_pose"])
        if "goal_pose" in opts:
            goal_pose = tuple(float(v) for v in opts["goal_pose"])

        self._x, self._y, self._yaw = start_pose
        if self.scan_only:
            from uc2_learning.env.scratch_inputs import new_scan_map
            self._obs_map, self._visit_map = new_scan_map(start_pose)
        self._goal = goal_pose
        self._remaining_goals = list(opts.get("remaining_goals", ()))
        self._v = 0.0
        self._w = 0.0
        self._prev_guarded = (0.0, 0.0)
        self._elapsed_s = 0.0
        self._step_count = 0

        self._history.reset()
        self._tracker.reset()
        self._arrival.reset()
        self._rewards.reset((self._x, self._y))
        self._update_distance_field()
        self._visit_map.mark(self._x, self._y)

        self._sense()

        obs = self._build_obs()
        info = {
            "scene": self._scene_name,
            "goal_pose": self._goal,
            "start_pose": start_pose,
            "episode_seed": base_seed,
            "traffic_seed": traffic_seed,
            "scan_seed": scan_seed,
            "goal_seed": goal_seed,
            "track_seed": track_seed,
            "privileged_labels": self._privileged_labels(),
        }
        return obs, info

    def _sense(self):
        sx = self._x + self.scan_offset_x * math.cos(self._yaw)
        sy = self._y + self.scan_offset_x * math.sin(self._yaw)
        all_boxes = self._static_boxes + self._movers
        self._last_scan = cast_scan(
            sx,
            sy,
            self._yaw,
            all_boxes,
            rng=self._scan_rng,
            noise=self.scan_noise,
            n_rays=SCAN_RAYS,
            range_min=SCAN_RANGE_MIN,
            range_max=SCAN_RANGE_MAX,
        )
        if self._episode_map_mode == "scan_built" and (not self.scan_only or self.obs_mode == "full"):
            self._obs_map.update_from_scan(sx, sy, self._yaw, self._last_scan)

        self._last_tracks_odom = [] if self.scan_only else self._tracker.update(
            sx,
            sy,
            self._yaw,
            self._last_scan,
            self._movers,
            self._mover_vels,
            rng=self._track_rng,
        )

    def _update_distance_field(self):
        if self.smooth_progress:
            # A smaller footprint here keeps tight bays navigable in the
            # scalar reward. The simulator still checks the true chassis.
            self._dist_field = (self._known_map.compute_distance_field(self._goal[:2], .15)
                                if self._static_boxes else None)
            return
        if self.progress_metric == "geodesic":
            self._dist_field = self._known_map.compute_distance_field(self._goal[:2], RADIUS)

    def _progress_distance(self, x, y, euclidean):
        if self._dist_field is None:
            return euclidean
        if self.smooth_progress:
            return self._known_map.sample_distance_smooth(self._dist_field, x, y)
        return self._known_map.sample_distance(self._dist_field, x, y)

    def _bearing_cosine(self, x, y, yaw, distance):
        return ((self._goal[0] - x) * math.cos(yaw)
                + (self._goal[1] - y) * math.sin(yaw)) / max(distance, 1e-9)

    def step(self, action):
        prev_x, prev_y, prev_yaw = self._x, self._y, self._yaw
        prev_velocity = (self._v, self._w)
        prev_pos_err = math.hypot(self._goal[0] - prev_x, self._goal[1] - prev_y)
        prev_yaw_err = wrap_angle(self._goal[2] - prev_yaw)
        prev_geo = self._progress_distance(prev_x, prev_y, prev_pos_err)

        v_req, w_req, clipped_act, valid_act, act_err = safe_scale_action(
            action, deadband=self.deadband, **self.velocity_limits
        )

        if self.guard_enabled and valid_act:
            to_base = inverse_pose(self._x, self._y, self._yaw)
            moving_base = [
                track_to_frame(tr, *to_base)
                for _tid, tr in self._last_tracks_odom
                if math.hypot(tr.vx, tr.vy) >= 0.15 and tr.score >= 0.3
            ]
            v_cmd, w_cmd, guard_intervened, guard_reason = apply_guard(
                v_req,
                w_req,
                self._last_scan,
                moving_tracks_base=moving_base,
                radius=RADIUS,
                scan_offset_x=self.scan_offset_x,
            )
        else:
            v_cmd, w_cmd = v_req, w_req
            guard_intervened = False
            guard_reason = "" if valid_act else act_err

        min_clear = 99.0
        min_mover_clear = 99.0
        contact = False

        for tick in range(1, PHYSICS_TICKS + 1):
            self._x, self._y, self._yaw, self._v, self._w = step_unicycle(
                self._x,
                self._y,
                self._yaw,
                self._v,
                self._w,
                v_cmd,
                w_cmd,
                dt=DT_PHYSICS,
                **self.motor_response,
            )
            # Scripted movers follow continuous paths. Seeded carts, like the ROS
            # runner, make one stochastic update at the end of each 10 Hz interval.
            if self._traffic is None:
                tick_time = round(self._elapsed_s + tick * DT_PHYSICS, 6)
                self._movers = movers_at(self._scene, tick_time)
            elif tick == PHYSICS_TICKS:
                self._traffic.step(DT_DECISION, (self._x, self._y), RADIUS)
                self._movers = self._traffic.boxes()
            sc = body_clearance(self._x, self._y, self._yaw, self._static_boxes)
            mc = body_clearance(self._x, self._y, self._yaw, self._movers)
            c = min(sc, mc)
            min_clear = min(min_clear, c)
            min_mover_clear = min(min_mover_clear, mc)
            if c <= 0.0:
                contact = True

        self._elapsed_s = round(self._elapsed_s + DT_DECISION, 6)
        self._step_count += 1

        self._mover_vels = (self._traffic.velocities() if self._traffic is not None
                            else mover_velocities_at(self._scene, self._elapsed_s))

        self._visit_map.mark(self._x, self._y)
        self._sense()
        self._prev_guarded = (float(v_cmd), float(w_cmd))

        curr_pos_err = math.hypot(self._goal[0] - self._x, self._goal[1] - self._y)
        curr_yaw_err = wrap_angle(self._goal[2] - self._yaw)
        curr_geo = self._progress_distance(self._x, self._y, curr_pos_err)

        waiting = traffic_blocking(
            self._x, self._y, self._yaw, [box_points(b) for b in self._movers]
        )
        if self.position_only_arrival:
            arrived, settle_count = curr_pos_err <= self._arrival.pos_tol, 0
        else:
            arrived, settle_count = self._arrival.update(curr_pos_err, curr_yaw_err, self._v, self._w)
        # Contact always takes priority over arrival on simultaneous events
        if contact:
            arrived = False

        cell_xy = self._known_map.world_to_cell(self._x, self._y)
        yaw_delta = wrap_angle(self._yaw - prev_yaw)
        bearings = (0.0, 0.0)
        if self._rewards.cfg.approach_weight:
            bearings = (self._bearing_cosine(prev_x, prev_y, prev_yaw, prev_pos_err),
                        self._bearing_cosine(self._x, self._y, self._yaw, curr_pos_err))
        reward, reward_components, stalled = self._rewards.step(
            elapsed_s=self._elapsed_s,
            curr_xy=(self._x, self._y),
            prev_geodesic=prev_geo,
            curr_geodesic=curr_geo,
            prev_pos_err=prev_pos_err,
            curr_pos_err=curr_pos_err,
            prev_yaw_err=prev_yaw_err,
            curr_yaw_err=curr_yaw_err,
            curr_action=clipped_act,
            min_clearance=min_clear,
            v_meas=self._v,
            w_meas=self._w,
            w_req=w_req,
            traffic_wait=waiting,
            guard_intervened=guard_intervened,
            contact=contact,
            arrived=arrived,
            cell_xy=cell_xy,
            yaw_delta=yaw_delta,
            settling=settle_count > 0,
            bearing_cosines=bearings,
            prev_velocity=prev_velocity,
        )

        leg_complete = bool(arrived and self._remaining_goals)
        if leg_complete:
            # Continue the same physical episode through pickup, dropoff and home.
            self._goal = self._remaining_goals.pop(0)
            self._arrival.reset()
            self._rewards.reset((self._x, self._y))
            self._update_distance_field()
            self._history.reset()
            arrived = False
        terminated = bool(contact or arrived)
        truncated = bool((not terminated) and (self._elapsed_s >= self._time_limit - 1e-9))

        if contact:
            terminal_reason = "contact"
        elif arrived:
            terminal_reason = "goal_reached"
        elif truncated:
            terminal_reason = "time_limit"
        else:
            terminal_reason = "in_progress"

        obs = self._build_obs()
        info = {
            "elapsed_s": self._elapsed_s,
            "step_count": self._step_count,
            "command": {
                "raw_action": [float(action[0]), float(action[1])] if valid_act else None,
                "clipped_action": clipped_act.tolist(),
                "action_valid": valid_act,
                "scaled_request": (v_req, w_req),
                "guarded_cmd": (v_cmd, w_cmd),
                "measured_velocity": (self._v, self._w),
                "guard_intervened": guard_intervened,
                "guard_reason": guard_reason,
            },
            "reward_components": reward_components,
            "clearance": float(min_clear),
            "mover_clearance": float(min_mover_clear),
            "contact": bool(contact),
            "arrived": bool(arrived),
            "leg_complete": leg_complete,
            "settle_count": int(settle_count),
            "pos_error": float(curr_pos_err),
            "yaw_error": float(curr_yaw_err),
            "traffic_wait": bool(waiting),
            "stall": bool(stalled),
            "repeated_visits": self._rewards.repeated_visits,
            "cumulative_rotation_rad": self._rewards.cumulative_rotation_rad,
            "terminal_reason": terminal_reason,
            "TimeLimit.truncated": bool(truncated),
            "privileged_labels": self._privileged_labels(),
        }
        return obs, float(reward), terminated, truncated, info
