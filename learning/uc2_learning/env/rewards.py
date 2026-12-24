"""Arrival rule, independent reward components, and stall/loop diagnostics (Step 12)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from uc2_learning.env.geometry import DT_DECISION, STALL_SPEED


class ArrivalChecker:
    """Require position, heading, and low speed to hold for settle_steps consecutive ticks."""

    def __init__(self, pos_tol=0.25, yaw_tol=0.25, v_tol=0.02, w_tol=0.02, settle_steps=3):
        self.pos_tol = float(pos_tol)
        self.yaw_tol = float(yaw_tol)
        self.v_tol = float(v_tol)
        self.w_tol = float(w_tol)
        self.settle_steps = int(settle_steps)
        self.consecutive = 0

    def reset(self):
        self.consecutive = 0

    def update(self, pos_err, yaw_err, v_meas, w_meas):
        within = (
            float(pos_err) <= self.pos_tol
            and abs(float(yaw_err)) <= self.yaw_tol
            and abs(float(v_meas)) <= self.v_tol
            and abs(float(w_meas)) <= self.w_tol
        )
        if within:
            self.consecutive += 1
        else:
            self.consecutive = 0
        return self.consecutive >= self.settle_steps, self.consecutive


@dataclass
class RewardConfig:
    arrival: float = 100.0
    contact: float = -100.0
    progress_per_m: float = 10.0
    alignment_per_rad: float = 2.0
    time_per_s: float = -0.1
    clearance_margin_m: float = 0.20
    clearance_per_s: float = -0.5
    stall_per_s: float = -1.0
    action_change: float = -0.05
    guard_per_s: float = -0.2
    pos_tol_m: float = 0.25
    stall_window_s: float = 1.0
    stall_progress_min_m: float = 0.02
    deliberate_turn_w_min: float = 0.10
    alignment_radius_m: float = 0.0
    stall_turn_budget_rad: float = 0.0
    stall_near_wall_scale: float = 1.0
    approach_weight: float = 0.0
    braking_weight: float = 0.0
    near_progress_per_m: float = 0.0
    turn_bias: float = 0.0


class RewardCalculator:
    """Compute and log all Step 12 reward terms independently."""

    def __init__(self, config=None, dt_decision=DT_DECISION):
        self.cfg = config if config is not None else RewardConfig()
        self.dt = float(dt_decision)
        self._arrived_awarded = False
        self._prev_action = (0.0, 0.0)
        self._pos_history = deque()
        self._reset_motion((0.0, 0.0))
        self._visited_cells = set()
        self.repeated_visits = 0
        self.cumulative_rotation_rad = 0.0

    def reset(self, start_xy):
        self._arrived_awarded = False
        self._prev_action = (0.0, 0.0)
        self._pos_history.clear()
        self._pos_history.append((0.0, float(start_xy[0]), float(start_xy[1])))
        self._reset_motion(start_xy)
        self._visited_cells.clear()
        self.repeated_visits = 0
        self.cumulative_rotation_rad = 0.0

    def _reset_motion(self, xy):
        self._motion_anchor = (float(xy[0]), float(xy[1]))
        self._turn_travel = 0.0
        self._turn_since_credit = 0.0
        self._no_progress_s = 0.0

    def _measured_stall(self, curr_xy, yaw_delta, traffic_wait, settling):
        """Credit measured displacement and a bounded amount of turning in place."""
        c = self.cfg
        moved = math.hypot(curr_xy[0] - self._motion_anchor[0],
                           curr_xy[1] - self._motion_anchor[1]) >= c.stall_progress_min_m
        if moved or traffic_wait or settling:
            self._reset_motion(curr_xy)
            return False

        self._turn_travel += abs(yaw_delta)
        self._turn_since_credit += yaw_delta
        turn_credit = (
            self._turn_travel <= c.stall_turn_budget_rad
            and abs(self._turn_since_credit) >= c.deliberate_turn_w_min * c.stall_window_s
        )
        if turn_credit:
            self._no_progress_s = 0.0
            self._turn_since_credit = 0.0
        else:
            self._no_progress_s += self.dt
        return self._no_progress_s >= c.stall_window_s - 1e-6

    def _legacy_stall(self, elapsed_s, curr_xy, curr_pos_err, curr_geodesic,
                      v_meas, w_meas, w_req, traffic_wait):
        c = self.cfg
        self._pos_history.append((float(elapsed_s), float(curr_xy[0]), float(curr_xy[1])))
        while len(self._pos_history) > 1 and (elapsed_s - self._pos_history[0][0]) > c.stall_window_s + 1e-9:
            self._pos_history.popleft()
        window_disp = math.hypot(
            curr_xy[0] - self._pos_history[0][1], curr_xy[1] - self._pos_history[0][2]
        )
        window_covered = (elapsed_s - self._pos_history[0][0]) >= (c.stall_window_s - 1e-6)
        lacking_progress = abs(float(v_meas)) < STALL_SPEED and (
            not window_covered or window_disp < c.stall_progress_min_m
        )
        exempt = (
            bool(traffic_wait)
            or curr_pos_err <= c.pos_tol_m
            or abs(float(w_meas)) >= c.deliberate_turn_w_min
            or abs(float(w_req)) >= c.deliberate_turn_w_min
            or not math.isfinite(curr_geodesic)
        )
        self._no_progress_s = self._no_progress_s + self.dt if lacking_progress and not exempt else 0.0
        return self._no_progress_s >= c.stall_window_s - 1e-6

    def step(
        self,
        elapsed_s,
        curr_xy,
        prev_geodesic,
        curr_geodesic,
        prev_pos_err,
        curr_pos_err,
        prev_yaw_err,
        curr_yaw_err,
        curr_action,
        min_clearance,
        v_meas,
        w_meas,
        w_req,
        traffic_wait,
        guard_intervened,
        contact,
        arrived,
        cell_xy=None,
        yaw_delta=0.0,
        settling=False,
        bearing_cosines=(0.0, 0.0),
        prev_velocity=(0.0, 0.0),
    ):
        """Calculate total reward and individual term dict."""
        c = self.cfg
        dt = self.dt

        if cell_xy is not None:
            if cell_xy in self._visited_cells:
                self.repeated_visits += 1
            self._visited_cells.add(cell_xy)
        self.cumulative_rotation_rad += abs(float(yaw_delta))

        # 1. Contact (takes priority over arrival on simultaneous events)
        r_contact = c.contact if contact else 0.0

        # 2. Arrival (awarded once, never on simultaneous contact)
        if arrived and not contact and not self._arrived_awarded:
            r_arrival = c.arrival
            self._arrived_awarded = True
        else:
            r_arrival = 0.0

        # 3. Distance progress (skip if either distance is undefined)
        finite_distance = math.isfinite(prev_geodesic) and math.isfinite(curr_geodesic)
        if c.near_progress_per_m and finite_distance:
            # Leave a small margin inside arrival tolerance, then stop
            # rewarding translation so the policy can settle at that pose.
            target = .88 * c.pos_tol_m
            before = max(target, prev_pos_err)
            after = max(target, curr_pos_err)
            r_progress = (c.progress_per_m * (before - after)
                          + c.near_progress_per_m * (min(before, 1.2) - min(after, 1.2)))
        elif finite_distance:
            r_progress = c.progress_per_m * (float(prev_geodesic) - float(curr_geodesic))
        else:
            r_progress = 0.0

        # 4. Final alignment inside position tolerance
        if c.approach_weight and c.alignment_radius_m > c.pos_tol_m:
            width = c.alignment_radius_m - c.pos_tol_m
            prev_weight = min(1.0, max(0.0, (c.alignment_radius_m - prev_pos_err) / width))
            curr_weight = min(1.0, max(0.0, (c.alignment_radius_m - curr_pos_err) / width))
            r_alignment = c.alignment_per_rad * (
                prev_weight * abs(prev_yaw_err) - curr_weight * abs(curr_yaw_err)
            )
        elif c.alignment_radius_m > 0:
            prev_weight = max(0.0, 1.0 - prev_pos_err / c.alignment_radius_m)
            curr_weight = max(0.0, 1.0 - curr_pos_err / c.alignment_radius_m)
            r_alignment = c.alignment_per_rad * (
                curr_weight * (math.pi - abs(curr_yaw_err))
                - prev_weight * (math.pi - abs(prev_yaw_err))
            )
        elif curr_pos_err <= c.pos_tol_m:
            r_alignment = c.alignment_per_rad * (abs(float(prev_yaw_err)) - abs(float(curr_yaw_err)))
        else:
            r_alignment = 0.0

        # Deltas give credit for useful rotation and braking, with no recurring
        # bonus for holding a pose or for cycling through the same states.
        if c.approach_weight or c.braking_weight:
            def approach(distance, cosine):
                weight = min(1.0, max(0.0, (distance - .35) / .55))
                alignment = (1.0 - c.turn_bias) * abs(cosine) + c.turn_bias * cosine
                return -c.approach_weight * weight * (1.0 - alignment)

            def braking(distance, heading, v, w):
                pose_weight = max(0.0, 1.0 - distance / .60) * max(0.0, 1.0 - abs(heading) / .8)
                speed = min(1.0, math.hypot(v / .25, w / .55))
                return -c.braking_weight * pose_weight * speed

            r_approach = approach(curr_pos_err, bearing_cosines[1]) - approach(prev_pos_err, bearing_cosines[0])
            r_braking = (braking(curr_pos_err, curr_yaw_err, v_meas, w_meas)
                         - braking(prev_pos_err, prev_yaw_err, *prev_velocity))

        # 5. Elapsed time
        r_time = c.time_per_s * dt

        # 6. Body clearance penalty below margin
        if min_clearance < c.clearance_margin_m:
            frac_lost = (c.clearance_margin_m - max(0.0, float(min_clearance))) / c.clearance_margin_m
            r_clearance = c.clearance_per_s * dt * frac_lost
        else:
            r_clearance = 0.0

        # 7. Sustained lack of motion, with credit for recovery turns and traffic waits.
        if c.stall_turn_budget_rad > 0.0:
            stalled = self._measured_stall(curr_xy, yaw_delta, traffic_wait, settling)
            clearance_fraction = min(1.0, max(0.0, min_clearance) / c.clearance_margin_m)
            stall_scale = c.stall_near_wall_scale + (1.0 - c.stall_near_wall_scale) * clearance_fraction
        else:
            stalled = self._legacy_stall(elapsed_s, curr_xy, curr_pos_err, curr_geodesic,
                                         v_meas, w_meas, w_req, traffic_wait)
            stall_scale = 1.0
        r_stall = c.stall_per_s * dt * stall_scale if stalled else 0.0

        # 8. Abrupt command change
        act_diff = abs(float(curr_action[0]) - self._prev_action[0]) + abs(
            float(curr_action[1]) - self._prev_action[1]
        )
        r_action_change = c.action_change * act_diff
        self._prev_action = (float(curr_action[0]), float(curr_action[1]))

        # 9. Guard intervention
        r_guard = c.guard_per_s * dt if guard_intervened else 0.0

        components = {
            "arrival": float(r_arrival),
            "contact": float(r_contact),
            "progress": float(r_progress),
            "alignment": float(r_alignment),
            "time": float(r_time),
            "clearance": float(r_clearance),
            "stall": float(r_stall),
            "action_change": float(r_action_change),
            "guard": float(r_guard),
        }
        if c.approach_weight or c.braking_weight:
            components.update(approach=float(r_approach), braking=float(r_braking))
        total = float(sum(components.values()))
        return total, components, bool(stalled)
