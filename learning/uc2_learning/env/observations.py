"""Shared versioned observation vector (128-D) and ego map (4x64x64) encoder (Step 11).

Pure Python + NumPy (no ROS, Torch, or Gymnasium) so Python simulator, local ROS recorder,
and ROS inference node share the exact same encoding math.
"""

from __future__ import annotations

import math

import numpy as np

from uc2_learning.env.geometry import (
    SCAN_RANGE_MAX,
    SCAN_RANGE_MIN,
    Track,
    inverse_pose,
    track_to_frame,
)

OBSERVATION_SCHEMA_VERSION = "2.0"
VECTOR_DIM = 128
FRAME_STACK = 4
MAP_CHANNELS = 4
MAP_SIZE = 64
DEFAULT_MAP_EXTENT_M = 40.0
MAX_ACTORS = 6
ACTOR_STRIDE = 8


def wrap_angle(angle):
    """Wrap angle in radians to [-pi, pi)."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def encode_lidar_72(
    ranges,
    angle_min=0.0,
    angle_increment=math.radians(1),
    range_min=SCAN_RANGE_MIN,
    range_max=SCAN_RANGE_MAX,
    clip_range=6.0,
):
    """Encode a 2D LaserScan into 72 x 5-degree sectors normalized by clip_range."""
    r = np.asarray(ranges, dtype=np.float64)
    if r.ndim != 1 or len(r) == 0:
        raise ValueError("Scan ranges must be a non-empty 1D sequence")
    if np.any(np.isneginf(r)):
        raise ValueError("Scan contains negative infinity")
    if np.sum(np.isnan(r)) > 0.5 * len(r):
        raise ValueError("Scan has too many NaN values")

    is_pos_inf = np.isposinf(r)
    is_valid_hit = np.isfinite(r) & (r >= float(range_min)) & (r <= float(range_max))
    usable = is_pos_inf | is_valid_hit
    if not np.any(usable):
        raise ValueError("Scan contains no usable beams (all invalid or out of range)")

    vals = np.where(is_pos_inf, float(clip_range), np.clip(r, 0.0, float(clip_range)))
    angles_deg = (np.rad2deg(float(angle_min) + float(angle_increment) * np.arange(len(r))) + 2.5) % 360.0
    sectors_idx = (angles_deg // 5.0).astype(np.int64) % 72

    out = np.full(72, float(clip_range), dtype=np.float64)
    for k in np.flatnonzero(usable):
        s_idx = int(sectors_idx[k])
        if vals[k] < out[s_idx]:
            out[s_idx] = vals[k]

    return (out / float(clip_range)).astype(np.float32)


def _coerce_track(item):
    """Accept (id, Track) tuple, Track, or dict and return (str_id, Track)."""
    if isinstance(item, tuple) and len(item) == 2:
        tid, tr = item
        return str(tid), tr if isinstance(tr, Track) else _coerce_track(tr)[1]
    if isinstance(item, dict):
        tid = str(item.get("id", item.get("track_id", "0")))
        tr = Track(
            float(item["x"]),
            float(item["y"]),
            float(item.get("yaw", 0.0)),
            float(item.get("length", 0.5)),
            float(item.get("width", 0.5)),
            float(item.get("vx", 0.0)),
            float(item.get("vy", 0.0)),
            str(item.get("label", "obstacle")),
            float(item.get("score", 1.0)),
        )
        return tid, tr
    if isinstance(item, Track):
        return "0", item
    raise TypeError(f"Unsupported track representation: {type(item)!r}")


def encode_frame_128(
    scan_ranges,
    odom_vx,
    odom_wz,
    robot_pose_map,
    goal_pose_map,
    tracks_odom=(),
    robot_pose_odom=None,
    prev_guarded_cmd=(0.0, 0.0),
    angle_min=0.0,
    angle_increment=math.radians(1),
    range_min=SCAN_RANGE_MIN,
    range_max=SCAN_RANGE_MAX,
    clip_range=6.0,
):
    """Build one finite float32[128] observation vector matching Step 11 schema."""
    if robot_pose_map is None or goal_pose_map is None:
        raise ValueError("robot_pose_map and goal_pose_map are required")
    if len(robot_pose_map) < 3 or len(goal_pose_map) < 3:
        raise ValueError("robot_pose_map and goal_pose_map must each have (x, y, yaw)")
    if not (math.isfinite(odom_vx) and math.isfinite(odom_wz)):
        raise ValueError("Non-finite odom velocity")

    lidar_72 = encode_lidar_72(
        scan_ranges,
        angle_min=angle_min,
        angle_increment=angle_increment,
        range_min=range_min,
        range_max=range_max,
        clip_range=clip_range,
    )

    rx_m, ry_m, ryaw_m = float(robot_pose_map[0]), float(robot_pose_map[1]), float(robot_pose_map[2])
    gx_m, gy_m, gyaw_m = float(goal_pose_map[0]), float(goal_pose_map[1]), float(goal_pose_map[2])
    if not all(math.isfinite(v) for v in (rx_m, ry_m, ryaw_m, gx_m, gy_m, gyaw_m)):
        raise ValueError("Non-finite robot or goal pose")

    dx = gx_m - rx_m
    dy = gy_m - ry_m
    cm, sm = math.cos(ryaw_m), math.sin(ryaw_m)
    gx_rel = cm * dx + sm * dy
    gy_rel = -sm * dx + cm * dy
    yaw_err = wrap_angle(gyaw_m - ryaw_m)
    goal_4 = np.array([gx_rel, gy_rel, math.sin(yaw_err), math.cos(yaw_err)], dtype=np.float32)

    actors_48 = np.zeros(MAX_ACTORS * ACTOR_STRIDE, dtype=np.float32)
    if tracks_odom:
        if robot_pose_odom is None:
            raise ValueError("robot_pose_odom is required when transforming odom-frame tracks")
        to_base = inverse_pose(
            float(robot_pose_odom[0]), float(robot_pose_odom[1]), float(robot_pose_odom[2])
        )
        base_tracks = []
        for item in tracks_odom:
            tid, tr = _coerce_track(item)
            tr_b = track_to_frame(tr, *to_base)
            dist = math.hypot(tr_b.x, tr_b.y)
            base_tracks.append((dist, tid, tr_b))
        base_tracks.sort(key=lambda entry: (entry[0], entry[1]))
        for slot_idx, (_dist, _tid, tr_b) in enumerate(base_tracks[:MAX_ACTORS]):
            off = slot_idx * ACTOR_STRIDE
            actors_48[off : off + ACTOR_STRIDE] = [
                float(tr_b.x),
                float(tr_b.y),
                float(tr_b.vx),
                float(tr_b.vy),
                float(tr_b.length),
                float(tr_b.width),
                float(tr_b.score),
                1.0,
            ]

    motion_2 = np.array([float(odom_vx), float(odom_wz)], dtype=np.float32)
    prev_2 = np.array([float(prev_guarded_cmd[0]), float(prev_guarded_cmd[1])], dtype=np.float32)

    vec = np.concatenate([lidar_72, motion_2, goal_4, actors_48, prev_2]).astype(np.float32)
    if vec.shape != (VECTOR_DIM,) or not np.all(np.isfinite(vec)):
        raise ValueError("Encoded observation vector is invalid or non-finite")
    return vec


def encode_ego_map_4x64x64(
    occ_grid,
    occ_origin_xy,
    occ_resolution,
    visit_grid,
    robot_pose_map,
    goal_xy_map,
    extent_m=DEFAULT_MAP_EXTENT_M,
    size=MAP_SIZE,
):
    """Build uint8[4, size, size] ego-centric map aligned with robot heading.

    Channels: [0]=occupancy (255), [1]=unknown (255), [2]=goal (255), [3]=recent visits (0..255).
    Pixel frame: robot centered at (size/2, size/2); +x forward -> smaller row; +y left -> smaller col.
    Uses conservative max-pooling over every fine grid cell so thin walls survive downsampling.
    """
    occ = np.asarray(occ_grid)
    h, w = occ.shape
    ox, oy = float(occ_origin_xy[0]), float(occ_origin_xy[1])
    res = float(occ_resolution)
    rx, ry, ryaw = float(robot_pose_map[0]), float(robot_pose_map[1]), float(robot_pose_map[2])

    pixel_m = float(extent_m) / float(size)
    half_ext = 0.5 * float(extent_m)
    out = np.zeros((MAP_CHANNELS, size, size), dtype=np.uint8)
    # Default unknown everywhere outside known free space until projected free/occupied overwrites
    out[1].fill(255)

    # Bounding sub-box in world grid indices within radius sqrt(2)*half_ext + res
    reach = math.sqrt(2.0) * half_ext + res
    ix0 = max(0, int(math.floor((rx - reach - ox) / res)))
    ix1 = min(w - 1, int(math.ceil((rx + reach - ox) / res)))
    iy0 = max(0, int(math.floor((ry - reach - oy) / res)))
    iy1 = min(h - 1, int(math.ceil((ry + reach - oy) / res)))

    if ix0 <= ix1 and iy0 <= iy1:
        sub_occ = occ[iy0 : iy1 + 1, ix0 : ix1 + 1]
        xs = ox + (np.arange(ix0, ix1 + 1, dtype=np.float64) + 0.5) * res
        ys = oy + (np.arange(iy0, iy1 + 1, dtype=np.float64) + 0.5) * res
        gx, gy = np.meshgrid(xs, ys)
        dx = gx - rx
        dy = gy - ry
        c, s = math.cos(ryaw), math.sin(ryaw)
        xb = c * dx + s * dy
        yb = -s * dx + c * dy

        rows = np.floor(size / 2.0 - xb / pixel_m).astype(np.int64)
        cols = np.floor(size / 2.0 - yb / pixel_m).astype(np.int64)
        in_view = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)

        # Any known free or occupied cell clears the default unknown mark on that pixel
        known_mask = in_view & (sub_occ >= 0)
        if np.any(known_mask):
            out[1, rows[known_mask], cols[known_mask]] = 0

        # Unknown cells explicitly keep unknown=255 unless overwritten by occupied
        unk_mask = in_view & (sub_occ < 0)
        if np.any(unk_mask):
            out[1, rows[unk_mask], cols[unk_mask]] = 255

        # Occupied cells conservatively win (255 in ch0, 0 in ch1)
        occ_mask = in_view & (sub_occ >= 50)
        if np.any(occ_mask):
            out[0, rows[occ_mask], cols[occ_mask]] = 255
            out[1, rows[occ_mask], cols[occ_mask]] = 0

        if visit_grid is not None:
            vis = np.asarray(visit_grid, dtype=np.uint8)
            sub_vis = vis[iy0 : iy1 + 1, ix0 : ix1 + 1]
            vis_mask = in_view & (sub_vis > 0)
            if np.any(vis_mask):
                np.maximum.at(out[3], (rows[vis_mask], cols[vis_mask]), sub_vis[vis_mask])

    # Channel 2: goal location in ego coordinates
    gx_w, gy_w = float(goal_xy_map[0]), float(goal_xy_map[1])
    c, s = math.cos(ryaw), math.sin(ryaw)
    gdx, gdy = gx_w - rx, gy_w - ry
    gxb = c * gdx + s * gdy
    gyb = -s * gdx + c * gdy
    grow = int(math.floor(size / 2.0 - gxb / pixel_m))
    gcol = int(math.floor(size / 2.0 - gyb / pixel_m))
    if 0 <= grow < size and 0 <= gcol < size:
        out[2, grow, gcol] = 255

    return out


class ObservationHistory:
    """Fixed-length temporal stack of 128-D observation vectors."""

    def __init__(self, frame_stack=FRAME_STACK, vector_dim=VECTOR_DIM):
        self.frame_stack = int(frame_stack)
        self.vector_dim = int(vector_dim)
        self._buf = np.zeros((self.frame_stack, self.vector_dim), dtype=np.float32)
        self._initialized = False

    def reset(self):
        self._buf.fill(0.0)
        self._initialized = False

    def push(self, vec):
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape != (self.vector_dim,):
            raise ValueError(f"Expected vector shape ({self.vector_dim},), got {arr.shape}")
        if not self._initialized:
            self._buf[:] = arr[None, :]
            self._initialized = True
        else:
            self._buf[:-1] = self._buf[1:]
            self._buf[-1] = arr
        return self.stacked()

    def stacked(self):
        return self._buf.copy()


class VectorNormalizer:
    """Per-feature mean/std normalizer fitted strictly on training episodes."""

    def __init__(self, mean=None, std=None, eps=1e-6):
        self.eps = float(eps)
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, vectors):
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != VECTOR_DIM or len(arr) == 0:
            raise ValueError(f"Expected non-empty (N, {VECTOR_DIM}) array")
        self.mean = arr.mean(axis=0).astype(np.float32)
        std = arr.std(axis=0)
        self.std = np.where(std < self.eps, 1.0, std).astype(np.float32)
        return self

    def transform(self, vec):
        if self.mean is None or self.std is None:
            raise RuntimeError("VectorNormalizer must be fitted before transform()")
        arr = np.asarray(vec, dtype=np.float32)
        return ((arr - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {
            "eps": self.eps,
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(mean=data.get("mean"), std=data.get("std"), eps=data.get("eps", 1e-6))
