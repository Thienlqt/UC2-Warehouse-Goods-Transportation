"""Lossless v2 map records. Grid snapshots are shared by consecutive decisions."""

import base64
import zlib

import numpy as np

from uc2_learning.env.maps import VisitMap
from uc2_learning.env.observations import MAP_CHANNELS, MAP_SIZE, encode_ego_map_4x64x64


def _pack(array):
    return base64.b64encode(zlib.compress(array.tobytes())).decode("ascii")


def decode_ego_map(update):
    """Restore the exact policy tensor without rerunning SLAM or requiring ROS."""
    shape = (MAP_CHANNELS, MAP_SIZE, MAP_SIZE)
    if tuple(update["ego_map_shape"]) != shape:
        raise ValueError("Unexpected recorded ego map shape")
    raw = zlib.decompress(base64.b64decode(update["ego_map_zlib"], validate=True))
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


class EpisodeMaps:
    def __init__(self):
        self.geometry = None
        self.visits = None
        self.last_seq = None

    def record(self, payload, seq, pose, goal):
        origin = payload["origin_xy"]
        width, height, res = payload["width"], payload["height"], payload["resolution"]
        geometry = (payload["frame_id"], *origin, width, height, res)
        if geometry != self.geometry:
            self.visits = VisitMap(*origin, width, height, res)
            self.geometry = geometry
            self.last_seq = None

        update = {key: payload[key] for key in
                  ("frame_id", "origin_xy", "width", "height", "resolution")}
        update["map_sequence"] = seq
        if seq != self.last_seq:
            update["grid_int8_zlib"] = _pack(np.asarray(payload["grid"], dtype=np.int8))
            self.last_seq = seq
        if pose is not None and goal is not None:
            self.visits.mark(pose["x"], pose["y"])
            ego = encode_ego_map_4x64x64(
                payload["grid"], origin, res, self.visits.grid,
                (pose["x"], pose["y"], pose["yaw"]), (goal["x"], goal["y"]),
            )
            update["ego_map_shape"] = list(ego.shape)
            update["ego_map_zlib"] = _pack(ego)
        return update
