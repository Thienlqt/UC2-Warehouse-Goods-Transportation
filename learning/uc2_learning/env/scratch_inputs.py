"""Scan-only observation settings shared by scratch PPO and Unity inference."""
from uc2_learning.env.maps import OccupancyMap, VisitMap

MAP_EXTENT_M = 10.0
SCAN_OFFSET_X = -0.064
OBSERVATION_VERSION = "scratch-scan-1"


def new_scan_map(pose):
    x, y, _ = pose
    grid = OccupancyMap.from_bounds((x - 20, y - 20, x + 20, y + 20))
    return grid, VisitMap.matching(grid)
