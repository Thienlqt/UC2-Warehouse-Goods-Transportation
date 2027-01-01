import math

import numpy as np

from uc2_learning.env.global_plan import _weighted_astar
from uc2_learning.env.maps import OccupancyMap


def test_astar_finds_a_route_that_needs_a_long_search():
    # A wall with one gap at the far end makes A* expand most of the 40,000 free cells.
    # A search budget that returns "no route" here leaves the robot driving without a plan.
    grid = OccupancyMap(0.0, 0.0, 200, 200, resolution=0.1)
    grid.grid = np.zeros((200, 200), dtype=np.int8)
    blocked = np.zeros((200, 200), dtype=bool)
    blocked[:195, 100] = True
    path = _weighted_astar(grid, (1.0, 1.0), (19.0, 1.0), blocked, np.zeros((200, 200), dtype=np.float32))
    assert path, "a route exists through the gap"
    assert math.dist(path[-1], (19.0, 1.0)) < 0.15
    assert max(y for _, y in path) > 19.4
