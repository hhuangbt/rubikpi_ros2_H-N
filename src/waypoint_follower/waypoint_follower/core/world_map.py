"""
arena, obstacle, start/goal and tag positions
uses feet measurements, can convert to meters

Frame: 
    (0,0) at the arena's bottom-left corner
    x along the bottom wall
    y along the left wall
"""
import math

FT = 0.3048

# ---------------------------------------------------------------
# Measured layout (feet)
# ---------------------------------------------------------------
ARENA_FT = (0.0, 0.0, 8.0, 8.0) # x_min, y_min, x_max, y_max

 # each a polygon, corners in order
OBSTACLES_FT = [   
    [ # 2 x 2 ft, centred in the arena
        (3.0, 3.0), 
        (5.0, 3.0), 
        (5.0, 5.0), 
        (3.0, 5.0)
    ],   
]

START_FT = (1.5, 1.5, math.pi / 4)  # x, y, heading (rad)
GOAL_FT = (6.5, 6.5, math.pi / 4)   # x, y, final heading (rad)

TAGS_FT = {                                        # tag id -> (x, y, facing yaw), 2 per wall, 2 ft from each corner
    3: (2.0, 0.0, math.pi / 2),     # bottom wall, facing +y
    0: (6.0, 0.0, math.pi / 2),     

    8: (8.0, 2.0, math.pi),         # right wall, facing -x
    4: (8.0, 6.0, math.pi),

    1: (6.0, 8.0, -math.pi / 2),    # top wall, facing -y
    5: (2.0, 8.0, -math.pi / 2),

    2: (0.0, 6.0, 0.0),             # left wall, facing +x
    7: (0.0, 2.0, 0.0),
    # obstacle tags (if added): one on each face, facing out, e.g.
    # 9: (4.0, 3.0, -math.pi / 2), 10: (5.0, 4.0, 0.0), 11: (4.0, 5.0, math.pi / 2), 12: (3.0, 4.0, math.pi),
}



# ---------------------------------------------------------------
# Meter versions
# ---------------------------------------------------------------
def _m(p):
    return tuple(v * FT for v in p)

ARENA = _m(ARENA_FT)
OBSTACLES = [[_m(c) for c in poly] for poly in OBSTACLES_FT]
START = (START_FT[0] * FT, START_FT[1] * FT, START_FT[2])
GOAL = (GOAL_FT[0] * FT, GOAL_FT[1] * FT, GOAL_FT[2])
TAGS = {i: (x * FT, y * FT, yaw) for i, (x, y, yaw) in TAGS_FT.items()}

ROBOT_RADIUS = 0.15
