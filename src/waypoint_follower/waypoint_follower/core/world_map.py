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
    # [ # 2 x 2 ft, centred in the arena
    #     (3.0, 3.0), 
    #     (5.0, 3.0), 
    #     (5.0, 5.0), 
    #     (3.0, 5.0)
    # ],   
]

START_FT = (0.75, 0.75, 0.0)  # x, y, heading (rad)
GOAL_FT = (6.5, 6.5, math.pi / 4)   # x, y, final heading (rad)

TAGS_FT = {                                        # tag id -> (x, y, facing yaw), 2 per wall, 2 ft from each corner
    2: (2.0, 0.0, math.pi / 2),     # bottom wall, facing +y
    7: (6.0, 0.0, math.pi / 2),

    3: (8.0, 2.0, math.pi),         # right wall, facing -x
    10: (8.0, 4.0, math.pi), 
    0: (8.0, 6.0, math.pi),

    8: (6.0, 8.0, -math.pi / 2),    # top wall, facing -y
    4: (2.0, 8.0, -math.pi / 2),

    5: (0.0, 2.0, 0.0),             # left wall, facing +x
    11: (0.0, 4.0, 0.0),  
    1: (0.0, 6.0, 0.0),

    # obstacle tags: one on each face, facing out
    # 9: (39 / 12, 49.5 / 12, math.pi),               # left face, facing -x
    # 10: (48 / 12, 39 / 12, -math.pi / 2),           # bottom face, facing -y
    # 11: (8 - (39.5 / 12), 48 / 12, 0.0),            # right face, facing +x
    # 12: (49.5 / 12, 8 - (39.5 / 12), math.pi / 2),  # top face, facing +y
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

ROBOT_RADIUS = 0.3 # m
