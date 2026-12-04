VARIANTS = [
    {"name": "op"},
    {"name": "r5o_def", "pd": "r5o"},
    {"name": "ahead2_d3", "pd": "r5o", "knobs": {"R5_READ_AHEAD": 2, "R5_STAGE_DEPTH": 3}},
    {"name": "ahead3_d4", "pd": "r5o", "knobs": {"R5_READ_AHEAD": 3, "R5_STAGE_DEPTH": 4}},
    {"name": "bankmaj", "pd": "r5o", "knobs": {"R5_READ_ORDER": 1}},
    {"name": "bankmaj_rot", "pd": "r5o", "knobs": {"R5_READ_ORDER": 1, "R5_READ_ROTATE": 1}},
    {"name": "rot_rw", "pd": "r5o", "knobs": {"R5_READ_ROTATE": 1, "R5_WRITE_ROTATE": 1}},
    {"name": "cols4", "pd": "r5o", "knobs": {"R5_MAX_BLOCK_COLS": 4}},
    {"name": "cols4_a2", "pd": "r5o", "knobs": {"R5_MAX_BLOCK_COLS": 4, "R5_READ_AHEAD": 2, "R5_STAGE_DEPTH": 3}},
    {"name": "rows_split", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows"}},
]
