VARIANTS = [
    {"name": "op"},
    {"name": "rows", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows"}},
    {"name": "rows_a2", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows", "R5_READ_AHEAD": 2, "R5_STAGE_DEPTH": 3}},
    {"name": "rows_a3", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows", "R5_READ_AHEAD": 3, "R5_STAGE_DEPTH": 4}},
    {"name": "rows_86", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows", "R5_MAX_CORES": 86}},
    {
        "name": "rows_a2_86",
        "pd": "r5o",
        "knobs": {"R5_SPLIT": "tile_rows", "R5_MAX_CORES": 86, "R5_READ_AHEAD": 2, "R5_STAGE_DEPTH": 3},
    },
    {"name": "rows_nocb", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows", "R5_CHECKERBOARD": False}},
    {"name": "rows_wrot", "pd": "r5o", "knobs": {"R5_SPLIT": "tile_rows", "R5_WRITE_ROTATE": 1}},
    {"name": "tiles_a2", "pd": "r5o", "knobs": {"R5_READ_AHEAD": 2, "R5_STAGE_DEPTH": 3}},
]
