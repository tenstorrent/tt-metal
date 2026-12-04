VARIANTS = [
    {"name": "op"},
    {"name": "bands", "pd": "r5o", "knobs": {"R5_SPLIT": "dram_bands"}},
    {"name": "bands_wrot", "pd": "r5o", "knobs": {"R5_SPLIT": "dram_bands", "R5_WRITE_ROTATE": 1}},
    {"name": "op_wrot", "pd": "r5o", "knobs": {"R5_WRITE_ROTATE": 1}},
]
