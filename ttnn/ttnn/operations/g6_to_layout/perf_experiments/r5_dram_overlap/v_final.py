# The recommended form: R5_SPLIT = "dram_rows" (everything else at the op's defaults).
VARIANTS = [
    {"name": "op"},
    {"name": "dram_rows", "pd": "r5o", "knobs": {"R5_SPLIT": "dram_rows"}},
]
