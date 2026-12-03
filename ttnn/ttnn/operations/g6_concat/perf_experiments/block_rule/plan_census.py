"""Host-only: block_pages / blocks of the most-loaded core of each measured cell under each candidate rule.
Mirrors choose_block_pages() of variant/g6_concat/g6_concat_program_descriptor.py (no device, no ttnn)."""
import math, sys

CELLS = {  # id: (core_pages of the most-loaded core, page_bytes, l1 inputs, inputs)
    "pan40": (84, 1088, 2, 2),
    "pan51": (47, 1088, 2, 2),
    "pan32": (24, 1088, 2, 2),
    "pan23": (24, 1088, 1, 5),
    "qw117": (4, 2048, 0, 2),
    "flux21": (3, 2048, 0, 2),
    "qw25": (9, 2048, 0, 2),
    "qw80": (18, 2048, 0, 4),
    "qw27": (28, 4096, 0, 2),
    "qw68": (38, 2048, 0, 16),
    "flux24": (63, 2048, 0, 2),
    "qw79": (18, 2048, 0, 16),
    "p1": (894, 4096, 0, 2),
    "p2": (894, 2048, 0, 16),
}


def choose(
    core_pages,
    page_bytes,
    nl1,
    n,
    BLOCK_BYTES_CAP=131072,
    L1_BLOCK_BYTES_CAP=None,
    L1_CAP_WHEN="any",
    MIN_BLOCKS_DRAM=1,
    MIN_BLOCKS_L1=1,
    MIN_BLOCK_PAGES=1,
    BALANCE_BLOCKS=False,
    **_,
):
    l1 = nl1 == n if L1_CAP_WHEN == "all" else nl1 > 0
    cap_bytes = L1_BLOCK_BYTES_CAP if l1 and L1_BLOCK_BYTES_CAP is not None else BLOCK_BYTES_CAP
    cap_pages = max(1, cap_bytes // page_bytes)
    cap_blocks = math.ceil(core_pages / cap_pages)
    mb = MIN_BLOCKS_L1 if l1 else MIN_BLOCKS_DRAM
    nb = max(cap_blocks, min(mb, core_pages // max(1, MIN_BLOCK_PAGES)), 1)
    if nb == cap_blocks and not BALANCE_BLOCKS:
        return min(core_pages, cap_pages)
    return math.ceil(core_pages / nb)


def parse(text):
    import ast

    return {k: ast.literal_eval(v) for k, v in (kv.split("=") for kv in text.split(",") if kv)}


if __name__ == "__main__":
    rules = sys.argv[1:] or [""]
    print("cell     " + "".join(f"{r[:28]:>30s}" for r in rules))
    for c, (p, pb, nl1, n) in CELLS.items():
        row = []
        for r in rules:
            bp = choose(p, pb, nl1, n, **parse(r))
            row.append(f"{bp}x{math.ceil(p / bp)}")
        print(f"{c:8s} " + "".join(f"{x:>30s}" for x in row))
