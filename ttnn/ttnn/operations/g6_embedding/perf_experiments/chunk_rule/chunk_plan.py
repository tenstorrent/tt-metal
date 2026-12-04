"""chunk_rule (perf idea I1): a drop-in replacement for g6_embedding._plan with a different
width-chunk (block_width_tiles) rule. Injected by bench_chunk.py via monkeypatch; the op tree is
not touched.

CHUNK_W=<w>        force block_width_tiles = w (fitting sweeps)
CHUNK_RULE=new     the candidate rule (choose_width below)
"""

import functools
import os

# ---- candidate rule ---------------------------------------------------------------------------
# Per-unit cost in "tile-column equivalents": a unit is 32 row reads (one per token) of w*64 B plus
# w tile writes. Its time is UNIT_OVERHEAD_TILES + w (the fixed part covers the 32 read/write request
# issues, barriers and the CB handshakes, which do not scale with w). The critical path of a plan is
# ceil(units / cores) units of that cost.
UNIT_OVERHEAD_TILES = float(os.environ.get("CHUNK_A", "32"))


def choose_width(tensor_tile_rows, tensor_width_tiles, num_cores_avail, candidates):
    def cost(w):
        units = tensor_tile_rows * (tensor_width_tiles // w)
        return -(-units // num_cores_avail) * (UNIT_OVERHEAD_TILES + w)

    # min cost; ties -> the widest chunk (fewest requests)
    return min(candidates, key=lambda w: (cost(w), -w))


def make_plan(module):
    m = module
    force_w = os.environ.get("CHUNK_W")
    TILE, TILE_COL_ROW_BYTES = m.TILE, m.TILE_COL_ROW_BYTES

    @functools.lru_cache(maxsize=256)
    def _plan(
        index_shape, D, grid_x, grid_y, block_tile_rows_cap, row_cb_depth, row_wise, write_bank_stagger, read_trid_depth
    ):
        if len(index_shape) == 1:
            B, S = 1, index_shape[0]
        else:
            B, S = index_shape
        tensor_width_tiles = D // TILE
        tensor_rows_per_image = -(-S // TILE)
        tensor_tile_rows = B * tensor_rows_per_image
        num_cores_avail = grid_x * grid_y

        min_bytes = min(m.MIN_ROW_READ_BYTES, 2 * D)
        candidates = [
            w
            for w in range(1, tensor_width_tiles + 1)
            if tensor_width_tiles % w == 0
            and w * TILE_COL_ROW_BYTES >= min_bytes
            and m.l1_cap_block_tile_rows(w, row_cb_depth) >= 1
        ]
        if not candidates:
            raise ValueError(f"g6_embedding: no width block fits the per-core L1 bound for D = {D}")
        if force_w is not None and int(force_w) in candidates:
            block_width_tiles = int(force_w)
        else:
            block_width_tiles = choose_width(tensor_tile_rows, tensor_width_tiles, num_cores_avail, candidates)
        width_chunks = tensor_width_tiles // block_width_tiles
        num_units = tensor_tile_rows * width_chunks

        num_cores, all_cores, core_group_1, core_group_2, units_g1, units_g2 = m.ttnn.split_work_to_cores(
            m.ttnn.CoreCoord(grid_x, grid_y), num_units, row_wise=row_wise
        )
        block_tile_rows = max(
            1, min(max(units_g1, units_g2), m.l1_cap_block_tile_rows(block_width_tiles, row_cb_depth))
        )
        if block_tile_rows_cap is not None:
            block_tile_rows = max(1, min(block_tile_rows, block_tile_rows_cap))
        footprint = m.l1_footprint(block_width_tiles, block_tile_rows, row_cb_depth)
        if footprint > m.L1_OP_BUDGET:
            raise ValueError(f"g6_embedding: footprint {footprint} B exceeds the per-core L1 bound")
        return {
            "regime": "R1a_tile_row_split" if width_chunks == 1 else "R1b_tile_row_x_width_split",
            "B": B,
            "S": S,
            "D": D,
            "tensor_width_tiles": tensor_width_tiles,
            "tensor_rows_per_image": tensor_rows_per_image,
            "tensor_tile_rows": tensor_tile_rows,
            "block_width_tiles": block_width_tiles,
            "width_chunks": width_chunks,
            "block_tile_rows": block_tile_rows,
            "num_units": num_units,
            "num_cores": num_cores,
            "units_per_core": (units_g1, units_g2),
            "core_roles": (core_group_1, core_group_2),
            "all_cores": all_cores,
            "row_cb_depth": row_cb_depth,
            "write_bank_stagger": write_bank_stagger,
            "read_trid_depth": min(read_trid_depth, row_cb_depth),
            "out_cb_depth": m.OUT_CB_DEPTH,
            "index_slot_depth": m.INDEX_SLOT_DEPTH,
            "tile_bytes": m.TILE_BYTES,
            "index_slot_bytes": m.INDEX_SLOT_BYTES,
            "l1_footprint": footprint,
        }

    return _plan
