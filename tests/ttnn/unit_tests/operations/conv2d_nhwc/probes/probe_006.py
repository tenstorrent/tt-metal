import sys

sys.path.insert(0, ".")
import ttnn
from eval.golden_tests.conv2d_nhwc import feature_spec as fs
import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd
from ttnn.operations.conv2d_nhwc.conv2d_nhwc import conv_geometry

device = ttnn.open_device(device_id=0)
grid = device.compute_with_storage_grid_size()
nc = grid.x * grid.y
budget = int(ttnn.get_max_worker_l1_unreserved_size() * pd.L1_BUDGET_FRACTION)
nb = device.dram_grid_size().x * device.dram_grid_size().y
for c in fs.LOOSE_CASES:
    if c["memory_layout"] != ttnn.TensorMemoryLayout.INTERLEAVED or c["layout"] != ttnn.ROW_MAJOR_LAYOUT:
        continue
    (shape, co, k, s, p, d, gr) = c["inputs"]
    g = conv_geometry(shape, co, k, s, p, d, gr, c["dtype"], ttnn.DRAM_MEMORY_CONFIG)
    hb = 1 if c["bias_mode"] == "with_bias" else 0
    tiles = tuple(
        ttnn.tile_size(x)
        for x in (
            c["dtype"],
            c["weight_dtype"],
            ttnn.float32 if c["fp32_dest_acc_en"] else ttnn.bfloat16,
            c["output_dtype"],
        )
    )
    ph = {ttnn.MathFidelity.LoFi: 1, ttnn.MathFidelity.HiFi2: 2, ttnn.MathFidelity.HiFi4: 4}[
        c["extras"]["math_fidelity"]
    ]
    pl = pd.select_plan(g, nc, budget, hb, tiles, ph, c["fp32_dest_acc_en"], nb)
    mblk = g.N * pd._cdiv(g.H_out, pl.block_h_out) * pd._cdiv(g.W_out, pl.block_w_out)
    nnb = pd._cdiv(g.N_band_tiles, pl.block_n_tiles)
    units = mblk * g.num_bands * nnb
    nkb = pd._cdiv(g.num_taps, pl.k_block_taps) * pd._cdiv(g.tap_tiles, pl.k_block_chunk_tiles) + hb
    sb = pd._subblock(pl.block_m_tiles, pl.block_n_tiles, c["fp32_dest_acc_en"])
    print(
        c["extras"]["case_id"],
        pl.regime,
        f"bh={pl.block_h_out} bw={pl.block_w_out} bm={pl.block_m_tiles} bn={pl.block_n_tiles}/{g.N_band_tiles} bk={pl.block_k_tiles}/{g.K_band_tiles} nkb={nkb} sb={sb} units={units} upc={units/nc:.2f} mblocks={mblk} l1={pl.l1_bytes} tap_stride={g.tap_stride}",
    )
print("conv cores", nc, "budget", budget, "banks", nb)
ttnn.close_device(device)
