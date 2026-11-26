"""Host-only: print the extent-solve plan for every golden case (no device)."""
import sys
import ttnn
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
import ttnn.operations.conv2d_nhwc.conv2d_nhwc_program_descriptor as pd
from ttnn.operations.conv2d_nhwc.conv2d_nhwc import conv_geometry, window_dtype

NUM_CORES, NUM_BANKS = 110, 8
BUDGET = int(1531520 * pd.L1_BUDGET_FRACTION)
for case in LOOSE_CASES:
    (shape, co, k, s, p, d, gr) = case["inputs"]
    ml = case["memory_layout"]
    mem = ttnn.MemoryConfig(
        ml, ttnn.BufferType.DRAM if ml == ttnn.TensorMemoryLayout.INTERLEAVED else ttnn.BufferType.L1
    )
    g = conv_geometry(shape, co, k, s, p, d, gr, case["dtype"], mem, case["layout"])
    fp32 = case["fp32_dest_acc_en"]
    act = window_dtype(case["dtype"])
    out_tiled = case["output_layout"] == ttnn.TILE_LAYOUT
    fm = pd.Formats(
        t_act=ttnn.tile_size(act),
        t_w=ttnn.tile_size(case["weight_dtype"]),
        t_p=ttnn.tile_size(ttnn.float32 if fp32 else ttnn.bfloat16),
        t_out=ttnn.tile_size(case["output_dtype"]),
        t_in=ttnn.tile_size(case["dtype"]) if g.tiled else 0,
        in_tiled=g.tiled,
        out_tiled=out_tiled,
        fp32_dest=fp32,
        in_ct_block=pd._in_ct_block(g) if g.tiled else 1,
    )
    fid = pd._FIDELITY_PHASES[case["extras"]["math_fidelity"]]
    has_bias = 0 if case["bias_mode"] == "no_bias" else 1
    plan = pd.select_plan(g, NUM_CORES, BUDGET, has_bias, fm, fid, NUM_BANKS)
    wd = getattr(plan, "weight_depth", 2)
    print(
        case["extras"]["case_id"],
        str(ml).split(".")[-1][:6],
        f"bh={plan.block_h_out} bw={plan.block_w_out} bm={plan.block_m_tiles} bn={plan.block_n_tiles} bk={plan.block_k_tiles} {plan.regime} mc={int(plan.weight_mcast)} wd={wd}",
    )
