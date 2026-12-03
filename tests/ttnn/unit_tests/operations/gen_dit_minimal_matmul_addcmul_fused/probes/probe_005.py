import os, torch, ttnn, ast
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)
from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.feature_spec import LOOSE_CASES

device = ttnn.open_device(device_id=0)


def setk(spec):
    for item in filter(None, spec.split(";")):
        n, v = item.split("=", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        setattr(pd, n, v)


base = {n: getattr(pd, n) for n in dir(pd) if n.isupper()}
for spec in os.environ["SPECS"].split("|"):
    for n, v in base.items():
        setattr(pd, n, v)
    pd._split_memo.clear()
    setk(spec)
    print("==", spec)
    for c in LOOSE_CASES:
        a, b, g = c["inputs"]
        n = b[-1]
        al = lambda s, dt=ttnn.bfloat16: ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(s)), dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        A = al(a)
        B = al(b, c["weight_dtype"])
        R = al(list(a[:-1]) + [n], c["weight_dtype"])
        G = al(g, c["gate_dtype"])
        O = al(list(a[:-1]) + [n])
        Z = al([1, n], c["weight_dtype"]) if c["bias"] == "bias" else None
        geom, grid, blk, _ = pd.plan(A, B, O, c["fp32_dest_acc_en"], device, R, G, Z, c["extras"]["math_fidelity"])
        t = pd.split_cost_terms(geom, grid, blk)
        print(
            f"  {a}x{b} grid={grid.grid_m}x{grid.grid_n}/{grid.placement} core={grid.core_m_tiles}x{grid.core_n_tiles} blk={blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w} rows={blk.rows_resident} d={blk.depth_act} mode={pd.operand_mode(geom,grid,blk)} split={pd.r1a_split(geom,grid,blk)} pf={pd.r1a_prefetch(geom,grid,blk)} ramp={pd.k_head_ramp(blk,pd.operand_mode(geom,grid,blk),blk.line_staging)} ratio={t[2]/t[0]:.2f}"
        )
        for t_ in (A, B, R, G, O, Z):
            if t_ is not None:
                t_.deallocate()
ttnn.close_device(device)
