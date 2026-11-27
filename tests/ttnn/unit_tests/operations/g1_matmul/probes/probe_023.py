import sys, torch, ttnn

sys.path.insert(0, "ttnn/ttnn/operations/g1_matmul/perf_experiments/write_split_decouple")
from wsd_op import g1_matmul_program_descriptor as pd
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor

BF16, BF8 = ttnn.bfloat16, ttnn.bfloat8_b
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
LOFI, HIFI2 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2
cases = [
    ("h_pass", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, DRAM),
    ("h_pass_19ch", (1, 19, 512, 128), (1, 19, 128, 1024), BF8, LOFI, DRAM, DRAM, DRAM),
    ("h_pass_l1_out", (1, 32, 512, 128), (1, 32, 128, 1024), BF8, LOFI, DRAM, L1, L1),
    ("h_pass_bf16", (1, 32, 512, 128), (1, 32, 128, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("w_pass", (1, 32, 128, 256), (1, 1, 256, 1024), BF8, LOFI, L1, DRAM, L1),
    ("w_pass_bf16", (1, 32, 128, 256), (1, 1, 256, 1024), BF16, HIFI2, DRAM, DRAM, DRAM),
    ("ragged_batched", (1, 7, 300, 128), (1, 7, 128, 320), BF16, LOFI, DRAM, DRAM, DRAM),
    ("multi_kblock", (1, 2, 256, 2048), (1, 2, 2048, 256), BF8, LOFI, DRAM, DRAM, DRAM),
]
device = ttnn.open_device(device_id=0)
try:
    for name, a, b, dt, fid, am, bm, om in cases:
        A = create_ttnn_input_tensor(torch.randn(a), device, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=am)
        B = create_ttnn_input_tensor(torch.randn(b), device, dtype=dt, layout=ttnn.TILE_LAYOUT, memory_config=bm)
        O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a[:-1], b[-1]]), dt, ttnn.TILE_LAYOUT, device, om)
        geom, grid, blk, _ = pd.plan(A, B, O, False, device, math_fidelity=fid)
        pd.OUT_SPLIT_MIN_SHARE = 0.5
        s1 = pd.out_split_all(geom, grid, blk, O)
        pd.OUT_SPLIT_MIN_SHARE = 0.0
        s0 = pd.out_split_all(geom, grid, blk, O)
        print(
            f"CELL {name}: mode={pd.operand_mode(geom,grid,blk)} grid={grid} block_batches={blk.block_batches} split_default={s1} split_forced={s0}"
        )
        for t in (A, B, O):
            t.deallocate()
finally:
    ttnn.close_device(device)
