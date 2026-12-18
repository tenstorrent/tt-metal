# Trial only: the Llama 3.3-70B decode MLP matmuls on one Blackhole card, with the block sizes swept.
#
# Why: in the model these two DRAM-sharded matmuls take 60 % of decode time, and their LLK work runs at only
# 13-23 % of its floor; in perf_matmul the same LLK reaches 88 %. If a larger in0_block_w (fewer k blocks,
# fewer waits per block) or another reader setting closes that gap, the gain needs op settings only.
#
# Shapes are per chip of the QB2 run (tensor parallel 4), from the ATTRIBUTES of run 48897024072:
#   FF1/FF3: 32 x 8192 @ 8192 x 7168, BF16 x BFP4_B -> BF16, LoFi,  in0_block_w 8, per_core_N 7, 32 cores
#   FF2:     32 x 7168 @ 7168 x 8192, BFP8_B x BFP8_B -> BF16, HiFi2, in0_block_w 7, per_core_N 8, 32 cores
# Run once per arm under tracy; the ops CSV carries the program config of every call.

import os
import sys
import torch
import ttnn

REPS = int(os.environ.get("MM_REPS", "10"))
WARM = 2

# name, K, N, in0 dtype, in1 dtype, fidelity, per_core_N, in0_block_w values, extra variants at the model value
CASES = [
    ("ff1", 8192, 7168, ttnn.bfloat16, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, 7, [1, 2, 4, 8, 16], 8),
    ("ff2", 7168, 8192, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, 8, [1, 7], 7),
]
GRID = ttnn.CoreGrid(y=4, x=8)  # 32 cores, as in the model
M = 32


def run_case(device, name, K, N, in0_dt, in1_dt, fid, per_core_N, ws, w_model):
    banks = device.dram_grid_size().x
    torch.manual_seed(0)
    a = torch.randn(1, 1, M, K).bfloat16()
    b = (torch.randn(1, 1, K, N) * 0.02).bfloat16()
    n_pad = -(-N // (32 * banks * 2)) * (32 * banks * 2)  # also valid for two readers per bank
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    in1_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [K, n_pad // banks], ttnn.ShardOrientation.ROW_MAJOR),
    )
    in0_mem = ttnn.create_sharded_memory_config(
        (M, K // GRID.num_cores), GRID, ttnn.ShardStrategy.WIDTH, ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    ta = ttnn.from_torch(a, dtype=in0_dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in0_mem)
    tb = ttnn.from_torch(b, dtype=in1_dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in1_mem)
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
    )
    out_mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1)
    golden = (a.float() @ b.float()).flatten()

    variants = [(w, 1, False) for w in ws] + [(w_model, 2, False), (w_model, 4, False), (w_model, 1, True)]
    if name == "ff1":
        variants.append((16, 2, False))
    for w, workers, pipe in variants:
        tag = f"{name} w={w} workers={workers} pipeline={int(pipe)}"
        try:
            pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                in0_block_w=w, per_core_M=1, per_core_N=per_core_N, fused_activation=None,
                num_workers_per_dram_bank=workers, use_multicore_pipeline=pipe,
            )
            for i in range(WARM + REPS):
                o = ttnn.matmul(ta, tb, program_config=pc, memory_config=out_mem, dtype=ttnn.bfloat16,
                                compute_kernel_config=ckc)
                if i == 0:
                    got = ttnn.to_torch(o).float().flatten()[: golden.numel()]
                    pcc = torch.corrcoef(torch.stack([golden, got]))[0, 1].item()
                ttnn.deallocate(o)
            ttnn.synchronize_device(device)
            ttnn.ReadDeviceProfiler(device)
            print(f"CASE {tag} OK pcc={pcc:.4f}", flush=True)
        except Exception as e:
            print(f"CASE {tag} FAILED {str(e).splitlines()[0][:300]}", flush=True)
    ttnn.deallocate(ta)
    ttnn.deallocate(tb)


def main():
    device = ttnn.open_device(device_id=0)
    try:
        for c in CASES:
            run_case(device, *c)
        ttnn.ReadDeviceProfiler(device)
    finally:
        ttnn.close_device(device)
    print("SWEEP OK", flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
