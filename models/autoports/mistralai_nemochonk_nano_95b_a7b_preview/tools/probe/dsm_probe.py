"""DRAMStreamingMatmul (deepseek_v3_b1 micro op) rate on one chip. Adapted from test_dram_streaming_matmul.py."""
import sys, time, torch, ttnn
from models.demos.deepseek_v3_b1.micro_ops.dram_streaming_matmul.op import DRAMStreamingMatmul
from models.demos.deepseek_v3_b1.tests.unit_tests.test_dram_streaming_matmul import shuffle_tensor_tiles, pad_to_dram_banks
from tt_py_test_utils_common.comparison_funcs import comp_pcc

BYTES = {"bf4": 576 / 1024, "bf8": 1088 / 1024}
DT = {"bf4": ttnn.bfloat4_b, "bf8": ttnn.bfloat8_b}

def run(device, k, n, m, dtn, loops, fp32):
    tile_w = 32
    in0_tile = ttnn.Tile([m, tile_w]); out_tile = ttnn.Tile([m, tile_w])
    cc = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    nb = device.dram_grid_size().x; nc = len(cc)
    n_pad = pad_to_dram_banks(n, tile_w, tile_w * nb)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in cc])
    torch.manual_seed(1)
    in0 = torch.randn(1, 1, m, k).bfloat16().float(); in1 = torch.randn(1, 1, k, n_pad).bfloat16().float()
    in0_t = ttnn.from_torch(in0.repeat(1, 1, nc, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=in0_tile,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [m, k], ttnn.ShardOrientation.ROW_MAJOR)))
    g = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 0))})
    in1_t = ttnn.from_torch(shuffle_tensor_tiles(in1, tile_w, nb), dtype=DT[dtn], layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(g, [k, n_pad // nb], ttnn.ShardOrientation.ROW_MAJOR)))
    out = ttnn.from_torch(torch.zeros(1, 1, m, n_pad), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, tile=out_tile,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, (m, n_pad // nb), ttnn.ShardOrientation.ROW_MAJOR)))
    Kt = k // 32
    sk = next(d for d in (Kt // 4, Kt // 2, Kt // 3, Kt) if d and Kt % d == 0)
    nbuf = 3
    wb = ttnn.from_torch(torch.zeros(1, 1, 32, sk * nbuf * 32 * nc), dtype=DT[dtn], layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile([32, 32]),
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, (32, sk * nbuf * 32), ttnn.ShardOrientation.ROW_MAJOR)))
    def call(it):
        return DRAMStreamingMatmul.op(in0_t, in1_t, out, fp32_dest_acc_en=fp32, math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                                      subblock_k=sk, fused_activation=None, num_loop_iters=it, working_buf_tensor=wb)
    r = call(loops); ttnn.synchronize_device(device)
    pcc = comp_pcc(DRAMStreamingMatmul.golden(in0, in1, None), ttnn.to_torch(r)[..., :n_pad].float(), 0.98)[1] if loops == 1 else "n/a"
    # timing: kernel-internal loop of `loops` iterations, wall around single call; difference of two loop counts removes launch cost
    def wall(it, reps=5):
        call(it); ttnn.synchronize_device(device)
        t = time.perf_counter()
        for _ in range(reps): call(it)
        ttnn.synchronize_device(device)
        return (time.perf_counter() - t) / reps * 1e6
    t1 = wall(1); t2 = wall(loops)
    per = (t2 - t1) / (loops - 1)
    nbytes = k * n_pad * BYTES[dtn]
    print(f"RES dsm k={k} n={n} m={m} {dtn} fp32={fp32} sk={sk} cores={nc}: wall1={t1:.1f}us wall{loops}={t2:.1f}us per_iter={per:.2f}us GBps={nbytes/per/1e3:.1f} (wbytes={nbytes/1e6:.2f}MB) pcc1={pcc}", flush=True)

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
try:
    d = dev
    for (k, n) in [(3072, 4608), (1536, 3072), (3072, 1024), (1024, 768)]:
        for dtn in ("bf4", "bf8"):
            for m in (1, 8):
                try: run(d, k, n, m, dtn, 50, False)
                except Exception as e: print(f"ERR dsm k={k} n={n} m={m} {dtn}: {str(e)[:200]!r}", flush=True)
    try: run(d, 3072, 4608, 1, "bf4", 1, False)
    except Exception as e: print("ERR pcc", str(e)[:200])
finally:
    ttnn.close_mesh_device(dev)
