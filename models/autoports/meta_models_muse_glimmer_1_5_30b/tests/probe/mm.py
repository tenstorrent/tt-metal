"""Cycles per weight tile of the [rows <= 32, KT tiles] x [KT, CT] matmul on one core, everything in L1, with the
output checked against torch (fp64) on the values the device holds."""
import torch, ttnn, sys
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/mm_c.cpp"
m = ttnn.open_device(device_id=0, l1_small_size=0)
CC = ttnn.CoreCoord; cs = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(0, 0))])
sh = lambda h, w: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cs, [h, w], ttnn.ShardOrientation.ROW_MAJOR))
res = ttnn.from_torch(torch.zeros(1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=sh(1, 16))
torch.manual_seed(0)
def run(mode, rows, dt, fid, fp32, ct, kt=16, rep=64, acc=8):
    mk = lambda x, d, h: ttnn.from_torch(x, dtype=d, layout=ttnn.TILE_LAYOUT, device=m, tile=ttnn.Tile((h, 32)), memory_config=sh(*x.shape[-2:]))
    a = mk(torch.randn(1, 1, rows, 32 * kt), ttnn.bfloat16, rows); w = mk(torch.randn(1, 1, 32 * kt, 32 * ct) * 0.02, dt, 32)
    o = mk(torch.zeros(1, 1, rows, 32 * ct), ttnn.float32 if fp32 else ttnn.bfloat16, rows)
    exp = ttnn.to_torch(a).double()[0, 0] @ ttnn.to_torch(w).double()[0, 0]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=fp32, dst_full_sync_en=True, math_approx_mode=False)
    out = []
    try:
        for r, ac in ((1, 1), (rep, acc)):
            rt = ttnn.RuntimeArgs(); rt[0][0] = [res.buffer_address()]
            k = ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cs, compile_time_args=[mode, ct, kt, r, ac], runtime_args=rt, config=cfg)
            ttnn.generic_op([a, w, res, o], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in enumerate((a, w, o))]))
            ttnn.synchronize_device(m)
            y = ttnn.to_torch(o).double()[0, 0] / ac
            d = ttnn.to_torch(res).to(torch.int64).flatten() & 0xFFFFFFFF
            out += [((y - exp).norm() / exp.norm()).item(), int(d[1] - d[0]) / (r * kt * ct)]
        g = (y * exp).sum() / (exp * exp).sum()
        print(f"mode {mode} rows {rows:2d} {str(dt)[9:]:10s} {fid:5s} fp32 {int(fp32)} ct {ct:2d}: {out[3]:6.2f} cycles/weight tile  rel err {out[0]:.2e}  gain-1 {g.item()-1:+.1e}", flush=True)
    except Exception as e: print("FAILED", mode, rows, dt, fid, ct, str(e)[:300], flush=True)
    for t in (a, w, o): ttnn.deallocate(t)
for dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
    for rows in (8, 16, 32):
        for fid in ("LoFi", "HiFi2", "HiFi4"): run(0, rows, dt, fid, True, 8)
    for ct in (1, 2, 4, 8): run(1, 8, dt, "LoFi", True, ct)
    run(1, 1, dt, "LoFi", True, 8); run(1, 8, dt, "LoFi", False, 8)
ttnn.close_device(m)
