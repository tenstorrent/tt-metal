"""Cycles per weight tile of the batch-1..32 matmul on one core (weights and activation in L1)."""
import torch, ttnn, sys
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/mm_c.cpp"
m = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=0, trace_region_size=0)
CC = ttnn.CoreCoord; cs = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(3, 3))])
mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cs, [1, 16], ttnn.ShardOrientation.ROW_MAJOR))
res = ttnn.from_torch(torch.zeros(16, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
TB = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.float32: 4096}
def run(mode, rows, dt, fid, fp32, full, ct, kt=16, rep=64, acc=8):
    cb = lambda i, d, h, n: ttnn.CBDescriptor(total_size=TB[d] * h // 32 * n, core_ranges=cs, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=TB[d] * h // 32, tile=ttnn.TileDescriptor(h, 32, False))])
    rt = ttnn.RuntimeArgs()
    for x in range(4):
        for y in range(4): rt[x][y] = [res.buffer_address()]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, fid), fp32_dest_acc_en=fp32, dst_full_sync_en=full, math_approx_mode=False)
    k = ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cs, compile_time_args=[mode, ct, kt, rep, acc], runtime_args=rt, config=cfg)
    try:
        ttnn.generic_op([res, res], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb(0, ttnn.bfloat16, rows, kt), cb(1, dt, 32, kt * ct), cb(2, ttnn.float32 if fp32 else ttnn.bfloat16, rows, ct)]))
        ttnn.synchronize_device(m)
        d = ttnn.to_torch(ttnn.get_device_tensors(res)[0]).to(torch.int64) & 0xFFFFFFFF
        cyc = int((d[:, 1] - d[:, 0]).max()); print(f"mode {mode} rows {rows:2d} {str(dt)[9:]:10s} {fid} fp32 {int(fp32)} full {int(full)} ct {ct}: {cyc / (rep * kt * ct):6.2f} cycles/weight tile", flush=True)
    except Exception as e: print("FAILED", mode, rows, dt, fid, ct, str(e)[:200], flush=True)
for dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
    for rows in (8, 16, 32):
        for fid in ("LoFi", "HiFi2", "HiFi4"):
            for ct in (4, 8): run(0, rows, dt, fid, True, True, ct)
    for rows in (1, 8):
        for ct in (4, 8): run(1, rows, dt, "LoFi", True, True, ct)
        run(1, rows, dt, "LoFi", False, True, 8)
ttnn.close_mesh_device(m)
