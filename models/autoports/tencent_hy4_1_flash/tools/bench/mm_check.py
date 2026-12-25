"""Matmul tile shapes on one core: cycles per in1 tile AND values against torch (weights dequantised from the device)."""
import os, torch, ttnn
D = os.path.dirname(os.path.abspath(__file__))
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
C = ttnn.CoreCoord(2, 2)
core = ttnn.CoreRangeSet([ttnn.CoreRange(C, C)])
F = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16}
def put(x, dt, tile=None):
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(core, tuple(x.shape[-2:]), ttnn.ShardOrientation.ROW_MAJOR))
    kw = dict(layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile(tile)) if tile else dict(layout=ttnn.ROW_MAJOR_LAYOUT)
    return ttnn.from_torch(x[None, None], dtype=dt, device=dev, memory_config=mc, **kw)
def run(U, kw, w, fid, KT, CT, rows, REP=16):
    torch.manual_seed(1)
    a = torch.zeros(U, kw * KT); a[:rows] = torch.randn(rows, kw * KT)
    b = torch.randn(kw * KT, 32 * CT) * 0.02
    ta, tb = put(a, ttnn.bfloat16, (U, kw)), put(b, F[w], (kw, 32))
    to, cnt = put(torch.zeros(U, 32 * CT), ttnn.float32, (U, 32)), put(torch.zeros(1, 16, dtype=torch.int32), ttnn.uint32)
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True)
    k = ttnn.KernelDescriptor(kernel_source=D + "/mm_c.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core,
        compile_time_args=[KT, CT, REP], runtime_args=[(C, [cnt.buffer_address()])], defines=[], config=cc)
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in enumerate((ta, tb, to))]
    ttnn.generic_op([ta, tb, cnt, to], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    got = ttnn.to_torch(to)[0, 0, :rows].double()
    ref = ttnn.to_torch(ta)[0, 0, :rows].double() @ ttnn.to_torch(tb)[0, 0].double()
    cyc = int(ttnn.to_torch(cnt).flatten()[0]) / (REP * KT * CT)
    return cyc, ((got - ref).norm() / ref.norm()).item()
LF, H2, H4 = ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4
for U, kw, w, fid, KT, CT, rows in [
    (1, 32, "bfp4", LF, 48, 3, 1), (1, 32, "bfp4", H2, 48, 3, 1), (1, 32, "bfp8", LF, 32, 4, 1), (1, 32, "bfp8", H2, 32, 4, 1), (1, 32, "bfp8", H4, 32, 4, 1),
    (16, 32, "bfp4", H2, 48, 3, 16), (16, 32, "bfp8", H4, 32, 4, 16),
    (16, 16, "bfp4", LF, 3, 4, 1), (16, 16, "bfp4", H2, 3, 4, 1), (16, 16, "bfp4", H2, 3, 4, 16), (16, 16, "bfp4", H2, 3, 2, 16)]:
    n = f"in0 {U}x{kw} in1 {kw}x32 {w} {str(fid).split('.')[-1]} KT={KT} CT={CT} rows={rows}"
    try:
        c, e = run(U, kw, w, fid, KT, CT, rows); print(f"RES {n}: {c:.1f} cycles/in1 tile, rel err {e:.2e}", flush=True)
    except Exception as x: print(f"RES {n}: FAIL {str(x)[:300]}", flush=True)
ttnn.close_mesh_device(dev)
