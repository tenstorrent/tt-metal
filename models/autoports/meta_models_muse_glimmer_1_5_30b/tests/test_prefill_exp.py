"""The exps of the attention scores on one core of each chip: same bits for every bf16 value and random fp32 values with |x| <= 43.8, cycles per vector.
VARIANT = NAME:EXP:SCT; EXP 0 in-tree, 1 short, 2 the short one in SFPLOADMACROs. The first variant is the reference."""
import os, re, sys
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

TILES, CC = 128, ttnn.CoreCoord
h = torch.arange(65536, dtype=torch.int64)
v = torch.from_numpy((h.numpy().astype("uint32") << 16).view("float32").copy())
v = v[torch.isfinite(v) & (v.abs() <= 43.8)]
g = torch.Generator().manual_seed(0)
x = torch.cat([v, (torch.rand(TILES * 1024 - len(v), generator=g) * 2 - 1) * 43.8])[torch.randperm(TILES * 1024, generator=g)].reshape(1, 1, TILES * 32, 32)
src = re.sub(r'#include "score_exp.hpp"', lambda m: open(os.path.join(P.KDIR, "score_exp.hpp")).read(), open(os.path.join(P.KDIR, "probe_exp.cpp")).read())
one = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(0, 0))])
mem = lambda *s: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(one, list(s), ttnn.ShardOrientation.ROW_MAJOR))  # noqa: E731
mesh, bad, ref = open_mesh(), 0, None
try:
    rep = ttnn.ReplicateTensorToMesh(mesh)
    # tilized on the host: the device's tilize needs a second copy in L1
    host = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)  # noqa: E731
    zero = host(torch.zeros_like(x))
    tx, ty = (ttnn.to_device(t, mesh, memory_config=mem(TILES * 32, 32)) for t in (host(x), zero))
    res = ttnn.from_torch(torch.zeros(1, 1, 1, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mem(1, 16), mesh_mapper=rep)
    for name, ex, sct in (a.split(":") for a in sys.argv[1:] or ["short:1:2", "macro:2:2", "macro4:2:4", "macro1:2:1", "intree:0:2"]):
        ttnn.copy_host_to_device_tensor(zero, ty)
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        rt = ttnn.RuntimeArgs(); rt[0][0] = [res.buffer_address()]
        defs = [("EXP_SHORT", ex), ("EXP_MACRO", str(int(ex == "2"))), ("SCT", sct), ("DBG", "0"), ("TILES", str(TILES))]
        k = ttnn.KernelDescriptor(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=one, compile_time_args=[], defines=defs, runtime_args=rt, config=cc)
        cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, tx), ttnn.cb_descriptor_from_sharded_tensor(2, ty),
               ttnn.CBDescriptor(total_size=4096, core_ranges=one, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.float32, page_size=4096)])]
        ttnn.generic_op([tx, res, ty], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)); ttnn.synchronize_device(mesh)
        out = [ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(ty)]
        cyc = [int(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(res)]
        ref = out[0] if ref is None else ref
        diff = [int((o.view(torch.int32) != ref.view(torch.int32)).sum()) for o in out]
        err = (ref.double() / x.reshape(-1).double().exp() - 1).abs().max().item()
        bad += sum(diff) * (ex != "0") + (err > 0.01)
        print(f"EXP {name}: values that differ from the reference, per chip {diff} of {x.numel()}; cycles per vector {[round(c / TILES / 32, 2) for c in cyc]}; reference against exp {err:.4f}", flush=True)
    print("EXP", "PASS" if not bad else "FAIL", flush=True)
finally:
    close_mesh(mesh)
