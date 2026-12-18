# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused GDN decode core stage (conv, l2norm, gates, exact-state delta rule, gated norm)
against torch fp32, with real layer-0 GDN weights and random states. B users = state slots 0..B-1."""
import os
import sys
import time

import torch
import torch.nn.functional as F

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import DEFAULT_CKPT, SafetensorsMMap, gdn_recurrent, l2norm  # noqa: E402
from tt.fused.common import CBAlloc, const_tiles, core, crs, f32_bits  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/test_gdn.cpp"
EPS = 1e-6


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def sharded(t, fmt, md):
    """t: [2, R, C] per-chip tensors -> TILE DRAM interleaved, chip c gets t[c]."""
    dt = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}[fmt]
    x = ttnn.from_torch(
        t.reshape(-1, t.shape[-1]),
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def back(t, md):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()


def main():
    B = int(os.environ.get("B", "1"))
    w = SafetensorsMMap(DEFAULT_CKPT)
    p = "model.language_model.layers.0.linear_attn."
    Wqkv = w.get(p + "in_proj_qkv.weight").float()  # [8192, 2048]
    Wz = w.get(p + "in_proj_z.weight").float()  # [4096, 2048]
    Wb = w.get(p + "in_proj_b.weight").float()  # [32, 2048]
    Wa = w.get(p + "in_proj_a.weight").float()
    cw = w.get(p + "conv1d.weight").float()[:, 0, :]  # [8192, 4]
    A_log = w.get(p + "A_log").float()
    dt_bias = w.get(p + "dt_bias").float()
    nw = w.get(p + "norm.weight").float()

    torch.manual_seed(0)
    x = (torch.randn(32, 2048) * 0.5).bfloat16().float()
    qkv = x @ Wqkv.T
    z = x @ Wz.T
    bb = x @ Wb.T
    aa = x @ Wa.T
    # per-chip column layout (local): q 1024 | k 1024 | v 2048 | z 2048 | b 16 | a 16
    proj, chans, cws, zs = [], [], [], []
    for c in range(2):
        qc = slice(1024 * c, 1024 * c + 1024)
        kc = slice(2048 + 1024 * c, 2048 + 1024 * c + 1024)
        vc = slice(4096 + 2048 * c, 4096 + 2048 * c + 2048)
        idx = torch.cat([torch.arange(8192)[qc], torch.arange(8192)[kc], torch.arange(8192)[vc]])
        chans.append(idx)
        hs = slice(16 * c, 16 * c + 16)
        proj.append(torch.cat([qkv[:, idx], z[:, 2048 * c : 2048 * c + 2048], bb[:, hs], aa[:, hs]], 1))
    proj = torch.stack(proj).bfloat16().float()  # [2, 32, 6176]
    conv_state = (torch.randn(2, 3, 32, 4096) * 0.5).bfloat16().float()
    rec = torch.randn(2, 32, 16, 128, 128) * 0.02
    convw = torch.zeros(2, 4, 32, 4096)
    adt = torch.zeros(2, 32, 64)
    for c in range(2):
        convw[c, :, 0, :] = cw[chans[c]].T
        adt[c, 0, 16:32] = dt_bias[16 * c : 16 * c + 16]
        adt[c, 0, 48:64] = -A_log[16 * c : 16 * c + 16].exp()
    convw = convw.bfloat16().float()
    nwt = torch.zeros(32, 128)
    nwt[0] = nw

    # golden per chip
    gold_o, gold_S, gold_cs = [], [], []
    for c in range(2):
        pr = proj[c]
        xq = pr[:, :4096]
        hist = torch.cat([conv_state[c], xq[None]], 0)  # [4, 32, 4096]
        y = F.silu(sum(convw[c, i, 0][None, :] * hist[i] for i in range(4)))
        q = l2norm(y[:, :1024].view(32, 8, 128)).repeat_interleave(2, 1) * 128**-0.5
        k = l2norm(y[:, 1024:2048].view(32, 8, 128)).repeat_interleave(2, 1)
        v = y[:, 2048:].view(32, 16, 128)
        beta = torch.sigmoid(pr[:, 6144:6160])
        g = -A_log[16 * c : 16 * c + 16].exp() * F.softplus(pr[:, 6160:6176] + dt_bias[16 * c : 16 * c + 16])
        o = torch.zeros(32, 16, 128)
        Sn = rec[c].clone()
        for b in range(B):
            ob, Sb = gdn_recurrent(q[b : b + 1], k[b : b + 1], v[b : b + 1], g[b : b + 1], beta[b : b + 1], rec[c, b])
            o[b] = ob[0]
            Sn[b] = Sb
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * nw
        o = o * torch.sigmoid(pr[:, 4096:6144].view(32, 16, 128))
        gold_o.append(o.reshape(32, 2048))
        gold_S.append(Sn)
        gold_cs.append(hist[1:])

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        t_x = sharded(F.pad(proj, (0, 193 * 32 - 6176)), "bf16", md)
        t_cs = sharded(conv_state.reshape(2, 96, 4096), "bf16", md)
        t_cw = sharded(convw.reshape(2, 128, 4096), "bf16", md)
        t_cst = sharded(torch.stack([const_tiles()] * 2), "bf16", md)
        t_adt = sharded(adt, "fp32", md)
        t_nw = sharded(torch.stack([nwt] * 2), "bf16", md)
        t_S = sharded(rec.reshape(2, 32 * 16 * 128, 128), "fp32", md)
        t_out = sharded(torch.zeros(2, 32, 2048), "bf16", md)

        gcores = [core(h) for h in range(16)]
        cores = crs(gcores)
        cb = CBAlloc(cores)
        spec = [
            ("x", "bf16", 17),
            ("cs", "bf16", 36),
            ("cw", "bf16", 48),
            ("cst", "bf16", 76),
            ("adt", "fp32", 2),
            ("nw", "bf16", 4),
            ("y", "fp32", 12),
            ("sq", "fp32", 4),
            ("rn", "fp32", 2),
            ("qk", "fp32", 8),
            ("t", "fp32", 3),
            ("gb", "fp32", 2),
            ("qkv0", "fp32", 12),
            ("t1", "fp32", 2),
            ("sc", "fp32", 2),
            ("S", "fp32", 32),
            ("sv", "fp32", 16),
            ("vr", "fp32", 4),
            ("u", "fp32", 4),
            ("kc", "fp32", 4),
            ("sn", "fp32", 32),
            ("snv", "fp32", 16),
            ("o0", "fp32", 4),
            ("O", "fp32", 8),
            ("tmp", "fp32", 4),
            ("out", "bf16", 4),
        ]
        for name, fmt, n in spec:
            cb.add(name, fmt, n)
        print(f"L1 per GDN core for CBs: {cb.total/1024:.1f} KB")
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[cb.ids["S"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[cb.ids["sc"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        )
        cfg.unpack_to_dest_mode = modes
        nc_rt, br_rt, tr_rt = [], [], []
        for h in range(16):
            sib = md.worker_core_from_logical_core(core(h & ~1))
            nc_rt.append((core(h), [h, sib.x, sib.y]))
            br_rt.append((core(h), [h]))
            tr_rt.append((core(h), [h]))
        addrs = [t.buffer_address() for t in (t_x, t_cs, t_cw, t_cst, t_adt, t_nw, t_S)]
        named = cb.named_args() + [("sem_cs", 0)]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=cores,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=addrs + [B],
            brisc_common_runtime_args=addrs + [B, t_out.buffer_address()],
            trisc_common_runtime_args=[f32_bits(EPS), B],
            trisc_compute_config=cfg,
            unified_compile_time_core_descriptors=[],
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=nc_rt, brisc_args=br_rt, trisc_args=tr_rt
            ),
        )
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0)]
        prog = ttnn.ProgramDescriptor(kernels=ukd.get_kernel_descriptors().kernels, cbs=cb.descs, semaphores=sems)
        io = [t_x, t_cs, t_cw, t_cst, t_adt, t_nw, t_S, t_out]
        t0 = time.time()
        ttnn.generic_op(io, prog)
        ttnn.synchronize_device(md)
        print(f"first run (incl. compile) {time.time()-t0:.1f} s")
        out = back(t_out, md).view(2, 32, 2048)
        S = back(t_S, md).view(2, 32, 16, 128, 128)
        cs = back(t_cs, md).view(2, 3, 32, 4096)
        ok = True
        for c in range(2):
            po = pcc(out[c, :B], gold_o[c][:B])
            ps = pcc(S[c, :B], gold_S[c][:B])
            se = ((S[c, :B] - gold_S[c][:B]).norm() / gold_S[c][:B].norm()).item()
            cse = (cs[c] - gold_cs[c]).abs().max().item()
            untouched = (S[c, B:] - rec[c, B:]).abs().max().item() if B < 32 else 0.0
            print(
                f"chip{c}: out pcc {po:.6f} maxabs {(out[c,:B]-gold_o[c][:B]).abs().max():.4f} | "
                f"state pcc {ps:.7f} rel {se:.2e} | conv state maxabs {cse:.4f} | other slots d {untouched:.1e}"
            )
            ok &= po > 0.999 and ps > 0.99999
        print("PASS" if ok else "FAIL")
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
