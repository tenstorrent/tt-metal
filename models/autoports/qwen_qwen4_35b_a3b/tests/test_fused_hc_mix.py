# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused HC-mix stage against torch fp32 with real layer-0 weights."""
import os
import sys
import time

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import DEFAULT_CKPT, SafetensorsMMap  # noqa: E402
from tt.fused.common import CBAlloc, all_cores, const_tiles, core, crs, f32_bits, tile_row_tensor  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/test_hc_mix.cpp"


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def golden(x, nw, wd, winj, wu, eps=1e-6):
    T = x.shape[0]
    xs = x.view(T, 4, 2048)
    xn = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)).reshape(T, 8192) * (1 + nw)
    h = torch.nn.functional.silu(xn @ wd.T / 4)
    g = torch.sigmoid(h @ wu.T).view(T, 4, 2048)
    mixed = (g * xn.view(T, 4, 2048)).mean(1)
    inj = 2 * torch.sigmoid(xn @ winj.T / 4)
    return mixed, inj


def main():
    B = int(os.environ.get("B", "32"))
    w = SafetensorsMMap(DEFAULT_CKPT)
    p = "model.language_model.layers.0.attn_hyper_connection."
    nw = w.get(p + "hc_norm.weight").float()
    wd = w.get(p + "input_mix_weight_down.weight").float()
    winj = w.get(p + "block_inject_weight.weight").float()
    wu = w.get(p + "input_mix_weight_up.weight").float()
    torch.manual_seed(0)
    x = torch.zeros(32, 8192)
    x[:B] = torch.randn(B, 8192) * torch.linspace(0.2, 3.0, 8192)
    x = x.bfloat16().float()
    gm, ginj = golden(x, nw, wd, winj, wu)

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        t_x = tile_row_tensor(x, "bf16", md)
        t_cst = tile_row_tensor(const_tiles(), "bf16", md)
        nwt = torch.zeros(32, 8192)
        nwt[0] = 1 + nw
        t_nw = tile_row_tensor(nwt, "bf16", md)
        wdT = torch.zeros(8192, 288)
        wdT[:, :256] = wd.T
        wdT[:, 256:260] = winj.T
        t_wd = tile_row_tensor(wdT, "bfp8", md)
        t_wu = tile_row_tensor(wu.T.contiguous(), "bfp8", md)
        t_out = tile_row_tensor(torch.zeros(32, 2048), "bf16", md)
        t_inj = tile_row_tensor(torch.zeros(32, 128), "bf16", md)
        t_dbg = tile_row_tensor(torch.zeros(32, 32 * 20), "bf16", md)

        cores_all = all_cores()
        cb = CBAlloc(cores_all)
        for name, fmt, n in [
            ("x", "bf16", 4),
            ("cst", "bf16", 12),
            ("nw", "bf16", 4),
            ("wd", "bfp8", 36),
            ("wu", "bfp8", 32),
            ("sq", "fp32", 4),
            ("ss", "fp32", 1),
            ("ssr", "fp32", 8),
            ("ssl", "fp32", 1),
            ("r", "bf16", 4),
            ("xn", "bf16", 4),
            ("dp", "fp32", 9),
            ("dpr", "fp32", 72),
            ("dl", "fp32", 9),
            ("h", "bf16", 8),
            ("inj", "bf16", 4),
            ("g", "bf16", 4),
            ("bin", "bf16", 1),
            ("hs", "fp32", 16),
            ("tmp", "bf16", 4),
        ]:
            cb.add(name, fmt, n)
        sems = {"sem_ss": 0, "sem_dp": 1, "sem_r": 2, "sem_h": 3}
        hc_cores = [core(j) for j in range(64)]
        leaders = [core(j) for j in range(0, 64, 8)]
        hub = core(109)
        hub_noc = md.worker_core_from_logical_core(hub)
        m0 = md.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        m1 = md.worker_core_from_logical_core(ttnn.CoreCoord(10, 5))
        common_nc = [
            t_x.buffer_address(),
            t_cst.buffer_address(),
            t_nw.buffer_address(),
            t_wd.buffer_address(),
            t_wu.buffer_address(),
        ]
        common_br = common_nc + [
            t_out.buffer_address(),
            t_inj.buffer_address(),
            m0.x,
            m0.y,
            m1.x,
            m1.y,
            66,
            hub_noc.x,
            hub_noc.y,
        ]
        rt = []
        for j in range(64):
            lead = md.worker_core_from_logical_core(core((j // 8) * 8))
            rt.append((core(j), [j, lead.x, lead.y]))
        rt.append((hub, [0, 0, 0]))
        named = cb.named_args() + list(sems.items())
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=cores_all,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=common_nc,
            brisc_common_runtime_args=common_br,
            trisc_common_runtime_args=[f32_bits(1e-6)],
            trisc_compute_config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
            unified_compile_time_core_descriptors=[
                UnifiedCompileTimeCoreDescriptor("is_hc", crs(hc_cores), 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_leader", crs(leaders), 1, 0),
                UnifiedCompileTimeCoreDescriptor("is_hub", crs([hub]), 1, 0),
            ],
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(ncrisc_args=rt, brisc_args=rt),
        )
        sem_descs = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores_all, initial_value=0) for i in sems.values()]
        prog = ttnn.ProgramDescriptor(kernels=ukd.get_kernel_descriptors().kernels, cbs=cb.descs, semaphores=sem_descs)
        print(f"L1 per core for CBs: {cb.total/1024:.1f} KB")
        io = [t_dbg, t_x, t_cst, t_nw, t_wd, t_wu, t_inj, t_out]
        ttnn.generic_op(io, prog)
        ttnn.synchronize_device(md)
        t0 = time.time()
        for _ in range(int(os.environ.get("NREP", "20"))):
            ttnn.generic_op(io, prog)
        ttnn.synchronize_device(md)
        print(f"avg wall per program (untraced, incl. dispatch): {(time.time()-t0)/20*1e6:.1f} us")
        out = ttnn.to_torch(t_out, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))
        inj = ttnn.to_torch(t_inj, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))
        dbg = ttnn.to_torch(t_dbg, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
        print(
            "dbg shape",
            dbg.shape,
            "abs sum per dev",
            dbg[:32].abs().sum(),
            dbg[32:].abs().sum(),
            "addr",
            t_dbg.buffer_address(),
            t_out.buffer_address(),
        )
        dbg = dbg[:32]
        T = 32
        xs = x.view(T, 4, 2048)
        rr = torch.rsqrt(xs.pow(2).mean(-1) + 1e-6)
        xn = (xs * rr[..., None]).reshape(T, 8192) * (1 + nw)
        hh = torch.nn.functional.silu(xn @ wd.T / 4)
        print("r   pcc", pcc(dbg[:B, 0:128].view(B, 4, 32)[:, :, 0], rr[:B]), dbg[0, 0:128].view(4, 32)[:, 0], rr[0])
        print("h   pcc", pcc(dbg[:B, 128:384], hh[:B]))
        xnj = xn.view(T, 4, 64, 32)[:, :, 0, :].reshape(T, 128)
        print("xn0 pcc", pcc(dbg[:B, 384:512], xnj[:B]))
        print("x0  pcc", pcc(dbg[:B, 512:640], x.view(T, 4, 64, 32)[:, :, 0, :].reshape(T, 128)[:B]))
        for d in range(2):
            o = out[d * 32 : (d + 1) * 32].float()
            ij = inj[d * 32 : (d + 1) * 32].float().view(32, 4, 32)[:, :, 0]
            print(
                f"dev{d}: mixed pcc {pcc(o[:B], gm[:B]):.6f} maxabs {(o[:B]-gm[:B]).abs().max():.4f} "
                f"| inject pcc {pcc(ij[:B], ginj[:B]):.6f} maxabs {(ij[:B]-ginj[:B]).abs().max():.4f}"
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
