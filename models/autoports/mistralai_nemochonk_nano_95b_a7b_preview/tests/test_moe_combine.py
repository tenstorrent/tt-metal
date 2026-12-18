"""Device test of the combine stage (tt/moe/kernels/combine_stage.hpp): sum of N worker partials, chip-order sum of 4
chip partials, routed_expert_norm RMSNorm -> bf16, vs fp32 torch on real norm weights.

python tests/test_moe_combine.py [--parts 32] [--block 3]
"""
import argparse
import os
from pathlib import Path

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt

KDIR = Path(__file__).resolve().parents[1] / "tt" / "moe" / "kernels"
(CB_PART, CB_REMOTE, CB_G, CB_SCALER, CB_TS, CB_SUM, CB_CHIPS, CB_R, CB_SQ, CB_S, CB_RN) = range(11)


def program(part_t, remote_t, g_t, out_t, n_parts, my_slot):
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])

    def cb(idx, dt, page, n):
        return ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)])

    F, B = ttnn.float32, ttnn.bfloat16
    cbs = [cb(CB_PART, F, 4096, n_parts), cb(CB_REMOTE, F, 4096, 3), cb(CB_G, F, 4096, 1), cb(CB_SCALER, B, 2048, 1),
           cb(CB_TS, ttnn.uint32, 64, 1), cb(CB_SUM, F, 4096, 1), cb(CB_CHIPS, F, 4096, 4), cb(CB_R, F, 4096, 1),
           cb(CB_SQ, F, 4096, 1), cb(CB_S, F, 4096, 1), cb(CB_RN, B, 2048, 1)]
    ra, wa, ca = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ra[0][0] = [part_t.buffer_address(), remote_t.buffer_address(), g_t.buffer_address()]
    wa[0][0] = [out_t.buffer_address(), my_slot]
    ca[0][0] = []
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    ks = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_combine_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_PART, CB_REMOTE, CB_G, CB_SCALER, CB_TS, n_parts],
                              runtime_args=ra, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_combine_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_SUM, CB_REMOTE, CB_CHIPS, CB_RN, CB_TS], runtime_args=wa,
                              config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_combine_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_PART, CB_SUM, CB_CHIPS, CB_R, CB_SQ, CB_S, CB_SCALER, CB_G, CB_RN,
                                                 n_parts], runtime_args=ca, config=cc),
    ]
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)


def pad4k(v):  # [n, 768] -> [n, 1024] (4th face zero)
    return torch.cat([v, torch.zeros(v.shape[0], 256)], dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, default=32)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    pre = ckpt.sub(ckpt.blocks()[a.block], "ffn")
    g = ckpt.vec(pre + "routed_expert_norm.weight")
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*[int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x")]))
    ok = True
    try:
        rep = ttnn.ReplicateTensorToMesh(mesh)
        mk = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep,
                                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
        g_t = mk(pad4k(g.reshape(1, 768)), ttnn.float32)
        out_t = mk(torch.zeros(1, 1024 + 32, dtype=torch.bfloat16), ttnn.bfloat16)
        for s in range(a.n):
            torch.manual_seed(s)
            # partials with cancellation: realistic routed latent magnitudes ~ O(1..10)
            parts = torch.randn(a.parts, 768) * (3.0 / a.parts ** 0.5) * (1 + torch.rand(1, 768) * 4)
            remote = torch.randn(3, 768) * 3.0
            my_slot = s % 4
            part_t = mk(pad4k(parts), ttnn.float32)
            rem_t = mk(pad4k(remote), ttnn.float32)
            ttnn.generic_op([part_t, rem_t, g_t, out_t], program(part_t, rem_t, g_t, out_t, a.parts, my_slot))
            o = ttnn.to_torch(ttnn.get_device_tensors(out_t)[0]).reshape(-1)
            rn = o[:768].float()
            ticks = o[1024:1056].contiguous().view(torch.int32)[:4].tolist()
            local = parts.double().sum(0)
            chips = [None] * 4
            rr = iter(remote.double())
            for c in range(4):
                chips[c] = local if c == my_slot else next(rr)
            r = sum(chips)
            ref = (r * torch.rsqrt(r.pow(2).mean() + 1e-5) * g.double()).float()
            rel = ((rn - ref).norm() / ref.norm()).item()
            gain = float((rn * ref).sum() / (ref * ref).sum())
            t_in, t_sum, t_chips, t_rn = ticks
            print(f"RES seed {s} parts {a.parts}: rn rel {rel:.3e} gain {gain:.5f} max abs {(rn - ref).abs().max():.3e} "
                  f"| ticks local-sum {t_sum - t_in} chips->rn {t_rn - t_chips}", flush=True)
            ok &= rel < 8e-3 and abs(gain - 1) < 2e-3
            ttnn.deallocate(part_t)
            ttnn.deallocate(rem_t)
    finally:
        ttnn.close_mesh_device(mesh)
    print("RES", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
