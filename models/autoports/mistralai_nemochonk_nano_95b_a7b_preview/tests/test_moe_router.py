"""Device test of the router stage (tt/moe/kernels/router_stage.hpp) on real gate weights and biases of one block:
sigmoid + bias on the SFPU, two-level top-10 (4 x 128 -> 40 -> 10) and one-level top-10 on a RISC-V, vs fp32 torch.

python tests/test_moe_router.py [--block 3] [--n 16]
"""
import argparse
import os
from pathlib import Path

import torch

import ttnn
import ttnn._ttnn as _T
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt

OPT = getattr(_T.program_spec.KernelBuildOptLevel, os.environ.get("NEMO_OPT", "O3"))  # router DM kernel

KDIR = Path(__file__).resolve().parents[1] / "tt" / "moe" / "kernels"
CB_LOGIT, CB_BIAS, CB_P, CB_KEY, CB_SCR = 0, 1, 2, 3, 4
NT = 16


def program(logit_t, bias_t, out_t):
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    t1x32 = ttnn.TileDescriptor(ttnn.Tile([1, 32]))

    def cb(idx, dt, page, n, tile=None):
        f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page, tile=tile) if tile else \
            ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=page * n, core_ranges=crs, format_descriptors=[f])

    cbs = [cb(CB_LOGIT, ttnn.float32, 128, NT, t1x32), cb(CB_BIAS, ttnn.float32, 128, NT, t1x32),
           cb(CB_P, ttnn.float32, 128, NT, t1x32), cb(CB_KEY, ttnn.float32, 128, NT, t1x32),
           cb(CB_SCR, ttnn.uint32, 8192, 1)]
    ra, wa, ca = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ra[0][0] = [logit_t.buffer_address(), bias_t.buffer_address()]
    wa[0][0] = [out_t.buffer_address()]
    ca[0][0] = []
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_LOGIT] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[CB_BIAS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    ks = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_router_reader.cpp"), core_ranges=crs,
                              compile_time_args=[CB_LOGIT, CB_BIAS, NT], runtime_args=ra,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_router_writer.cpp"), core_ranges=crs,
                              compile_time_args=[CB_P, CB_KEY, CB_SCR, NT], runtime_args=wa,
                              config=ttnn.WriterConfigDescriptor(), opt_level=OPT),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_router_compute.cpp"), core_ranges=crs,
                              compile_time_args=[CB_LOGIT, CB_BIAS, CB_P, CB_KEY, NT], runtime_args=ca, config=cc),
    ]
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)


def ref_route(r, b):
    p = torch.sigmoid(r.float())
    key = p + b.float()
    order = torch.sort(-key, stable=True).indices
    ids = order[:10]
    w = p[ids] / p[ids].sum() * 3.16
    return ids, w, p, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    blk = ckpt.blocks()[a.block]
    pre = ckpt.sub(blk, "ffn")
    wg = ckpt.linear(pre + "gate")  # [512, 3072]
    bias = ckpt.vec(pre + "router_biases")
    nw = ckpt.vec(pre + "shortcut_moe_pre_norm.weight")
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*[int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x")]))
    fails = 0
    try:
        rep = ttnn.ReplicateTensorToMesh(mesh)
        mk = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep,
                                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bias_t = mk(bias.reshape(1, 512), ttnn.float32)
        out_t = mk(torch.zeros(1, 2048, dtype=torch.int32), ttnn.uint32)
        for s in range(a.n):
            torch.manual_seed(s)
            c = torch.randn(ckpt.D)
            u = (c * torch.rsqrt(c.pow(2).mean() + 1e-5) * nw).bfloat16().float()
            r = (wg.double() @ u.double()).float()
            logit_t = mk(r.reshape(1, 512), ttnn.float32)
            ttnn.generic_op([logit_t, bias_t, out_t], program(logit_t, bias_t, out_t))
            o = ttnn.to_torch(ttnn.get_device_tensors(out_t)[0]).reshape(-1)
            ids_ref, w_ref, p_ref, key_ref = ref_route(r, bias)
            ids2 = o[0:10].long()
            w2 = o[16:26].view(torch.float32)
            ids1 = o[32:42].long()
            p_dev = o[512:1024].view(torch.float32)
            key_dev = o[1024:1536].view(torch.float32)
            perr = ((p_dev - p_ref).abs() / p_ref.abs()).max().item()
            kerr = (key_dev - key_ref).abs().max().item()
            werr = ((w2 - w_ref).abs() / w_ref.abs()).max().item()
            # the device's own top-10 of its own keys (checks the RISC-V selection exactly)
            ids_own = torch.sort(-key_dev, stable=True).indices[:10]
            ok_sel = torch.equal(ids2, ids_own) and torch.equal(ids1, ids_own)
            ok_ref = torch.equal(ids2, ids_ref)
            margin = (key_ref[ids_ref[-1]] - key_ref[torch.sort(-key_ref, stable=True).indices[10]]).item()
            ticks = o[64:67].tolist()
            print(f"RES seed {s}: sel_exact {ok_sel} ids==fp32 {ok_ref} (10th margin {margin:.2e}) p relerr {perr:.2e} "
                  f"key abserr {kerr:.2e} w relerr {werr:.2e} ticks {ticks}", flush=True)
            fails += (not ok_sel) + (not ok_ref and margin > 4 * kerr)
            ttnn.deallocate(logit_t)
    finally:
        ttnn.close_mesh_device(mesh)
    print("RES", "PASS" if fails == 0 else f"FAIL {fails}")


if __name__ == "__main__":
    main()
