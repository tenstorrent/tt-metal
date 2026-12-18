#!/usr/bin/env python3
"""Op-level check of the QWEN4_PF_NULLNORM perturbation: Qwen4Prefill.norm (ttnn.rms_norm) and norm_alt (other
summation order) vs an fp64 rms_norm on the HC norm's shapes (fp32 x [1,1,T,2048], gamma [32,2048]).
Run through tools/devjob.sh: python -u tests/debug_null_norm.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tt"))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, os.path.join(HERE, ".."))

from prefill import Qwen4Prefill  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402


class _Cfg:
    eps = 1e-6


def main():
    md = open_q4_mesh()
    try:
        P = Qwen4Prefill.__new__(Qwen4Prefill)
        P.cfg = _Cfg()
        P.cc_norm = ttnn.init_device_compute_kernel_config(  # as Qwen4Prefill.cc_norm
            md.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        rep = ttnn.ReplicateTensorToMesh(md)
        up = lambda t: ttnn.from_torch(  # noqa: E731
            t,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            mesh_mapper=rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()  # noqa: E731
        torch.manual_seed(0)
        x = torch.randn(1, 1, 512, 2048) * torch.rand(1, 1, 512, 1) * 30
        gm = 1 + 0.2 * torch.randn(32, 2048)
        ref = x.double() * torch.rsqrt((x.double() ** 2).mean(-1, keepdim=True) + 1e-6) * gm[0].double()

        def alt2(x_, g_):
            P.null_norm = 2
            o_ = P.norm_alt(x_, g_)
            P.null_norm = 1
            return o_

        P.null_norm = 1
        for nm, f in (("rms_norm", P.norm), ("norm_alt", P.norm_alt), ("norm_alt bf16-rounded (NULLNORM=2)", alt2)):
            o = host(f(up(x), up(gm)))
            e = o - ref
            print(
                f"[null-norm] {nm}: rel err vs fp64 {(e.norm() / ref.norm()).item():.3e}, max |err| "
                f"{e.abs().max().item():.3e}",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
