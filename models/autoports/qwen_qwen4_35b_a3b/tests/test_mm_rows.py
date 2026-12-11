# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Is a prefill matmul's result per row independent of the padded row count? For each layer-0 weight: ttnn.matmul
(auto config) at M=512 vs at M=256 (rows 0..255), and pinned 2D-mcast configs (in0_block_w candidates) vs the auto
M=512 result. A config that equals auto-512 at both M makes the 256 bucket bitwise for that matmul."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

DRAM = ttnn.DRAM_MEMORY_CONFIG


def pc(gx, gy, M, N, ibw):
    Mt, Nt = M // 32, N // 32
    pcn, pcm = -(-Nt // gx), -(-Mt // gy)
    sbw = max(d for d in (1, 2, 3, 4) if pcn % d == 0)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=ibw,
        out_subblock_h=1,
        out_subblock_w=sbw,
        out_block_h=pcm,
        out_block_w=pcn,
        per_core_M=pcm,
        per_core_N=pcn,
        transpose_mcast=False,
        fused_activation=None,
    )


def main():
    mesh = open_mesh()
    try:
        pf = PF.Prefill(mesh, layers=[0], head=False)
        cfg = PF._cfg()
        g = mesh.compute_with_storage_grid_size()
        torch.manual_seed(0)
        for L, name, odt, fid in ((0, "gdn_in", ttnn.bfloat16, "hifi4"), (0, "gdn_out", ttnn.float32, "hifi4"),
                                  (0, "router", ttnn.float32, "hifi4"), (0, "sh_gate", ttnn.float32, "hifi4"),
                                  (0, "sh_gu", ttnn.float32, "hifi4"), (0, "sh_dn", ttnn.float32, "hifi4")):  # fmt: skip
            w = pf.w[L].get(name)
            if w is None:
                print(f"{name}: no weight", flush=True)
                continue
            K, N = w.shape[-2], w.shape[-1]
            x = ttnn.from_torch(torch.randn(1, 1, 512, K) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM)  # fmt: skip
            x2 = ttnn.slice(x, (0, 0, 0, 0), (1, 1, 256, K))
            rd = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()[..., :256, :]  # noqa: E731
            ck_ = cfg[fid]
            ref = rd(ttnn.matmul(x, w, dtype=odt, compute_kernel_config=ck_, memory_config=DRAM))
            a256 = rd(ttnn.matmul(x2, w, dtype=odt, compute_kernel_config=ck_, memory_config=DRAM))
            line = [f"{name} K{K} N{N} {w.dtype}: auto256==auto512 {torch.equal(ref, a256)}"]
            Kt = K // 32
            for ibw in [d for d in (1, 2, 4, 8, 16) if Kt % d == 0]:
                try:
                    p5 = rd(ttnn.matmul(x, w, dtype=odt, compute_kernel_config=ck_, memory_config=DRAM,
                                        program_config=pc(g.x, g.y, 512, N, ibw)))  # fmt: skip
                    p2 = rd(ttnn.matmul(x2, w, dtype=odt, compute_kernel_config=ck_, memory_config=DRAM,
                                        program_config=pc(g.x, g.y, 256, N, ibw)))  # fmt: skip
                    line.append(f"ibw{ibw}: p512==auto512 {torch.equal(p5, ref)} p256==auto512 {torch.equal(p2, ref)}")
                except Exception as e:  # noqa: BLE001
                    line.append(f"ibw{ibw}: {type(e).__name__} {str(e)[:80]}")
            print(" | ".join(line), flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
