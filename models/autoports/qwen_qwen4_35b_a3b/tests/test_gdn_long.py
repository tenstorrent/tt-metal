# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The prefill GDN op (ttnn.transformer.chunk_gated_delta_rule, as tt/prefill.py calls it) over the 32K long prompt,
layer 0, chip-0 heads, fed the fp32 reference q / k / v / g / beta (tests/gdn_long_ref.py), in chunks with the
state carried on device; S rel vs the fp32 reference (S_ref) and vs the reference fed bf16 q / k / v (S_ref16, what
the op sees) at each checkpoint, per variant (call geometry, program, WY inverse, chunk size).
  SNAPSHOT=1 tools/devjob.sh gdn_long 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_gdn_long
"""
from __future__ import annotations

import argparse
import json
import os

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import fused_const_tiles

INP = "/home/ubuntu/bringup/ref/gdn_long_bisect/pf/l0_inputs.pt"
T = ttnn.transformer


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=INP)
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--kroot",
        default="",
        help="cwd for the run: a tree with modified GDN op kernels at their ttnn "
        "relative paths (resolved before TT_METAL_HOME); pair with a private TT_METAL_CACHE",
    )
    a = ap.parse_args()
    if a.kroot:
        os.chdir(a.kroot)
    d = torch.load(a.inp)
    N = d["q"].shape[0]
    ck = sorted(d["S_ref"])
    mesh = open_mesh()
    res = {}
    try:
        rep = ttnn.ReplicateTensorToMesh(mesh)
        up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh,  # noqa: E731
                                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip
        consts = fused_const_tiles(mesh)
        ph = getattr(T, "ChunkGdnPhasedProgramConfig", None) or ttnn.ChunkGdnPhasedProgramConfig
        wy = getattr(T, "ChunkGdnWyInverse", None) or ttnn.ChunkGdnWyInverse
        V = {  # name: (call length, kwargs)
            "c8192": (8192, {}),
            "c1024": (1024, {}),
            "c32768": (32768, {}),
            "c8192_horner": (8192, dict(wy_inverse=wy.HORNER)),
            "c8192_phased": (8192, dict(program_config=ph())),
            "c8192_phased_horner": (8192, dict(program_config=ph(), wy_inverse=wy.HORNER)),
            "c8192_noconsts": (8192, dict(consts=False)),
            "c8192_cs64": (8192, dict(consts=False, chunk_size=64)),
            "ours_c8192": (8192, dict(ours=True)),  # tt/gdn_chunk.py (Opts.gdn_fp32_state)
            "ours_c1024": (1024, dict(ours=True)),
        }
        gdnc = None
        for name, (CL, kw) in V.items():
            if a.variants and name not in a.variants:
                continue
            kw = dict(kw)
            use_c = kw.pop("consts", True)
            cs = kw.pop("chunk_size", 32)
            ours = kw.pop("ours", False)
            if ours and gdnc is None:
                from models.autoports.qwen_qwen4_35b_a3b.tt.gdn_chunk import GdnChunkFp32

                gdnc = GdnChunkFp32(mesh)
            S = up(torch.zeros(1, 8, 128, 128), ttnn.float32)
            out = {}
            try:
                for p in range(0, N, CL):
                    sl = slice(p, p + CL)
                    q = up(d["q"][sl][None].contiguous(), ttnn.bfloat16)
                    k = up(d["k"][sl][None].contiguous(), ttnn.bfloat16)
                    v = up(d["v"][sl][None].contiguous(), ttnn.bfloat16)
                    g = up(d["g"][sl][None].contiguous(), ttnn.float32)
                    b = up(d["beta"][sl][None].contiguous(), ttnn.float32)
                    if use_c:
                        kw.update(eye=consts[0], tril=consts[1], ones=consts[2], masks=consts[3])
                    if ours:
                        o, S1 = gdnc.run(q, k, v, g, b, S, consts)
                    else:
                        o, S1 = T.chunk_gated_delta_rule(q, k, v, g, b, scale=128**-0.5, initial_state=S,
                                                     output_final_state=True, chunk_size=cs, output_head_major=True,
                                                     **kw)  # fmt: skip
                    for t in (q, k, v, g, b, o, S):
                        ttnn.deallocate(t)
                    S = S1
                    n = p + CL
                    if n in d["S_ref"]:
                        Sh = ttnn.to_torch(ttnn.get_device_tensors(S)[0]).float().reshape(8, 128, 128)
                        out[n] = dict(ref=rel(Sh, d["S_ref"][n]), ref16=rel(Sh, d["S_ref16"][n]),
                                      heads16=[round(rel(Sh[h], d["S_ref16"][n][h]), 4) for h in range(8)])  # fmt: skip
                ttnn.deallocate(S)
            except Exception as e:  # noqa: BLE001  (a variant the op refuses: report and go on)
                print(f"{name}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
                continue
            res[name] = out
            for n, r in out.items():
                print(f"{name:20s} n {n:6d}: S rel vs fp32 ref {r['ref']:.5f}, vs bf16-qkv ref {r['ref16']:.5f}; "
                      f"per head {r['heads16']}", flush=True)  # fmt: skip
        if (
            gdnc is not None
        ):  # o of one 2048-token call from zero state: ours vs the stock op (state drift is small here)
            sl = slice(0, 2048)
            args = [up(d[n][sl][None].contiguous(), ttnn.bfloat16) for n in ("q", "k", "v")]
            args += [up(d[n][sl][None].contiguous(), ttnn.float32) for n in ("g", "beta")]
            S = up(torch.zeros(1, 8, 128, 128), ttnn.float32)
            o1, f1 = gdnc.run(*args, S, consts)
            o2, f2 = T.chunk_gated_delta_rule(*args, scale=128**-0.5, initial_state=S, output_final_state=True,
                                              chunk_size=32, output_head_major=True, eye=consts[0], tril=consts[1],
                                              ones=consts[2], masks=consts[3])  # fmt: skip
            h = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
            r = dict(o=rel(h(o1), h(o2)), S=rel(h(f1), h(f2)))
            print(f"one 2048 call, ours vs stock: o rel {r['o']:.2e}, S rel {r['S']:.2e}")
            res["ours_vs_stock_2048"] = r
            ok = r["o"] < 1e-2
            print("PASS" if ok else "FAIL")
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
