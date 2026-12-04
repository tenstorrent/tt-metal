# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GDN stage timing harness: per-step µs (stage looped REPS times inside one program) vs the stage's floor, with
optional ablations (kernels/stages/gdn.hpp GDN_ABL: 1 no SFPU math, 2 no pass1/2, 4 no reader scatter, 8 no state DMA).
  tools/devjob.sh gdn_time 600 python models/autoports/qwen_qwen4_35b_a3b/tests/time_mk_gdn.py --B 1 32 --abl 0 1 8
"""

import argparse

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt.mk import gdn_ref as R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, nargs="+", default=[1, 32])
    p.add_argument("--abl", type=int, nargs="+", default=[0])
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--max-cores", type=int, nargs="+", default=[None])
    p.add_argument("--timeline", action="store_true")
    p.add_argument("--perm", action="store_true")  # in_perm: fp32 input, columns permuted (scatter-free reader)
    p.add_argument("--split", type=int, nargs="+", default=[None])
    a = p.parse_args()
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnStage, floor_us

    params = dict(conv_w=torch.randn(2048, 4) * 0.02, A_log=torch.rand(8) * 3, dt_bias=torch.randn(8),
                  norm_w=torch.ones(128))  # fmt: skip
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1))
    try:
        st = GdnStage(mesh, params, in_perm=a.perm)
        for B in a.B:
            conv = torch.randn(B, 2048, 3)
            S = torch.randn(B, 8, 128, 128) * 0.02
            rec_t, s_t = st.make_state(conv, S)
            out = st.output(B)
            x = torch.randn(B, R.WIDTH)
            if a.perm:
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_layout import in_proj_perm

                x = x[:, in_proj_perm()]
            xt = ttnn.from_torch(x.reshape(1, 1, B, R.WIDTH), dtype=ttnn.float32 if a.perm else ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
            fl = floor_us(B)
            if a.timeline:
                for mc, spl in [(m, q) for m in a.max_cores for q in a.split]:
                    st(xt, rec_t, s_t, out, B=B, max_cores=mc, split=spl)  # compile / warm
                    asg, t = st.timeline(xt, rec_t, s_t, out, B=B, max_cores=mc, split=spl)
                    print(
                        f"TIMELINE B={B} cores={len(asg)} split={st.split(B, mc, spl)} (cycles from first reader start)"
                    )
                    for i in range(min(len(asg), 16)):
                        nb = asg[i][5]
                        r = [int(t[i, 0])] + [int(t[i, 1 + 3 * j + k]) for j in range(nb) for k in range(3)]
                        c = [int(t[i, 32])] + [int(t[i, 33 + 3 * j + k]) for j in range(nb) for k in range(3)]
                        w = [int(t[i, 64])] + [int(t[i, 65 + j]) for j in range(nb)] + [int(t[i, 127])]
                        print(f"  core {i:3d} nb={nb} R(start,[in,scat,st]*) {r}  C(start,[W1,W25,W6]*) {c}  W {w}")
                    print(f"  max writer end {int(t[:, 127].max())} cycles; median {int(t[:, 127].median())}")
            for mc, spl in [(m, q) for m in a.max_cores for q in a.split]:
                for abl in a.abl:
                    us = st.time_us(xt, rec_t, s_t, out, B=B, reps=a.reps, max_cores=mc, abl=abl, split=spl)
                    print(f"TIME B={B} cores={st.n_cores(B, mc, spl)} split={st.split(B, mc, spl)} abl={abl}: "
                          f"{us:.2f} us/step; DRAM floor "
                          f"{fl['dram_us']:.2f} us -> {fl['dram_us'] / us:.2f}")  # fmt: skip
            for t in (xt, rec_t, s_t, out):
                ttnn.deallocate(t)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
