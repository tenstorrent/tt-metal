#!/usr/bin/env python3
"""Why a QSA one-shot chunk degrades when the context bucket exceeds the chunk (Tp=2560, Lb=4096 vs Lb=2560):
checks topk thresholds of a causal score matrix and chunked SDPA (flexible start, additive mask) at both widths.
Run through tools/devjob.sh: python -u tests/debug_ctx_bucket.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402


def dev(md, t, dt=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dt, layout=layout, device=md, mesh_mapper=ttnn.ReplicateTensorToMesh(md))


def host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def main():
    md = open_q4_mesh()
    torch.manual_seed(0)
    Sq = 2560
    try:
        # ---- topk threshold
        for NB in (640, 1024):
            s = torch.randn(Sq, NB)
            r = torch.arange(Sq)[:, None]
            g = torch.arange(NB)[None, :]
            s[g >= (r + 1) // 4] = float("-inf")
            sb = s.bfloat16()
            vals, _ = ttnn.topk(dev(md, sb.reshape(1, 1, Sq, NB)), 512, dim=-1, largest=True, sorted=True)
            thr = host(vals)[0, 0, :, 511]
            ref = torch.topk(sb.float(), 512, dim=-1).values[:, 511]
            bad = ~((thr == ref) | (torch.isinf(thr) & torch.isinf(ref)))
            print(f"[topk] NB={NB}: rows with wrong threshold {int(bad.sum())} / {Sq}", flush=True)
        # ---- chunked SDPA, flexible start 0, zero additive mask, page table width 40 vs 64
        nh, hd, B = 8, 256, 64
        nblk = 80
        K = torch.randn(nblk, 1, B, hd).bfloat16()
        V = torch.randn(nblk, 1, B, hd).bfloat16()
        q = torch.randn(1, nh, Sq, hd).bfloat16()
        Kd, Vd, qd = dev(md, K), dev(md, V), dev(md, q)
        cs = dev(md, torch.tensor([0], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        outs = {}
        masks_h = {}
        for npages in (40, 64):
            pt = torch.arange(npages, dtype=torch.int32)
            pt[40:] = 39
            ptd = dev(md, pt.reshape(1, npages), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
            Lv = npages * B
            al = torch.rand(Sq, Lv) < 0.5
            al |= torch.eye(Sq, Lv, dtype=torch.bool)
            mh = torch.where(al, 0.0, -1.0e4)
            masks_h[npages] = mh
            mask = dev(md, mh.reshape(1, 1, Sq, Lv).bfloat16())
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=md.compute_with_storage_grid_size(),
                q_chunk_size=128,
                k_chunk_size=128,
                exp_approx_mode=False,
            )
            cc = ttnn.init_device_compute_kernel_config(
                md.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            for name, m in (("mask", mask), ("nomask", None)):
                o = ttnn.transformer.chunked_scaled_dot_product_attention_ext(
                    qd,
                    Kd,
                    Vd,
                    ptd,
                    chunk_start_idx_tensor=cs,
                    attn_mask=m,
                    scale=hd**-0.5,
                    program_config=pc,
                    compute_kernel_config=cc,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                outs[(npages, name)] = host(o)
        Kf = K.float().reshape(-1, hd)[:Sq]
        Vf = V.float().reshape(-1, hd)[:Sq]
        sc = (q.float()[0] @ Kf.T) * hd**-0.5
        sc = sc.masked_fill(torch.triu(torch.ones(Sq, Sq, dtype=torch.bool), 1), float("-inf"))
        ref = torch.softmax(sc, -1) @ Vf
        for k, o in outs.items():
            r = ref
            if k[1] == "mask":
                scm = sc + masks_h[k[0]][:, :Sq]
                r = torch.softmax(scm, -1) @ Vf
            err = (o[0] - r).abs().max().item()
            print(f"[sdpa] npages={k[0]} {k[1]}: max abs err vs torch {err:.4f}", flush=True)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
