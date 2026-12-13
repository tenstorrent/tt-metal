# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Non-causal SDPA with one K chunk per Q chunk: K and V stay resident across a core's consecutive
Q chunks of one head (the reader reads them once per head segment, compute pops them at the head change); a core's
K/V chain segment (its first) keeps the chain's per Q chunk relay. Cores whose Q range covers parts of two or three
heads, heads of one Q chunk, grouped K/V heads, padded K, chains beside resident segments, the fused QKV input with a
mask and its block map, float32 and bfloat16 sums; against torch. TT_METAL_SDPA_KV_RESIDENT=0 turns
residency off (the outputs are the same bit for bit)."""

import pytest
import torch

import ttnn


def block_map(vis, qc, kc):
    b, _, sq, sk = vis.shape
    nq, nk = -(-sq // qc), -(-sk // kc)
    v = torch.zeros(b, 1, nq * qc, nk * kc, dtype=torch.bool)
    v[:, :, :sq, :sk] = vis
    v = v.reshape(b, 1, nq, qc, nk, kc)
    return (v.any(dim=5).any(dim=3).int() + v.all(dim=5).all(dim=3).int()).to(torch.int32)


@pytest.mark.parametrize(
    "b, nh, nkv, s, d, qc, kc, fp32, lens, fused",
    [
        (8, 16, 16, 512, 64, 128, 512, True, None, False),  # BGE-M3: 4 Q chunks per head, 4.65 per core
        (8, 16, 16, 512, 64, 64, 512, False, None, False),
        (2, 16, 16, 512, 64, 128, 512, True, [512, 200], True),  # the backend's call: fused QKV, mask + block map
        (10, 12, 12, 197, 64, 32, 224, True, None, False),  # ViT-Base: padded K, 7 Q chunks per head
        (2, 32, 8, 256, 64, 64, 256, True, None, False),  # grouped K/V heads
        (16, 16, 16, 128, 64, 128, 128, True, None, False),  # one Q chunk per head: no reuse, 2-3 heads per core
        (4, 16, 16, 196, 64, 32, 224, True, None, False),  # K/V chains on some cores' first segments, resident after
        (4, 16, 16, 196, 64, 32, 224, False, None, False),
    ],
    ids=["bge_q128", "bge_q64_bf16", "bge_fused_mask_map", "vit_q32", "gqa", "one_chunk_heads", "chains_fp32",
         "chains_bf16"],
)
def test_sdpa_kv_resident(device, b, nh, nkv, s, d, qc, kc, fp32, lens, fused):
    torch.manual_seed(0)
    q = torch.randn(b, nh, s, d).bfloat16()
    k, v = (torch.randn(b, nkv, s, d).bfloat16() for _ in range(2))
    vis = None
    if lens is not None:
        vis = torch.zeros(b, 1, s, s, dtype=torch.bool)
        for i, ln in enumerate(lens):
            vis[i, :, :, :ln] = True
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.double(), v.double(), attn_mask=vis, enable_gqa=nkv != nh
    )
    grid = device.compute_with_storage_grid_size()
    cfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y), q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=False
    )
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=fp32
    )
    kw = dict(is_causal=False, scale=d**-0.5, program_config=cfg, compute_kernel_config=ckc)
    if vis is not None:
        add = torch.where(vis, torch.tensor(0.0), torch.tensor(-(2.0**100))).bfloat16()
        kw["attn_mask"] = ttnn.typecast(
            ttnn.from_torch(add, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device), ttnn.bfloat4_b
        )
        kw["attn_mask_block_map"] = ttnn.from_torch(
            block_map(vis, qc, kc), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
    if fused:
        qkv = torch.cat([t.transpose(1, 2).reshape(b, 1, s, -1) for t in (q, k, v)], dim=-1)
        tq = tk = tv = ttnn.from_torch(qkv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        kw.update(fused_qkv_num_heads=nh, fused_qkv_num_kv_heads=nkv, output_concat_heads=True)
        ref = ref.transpose(1, 2).reshape(b, 1, s, nh * d)
    else:
        tq, tk, tv = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v))
    out = ttnn.to_torch(ttnn.transformer.scaled_dot_product_attention(tq, tk, tv, **kw))
    assert out.shape == ref.shape
    pcc = torch.corrcoef(torch.stack([out.flatten().double(), ref.flatten()]))[0, 1].item()
    assert pcc > (0.9999 if fp32 else 0.999), f"PCC {pcc}"
