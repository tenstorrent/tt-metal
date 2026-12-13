# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""SDPA's mask block map with fully visible blocks (state 2): the streaming kernel neither reads nor adds the mask's
block there. The scores are those of adding the block's zeros, so the output equals, bit for bit, the same call whose
map marks those blocks 1 (mask read and added); and it matches torch. Covers one and several K chunks, key padding
(partly and wholly hidden blocks), random block patterns, a per-head mask, float32 and bfloat16 sums, and heads on
K/V chains (a mostly visible map keeps the chains: their heads process every block but still skip visible masks), and
the fused QKV input with the heads side by side in the output."""

import pytest
import torch

import ttnn


def block_map(vis, qc, kc):
    b, h, sq, sk = vis.shape
    v = vis.reshape(b, h, sq // qc, qc, sk // kc, kc)
    return (v.any(dim=5).any(dim=3).int() + v.all(dim=5).all(dim=3).int()).to(torch.int32)


def run(device, b, h, s, d, vis, qc, kc, fp32, seed=0, fused=False):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(b, h, s, d, generator=g).bfloat16() for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=vis)
    put = lambda t, dt=ttnn.bfloat16, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(  # noqa: E731
        t, dtype=dt, layout=lay, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    extra = {}
    if fused:  # Q, K and V read in place from one fused projection output, the heads side by side in the output
        tq = tk = tv = put(torch.cat([t.transpose(1, 2).reshape(b, 1, s, h * d) for t in (q, k, v)], dim=-1))
        ref = ref.transpose(1, 2).reshape(b, 1, s, h * d)
        extra = dict(fused_qkv_num_heads=h, fused_qkv_num_kv_heads=h, output_concat_heads=True)
    else:
        tq, tk, tv = put(q), put(k), put(v)
    add = torch.where(vis, torch.tensor(0.0), torch.tensor(-(2.0 ** 100))).bfloat16()
    tm = ttnn.typecast(put(add), ttnn.bfloat4_b)
    grid = device.compute_with_storage_grid_size()
    cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(grid.x, grid.y), q_chunk_size=qc, k_chunk_size=kc,
                                 exp_approx_mode=False)
    ckc = ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi3,
                                                 math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=True)
    bm = block_map(vis, qc, kc)
    outs = {}
    for name, m in (("3state", bm), ("01", torch.clamp(bm, max=1))):
        r = ttnn.transformer.scaled_dot_product_attention(
            tq, tk, tv, attn_mask=tm, is_causal=False, scale=1.0 / d ** 0.5, program_config=cfg,
            compute_kernel_config=ckc, attn_mask_block_map=put(m, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), **extra)
        outs[name] = ttnn.to_torch(r)
    pcc = torch.corrcoef(torch.stack([outs["3state"].flatten().double(), ref.flatten()]))[0, 1].item()
    assert torch.equal(outs["3state"], outs["01"]), "fully visible blocks changed the output"
    assert pcc > (0.9999 if fp32 else 0.999), f"PCC {pcc}"
    return bm


def key_padding(b, h, s, lens):
    vis = torch.zeros(b, h, s, s, dtype=torch.bool)
    for i, ln in enumerate(lens):
        vis[i, :, :, :ln] = True
    return vis


@pytest.mark.parametrize("fp32", [True, False])
@pytest.mark.parametrize("qc, kc", [(128, 512), (64, 256), (128, 128)])
def test_all_visible(device, fp32, qc, kc):
    bm = run(device, 2, 4, 512, 64, key_padding(2, 1, 512, [512, 512]), qc, kc, fp32)
    assert (bm == 2).all()


@pytest.mark.parametrize("fp32", [True, False])
@pytest.mark.parametrize("qc, kc", [(128, 512), (64, 128)])
def test_key_padding(device, fp32, qc, kc):
    # partly hidden (1), wholly hidden (0, with k128) and fully visible (2) blocks
    bm = run(device, 4, 2, 512, 64, key_padding(4, 1, 512, [512, 300, 128, 64]), qc, kc, fp32)
    assert (bm == 2).any() and (bm == 1).any()


@pytest.mark.parametrize("fp32", [True, False])
def test_random_blocks_per_head(device, fp32):
    # a per-head mask whose 64 x 64 blocks are fully visible, fully hidden or random, every query row seeing something
    b, h, s, qc, kc = 2, 3, 256, 64, 64
    g = torch.Generator().manual_seed(1)
    kind = torch.randint(0, 3, (b, h, s // qc, s // kc), generator=g)
    vis = torch.rand(b, h, s, s, generator=g) > 0.5
    full = kind.repeat_interleave(qc, 2).repeat_interleave(kc, 3)
    vis = torch.where(full == 0, torch.zeros_like(vis), torch.where(full == 2, torch.ones_like(vis), vis))
    vis[..., 0] = True  # no query row without a visible key
    bm = run(device, b, h, s, 64, vis, qc, kc, fp32)
    assert (bm == 2).any() and (bm == 1).any() and (bm == 0).any()


@pytest.mark.parametrize("fp32", [True, False])
def test_chain_heads(device, fp32):
    # many Q chunks per head: K/V chains; a mostly visible map keeps them (their heads ignore the map's hidden blocks)
    b, h, s, qc, kc = 1, 2, 2048, 64, 256
    vis = key_padding(b, 1, s, [s - 300])
    bm = run(device, b, h, s, 64, vis, qc, kc, fp32)
    assert (bm == 2).float().mean() > 0.6


@pytest.mark.parametrize("lens", [[512, 512], [512, 200]], ids=["all_visible", "padded"])
def test_fused_qkv_concat_heads(device, lens):
    # the backend's BGE-M3 call: fused QKV input, heads side by side out, q128 / k512, float32 sums
    run(device, 2, 16, 512, 64, key_padding(2, 1, 512, lens), 128, 512, True, fused=True)
