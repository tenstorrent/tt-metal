# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The float32-sum streaming SDPA kernel's exact rescale (fp32_dest_acc_en with the accurate exp): past 16 K chunks,
in chunked mode (the start a device tensor, one program for every start), with attention sinks and a sliding window,
the K/V chains over a mask's block map, and FlashMLA's prefill. Each output against float64 of the same bfloat16
inputs: the relative RMS error must stay at the level of a few K chunks however many the kernel processes (the old
truncated rescale, a TF32 multiply of the accumulators per K chunk, grew with their number: a 16384-key call 0.043 at
64 K chunks against 0.011 now).

Data with the LLM attention sink ("sink": every query attends key 0 strongly, its value small) makes the rescale
factors of the later chunks the accumulators' main error source, as in a long prefill."""

import math

import pytest
import torch

import ttnn


def _put(device, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _inputs(b, hq, hkv, sq, sk, d, seed, sink=0.0, dv=None):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, hq, sq, d, generator=g)
    k = torch.randn(b, hkv, sk, d, generator=g)
    v = torch.randn(b, hkv, sk, dv or d, generator=g)
    if sink:
        u = torch.randn(d, generator=g)
        u = u / u.norm() * math.sqrt(d)
        q = q + u
        k[:, :, 0, :] = u * (sink / math.sqrt(d))
        v[:, :, 0, :] *= 0.1
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _reference(q, k, v, vis=None, sinks=None, scale=None, blk=256):
    """float32 attention of the bf16 inputs (its error is far below the kernel's), per head and block of 256 query
    rows; vis: bool [Bm, 1, sq, sk] (True: visible); sinks: [hq] logits."""
    b, hq, sq, d = q.shape
    r = hq // k.shape[1]
    scale = scale if scale is not None else d ** -0.5
    out = torch.empty(b, hq, sq, v.shape[-1])
    for bi in range(b):
        for h in range(hq):
            kf, vf = k[bi, h // r].float(), v[bi, h // r].float()
            for i0 in range(0, sq, blk):
                s = (q[bi, h, i0 : i0 + blk].float() @ kf.T) * scale
                if vis is not None:
                    s = s.masked_fill(~vis[min(bi, vis.shape[0] - 1), 0, i0 : i0 + blk], float("-inf"))
                if sinks is not None:
                    s = torch.cat([s, torch.full((s.shape[0], 1), float(sinks[h]))], dim=-1)
                    p = torch.softmax(s, dim=-1)[:, :-1]
                else:
                    p = torch.softmax(s, dim=-1)
                out[bi, h, i0 : i0 + blk] = p @ vf
    return out


def _rel_rms(out, ref):
    d = out.double() - ref.double()
    err = (d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt()).item()
    print(f"relative RMS {err:.5f}")
    return err


def _ckc(device, fp32=True, full_sync=False):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                                                  math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=False,
                                                  dst_full_sync_en=full_sync)


def _cfg(device, qc, kc):
    grid = device.compute_with_storage_grid_size()
    return ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(grid.x, grid.y), q_chunk_size=qc, k_chunk_size=kc,
                                  exp_approx_mode=False)


@pytest.mark.parametrize("kc, bound, full_sync", [(128, 0.016, False), (512, 0.016, False), (128, 0.016, True)])
def test_many_k_chunks_non_causal(device, kc, bound, full_sync):
    """A non-causal call over 16384 keys: 128 / 32 K chunks, past the 16 the truncated rescale stayed accurate for
    (with a full-sync DEST too: eight fp32 tiles, of which the rescale uses four)."""
    q, k, v = _inputs(1, 4, 4, 256, 16384, 128, seed=1)
    out = ttnn.transformer.scaled_dot_product_attention(
        _put(device, q), _put(device, k), _put(device, v), is_causal=False, program_config=_cfg(device, 128, kc),
        compute_kernel_config=_ckc(device, full_sync=full_sync))
    err = _rel_rms(ttnn.to_torch(out), _reference(q, k, v))
    assert err < bound, f"relative RMS {err:.5f} over {16384 // kc} K chunks"


def test_static_cache_block_map(device):
    """A prefill chunk over a static cache under the causal mask of its positions (start 6144, 16384 slots) with the
    mask's block map: the K/V chains walk the union of the head's visible blocks, each core computes its own."""
    b, hq, hkv, sq, sk, d, start, qc, kc = 1, 8, 2, 2048, 16384, 128, 6144, 128, 512
    q, k, v = _inputs(b, hq, hkv, sq, sk, d, seed=2, sink=10.0)
    i = torch.arange(sq).view(sq, 1)
    j = torch.arange(sk).view(1, sk)
    vis = (j <= start + i).view(1, 1, sq, sk)
    add = torch.where(vis, torch.tensor(0.0), torch.tensor(-(2.0 ** 100))).bfloat16()
    nq, nk = sq // qc, sk // kc
    pv = vis.view(1, 1, nq, qc, nk, kc)
    bm = (pv.any(dim=5).any(dim=3).int() + pv.all(dim=5).all(dim=3).int()).to(torch.int32)
    out = ttnn.transformer.scaled_dot_product_attention(
        _put(device, q), _put(device, k), _put(device, v), attn_mask=_put(device, add, ttnn.bfloat4_b),
        attn_mask_block_map=_put(device, bm, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT), is_causal=False,
        program_config=_cfg(device, qc, kc), compute_kernel_config=_ckc(device))
    err = _rel_rms(ttnn.to_torch(out), _reference(q, k, v, vis))
    assert err < 0.02, f"relative RMS {err:.5f}"


@pytest.mark.parametrize(
    "hq, hkv, d, qc, kc, starts",
    [
        (8, 2, 128, 128, 512, (0, 6144, 14336)),  # Llama-3.1-8B's grouping: causal K/V chains in chunked mode
        (6, 1, 256, 256, 128, (0, 6144)),  # head dim 256
    ],
)
def test_chunked_start_tensor(device, hq, hkv, d, qc, kc, starts):
    """Chunked prefill over a one-page cache (page table [1, 8] of block 0), the start a device tensor: every start
    with the same program (no new program after the first), each chunk against float64."""
    sq, cap = 2048, 16384
    q_all, k, v = _inputs(1, hq, hkv, cap, cap, d, seed=3, sink=10.0)
    tk, tv = _put(device, k), _put(device, v)
    pt = _put(device, torch.zeros(1, 8, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    programs = None
    for s0 in starts:
        q = q_all[:, :, s0 : s0 + sq].contiguous()
        st = _put(device, torch.tensor([s0], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        out = ttnn.transformer.chunked_scaled_dot_product_attention(
            _put(device, q), tk, tv, pt, chunk_start_idx_tensor=st, scale=d ** -0.5,
            program_config=_cfg(device, qc, kc), compute_kernel_config=_ckc(device))
        n = s0 + sq
        i = torch.arange(sq).view(sq, 1)
        vis = (torch.arange(n).view(1, n) <= s0 + i).view(1, 1, sq, n)
        err = _rel_rms(ttnn.to_torch(out), _reference(q, k[:, :, :n], v[:, :, :n], vis))
        assert err < 0.02, f"start {s0}: relative RMS {err:.5f}"
        if programs is None:
            programs = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == programs, f"start {s0} built a new program"


@pytest.mark.parametrize("window", [None, 128])
def test_chunked_sinks(device, window):
    """GPT-OSS's per-chip shape: chunked prefill with attention sinks (head dim 64, 8 q heads over 1 kv head), with and
    without its sliding window."""
    hq, hkv, d, sq, s0, cap = 8, 1, 64, 2048, 4096, 8192
    q_all, k, v = _inputs(1, hq, hkv, cap, cap, d, seed=4)
    g = torch.Generator().manual_seed(5)
    sinks = (torch.randn(1, hq, 1, 1, generator=g) + 2.0).bfloat16()  # the operand: logit / scale
    q = q_all[:, :, s0 : s0 + sq].contiguous()
    pt = _put(device, torch.zeros(1, 8, dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    st = _put(device, torch.tensor([s0], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    kw = {"sliding_window_size": window} if window else {}
    scale = d ** -0.5
    out = ttnn.transformer.chunked_scaled_dot_product_attention(
        _put(device, q), _put(device, k), _put(device, v), pt, chunk_start_idx_tensor=st, scale=scale,
        program_config=_cfg(device, 64, 512), compute_kernel_config=_ckc(device), attention_sink=_put(device, sinks),
        **kw)
    n = s0 + sq
    pos = s0 + torch.arange(sq).view(sq, 1)
    j = torch.arange(n).view(1, n)
    vis = j <= pos
    if window:
        vis = vis & (j > pos - window)
    ref = _reference(q, k[:, :, :n], v[:, :, :n], vis.view(1, 1, sq, n), sinks.float().view(hq) * scale, scale)
    err = _rel_rms(ttnn.to_torch(out), ref)
    assert err < 0.02, f"relative RMS {err:.5f}"


def test_flash_mla_prefill_fp32(device):
    """FlashMLA's prefill (K = [latent | rope] 576 wide, V its first 512 columns) with float32 sums over 32 K chunks."""
    b, nh, s, lora, rope = 1, 16, 2048, 512, 64
    g = torch.Generator().manual_seed(6)
    q = torch.randn(b, nh, s, lora + rope, generator=g).bfloat16()
    k = torch.randn(b, 1, s, lora + rope, generator=g).bfloat16()
    scale = (lora + rope) ** -0.5
    out = ttnn.transformer.flash_mla_prefill(
        _put(device, q), _put(device, k), head_dim_v=lora, scale=scale, program_config=_cfg(device, 128, 64),
        compute_kernel_config=_ckc(device), memory_config=ttnn.DRAM_MEMORY_CONFIG, attn_mask=None, is_causal=True)
    vis = (torch.arange(s).view(1, s) <= torch.arange(s).view(s, 1)).view(1, 1, s, s)
    ref = _reference(q, k, k[..., :lora], vis, scale=scale)
    err = _rel_rms(ttnn.to_torch(out)[:, :nh, :s, :lora], ref)
    assert err < 0.02, f"relative RMS {err:.5f}"
