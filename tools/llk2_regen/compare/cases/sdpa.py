# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for scaled_dot_product_attention (the SDPA compute kernel sdpa.cpp, 1.0 vs LLK 2.0).

Usage (board or ttsim, one chip):
  compare.py kernel --case tools/llk2_regen/compare/cases/sdpa.py:cross_attn --switch TT_LLK2 --out r.json
  timing.py kernel --case tools/llk2_regen/compare/cases/sdpa.py:cross_attn --out t.json
Cases (FUNC(device, seed)):
  cross_attn        the DiT cross-attention (traced k:sdpa_operation_sdpa_5fde281e): Q 1x20x16384x128, K/V
                    1x20x512x128, q/k chunk 256, full grid, HiFi2, 16-bit Dest, min_blocked_pack_tiles 2
  cross_attn_small  the same chunking on 4 heads x 2048 queries (quick, ttsim)
  ring_proxy        the ring SDPA's per-device compute on one chip (the ring op needs >= 2 chips: fabric): the same
                    2.0 step (sdpa_streaming.h) and 1.0 inner step (sdpa_inner_loop_step) with the ring's chunking
                    (q 128, k 512, qk subblock 4, P V rows 2) and worker grid (last column reserved): Q 1x20x16384x128
                    against the full K/V 1x20x32768x128 of the 2-chip ring
  ring_proxy_pad    the same with K/V 32760 long (the traced logical length): the last K chunk narrowed to 16 live tiles
                    of which the last is partial (24 live columns), the writer's mask tile stamped
  ring_proxy_small  4 heads x 2048 queries against 4040 keys (last chunk 15 live tiles, the last partial): ttsim
  vae               the VAE's mid-block attention (traced k:sdpa_operation_sdpa_14e23a4c): 1x1x6240x384, q chunk 32,
                    k chunk 256, HiFi2, fp32 Dest (SDPA_EXACT_FP32_ROW_MAX, 1.0's non-streaming path), the traced
                    scale's FP32 bits (0x3D5105EB, one ulp under 384 ** -0.5): the last K chunk 3 live tiles of 8,
                    the writer's padded mask added
  vae_small         the same config on 2 heads x 2016 tokens (63 tiles: last K chunk 7 live tiles): ttsim
  vae_partial       2 heads x 2000 tokens: the last key tile partial (the mask's vertical tile)
  vae_sq4_pad       fp32 Dest, Sq_chunk_t 4 / Sk_chunk_t 4 (STATS_GRANULARITY > 1, multi-row QK / P V subblocks), padded
                    mask with a partial key tile: 2 heads x 1000 tokens x 64, q / k chunk 128 (the second review's
                    rv_sq4_pad)
  vae_sq2_nomask    fp32 Dest, Sq_chunk_t 2, Sk_chunk_t 8 (two SUB_EXP blocks per row), no mask (ct[19] = 0), scale
                    0.1: 2 x 1024 x 128, q 64 / k 256 (rv_sq2_nomask)
  vae_bfp8          fp32 Dest, Q / K / V / out Bfp8_b, Sq_chunk_t 2, padded: 2 x 1000 x 64, q 64 / k 128 (rv_bfp8)
  vae_hifi4         vae_small at HiFi4: the factory keeps 1.0 (LLK2_SWITCH_MISS; only HiFi2 is tested on the fp32
                    path)
  cross_attn_approx cross_attn_small with math_approx_mode = True: 1.0's normalization runs the approximate
                    reciprocal, which the 2.0 kernel does not: the factory keeps 1.0 (LLK2_SWITCH_MISS)
Negative control: REGEN_SDPA_NEGCTL=1 at launch (--b-env REGEN_SDPA_NEGCTL=1) scales the attention by 1.01, standing
in for a kernel with a wrong scale: the comparison must fail.
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402


def _sdpa_case(
    device,
    seed,
    q_shape,
    kv_shape,
    qc,
    kc,
    fp32,
    meta,
    min_blocked=2,
    grid=None,
    scale=None,
    approx=False,
    dtype=None,
    fidelity=None,
):
    def dev(t):
        return ttnn.from_torch(
            t,
            dtype=dtype or ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    q = dev(generate({"shape": q_shape, "dist": "activation"}, seed, 0))
    k = dev(generate({"shape": kv_shape, "dist": "activation"}, seed, 1))
    v = dev(generate({"shape": kv_shape, "dist": "activation"}, seed, 2))
    kwargs = dict(exp_approx_mode=False)
    if min_blocked is not None:
        kwargs["min_blocked_pack_tiles"] = min_blocked
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid or device.compute_with_storage_grid_size(),
        q_chunk_size=qc,
        k_chunk_size=kc,
        **kwargs,
    )
    ck = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity or ttnn.MathFidelity.HiFi2, math_approx_mode=approx, fp32_dest_acc_en=fp32
    )
    if scale is None:
        scale = q_shape[-1] ** -0.5

    def launch():
        s = scale * (1.01 if os.environ.get("REGEN_SDPA_NEGCTL") == "1" else 1.0)
        return ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=s, program_config=pc, compute_kernel_config=ck
        )

    def run():
        out = launch()
        t = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return t.float()

    meta = dict(meta, op="SDPAOperation", q=q_shape, kv=kv_shape, chunks=[qc, kc], fp32_dest=fp32)
    return {"run": run, "launch": launch, "meta": meta}


def cross_attn(device, seed):
    return _sdpa_case(device, seed, [1, 20, 16384, 128], [1, 20, 512, 128], 256, 256, False, {"item": "5fde281e"})


def cross_attn_small(device, seed):
    return _sdpa_case(device, seed, [1, 4, 2048, 128], [1, 4, 512, 128], 256, 256, False, {"item": "5fde281e-small"})


def _ring_grid(device):
    full = device.compute_with_storage_grid_size()
    return (full.x - 1, full.y)


def ring_proxy(device, seed):
    return _sdpa_case(
        device,
        seed,
        [1, 20, 16384, 128],
        [1, 20, 32768, 128],
        128,
        512,
        False,
        {"item": "ring-proxy"},
        grid=_ring_grid(device),
    )


def ring_proxy_pad(device, seed):
    return _sdpa_case(
        device,
        seed,
        [1, 20, 16384, 128],
        [1, 20, 32760, 128],
        128,
        512,
        False,
        {"item": "ring-proxy-pad"},
        grid=_ring_grid(device),
    )


def ring_proxy_small(device, seed):
    return _sdpa_case(
        device,
        seed,
        [1, 4, 2048, 128],
        [1, 4, 4040, 128],
        128,
        512,
        False,
        {"item": "ring-proxy-small"},
        grid=_ring_grid(device),
    )


# The traced VAE scale (compile arg 21 of k:sdpa_operation_sdpa_14e23a4c): FP32 0x3D5105EB.
VAE_SCALE = struct.unpack("<f", struct.pack("<I", 1028720107))[0]


def _vae(device, seed, n, heads, item):
    shape = [1, heads, n, 384]
    return _sdpa_case(device, seed, shape, shape, 32, 256, True, {"item": item}, min_blocked=None, scale=VAE_SCALE)


def vae(device, seed):
    return _vae(device, seed, 6240, 1, "14e23a4c")


def vae_small(device, seed):
    return _vae(device, seed, 2016, 2, "14e23a4c-small")


def vae_partial(device, seed):
    return _vae(device, seed, 2000, 2, "14e23a4c-partial")


def vae_sq4_pad(device, seed):
    shape = [1, 2, 1000, 64]
    return _sdpa_case(device, seed, shape, shape, 128, 128, True, {"item": "14e23a4c-sq4-pad"}, min_blocked=None)


def vae_sq2_nomask(device, seed):
    shape = [1, 2, 1024, 128]
    return _sdpa_case(
        device, seed, shape, shape, 64, 256, True, {"item": "14e23a4c-sq2-nomask"}, min_blocked=None, scale=0.1
    )


def vae_bfp8(device, seed):
    shape = [1, 2, 1000, 64]
    return _sdpa_case(
        device, seed, shape, shape, 64, 128, True, {"item": "14e23a4c-bfp8"}, min_blocked=None, dtype=ttnn.bfloat8_b
    )


def vae_hifi4(device, seed):
    shape = [1, 2, 2016, 384]
    return _sdpa_case(
        device,
        seed,
        shape,
        shape,
        32,
        256,
        True,
        {"item": "14e23a4c-hifi4"},
        min_blocked=None,
        scale=VAE_SCALE,
        fidelity=ttnn.MathFidelity.HiFi4,
    )


def cross_attn_approx(device, seed):
    return _sdpa_case(
        device,
        seed,
        [1, 4, 2048, 128],
        [1, 4, 512, 128],
        256,
        256,
        False,
        {"item": "5fde281e-approx"},
        approx=True,
    )
