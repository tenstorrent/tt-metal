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
                    k chunk 256, fp32 Dest (SDPA_EXACT_FP32_ROW_MAX, non-streaming): the factory keeps 1.0 (MISS)
Negative control: REGEN_SDPA_NEGCTL=1 at launch (--b-env REGEN_SDPA_NEGCTL=1) scales the attention by 1.01, standing
in for a kernel with a wrong scale: the comparison must fail.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402


def _sdpa_case(device, seed, q_shape, kv_shape, qc, kc, fp32, meta, min_blocked=2, grid=None):
    def dev(t):
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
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
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=fp32
    )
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


def vae(device, seed):
    return _sdpa_case(
        device, seed, [1, 1, 6240, 384], [1, 1, 6240, 384], 32, 256, True, {"item": "14e23a4c"}, min_blocked=None
    )
