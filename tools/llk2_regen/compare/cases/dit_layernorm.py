# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for ttnn.experimental.dit_fused_distributed_layernorm (Wan2.2 DiT LayerNorm), 1.0 vs 2.0.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/dit_layernorm.py:<FUNC> --out r.json [--mesh 2x2 --fabric FABRIC_1D]
       timing.py kernel --case tools/llk2_regen/compare/cases/dit_layernorm.py:<FUNC> --out t.json

The traced kernel (d740420d) is the ring-2 all-gather form (4-chip QB2 mesh, cluster axis 1): x [1, 1, N, 2560] bf16
per device, weight and bias broadcast [1, 2560] per device, eps 1e-6, HiFi4, fp32 Dest, the Welford reciprocal table
(row-major fp32 [1, 1, 1, 2560], replicated), block 4, streamed block-major POST, 34 workers. Its three traced format
sets, one case suffix each:
  f32aff  weight/bias fp32 [1, 1, 1, H] (adaLN modulation), output bf16   (6720 of 9680 calls)
  bf16aff weight/bias bf16 [1, H] (static affine), output bf16            (3360 calls)
  f32out  weight/bias fp32 [1, 1, 1, H], output fp32 (dtype=float32)      (84 calls)
Ring cases need a 4-chip mesh (ttsim bh_x4 with --mesh 2x2 --fabric FABRIC_1D): N = 1088 is 34 tile rows -> 34
workers (the traced CT args), N = 2176 gives two rows per worker (the row loop). TP-1 cases (cluster_axis None: the
local-stat branch) run on one chip (the P150) at the traced per-device shape: a proxy for board timing.
ring_shift_* cases give the two shards different means (and variances): the ring combine's between-shard term then
carries the variance, which the N(0, 1) cases leave at ~1e-4 of it. ring_*_16384 run the traced per-device token
count on the ring (15-16 rows per worker).
REGEN_DIT_NEG=1 (B side only, negative control) scales the weight B reads by 1.05, so B must fail.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402

H_PER_DEVICE = 2560
EPS = 1e-6


def _ckc():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def _put(t, dev, dtype, layout=ttnn.TILE_LAYOUT, mapper=None):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )


def _to_torch(out, ring):
    if ring:
        return torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)])
    return ttnn.to_torch(out)


def _ln_case(dev, seed, n, ring, form, nonfinite=False, shift=None):
    mesh_shape = tuple(dev.shape) if ring else (1, 1)
    cols = mesh_shape[1] if ring else 1
    h_total = H_PER_DEVICE * cols
    fp32_affine = form in ("f32aff", "f32out")
    out_dtype = ttnn.float32 if form == "f32out" else None
    aff_shape = [1, 1, 1, h_total] if fp32_affine else [1, h_total]
    aff_dtype = ttnn.float32 if fp32_affine else ttnn.bfloat16
    x_t = generate({"shape": [1, 1, n, h_total], "dist": "activation"}, seed, 0)
    if shift == "flat":
        # Every row ~ 1 + 0.01 N(0, 1), device 1's half of the gathered row (columns H..2H) + 1: the shard means
        # differ by 1, so the row variance is ~all between-shard term ((m0 - m1)^2 / 4 = 0.25 vs 1e-4 within).
        x_t = 1.0 + 0.01 * x_t
        x_t[..., H_PER_DEVICE:] += 1.0
    elif shift == "rows":
        # Per-row mean m_r ~ 3 N(0, 1) on both halves; device 1's half scaled by 2 and offset by d_r ~ 2 N(0, 1):
        # unequal shard means and unequal shard variances, both varying per row.
        m_r = 3.0 * generate({"shape": [1, 1, n, 1], "dist": "normal", "params": {"mean": 0.0, "std": 1.0}}, seed, 3)
        d_r = 2.0 * generate({"shape": [1, 1, n, 1], "dist": "normal", "params": {"mean": 0.0, "std": 1.0}}, seed, 4)
        x_t = x_t + m_r
        x_t[..., H_PER_DEVICE:] = 2.0 * x_t[..., H_PER_DEVICE:] - m_r + d_r
    if nonfinite:
        # inf / -inf / nan in three rows (one element each, on either half of the gathered row): those rows' Welford
        # stats go nonfinite on every device of the ring; every other row must stay finite.
        x_t[0, 0, 5, 7] = float("inf")
        x_t[0, 0, 40, h_total - 3] = float("-inf")
        x_t[0, 0, 100, h_total // 2 + 11] = float("nan")
    w_t = 1.0 + generate({"shape": aff_shape, "dist": "normal", "params": {"mean": 0.0, "std": 0.1}}, seed, 1)
    b_t = generate({"shape": aff_shape, "dist": "normal", "params": {"mean": 0.0, "std": 0.1}}, seed, 2)
    recip_t = torch.tensor([1.0 / (i + 1) for i in range(H_PER_DEVICE)], dtype=torch.float32).reshape(
        1, 1, 1, H_PER_DEVICE
    )
    if ring:
        shard = ttnn.ShardTensor2dMesh(dev, dims=(None, 3), mesh_shape=mesh_shape)
        shard_aff = ttnn.ShardTensor2dMesh(dev, dims=(None, len(aff_shape) - 1), mesh_shape=mesh_shape)
        repl = ttnn.ReplicateTensorToMesh(dev)
    else:
        shard = shard_aff = repl = None
    x = _put(x_t, dev, ttnn.bfloat16, mapper=shard)
    w = _put(w_t, dev, aff_dtype, mapper=shard_aff)
    w_neg = _put(w_t * 1.05, dev, aff_dtype, mapper=shard_aff)
    b = _put(b_t, dev, aff_dtype, mapper=shard_aff)
    recip = _put(recip_t, dev, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mapper=repl)
    axis = 1 if ring else None
    sems = []
    stats = None
    if ring:
        g = dev.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        sems = [ttnn.create_global_semaphore(dev, cores, 0) for _ in range(2)]
        stats = ttnn.experimental.dit_fused_distributed_layernorm_create_stats_buffer(
            x, axis, dev, num_heads_per_device=1, num_links=2, weight=w
        )

    def launch():
        weight = w_neg if os.environ.get("REGEN_DIT_NEG") == "1" else w
        return ttnn.experimental.dit_fused_distributed_layernorm(
            x,
            axis,
            dev,
            sems,
            topology=ttnn.Topology.Linear,
            epsilon=EPS,
            num_heads_per_device=1,
            weight=weight,
            bias=b,
            dtype=out_dtype,
            persistent_output_buffer=stats,
            num_preferred_links=2 if ring else None,
            compute_kernel_config=_ckc(),
            reciprocals=recip,
        )

    def run():
        out = launch()
        if ring:
            ttnn.synchronize_device(dev)
        t = _to_torch(out, ring)
        ttnn.deallocate(out)
        return t

    meta = {
        "op": "DitFusedDistributedRmsnormDeviceOperation",
        "norm": "layernorm",
        "per_device_input": [1, 1, n, H_PER_DEVICE],
        "form": form,
        "affine_dtype": str(aff_dtype),
        "affine_shape": aff_shape,
        "output_dtype": str(out_dtype or ttnn.bfloat16),
        "ring": 2 if ring else 1,
        "mesh": list(mesh_shape),
        "eps": EPS,
        "nonfinite_inputs": nonfinite,
        "shard_shift": shift,
    }
    return {"run": run, "launch": launch, "meta": meta, "tolerance_class": "composite"}


# ---- Ring 2 (the traced kernel; 4-chip mesh 2x2, cluster axis 1): 34 tile rows -> 34 workers, one row each ----
def ring_f32aff_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="f32aff")


def ring_bf16aff_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="bf16aff")


def ring_f32out_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="f32out")


def ring_f32aff_2176(dev, seed):  # 68 tile rows over 34 workers: two rows per worker (the row loop)
    return _ln_case(dev, seed, 2176, ring=True, form="f32aff")


def ring_nonfinite_f32aff_1088(dev, seed):  # inf / -inf / nan inputs through the Welford stats and the ring combine
    return _ln_case(dev, seed, 1088, ring=True, form="f32aff", nonfinite=True)


# Unequal shard means: the ring combine's between-shard term carries the variance (the N(0, 1) cases above have
# equal shard means, so that term is ~1e-4 of the variance there and a broken combine would pass the tolerance).
def ring_shift_flat_f32aff_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="f32aff", shift="flat")


def ring_shift_rows_f32aff_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="f32aff", shift="rows")


def ring_shift_rows_bf16aff_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="bf16aff", shift="rows")


def ring_shift_rows_f32out_1088(dev, seed):
    return _ln_case(dev, seed, 1088, ring=True, form="f32out", shift="rows")


# The traced per-device token count on the ring: 512 tile rows over 34 workers (15-16 rows each).
def ring_f32aff_16384(dev, seed):
    return _ln_case(dev, seed, 16384, ring=True, form="f32aff")


def ring_shift_rows_f32aff_16384(dev, seed):
    return _ln_case(dev, seed, 16384, ring=True, form="f32aff", shift="rows")


# ---- TP 1 (one chip), the local-stat branch: the board proxy at the traced per-device shape ----
def tp1_f32aff_16384(dev, seed):
    return _ln_case(dev, seed, 16384, ring=False, form="f32aff")


def tp1_bf16aff_16384(dev, seed):
    return _ln_case(dev, seed, 16384, ring=False, form="bf16aff")


def tp1_f32out_16384(dev, seed):
    return _ln_case(dev, seed, 16384, ring=False, form="f32out")


def tp1_f32aff_512(dev, seed):
    return _ln_case(dev, seed, 512, ring=False, form="f32aff")


def tp1_bf16aff_512(dev, seed):
    return _ln_case(dev, seed, 512, ring=False, form="bf16aff")


def tp1_f32out_512(dev, seed):
    return _ln_case(dev, seed, 512, ring=False, form="f32out")
