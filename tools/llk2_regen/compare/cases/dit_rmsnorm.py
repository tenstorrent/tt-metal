# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for ttnn.experimental.dit_fused_distributed_rmsnorm (Wan2.2 DiT QK norm), 1.0 vs 2.0.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/dit_rmsnorm.py:<FUNC> --out r.json [--mesh 2x2 --fabric FABRIC_1D]
       timing.py kernel --case tools/llk2_regen/compare/cases/dit_rmsnorm.py:<FUNC> --out t.json

Ring cases (the traced variants: all-gather of the stats over cluster axis 1 of a 2x2 mesh, ring 2) need a 4-chip
mesh (ttsim bh_x4 with --mesh 2x2 --fabric FABRIC_1D). TP-1 cases (cluster_axis None: local reduce, is_tp_1) run on
one chip (the P150 board) at the traced per-device shape.
Per device, as traced: x [1, 1, N, 2560] bf16, weight [1, 2560] bf16, 20 heads per device, eps 1e-6, HiFi4, fp32 Dest;
RoPE variant: trans_mat [1, 1, 32, 32] bf16, cos/sin [1, 1, N, 128] fp32 (broadcast over heads).
The kernel id each case reaches is in meta (the traced CT args differ only in num_workers = min(tile rows, cap) and
fuse_rope): N = 1536 -> 48 workers (= d4fb0e48 / 9b993e39), N = 512 -> 16 workers (= d3a3dae2).
REGEN_DIT_NEG=1 (B side only, negative control) perturbs the weight B reads, so B must fail.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402

H_PER_DEVICE = 2560
HEADS = 20
EPS = 1e-6
# Fabric links of the stats all-gather (traced: 2). REGEN_DIT_LINKS=1 changes only the data movement (forwarders),
# not the compute kernel's CT args / id.
LINKS = int(os.environ.get("REGEN_DIT_LINKS", "2"))


def _ckc():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def _rot_mat():
    m = torch.zeros(1, 1, 32, 32)
    m[..., torch.arange(0, 32, 2), torch.arange(1, 32, 2)] = 1
    m[..., torch.arange(1, 32, 2), torch.arange(0, 32, 2)] = -1
    return m


def _put(t, dev, dtype, layout=ttnn.TILE_LAYOUT, mapper=None):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )


def _to_torch(out, dev, ring):
    if ring:
        # Every device's output, stacked: [num_devices, ...].
        return torch.stack([ttnn.to_torch(t) for t in ttnn.get_device_tensors(out)])
    return ttnn.to_torch(out)


def _norm_case(dev, seed, n, rope, ring, nonfinite=False):
    num_dev = dev.get_num_devices() if ring else 1
    mesh_shape = tuple(dev.shape) if ring else (1, 1)
    cols = mesh_shape[1] if ring else 1
    h_total = H_PER_DEVICE * cols
    x_t = generate({"shape": [1, 1, n, h_total], "dist": "activation"}, seed, 0)
    if nonfinite:
        # A few rows carry inf / -inf / nan (one element each, on either half of the gathered row): those rows'
        # 1/rms is 0 or nan on every device of the ring; the other rows must stay finite.
        x_t[0, 0, 5, 7] = float("inf")
        x_t[0, 0, 40, h_total - 3] = float("-inf")
        x_t[0, 0, 100, h_total // 2 + 11] = float("nan")
    w_t = 1.0 + generate({"shape": [1, h_total], "dist": "normal", "params": {"mean": 0.0, "std": 0.1}}, seed, 1)
    if ring:
        shard = ttnn.ShardTensor2dMesh(dev, dims=(None, 3), mesh_shape=mesh_shape)
        shard_w = ttnn.ShardTensor2dMesh(dev, dims=(None, 1), mesh_shape=mesh_shape)
        repl = ttnn.ReplicateTensorToMesh(dev)
    else:
        shard = shard_w = repl = None
    x = _put(x_t, dev, ttnn.bfloat16, mapper=shard)
    w = _put(w_t, dev, ttnn.bfloat16, mapper=shard_w)
    w_neg = _put(w_t * 1.01, dev, ttnn.bfloat16, mapper=shard_w)
    kw = {}
    if rope:
        ang = generate({"shape": [1, 1, n, 128], "dist": "uniform", "params": {"lo": -math.pi, "hi": math.pi}}, seed, 2)
        kw["transformation_mat"] = _put(_rot_mat(), dev, ttnn.bfloat16, mapper=repl)
        kw["rope_cos"] = _put(torch.cos(ang), dev, ttnn.float32, mapper=repl)
        kw["rope_sin"] = _put(torch.sin(ang), dev, ttnn.float32, mapper=repl)
    axis = 1 if ring else None
    sems = []
    stats = None
    if ring:
        g = dev.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        sems = [ttnn.create_global_semaphore(dev, cores, 0) for _ in range(2)]
        stats = ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer(
            x,
            axis,
            dev,
            num_heads_per_device=HEADS,
            per_head_norm=False,
            num_links=LINKS,
            weight=w,
            transformation_mat=kw.get("transformation_mat"),
            rope_cos=kw.get("rope_cos"),
            rope_sin=kw.get("rope_sin"),
        )

    def launch():
        weight = w_neg if os.environ.get("REGEN_DIT_NEG") == "1" else w
        return ttnn.experimental.dit_fused_distributed_rmsnorm(
            x,
            axis,
            dev,
            sems,
            topology=ttnn.Topology.Linear,
            epsilon=EPS,
            num_heads_per_device=HEADS,
            per_head_norm=False,
            weight=weight,
            compute_kernel_config=_ckc(),
            persistent_output_buffer=stats,
            num_preferred_links=LINKS if ring else None,
            **kw,
        )

    def run():
        out = launch()
        if ring:
            ttnn.synchronize_device(dev)
        t = _to_torch(out, dev, ring)
        ttnn.deallocate(out)
        return t

    workers = min(n // 32, 64 if ring else 130)
    meta = {
        "op": "DitFusedDistributedRmsnormDeviceOperation",
        "per_device_input": [1, 1, n, H_PER_DEVICE],
        "rope": rope,
        "ring": 2 if ring else 1,
        "mesh": list(mesh_shape),
        "num_devices": num_dev,
        "expected_num_workers": workers,
        "heads": HEADS,
        "eps": EPS,
    }
    return {"run": run, "launch": launch, "meta": meta, "tolerance_class": "composite"}


# ---- Ring 2 (the traced variants; 4-chip mesh 2x2, cluster axis 1) ----
def ring_rope_1536(dev, seed):  # d4fb0e48's CT args (48 workers)
    return _norm_case(dev, seed, 1536, rope=True, ring=True)


def ring_norope_1536(dev, seed):  # 9b993e39's CT args (48 workers)
    return _norm_case(dev, seed, 1536, rope=False, ring=True)


def ring_norope_512(dev, seed):  # d3a3dae2: its traced shape (16 workers)
    return _norm_case(dev, seed, 512, rope=False, ring=True)


def ring_rope_3072(dev, seed):  # 96 tile rows over 64 workers: two rows on some workers (the row loop)
    return _norm_case(dev, seed, 3072, rope=True, ring=True)


def ring_nonfinite_rope_512(dev, seed):  # inf / -inf / nan inputs through the ring stats (d3a3dae2's ids + RoPE)
    return _norm_case(dev, seed, 512, rope=True, ring=True, nonfinite=True)


def ring_nonfinite_norope_512(dev, seed):  # d3a3dae2's kernel id with inf / -inf / nan inputs
    return _norm_case(dev, seed, 512, rope=False, ring=True, nonfinite=True)


def ring_rope_512(dev, seed):
    return _norm_case(dev, seed, 512, rope=True, ring=True)


# ---- TP 1 (one chip: the P150), the traced per-device shapes ----
def tp1_rope_16384(dev, seed):
    return _norm_case(dev, seed, 16384, rope=True, ring=False)


def tp1_norope_16384(dev, seed):
    return _norm_case(dev, seed, 16384, rope=False, ring=False)


def tp1_norope_512(dev, seed):
    return _norm_case(dev, seed, 512, rope=False, ring=False)


def tp1_rope_512(dev, seed):
    return _norm_case(dev, seed, 512, rope=True, ring=False)
