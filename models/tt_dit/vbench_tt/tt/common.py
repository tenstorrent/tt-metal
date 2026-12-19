# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mesh and tensor helpers shared by the VBench model ports.

The scoring models are small, so every chip holds a full copy of the weights and a batch is split
across the chips along its first dimension (data parallel). No collective ops are needed.

Numerics follow the bf16 target the tolerances were set for: bf16 weights and activations, HiFi4 math
with fp32 accumulation. Values whose rounding moves the score more than bf16 allows (sampling
coordinates, flow, the final normalized features) stay in fp32 or on the host.
"""

from __future__ import annotations

import math
import os

import torch

import ttnn

TILE = 32


def open_mesh(shape=None, *, l1_small_size=32768, trace_region_size=0):
    """Open every chip as one mesh (or ``VBENCH_TT_MESH=RxC``) for data-parallel scoring."""
    if shape is None and os.environ.get("VBENCH_TT_MESH"):
        shape = tuple(int(x) for x in os.environ["VBENCH_TT_MESH"].lower().split("x"))
    if shape is None:
        shape = tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    return ttnn.open_mesh_device(
        ttnn.MeshShape(*shape), l1_small_size=l1_small_size, trace_region_size=trace_region_size
    )


def compute_config(mesh, *, fidelity=ttnn.MathFidelity.HiFi4):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def num_chips(mesh):
    return mesh.get_num_devices()


def replicate(mesh, tensor, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    """Upload a weight-like tensor, one full copy per chip."""
    return ttnn.from_torch(
        tensor.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def linear_weight(mesh, weight, bias=None, *, dtype=ttnn.bfloat16):
    """torch nn.Linear (out, in) weight and (out,) bias -> device (in, out) weight and (1, out) bias."""
    w = replicate(mesh, weight.detach().float().T, dtype=dtype)
    b = replicate(mesh, bias.detach().float().reshape(1, -1), dtype=dtype) if bias is not None else None
    return w, b


def pad_batch(tensor, multiple):
    """Pad dim 0 to a multiple of the chip count; returns the padded tensor and the real size."""
    n = tensor.shape[0]
    padded = math.ceil(n / multiple) * multiple
    if padded != n:
        tensor = torch.cat([tensor, tensor[-1:].expand(padded - n, *tensor.shape[1:])])
    return tensor, n


def shard_batch(mesh, tensor, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    """Split dim 0 across the chips (the caller pads it to a multiple of the chip count)."""
    return ttnn.from_torch(
        tensor.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def gather_batch(mesh, tensor, n=None):
    """Bring a batch-sharded tensor back to the host as fp32, trimmed to its real size ``n``."""
    out = ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
    return out if n is None else out[:n]


def round_up(n, multiple=TILE):
    return math.ceil(n / multiple) * multiple


def pcc(a, b):
    """Pearson correlation of two tensors, flattened, in float64."""
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return 1.0 if denom == 0 else float((a @ b) / denom)


def relative_rmse(ref, out):
    """RMSE / std(ref), as tt_dit's assert_quality."""
    ref, out = ref.double(), out.double()
    return float((ref - out).pow(2).mean().sqrt() / ref.std())
