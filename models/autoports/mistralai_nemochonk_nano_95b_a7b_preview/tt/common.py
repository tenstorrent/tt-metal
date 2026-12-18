"""Mesh, tensor and CCL helpers shared by the model's prefill glue (ttnn ops), TP=4 on a 1x4 QB2 mesh."""
from __future__ import annotations

import os

import torch

import ttnn

MESH_SHAPE = (1, 4)
TP = 4


def fabric_router_config(payload_bytes=8192):
    r = ttnn.FabricRouterConfig()
    r.max_packet_payload_size_bytes = payload_bytes
    return r


def open_mesh(trace_region_size=400_000_000, l1_small_size=0, worker_l1_size=None):
    """Open the 1x4 mesh with a 1D ring fabric (QB2 supports a ring over its 4 chips)."""
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=fabric_router_config())
    kw = dict(trace_region_size=trace_region_size, l1_small_size=l1_small_size)
    if worker_l1_size is not None:
        kw["worker_l1_size"] = worker_l1_size
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), **kw)
    return mesh


def close_mesh(mesh):
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def replicate(mesh, t: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def shard(mesh, t: torch.Tensor, dim: int, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    """Split `t` along `dim` into TP chunks, chunk i on chip i."""
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim)
    )


def to_torch_chip(t, chip=0) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float()


def to_torch_concat(t, dim) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t)], dim=dim)


def all_reduce(t, mem=ttnn.DRAM_MEMORY_CONFIG):
    """Sum of the per-chip partials, replicated on every chip."""
    return ttnn.all_reduce(t, cluster_axis=1, memory_config=mem, topology=ttnn.Topology.Ring)


def all_gather(t, dim, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.all_gather(t, dim=dim, cluster_axis=1, memory_config=mem, topology=ttnn.Topology.Ring)


def compute_cfg(fidelity="hifi2", fp32_acc=True, packer_l1_acc=False):
    f = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
         "hifi4": ttnn.MathFidelity.HiFi4}[fidelity]
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=fp32_acc, packer_l1_acc=packer_l1_acc
    )
