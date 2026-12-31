# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Configuration for the MoonViT-V2 encoder, patch merger and projector on device.

`MoonViTConfig` is `host_config.HostConfig` with the buckets, which are defined in `bucket_config.py`.
`VisionParallel` is the mesh layout the TT modules receive, resolved from a sequence-parallel `ParallelFactor` and
the `TT_CCL` that owns the ring resources (`ccl.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import ttnn

from .bucket_config import BUCKETS, ONE_DEVICE_MAX_PATCHES, BucketConfig, check_bucket_split
from .ccl import ParallelFactor, TT_CCL
from .host_config import HostConfig


@dataclass(frozen=True)
class MoonViTConfig(HostConfig):
    # The padded lengths: a grid is padded to the rows of the shortest bucket that holds it (`select_bucket`), and
    # ring attention masks the padding.
    buckets: tuple[BucketConfig, ...] = BUCKETS


class VisionParallel(NamedTuple):
    """Sequence parallelism only: weights are replicated, the sequence is split along `sp_axis`."""

    sp_axis: int | None
    sp_factor: int
    ccl: TT_CCL | None

    @property
    def sp(self) -> bool:
        return self.sp_factor > 1


def resolve_parallel(
    mesh_device: ttnn.MeshDevice,
    sequence_parallel: ParallelFactor | None,
    ccl: TT_CCL | None,
    config: MoonViTConfig,
) -> VisionParallel:
    """The mesh layout, checked against every one of `config.buckets`."""
    sp = sequence_parallel
    if sp is None or sp.factor == 1:
        longest = max(bucket.padded_length for bucket in config.buckets)
        if longest > ONE_DEVICE_MAX_PATCHES:
            raise ValueError(
                f"a bucket of {longest} rows on one device: it runs at most one ring chip's share, "
                f"{ONE_DEVICE_MAX_PATCHES} rows"
            )
        check_bucket_split(config, 1)
        return VisionParallel(sp_axis=None, sp_factor=1, ccl=ccl)
    if ccl is None:
        raise ValueError("sequence parallelism needs a TT_CCL")
    if tuple(mesh_device.shape)[sp.mesh_axis] != sp.factor:
        raise ValueError(f"sp factor {sp.factor} != mesh axis {sp.mesh_axis} size {tuple(mesh_device.shape)}")
    check_bucket_split(config, sp.factor)
    return VisionParallel(sp_axis=sp.mesh_axis, sp_factor=sp.factor, ccl=ccl)


def _kernel_config(mesh_device: ttnn.MeshDevice, fidelity: ttnn.MathFidelity, *, packer_l1_acc: bool = False):
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=packer_l1_acc,
    )


def compute_kernel_config(mesh_device: ttnn.MeshDevice):
    """HiFi4 with fp32 accumulation: the norms, patch embed and projector."""
    return _kernel_config(mesh_device, ttnn.MathFidelity.HiFi4)


def linear_kernel_config(mesh_device: ttnn.MeshDevice):
    """HiFi3 with fp32 accumulation and packer L1 accumulation: the encoder's wqkv, wo, fc0 and fc1."""
    return _kernel_config(mesh_device, ttnn.MathFidelity.HiFi3, packer_l1_acc=True)


def sdpa_kernel_config(mesh_device: ttnn.MeshDevice):
    """HiFi3 with fp32 accumulation: the ring attention op, which also uses its approximate exp
    (`vision_attention.py`)."""
    return _kernel_config(mesh_device, ttnn.MathFidelity.HiFi3)
