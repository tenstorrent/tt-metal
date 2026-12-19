# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from functools import cached_property
from typing import TYPE_CHECKING, Protocol, TypeVar

import ttnn
from tt_py_test_utils_common.device_params import close_mesh, open_mesh

from ..utils.tracing import Tracer
from .residency import Residency

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .events import PipelineEventCallback


_R_co = TypeVar("_R_co", covariant=True)

# The device params get_device_params may return; leave one out to keep the opener's default.
DEVICE_PARAM_KEYS = (
    "l1_small_size",
    "trace_region_size",  # absent: the fixture picks the SKU's trace budget when it knows one
    "worker_l1_size",
    "num_command_queues",
    "dispatch_core_axis",
    "dispatch_core_type",
    "fabric_config",  # set by fabric_params
    "fabric_router_config",
    "fabric_tensix_config",
    "reliability_mode",
    "fabric_manager",
)

# Default fabric per CCL topology. Linear also runs on FABRIC_1D_RING; another fabric (e.g. 2D) is a
# fabric_config device override.
_FABRICS = {ttnn.Topology.Linear: ttnn.FabricConfig.FABRIC_1D, ttnn.Topology.Ring: ttnn.FabricConfig.FABRIC_1D_RING}


def fabric_params(mesh_shape: tuple[int, ...], topology: ttnn.Topology) -> dict:
    """The default fabric for the topology; none on one device."""
    if math.prod(mesh_shape) == 1:
        return {}
    return {"fabric_config": _FABRICS[topology]}


class _Pipeline(Protocol[_R_co]):
    def __call__(
        self,
        *,
        prompts: Sequence[str],
        negative_prompts: Sequence[str] | None,
        num_inference_steps: int,
        seed: int,
        traced: bool,
        on_event: PipelineEventCallback | None,
    ) -> _R_co:
        ...


class PipelineAPIMixin:
    @classmethod
    def get_pipeline_config(cls, mesh_shape: tuple[int, ...], **overrides) -> dict:
        """The pipeline settings for this shape (parallel axes, links, ...), which `create_pipeline` builds from."""
        raise NotImplementedError(f"{cls.__name__} must define get_pipeline_config")

    @classmethod
    def get_device_params(cls, mesh_shape: tuple[int, ...], pipeline_config: dict | None = None) -> dict:
        """The settings to open this shape's mesh with; `pipeline_config` None means this shape's preset.

        Returns only the DEVICE_PARAM_KEYS the pipeline sets.
        """
        raise NotImplementedError(f"{cls.__name__} must define get_device_params")

    @classmethod
    def open_mesh_device(cls, mesh_shape: tuple[int, ...], pipeline_config: dict | None = None) -> ttnn.MeshDevice:
        """Set the fabric and open a mesh with `get_device_params(mesh_shape, pipeline_config)`.

        Pass `create_pipeline` the same `pipeline_config`, so the fabric matches its topology.
        """
        return open_mesh(mesh_shape, cls.get_device_params(mesh_shape, pipeline_config))

    @classmethod
    def close_mesh_device(cls, mesh_device: ttnn.MeshDevice) -> None:
        """Close a mesh from `open_mesh_device` and disable the fabric it set."""
        close_mesh(mesh_device)

    @cached_property
    def residency(self) -> Residency:
        return Residency(self)

    def release_traces(self) -> None:
        """Release every captured trace.

        Override only to also release traces that are not `Tracer`s; releasing less than every `Tracer` is unsound,
        since a load after any capture can land in any live trace's scratch.
        """
        Tracer.release_all()

    def run_single_prompt(
        self: _Pipeline[_R_co],
        *,
        prompt: str,
        negative_prompt: str | None = None,
        num_inference_steps: int,
        seed: int = 0,
        on_event: PipelineEventCallback | None = None,
    ) -> _R_co:
        return self(
            prompts=[prompt],
            negative_prompts=[negative_prompt] if negative_prompt is not None else None,
            num_inference_steps=num_inference_steps,
            seed=seed,
            traced=True,
            on_event=on_event,
        )
