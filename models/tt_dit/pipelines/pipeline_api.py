# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import math
from functools import cached_property
from typing import TYPE_CHECKING, Protocol, TypeVar

import ttnn

from ..utils.tracing import Tracer
from .residency import Residency

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .events import PipelineEventCallback


_R_co = TypeVar("_R_co", covariant=True)

# Every key a mesh is opened with (fabric settings and ttnn.open_mesh_device kwargs), at ttnn's default.
_BASE_DEVICE_PARAMS = {
    "l1_small_size": 0,
    "trace_region_size": 0,  # dynamic trace allocation
    "worker_l1_size": 0,  # the chip type's size
    "num_command_queues": 1,
    "reliability_mode": ttnn.FabricReliabilityMode.STRICT_INIT,
    "fabric_manager": ttnn.FabricManagerMode.DEFAULT,
    "require_exact_physical_num_devices": False,
    # None: the opener picks the value. get_device_params drops these keys, since the opener checks some by presence.
    "fabric_config": None,  # no fabric
    "fabric_router_config": None,  # the chip type's payload
    "fabric_tensix_config": None,  # the fixture's default for the chip type
    "dispatch_core_config": None,  # built from dispatch_core_axis and dispatch_core_type
    "dispatch_core_axis": None,  # the chip type's axis
    "dispatch_core_type": None,  # worker cores
    "offset": None,  # the mesh starts at the origin
    "physical_device_ids": None,  # the opener maps the devices
}

# The fabric each CCL topology runs on.
_FABRICS = {ttnn.Topology.Linear: ttnn.FabricConfig.FABRIC_1D, ttnn.Topology.Ring: ttnn.FabricConfig.FABRIC_1D_RING}


class MissingPresetError(ValueError):
    """This chip type has no preset for the mesh shape."""


def build_pipeline_config(
    mesh_shape: tuple[int, ...], overrides: dict, *, wh: dict, bh: dict, pipeline, consumer
) -> dict:
    """This chip type's preset for the shape (`bh` on Blackhole, else `wh`) with `overrides` on top.

    Raises MissingPresetError if the table has no row for the shape, TypeError for an override of a key no row of
    the table sets (the pipeline's other settings are `create_pipeline` arguments), and TypeError for a preset key
    `consumer` does not take: every key must be a keyword name of the function the config is passed to.
    """
    shape = tuple(mesh_shape)
    blackhole = ttnn.device.is_blackhole()
    presets = bh if blackhole else wh
    chip = "Blackhole" if blackhole else "Wormhole"
    if shape not in presets:
        known = ", ".join(map(str, sorted(presets)))
        raise MissingPresetError(f"no {pipeline.__name__} preset for mesh shape {shape} on {chip}; known: {known}")
    unset = overrides.keys() - {key for row in presets.values() for key in row}
    if unset:
        key = min(unset)
        raise TypeError(f"{pipeline.__name__}.get_pipeline_config: {key} is not a key of the {chip} preset table")
    config = {**presets[shape], **overrides}
    params = inspect.signature(consumer).parameters.values()
    named = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    unknown = config.keys() - named
    if unknown:
        raise TypeError(f"{consumer.__qualname__} takes no {', '.join(sorted(unknown))}")
    return config


def build_device_params(mesh_shape: tuple[int, ...], pipeline_config: dict, params: dict, overrides: dict) -> dict:
    """The settings to open the mesh with: ttnn's defaults, the Blackhole router payload (8192), the fabric of the
    config's topology (none on a single-device mesh), the pipeline's `params`, then the caller's `overrides`.

    `params` and `overrides` may not set `fabric_config` and must be keys of the base device params (TypeError). Values
    left at None are dropped, since the opener checks some keys by presence.
    """
    if "fabric_config" in params.keys() | overrides.keys():
        raise TypeError("fabric_config follows the pipeline config's topology; override the topology instead")
    unknown = (params.keys() | overrides.keys()) - _BASE_DEVICE_PARAMS.keys()
    if unknown:
        raise TypeError(f"unknown device params: {', '.join(sorted(unknown))}")
    device_params = dict(_BASE_DEVICE_PARAMS)
    if ttnn.device.is_blackhole():
        device_params["fabric_router_config"] = ttnn.FabricRouterConfig()
        device_params["fabric_router_config"].max_packet_payload_size_bytes = 8192
    if math.prod(mesh_shape) > 1:
        topology = pipeline_config["topology"]
        if topology not in _FABRICS:
            raise ValueError(f"no fabric for topology {topology}")
        device_params["fabric_config"] = _FABRICS[topology]
    device_params.update(params)
    device_params.update(overrides)
    return {key: value for key, value in device_params.items() if value is not None}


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
        """The pipeline settings for this shape (parallel axes, links, ...), which `create_pipeline` builds from.

        Each pipeline writes its own, usually one `build_pipeline_config` call on its preset table.
        """
        raise NotImplementedError(f"{cls.__name__} must define get_pipeline_config")

    @classmethod
    def get_device_params(cls, mesh_shape: tuple[int, ...], pipeline_config: dict | None = None, **overrides) -> dict:
        """The settings to open this shape's mesh with, so that `create_pipeline` works on it.

        Each pipeline writes its own, usually one `build_device_params` call with its constant device params;
        `pipeline_config` None means this shape's `get_pipeline_config`.
        """
        raise NotImplementedError(f"{cls.__name__} must define get_device_params")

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
