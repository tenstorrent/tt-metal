# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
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

# Every key a mesh is opened with (fabric settings and ttnn.open_mesh_device kwargs), at ttnn's default.
BASE_DEVICE_PARAMS = {
    "l1_small_size": 0,
    "trace_region_size": 0,  # dynamic trace allocation
    "worker_l1_size": 0,  # the chip type's size
    "num_command_queues": 1,
    "reliability_mode": ttnn.FabricReliabilityMode.STRICT_INIT,
    "fabric_manager": ttnn.FabricManagerMode.DEFAULT,
    "require_exact_physical_num_devices": False,
    # None: the opener picks the value. finish_device_params drops these keys, since the opener checks some by presence.
    "fabric_config": None,  # no fabric
    "fabric_router_config": None,  # the chip type's payload
    "fabric_tensix_config": None,  # the fixture's default for the chip type
    "dispatch_core_config": None,  # built from dispatch_core_axis and dispatch_core_type
    "dispatch_core_axis": None,  # the chip type's axis
    "dispatch_core_type": None,  # worker cores
    "offset": None,  # the mesh starts at the origin
    "physical_device_ids": None,  # the opener maps the devices
}


def base_device_params() -> dict:
    """A copy of BASE_DEVICE_PARAMS, plus what every pipeline sets on this chip type."""
    params = dict(BASE_DEVICE_PARAMS)
    if ttnn.device.is_blackhole():
        router = ttnn.FabricRouterConfig()
        router.max_packet_payload_size_bytes = 8192
        params["fabric_router_config"] = router
    return params


def fabric_config_for(topology: ttnn.Topology, mesh_shape: tuple[int, ...] | None = None) -> ttnn.FabricConfig | None:
    """The fabric a pipeline config's CCL topology runs on; a single-device `mesh_shape` opens none (None)."""
    if mesh_shape is not None and math.prod(mesh_shape) == 1:
        return None
    fabrics = {ttnn.Topology.Linear: ttnn.FabricConfig.FABRIC_1D, ttnn.Topology.Ring: ttnn.FabricConfig.FABRIC_1D_RING}
    if topology not in fabrics:
        raise ValueError(f"no fabric for topology {topology}")
    return fabrics[topology]


def finish_device_params(params: dict, overrides: dict) -> dict:
    """Apply a caller's overrides, which must be keys of BASE_DEVICE_PARAMS, and drop the keys left at None.

    The fabric is not an override: it follows the pipeline config's topology (`fabric_config_for`).
    """
    if "fabric_config" in overrides:
        raise TypeError("fabric_config follows the pipeline config's topology; override the topology instead")
    unknown = overrides.keys() - BASE_DEVICE_PARAMS.keys()
    if unknown:
        raise TypeError(f"unknown device params: {', '.join(sorted(unknown))}")
    params.update(overrides)
    return {key: value for key, value in params.items() if value is not None}


class MissingPresetError(ValueError):
    """This chip type has no preset for the mesh shape."""


def lookup_preset(mesh_shape: tuple[int, ...], *, wh: dict, bh: dict, pipeline: str):
    """This chip type's preset for the shape, else MissingPresetError.

    The shape-table lookup used by `build_pipeline_config` and by `get_device_params` for per-shape device values.
    """
    shape = tuple(mesh_shape)
    chip, presets = ("Blackhole", bh) if ttnn.device.is_blackhole() else ("Wormhole", wh)
    if shape not in presets:
        known = ", ".join(map(str, sorted(presets)))
        raise MissingPresetError(f"no {pipeline} preset for mesh shape {shape} on {chip}; known: {known}")
    return presets[shape]


# The pipeline config every pipeline starts from, by chip type and mesh shape: the DiT layout and its CCL settings.
# A pipeline's own table holds only its differences.
BASE_PIPELINE_CONFIG_BH = {
    (1, 2): {"sp": (1, 0), "tp": (2, 1), "num_links": 2, "topology": ttnn.Topology.Linear},
    (1, 4): {"sp": (1, 0), "tp": (4, 1), "num_links": 2, "topology": ttnn.Topology.Linear},
    (2, 2): {"sp": (2, 0), "tp": (2, 1), "num_links": 2, "topology": ttnn.Topology.Linear},
    (2, 4): {"sp": (2, 0), "tp": (4, 1), "num_links": 2, "topology": ttnn.Topology.Linear},
    (4, 8): {"sp": (8, 1), "tp": (4, 0), "num_links": 2, "topology": ttnn.Topology.Linear},
    (4, 32): {"sp": (32, 1), "tp": (4, 0), "num_links": 2, "topology": ttnn.Topology.Ring},
}
BASE_PIPELINE_CONFIG_WH = {
    (1, 4): {"sp": (1, 0), "tp": (4, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    (1, 8): {"sp": (1, 0), "tp": (8, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    (2, 4): {"sp": (2, 0), "tp": (4, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    (4, 4): {"sp": (4, 0), "tp": (4, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    (4, 8): {"sp": (8, 1), "tp": (4, 0), "num_links": 4, "topology": ttnn.Topology.Linear},
}


def check_pipeline_config(config: dict, consumer) -> None:
    """Raise TypeError unless every key of `config` is a named parameter of `consumer`, the function it is passed to."""
    params = inspect.signature(consumer).parameters.values()
    named = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    unknown = config.keys() - named
    if unknown:
        raise TypeError(f"{consumer.__qualname__} takes no {', '.join(sorted(unknown))}")


def build_pipeline_config(
    mesh_shape: tuple[int, ...], overrides: dict, *, wh: dict, bh: dict, pipeline: str, consumer
) -> dict:
    """The shape's base config with the pipeline's differences (`wh`, `bh`) and a caller's overrides on top.

    The shape is found as in `lookup_preset`. Every key must be a parameter of `consumer`.
    """
    wh = {shape: {**BASE_PIPELINE_CONFIG_WH.get(shape, {}), **differences} for shape, differences in wh.items()}
    bh = {shape: {**BASE_PIPELINE_CONFIG_BH.get(shape, {}), **differences} for shape, differences in bh.items()}
    config = {**lookup_preset(mesh_shape, wh=wh, bh=bh, pipeline=pipeline), **overrides}
    check_pipeline_config(config, consumer)
    return config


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
    def get_device_params(cls, mesh_shape: tuple[int, ...], pipeline_config: dict | None = None, **overrides) -> dict:
        """The settings to open this shape's mesh with, so that create_pipeline(mesh_device) works on it.

        Fabric settings and ttnn.open_mesh_device kwargs; the mesh_device fixture consumes them. The fabric follows
        `pipeline_config`'s topology (`fabric_config_for`); `None` means this shape's `get_pipeline_config`.

        Three layers:
        1. `base_device_params()`: every key at ttnn's default, plus what all pipelines share.
        2. Each pipeline sets what is consistent for that model: by shape (its preset, through `lookup_preset`), chip
           type, and the settings it reads from the pipeline config (its topology, and variant settings such as
           MiniMax's `task`). A pipeline built on another calls `super()`, then adjusts.
        3. A caller's one-off needs are `**overrides`, keys of `BASE_DEVICE_PARAMS`, applied by
           `finish_device_params`.
        """
        raise NotImplementedError(f"{cls.__name__} must define get_device_params")

    @classmethod
    def get_pipeline_config(cls, mesh_shape: tuple[int, ...], **overrides) -> dict:
        """The pipeline settings for this shape (parallel axes, links, ...), which `create_pipeline` builds from.

        Three layers, as for device params, through `build_pipeline_config`:
        1. `BASE_PIPELINE_CONFIG_BH` / `_WH`: the DiT layout and CCL settings for the shape.
        2. The pipeline's differences for the shape, and named keywords for real variants of the pipeline.
        3. A caller's one-off needs as `**overrides`.
        Every key must be a parameter of the function the config is passed to.
        """
        raise NotImplementedError(f"{cls.__name__} must define get_pipeline_config")

    @classmethod
    def open_mesh_device(
        cls, mesh_shape: tuple[int, ...], pipeline_config: dict | None = None, **overrides
    ) -> ttnn.MeshDevice:
        """Set the fabric and open a mesh with `get_device_params(mesh_shape, pipeline_config, **overrides)`.

        Pass `create_pipeline` the same `pipeline_config`, so the fabric matches its topology.
        """
        return open_mesh(mesh_shape, cls.get_device_params(mesh_shape, pipeline_config, **overrides))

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
