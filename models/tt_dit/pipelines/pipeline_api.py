# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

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

DEVICE_PARAM_KEYS = (
    "l1_small_size",
    "trace_region_size",
    "worker_l1_size",
    "num_command_queues",
    "dispatch_core_axis",
    "dispatch_core_type",
    "fabric_config",
    "fabric_router_config",
    "fabric_tensix_config",
    "reliability_mode",
    "fabric_manager",
)

_DEFAULT_FABRIC = {
    ttnn.Topology.Linear: ttnn.FabricConfig.FABRIC_1D,
    ttnn.Topology.Ring: ttnn.FabricConfig.FABRIC_1D_RING,
}


def fabric_params(mesh_shape: tuple[int, ...], topology: ttnn.Topology) -> dict:
    if math.prod(mesh_shape) == 1:
        return {}
    return {"fabric_config": _DEFAULT_FABRIC[topology]}


def with_device_overrides(device_params: dict, overrides: dict) -> dict:
    unknown = sorted(set(overrides) - set(DEVICE_PARAM_KEYS))
    if unknown:
        raise ValueError(f"not device params: {unknown}")
    return {**device_params, **overrides}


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
        raise NotImplementedError(f"{cls.__name__} must define get_pipeline_config")

    @classmethod
    def get_device_params(cls, mesh_shape: tuple[int, ...], **overrides) -> dict:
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
