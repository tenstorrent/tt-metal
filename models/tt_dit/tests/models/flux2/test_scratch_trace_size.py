# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: the trace region each Klein trace takes, per size and tracer."""

from __future__ import annotations

import functools
from collections.abc import Callable

import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from models.tt_dit.utils import tracing

from .device_params import line_params_flux2

PARAMS = {**line_params_flux2, "trace_region_size": 400_000_000}


def _trace_bytes(device: ttnn.MeshDevice) -> int:
    view = ttnn.device.get_memory_view(device, ttnn.BufferType.TRACE)
    return sum(int(b["size"]) for b in view.block_table if b.get("allocated") == "yes")


@pytest.mark.parametrize("mesh_device, device_params", [[(2, 4), PARAMS], [(2, 2), PARAMS]], ids=["2x4", "2x2"], indirect=True)
def test_scratch_trace_size(
    *, mesh_device: ttnn.MeshDevice, model_location_generator: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    label = {"name": "?"}
    end = ttnn.end_trace_capture

    @functools.wraps(end)
    def end_and_log(device, trace_id, *args, **kwargs):
        before = _trace_bytes(device)
        out = end(device, trace_id, *args, **kwargs)
        after = _trace_bytes(device)
        logger.info(f"TRACE_SIZE {label['name']} +{after - before} total {after}")
        return out

    monkeypatch.setattr(ttnn, "end_trace_capture", end_and_log)
    call = tracing.Tracer.__call__

    def labelled(self, *args, **kwargs):
        label["name"] = getattr(self._function, "__qualname__", str(self._function)) if hasattr(self, "_function") else "?"
        return call(self, *args, **kwargs)

    monkeypatch.setattr(tracing.Tracer, "__call__", labelled)

    pipeline = Flux2Pipeline.create_pipeline(
        mesh_device=mesh_device,
        checkpoint_name=model_location_generator("black-forest-labs/FLUX.2-klein-4B"),
        trace_warmup=False,
    )
    reference = Image.open("models/sample_data/demo.jpeg")
    for width, height in pipeline.resolutions:
        for edit in (False, True):
            label["size"] = f"{width}x{height}{' edit' if edit else ''}"
            logger.info(f"TRACE_CASE {label['size']}")
            pipeline(
                prompts=["a lighthouse"],
                images=[reference] if edit else None,
                num_inference_steps=4,
                seed=0,
                width=width,
                height=height,
                traced=True,
            )
