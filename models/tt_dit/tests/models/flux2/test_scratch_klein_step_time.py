# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: FLUX.2 klein 4B denoising time per step, untraced against traced, at 1024x1024 with the GPU
benchmark's text-to-image inputs. Run under scratch_host_time_wrapper.py, the untraced timed runs also
report the ttnn op calls per step and their host time.

Untraced runs come first, since a pipeline refuses untraced calls after it has captured a trace.
"""

import os
import statistics
from collections.abc import Callable

import pytest
from loguru import logger

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler
from models.tt_dit.pipelines.events import profiler_event_callback

from ....pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from .device_params import REQ_EXACT, line_params_flux2

_STEPS = 4
_RUNS = 3
_WIDTH, _HEIGHT = (int(v) for v in os.environ.get("KLEIN_WH", "1024x1024").split("x"))
_DEVICE_PARAMS = {**line_params_flux2, **REQ_EXACT, "trace_region_size": 200_000_000}


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [[(2, 4), _DEVICE_PARAMS], [(2, 2), _DEVICE_PARAMS]],
    ids=["2x4", "2x2"],
    indirect=["mesh_device", "device_params"],
)
def test_klein_step_time(*, mesh_device: ttnn.MeshDevice, model_location_generator: Callable[[str], str]) -> None:
    pipeline = Flux2Pipeline.create_pipeline(
        mesh_device=mesh_device,
        checkpoint_name=model_location_generator("black-forest-labs/FLUX.2-klein-4B"),
        width=_WIDTH,
        height=_HEIGHT,
        resolutions=[(_WIDTH, _HEIGHT)],
        trace_warmup=False,
    )
    profiler = BenchmarkProfiler()

    def run(*, traced: bool, iteration: int) -> None:
        with profiler("request", iteration=iteration):
            _run(traced=traced, iteration=iteration)

    def _run(*, traced: bool, iteration: int) -> None:
        pipeline(
            prompts=["A cat holding a sign that says hello world"],
            num_inference_steps=_STEPS,
            guidance_scale=1.0,
            seed=123,
            width=_WIDTH,
            height=_HEIGHT,
            traced=traced,
            on_event=profiler_event_callback(profiler, iteration),
        )
        ttnn.synchronize_device(mesh_device)

    def steps(its: range) -> list[float]:
        return [
            profiler.get_duration(f"denoising_step_{j}", i)
            for i in its
            for j in range(_STEPS)
            if profiler.contains_step(f"denoising_step_{j}", i)
        ]

    def totals(its: range) -> list[float]:
        return [profiler.get_duration("denoising", i) for i in its]

    totals_of_host = getattr(ttnn, "_host_time_totals", None)

    run(traced=False, iteration=0)  # compiles
    untraced = range(1, 1 + _RUNS)
    ttnn_reset = getattr(ttnn, "_host_time_reset", lambda: None)
    ttnn_reset()
    for i in untraced:
        run(traced=False, iteration=i)
    if totals_of_host is not None:
        # The whole request's calls; the denoising loop is most of them.
        seconds = sum(v[0] for v in totals_of_host.values())
        calls = sum(v[1] for v in totals_of_host.values())
        logger.info(
            f"KLEIN_STEP host: {calls / _RUNS:.0f} ttnn calls and {seconds / _RUNS:.3f} s of host time per request, "
            f"{1e6 * seconds / max(calls, 1):.1f} us per call"
        )
    ttnn_reset()

    for i in range(10, 12):  # the first captures the traces
        run(traced=True, iteration=i)
    traced = range(20, 20 + _RUNS)
    for i in traced:
        run(traced=True, iteration=i)

    for name, its in (("untraced", untraced), ("traced", traced)):
        s = steps(its)
        logger.info(
            f"KLEIN_STEP {_WIDTH}x{_HEIGHT} {tuple(mesh_device.shape)} {name}: step median "
            f"{statistics.median(s):.4f} s, steps {[round(x, 4) for x in s]}, denoising "
            f"{[round(x, 3) for x in totals(its)]}, whole request "
            f"{[round(profiler.get_duration('request', i), 3) for i in its]}"
        )
