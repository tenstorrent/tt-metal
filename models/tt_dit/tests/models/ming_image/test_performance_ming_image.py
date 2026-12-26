# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design latency on a 4x8 Blackhole Galaxy at the production configuration (2048x2048, 12 steps,
guidance 1.0, seed 0), lossless and at `precision="low"`, measured at the 160 W limit (TT_METAL_TDP_LIMIT_WATTS=160).

One image compiles, then the warm image is timed by sections (the tt_dit event -> BenchmarkProfiler path); its final
latents must equal the first image's bit for bit. Each section must stay under a ceiling that catches a gross
regression; BenchmarkData is saved in CI.
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

from models.perf.benchmarking_utils import BenchmarkData, BenchmarkProfiler
from models.tt_dit.pipelines.events import profiler_event_callback
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from models.tt_dit.tests.models.ming_image.common import DEVICE_PARAMS, MESH_SHAPE, PROMPTS, weights_dir

WIDTH = HEIGHT = 2048
STEPS = 12
SECTIONS = ("encoder", "denoising", "vae", "total")
# Warm seconds; measured 0.20 / 2.52 / 0.12 / 2.84 lossless and 0.20 / 1.55 / 0.12 / 1.87 low.
TARGETS = {
    "lossless": {"encoder": 0.4, "denoising": 2.9, "vae": 0.25, "total": 3.2},
    "low": {"encoder": 0.4, "denoising": 1.9, "vae": 0.25, "total": 2.2},
}


@pytest.mark.parametrize(
    ("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8sp4tp8"]
)
@pytest.mark.parametrize("precision", ["lossless", "low"])
def test_ming_image_performance(*, mesh_device, is_ci_env, precision: str) -> None:
    pipe = MingImagePipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(), precision=precision, run_warmup=False
    )
    kwargs = dict(width=WIDTH, height=HEIGHT, num_inference_steps=STEPS, guidance_scale=1.0, seed=0)
    pipe(PROMPTS[0], **kwargs)  # compiles
    first_latents = pipe.last_latents

    profiler = BenchmarkProfiler()
    with profiler("run", iteration=0):
        pipe(PROMPTS[0], **kwargs, on_event=profiler_event_callback(profiler, 0))
    measurements = {s: profiler.get_duration(s) for s in SECTIONS}
    logger.info(
        f"{precision} {WIDTH}x{HEIGHT}, {STEPS} steps: "
        + " | ".join(f"{s} {measurements[s]:.3f} s" for s in SECTIONS)
        + f" | {pipe.last_timings.summary()}"
    )
    assert torch.equal(first_latents, pipe.last_latents), "the warm image differs from the first"

    targets = TARGETS[precision]
    if is_ci_env:
        benchmark_data = BenchmarkData()
        for s in SECTIONS:
            benchmark_data.add_measurement(
                profiler=profiler, iteration=0, step_name=s, name=s, value=measurements[s], target=targets[s]
            )
        benchmark_data.save_partial_run_json(
            profiler,
            run_type="BH_GLX",
            ml_model_name="Ming-Image-0.2-Design",
            batch_size=1,
            config_params={"width": WIDTH, "height": HEIGHT, "steps": STEPS, "precision": precision},
        )
    regressions = [f"{s}: {measurements[s]:.3f} s > {targets[s]} s" for s in SECTIONS if measurements[s] > targets[s]]
    assert not regressions, "perf regression: " + "; ".join(regressions)
