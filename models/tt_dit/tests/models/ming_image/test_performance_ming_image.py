# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design latency on a 4x8 Blackhole Galaxy at the production configuration (2048x2048, 12 steps,
guidance 1.0, seed 0), measured at the 160 W limit (TT_METAL_TDP_LIMIT_WATTS=160).

One image compiles, then the warm image is timed by sections (the tt_dit event -> BenchmarkProfiler path); its final
latents must equal the first image's bit for bit. Each section must stay under a ceiling that catches a gross
regression; BenchmarkData is saved in CI.
"""

import torch
from loguru import logger

import ttnn
from models.perf.benchmarking_utils import BenchmarkData, BenchmarkProfiler

from ....pipelines.events import profiler_event_callback
from ....pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from .common import GENERATE_KWARGS, MESH_PARAMS, PROMPTS

# Ceilings in seconds. Measured warm: 0.26, 1.93, 0.15 and 2.34.
TARGETS = {"encoder": 0.35, "denoising": 2.2, "vae": 0.2, "total": 2.7}


@MESH_PARAMS
def test_ming_image_performance(*, mesh_device: ttnn.MeshDevice, is_ci_env: bool) -> None:
    pipe = MingImagePipeline.create_pipeline(mesh_device=mesh_device, run_warmup=False)
    pipe(PROMPTS[0], **GENERATE_KWARGS)  # compiles
    first_latents = pipe.last_latents

    profiler = BenchmarkProfiler()
    with profiler("run", iteration=0):
        pipe(PROMPTS[0], **GENERATE_KWARGS, on_event=profiler_event_callback(profiler, 0))
    measurements = {s: profiler.get_duration(s) for s in TARGETS}
    logger.info(" | ".join(f"{s} {t:.3f} s" for s, t in measurements.items()))
    assert torch.equal(first_latents, pipe.last_latents), "the warm image differs from the first"

    if is_ci_env:
        benchmark_data = BenchmarkData()
        for s, target in TARGETS.items():
            benchmark_data.add_measurement(
                profiler=profiler, iteration=0, step_name=s, name=s, value=measurements[s], target=target
            )
        benchmark_data.save_partial_run_json(
            profiler,
            run_type="BH_GLX",
            ml_model_name="Ming-Image-0.2-Design",
            batch_size=1,
            config_params=GENERATE_KWARGS,
        )
    regressions = [f"{s}: {measurements[s]:.3f} s > {t} s" for s, t in TARGETS.items() if measurements[s] > t]
    assert not regressions, "perf regression: " + "; ".join(regressions)
