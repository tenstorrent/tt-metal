# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: Klein 4B performance with 0 and 1 reference image at several sizes, with the GPU benchmark's
inputs (gpu-benchmark/inputs/flux2-klein.json: seed 123, guidance 1.0, its prompt and edit prompt, its first
edit image).

Every size in KLEIN_WH is in the pipeline's `resolutions`, so all are timed traced. Per size and reference
count: one untraced run, NUM_UNMEASURED_RUNS traced runs (the first captures the traces), then NUM_PERF_RUNS
timed traced runs. The untraced image and the last traced one are written to generated/outputs/klein_perf/,
which the dispatch uploads as an artifact.
"""

import os
import statistics
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler
from models.tt_dit.pipelines.events import profiler_event_callback

from ....pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from .device_params import REQ_EXACT, line_params_flux2

NUM_UNMEASURED_RUNS = 2
NUM_PERF_RUNS = int(os.environ.get("KLEIN_PERF_RUNS", "5"))
_SEED = 123
_GUIDANCE = 1.0
_PROMPT = "A cat holding a sign that says hello world"
_EDIT_PROMPT = (
    "The magician bear is on the left, the alchemist bear is on the right, facing each other in the central park "
    "square."
)
_REFERENCE = Path(__file__).resolve().parent.parent / "gpu_benchmark_inputs" / "farmers-market.jpg"
_SIZES = [
    tuple(int(v) for v in wh.split("x"))
    for wh in os.environ.get("KLEIN_WH", "1024x1024,2048x2048,1536x1536,1200x864,1344x768,768x1344").split(",")
]
_OUT_DIR = Path("generated/outputs/klein_perf")
_TRACE_REGION_SIZE = int(os.environ.get("KLEIN_TRACE_REGION_SIZE", "200000000"))
_DEVICE_PARAMS = {**line_params_flux2, **REQ_EXACT, "trace_region_size": _TRACE_REGION_SIZE}


@pytest.mark.timeout(7200)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [[(2, 2), _DEVICE_PARAMS], [(2, 4), _DEVICE_PARAMS], [(4, 8), _DEVICE_PARAMS]],
    ids=["2x2", "2x4", "4x8"],
    indirect=["mesh_device", "device_params"],
)
def test_klein_benchmark_performance(
    *, mesh_device: ttnn.MeshDevice, model_location_generator: Callable[[str], str]
) -> None:
    mesh_shape = tuple(mesh_device.shape)
    width, height = _SIZES[0]
    pipeline = Flux2Pipeline.create_pipeline(
        mesh_device=mesh_device,
        checkpoint_name=model_location_generator("black-forest-labs/FLUX.2-klein-4B"),
        width=width,
        height=height,
        resolutions=_SIZES,
        trace_warmup=False,
    )
    reference = Image.open(_REFERENCE).convert("RGB")
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    profiler = BenchmarkProfiler()

    def run(width: int, height: int, count: int, *, traced: bool, iteration: int | None = None) -> Image.Image:
        images = pipeline(
            prompts=[_EDIT_PROMPT if count else _PROMPT],
            images=[reference] if count else None,
            num_inference_steps=4,
            guidance_scale=_GUIDANCE,
            seed=_SEED,
            width=width,
            height=height,
            traced=traced,
            on_event=None if iteration is None else profiler_event_callback(profiler, iteration),
        )
        ttnn.synchronize_device(mesh_device)
        return images[0].convert("RGB")

    def first_line(error: Exception) -> str:
        return (str(error).splitlines() or [repr(error)])[0][:300]

    lines = []
    summary = []
    failures = []
    case = 0
    for width, height in _SIZES:
        for count in (0, 1):
            label = f"{width}x{height}, {count} input image{'' if count == 1 else 's'}"
            name = f"{width}x{height}_{count}ref"
            first = 100_000 + case
            case += 1
            try:
                with profiler("untraced", iteration=first):
                    untraced = run(width, height, count, traced=False)
                untraced.save(_OUT_DIR / f"{name}_untraced.png")
                for _ in range(NUM_UNMEASURED_RUNS):  # the first captures this case's traces
                    run(width, height, count, traced=True)
                its = []
                for i in range(NUM_PERF_RUNS):
                    it = case * NUM_PERF_RUNS + i
                    with profiler("run", iteration=it):
                        image = run(width, height, count, traced=True, iteration=it)
                    its.append(it)
                    logger.info(f"{label} run {i + 1}: {profiler.get_duration('run', it):.3f}s")
                image.save(_OUT_DIR / f"{name}_traced.png")
            except Exception as error:  # noqa: BLE001
                failures.append(f"{label}: {first_line(error)}")
                logger.error(failures[-1])
                continue

            a = np.asarray(image).astype(np.float64)
            b = np.asarray(untraced).astype(np.float64)
            mse = np.mean((a - b) ** 2)
            psnr = 10 * np.log10(255**2 / mse) if mse > 0 else np.inf
            totals = [profiler.get_duration("run", it) for it in its]
            median = statistics.median(totals)
            summary.append(f"  {label:32} | median {median:7.3f}s")
            lines.append(f"Case: {label}  (traced against untraced {psnr:.1f} dB)")
            lines.append(
                f"  {'Total':14} | Median {median:8.4f}s | Mean {statistics.mean(totals):8.4f}s | "
                f"Min {min(totals):8.4f}s | Max {max(totals):8.4f}s | Runs {[round(t, 4) for t in totals]}"
            )
            for title, step in (
                ("Encoding", "encoder"),
                ("Image encoder", "image_encoder"),
                ("Denoising", "denoising"),
                ("VAE", "vae"),
            ):
                times = [profiler.get_duration(step, it) for it in its if profiler.contains_step(step, it)]
                if times:
                    lines.append(
                        f"  {title:14} | Median {statistics.median(times):8.4f}s | Min {min(times):8.4f}s | "
                        f"Max {max(times):8.4f}s"
                    )
            lines.append(f"  {'Untraced':14} | {profiler.get_duration('untraced', first):8.4f}s (first run)")

    print("\n" + "=" * 100)
    print("FLUX2 KLEIN BENCHMARK-INPUT PERFORMANCE RESULTS")
    print("=" * 100)
    print(f"Mesh Shape: {mesh_shape}, steps: 4, timed traced runs per case: {NUM_PERF_RUNS}")
    print("\n".join(lines))
    print("SUMMARY")
    print("\n".join(summary))
    for failure in failures:
        print(f"FAILED {failure}")
    print("=" * 100)
    assert not failures, "\n".join(failures)
