# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import os
import statistics

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.perf.benchmarking_utils import BenchmarkData, BenchmarkProfiler
from models.tt_dit.pipelines.events import profiler_event_callback

from ....pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from ....utils.test import create_fabric_router_config, preset_row
from .device_params import REQ_EXACT

# The Galaxy rows send 8 KB packets.
GALAXY_DEVICE = {**REQ_EXACT, "fabric_router_config": create_fabric_router_config()}
GALAXY_RING_DEVICE = {**GALAXY_DEVICE, "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}

NUM_INFERENCE_STEPS = 50
NUM_PERF_RUNS = 3

# Upper bounds in seconds, 1.5x the 1024x1024 / 50-step numbers
# These are more like regression tripwires, not a-priori determined perf targets.
#
# The key is (mesh shape, width, topology, sp_axis, is_fsdp), which is what it takes to name one
# parametrization uniquely.
#
# Configs absent from this table are reported but we don't asssert on any perf targets.
PERF_THRESHOLDS = {
    ((4, 8), 1024, ttnn.Topology.Ring, 0, False): {
        "total_encoding_time": 0.13,  # measured 0.0971
        "denoising_steps_time": 0.20 * NUM_INFERENCE_STEPS,  # measured 0.1476/step, 7.3997 total
        "vae_decoding_time": 0.49,  # measured 0.1797
        "total_time": 9.8125,  # measured 7.6956
    },
}

# Profiler step name -> the PERF_THRESHOLDS key it is gated against.
_STEP_TO_METRIC = {
    "encoder": "total_encoding_time",
    "denoising": "denoising_steps_time",
    "vae": "vae_decoding_time",
    "run": "total_time",
}


@pytest.mark.timeout(6000)
@pytest.mark.parametrize(
    "width, height",
    [
        (1024, 1024),
        (2048, 2048),
        (4096, 4096),
        (8192, 8192),
    ],
    ids=[
        "1024x1024",
        "2048x2048",
        "4096x4096",
        "8192x8192",
    ],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, pipeline_config, is_fsdp, dynamic_load",
    [
        # Without dynamic_load the encoder OOMs during weight conversion on 4 chips.
        preset_row(Flux2Pipeline, (2, 2), device=REQ_EXACT, extra=(True, True), id="bh_qb"),
        # The Blackhole layout on both chip types (the Wormhole 2x4 preset swaps the axes and has one link).
        preset_row(
            Flux2Pipeline,
            (2, 4),
            device=REQ_EXACT,
            config={"sp_axis": 0, "tp_axis": 1, "vae_tp_axis": 1, "vae_h_axis": 0, "num_links": 2},
            extra=(False, False),
            id="bh_lb",
        ),
        preset_row(Flux2Pipeline, (4, 8), device=GALAXY_DEVICE, extra=(False, False), id="bh_glx_linear"),
        preset_row(
            Flux2Pipeline,
            (4, 8),
            device=GALAXY_RING_DEVICE,
            config={"topology": ttnn.Topology.Ring},
            extra=(False, False),
            id="bh_glx_ring_sp0tp1_nofsdp",
        ),
        preset_row(
            Flux2Pipeline,
            (4, 8),
            device=GALAXY_RING_DEVICE,
            config={"topology": ttnn.Topology.Ring, "sp_axis": 1, "tp_axis": 0},
            extra=(False, False),
            id="bh_glx_ring_sp1tp0",
        ),
        preset_row(
            Flux2Pipeline,
            (4, 8),
            device=GALAXY_RING_DEVICE,
            config={"topology": ttnn.Topology.Ring},
            extra=(True, False),
            id="bh_glx_ring_sp0tp1_fsdp",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_flux2_performance(
    *,
    mesh_device: ttnn.MeshDevice,
    pipeline_config: dict,
    is_fsdp: bool,
    dynamic_load: bool,
    width: int,
    height: int,
    model_location_generator,
    is_ci_env: bool,
) -> None:
    """Performance test for Flux2 pipeline across machine types and resolutions."""

    benchmark_profiler = BenchmarkProfiler()

    sp_axis = pipeline_config["sp_axis"]
    topology = pipeline_config["topology"]
    sp_factor = tuple(mesh_device.shape)[sp_axis]
    tp_factor = tuple(mesh_device.shape)[pipeline_config["tp_axis"]]

    logger.info(
        f"Config: {width}x{height}, mesh={tuple(mesh_device.shape)}, "
        f"sp={sp_factor}, tp={tp_factor}, topology={topology}"
    )

    # Pipeline creation includes internal warmup (2 steps at target resolution).
    pipeline = Flux2Pipeline.create_pipeline(
        mesh_device=mesh_device,
        checkpoint_name=model_location_generator("black-forest-labs/FLUX.2-dev"),
        pipeline_config=pipeline_config,
        width=width,
        height=height,
        resolutions=[(width, height)],
        dynamic_load=dynamic_load,
        is_fsdp=is_fsdp,
        trace_warmup=True,
        shard_prompt=True,
    )

    # Performance measurement runs
    logger.info(f"Running {NUM_PERF_RUNS} timed iterations...")

    prompts = [
        "A photo of a cat sitting on a windowsill at sunset",
        "A lifelike, warm portrait of a woman in her late 30s, shot on an 85mm lens, golden-hour lighting casting a soft glow, shallow depth of field, sharp focus on the eyes, highly detailed skin texture, photorealistic editorial style.",
        "Create an image of an alien world with floating rock islands, massive glowing tropical plants, and twin moons in the night sky. Wide-angle shot, cinematic lighting, vivid colors, highly detailed sci-fi concept art.",
    ]

    results = []
    for i in range(NUM_PERF_RUNS):
        logger.info(f"Performance run {i + 1}/{NUM_PERF_RUNS}...")

        ttnn.synchronize_device(mesh_device)
        ttnn.distributed_context_barrier()

        with benchmark_profiler("run", iteration=i):
            with torch.no_grad():
                images = pipeline(
                    prompts=[prompts[i % len(prompts)]],
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    seed=42,
                    traced=True,
                    on_event=profiler_event_callback(benchmark_profiler, i),
                )
                results.append(images)
                ttnn.synchronize_device(mesh_device)

        logger.info(f"  Run {i + 1} completed in {benchmark_profiler.get_duration('run', i):.2f}s")

    # Collect timing data across all runs
    encoder_times = [benchmark_profiler.get_duration("encoder", i) for i in range(NUM_PERF_RUNS)]
    denoising_times = [benchmark_profiler.get_duration("denoising", i) for i in range(NUM_PERF_RUNS)]
    vae_times = [benchmark_profiler.get_duration("vae", i) for i in range(NUM_PERF_RUNS)]
    total_times = [benchmark_profiler.get_duration("run", i) for i in range(NUM_PERF_RUNS)]

    all_denoising_steps = []
    for i in range(NUM_PERF_RUNS):
        for j in range(NUM_INFERENCE_STEPS):
            if benchmark_profiler.contains_step(f"denoising_step_{j}", i):
                all_denoising_steps.append(benchmark_profiler.get_duration(f"denoising_step_{j}", i))

    # Save output image on rank 0 (from last run)
    if not is_ci_env:
        rank = int(ttnn.distributed_context_get_rank())
        if rank == 0:
            for i in range(NUM_PERF_RUNS):
                mesh_tag = "x".join(str(s) for s in mesh_device.shape)
                output_path = f"flux2_{mesh_tag}_{width}x{height}_{i}.png"
                results[i][0].save(output_path)
                logger.info(f"Image {i} saved as {output_path}")

    # Report results
    print("\n" + "=" * 80)
    print("FLUX2 PERFORMANCE RESULTS")
    print("=" * 80)
    print(f"Image Size: {width}x{height}")
    print(f"Inference Steps: {NUM_INFERENCE_STEPS}")
    print(f"Performance Runs: {NUM_PERF_RUNS}")
    print(f"DiT Configuration: sp={sp_factor}, tp={tp_factor}")
    print(f"Mesh Shape: {tuple(mesh_device.shape)}")
    print(f"Topology: {topology}")
    print("-" * 80)

    def print_stats(name, times):
        if not times:
            print(f"{name:25} | No data available")
            return
        mean_time = statistics.mean(times)
        std_time = statistics.stdev(times) if len(times) > 1 else 0
        min_time = min(times)
        max_time = max(times)
        print(
            f"{name:25} | Mean: {mean_time:8.4f}s | Std: {std_time:8.4f}s | "
            f"Min: {min_time:8.4f}s | Max: {max_time:8.4f}s"
        )

    print_stats("Encoding", encoder_times)
    print_stats("Denoising (per step)", all_denoising_steps)
    print_stats("Denoising (total)", denoising_times)
    print_stats("VAE Decoding", vae_times)
    print_stats("Total Pipeline", total_times)
    print("-" * 80)

    # Additional metrics
    avg_total = statistics.mean(total_times)
    avg_encoding = statistics.mean(encoder_times)
    avg_denoising = statistics.mean(denoising_times)
    avg_vae = statistics.mean(vae_times)

    if all_denoising_steps:
        print(f"Average total denoising time: {avg_denoising:.4f}s")
        print(f"Denoising throughput: {NUM_INFERENCE_STEPS / avg_denoising:.2f} steps/second")

    print(f"Overall throughput: {1 / avg_total:.4f} images/second")

    print(f"\nTime breakdown:")
    print(f"  Encoding:  {avg_encoding / avg_total * 100:5.1f}%")
    print(f"  Denoising: {avg_denoising / avg_total * 100:5.1f}%")
    print(f"  VAE:       {avg_vae / avg_total * 100:5.1f}%")

    print("=" * 80)

    measurements = {
        "total_encoding_time": avg_encoding,
        "denoising_steps_time": avg_denoising,
        "vae_decoding_time": avg_vae,
        "total_time": avg_total,
    }
    perf_key = (tuple(mesh_device.shape), width, topology, sp_axis, is_fsdp)
    expected_metrics = PERF_THRESHOLDS.get(perf_key)
    if expected_metrics is None:
        logger.warning(
            f"No perf thresholds for {perf_key}: reporting timings only. "
            "Add a PERF_THRESHOLDS entry to gate this config against regressions."
        )

    if is_ci_env:
        device_name_map = {
            (2, 2): "BH_QB",
            (2, 4): "BH_LB" if is_blackhole() else "WH_T3K",
            (4, 8): "BH_GLX" if is_blackhole() else "WH_GLX",
        }

        benchmark_data = BenchmarkData()
        for i in range(NUM_PERF_RUNS):
            for step_name in ["encoder", "denoising", "vae", "run"]:
                value = benchmark_profiler.get_duration(step_name, i)
                benchmark_data.add_measurement(
                    profiler=benchmark_profiler,
                    iteration=i,
                    step_name=step_name,
                    name=step_name,
                    value=value,
                    target=(expected_metrics or {}).get(_STEP_TO_METRIC[step_name], value),
                )
        benchmark_profiler.start("inference")
        benchmark_profiler.end("inference")
        benchmark_data.add_measurement(benchmark_profiler, 0, "inference", "fps", 1.0 / total_times[-1])
        benchmark_data.save_partial_run_json(
            benchmark_profiler,
            run_type=device_name_map.get(tuple(mesh_device.shape), "UNKNOWN"),
            ml_model_name=os.path.basename(pipeline.checkpoint_name),
            batch_size=1,
            config_params={
                "width": width,
                "height": height,
                "num_steps": NUM_INFERENCE_STEPS,
                "num_perf_runs": NUM_PERF_RUNS,
                "sp_factor": sp_factor,
                "tp_factor": tp_factor,
                "topology": str(topology),
            },
        )

    if expected_metrics is not None:
        regressions = [
            f"  {k}: {measurements[k]:.4f}s exceeds threshold {expected_metrics[k]:.4f}s"
            for k in expected_metrics
            if measurements[k] > expected_metrics[k]
        ]
        assert not regressions, f"FLUX.2 performance regression for {perf_key}:\n" + "\n".join(regressions)

    logger.info("Performance test completed successfully!")
