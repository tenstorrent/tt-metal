# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import itertools
import os

import pytest
from loguru import logger

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler

from ....models.transformers.transformer_flux1 import Flux1Checkpoint
from ....pipelines.events import profiler_event_callback
from ....pipelines.flux1.pipeline_flux1 import Flux1Pipeline, Flux1PipelineConfig
from ....utils.test import REQ_EXACT


@pytest.mark.parametrize(
    "no_prompt",
    [{"1": True, "0": False}.get(os.environ.get("NO_PROMPT"), False)],
)
@pytest.mark.parametrize(
    ("model_variant", "width", "height", "num_inference_steps"),
    [
        ("schnell", 1024, 1024, 4),
        ("dev", 1024, 1024, 28),
    ],
    ids=["flux_schnell", "flux_dev"],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, pipeline_config",
    [
        [(1, 2), Flux1Pipeline.get_device_params((1, 2), **REQ_EXACT), Flux1Pipeline.get_pipeline_config((1, 2))],
        [(2, 2), Flux1Pipeline.get_device_params((2, 2), **REQ_EXACT), Flux1Pipeline.get_pipeline_config((2, 2))],
        # One link on both chip types (the Blackhole preset has two).
        [
            (2, 4),
            Flux1Pipeline.get_device_params((2, 4), **REQ_EXACT),
            Flux1Pipeline.get_pipeline_config((2, 4), num_links=1),
        ],
        # Four links on both chip types (the Blackhole preset has two).
        [
            (4, 8),
            Flux1Pipeline.get_device_params((4, 8), **REQ_EXACT),
            Flux1Pipeline.get_pipeline_config((4, 8), num_links=4),
        ],
        # The preset's axes swapped (sequence parallel on mesh axis 1), four links on both chip types.
        [
            (4, 8),
            Flux1Pipeline.get_device_params((4, 8), **REQ_EXACT),
            Flux1Pipeline.get_pipeline_config((4, 8), sp=(8, 1), tp=(4, 0), num_links=4),
        ],
    ],
    ids=["1x2sp0tp1", "2x2sp0tp1", "2x4sp0tp1", "4x8sp0tp1", "4x8sp1tp0"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("enable_t5_text_encoder", "use_torch_t5_text_encoder", "use_torch_clip_text_encoder"),
    [
        # pytest.param(True, True, True, id="encoder_cpu"),
        pytest.param(True, False, False, id="encoder_device"),
    ],
)
@pytest.mark.parametrize(
    "traced",
    [
        pytest.param(True, id="traced"),
        pytest.param(False, id="not_traced"),
    ],
)
@pytest.mark.parametrize(
    "use_cache",
    [
        pytest.param(True, id="yes_use_cache"),
        pytest.param(False, id="no_use_cache"),
    ],
)
def test_flux1_pipeline(
    *,
    mesh_device: ttnn.MeshDevice,
    model_variant: str,
    width: int,
    height: int,
    num_inference_steps: int,
    pipeline_config: dict,
    no_prompt: bool,
    enable_t5_text_encoder: bool,
    use_torch_t5_text_encoder: bool,
    use_torch_clip_text_encoder: bool,
    model_location_generator,
    traced: bool,
    use_cache: bool,
    is_ci_env: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Setup CI environment
    if is_ci_env and traced:
        pytest.skip("Skipping traced test in CI environment. Use Performance test for detailed timing analysis.")

    config = Flux1PipelineConfig.default(
        mesh_shape=mesh_device.shape,
        pipeline_config=pipeline_config,
        enable_t5_text_encoder=enable_t5_text_encoder,
        use_torch_t5_text_encoder=use_torch_t5_text_encoder,
        use_torch_clip_text_encoder=use_torch_clip_text_encoder,
        width=width,
        height=height,
        checkpoint_name=model_location_generator(f"black-forest-labs/FLUX.1-{model_variant}"),
    )

    logger.info(f"Mesh device shape: {mesh_device.shape}")
    logger.info(f"Parallel config: {config.dit_parallel_config}")
    logger.info(f"Encoder parallel config: {config.encoder_parallel_config}")
    logger.info(f"VAE parallel config: {config.vae_parallel_config}")
    logger.info(f"T5 enabled: {enable_t5_text_encoder}")
    logger.info(f"HF_HUB_OFFLINE: {os.environ.get('HF_HUB_OFFLINE', '<unset>')}")

    pipeline = Flux1Pipeline(device=mesh_device, config=config)

    prompts = [
        "A luxury sports car.",
        # "Neon-lit cyberpunk alley, rain-soaked, cinematic wide shot",
        # "Golden retriever astronaut drifting in sunlit space",
        # "Minimalist Scandinavian kitchen, morning light, ultra clean",
        # "Ancient desert temple at dawn, soft fog, wide angle",
        # "Steampunk airship over Victorian city, dramatic clouds",
        # "Macro dewdrops on fern, shallow depth of field",
        # "Luxury wristwatch on marble, studio lighting, hyper-detail",
        # "Stormy coastline lighthouse, crashing waves, long exposure",
        # "Futuristic Tokyo street market, vibrant signage, motion blur",
    ]

    rows, cols = tuple(mesh_device.shape)
    mesh_test_id = f"{rows}x{cols}sp{pipeline_config['sp'][1]}tp{pipeline_config['tp'][1]}"
    filename_prefix = f"flux_{model_variant}_{width}_{height}_{mesh_test_id}"
    if enable_t5_text_encoder:
        if use_torch_t5_text_encoder:
            filename_prefix += "_t5cpu"
    else:
        filename_prefix += "_t5off"
    if use_torch_clip_text_encoder:
        filename_prefix += "_clipcpu"
    if not traced:
        filename_prefix += "_untraced"

    def run(*, prompt: str, number: int, seed: int) -> None:
        benchmark_profiler = BenchmarkProfiler()
        with benchmark_profiler("run", iteration=0):
            images = pipeline(
                prompts=[prompt],
                num_inference_steps=num_inference_steps,
                seed=seed,
                traced=traced,
                vae_traced=False,
                encoder_traced=False,
                on_event=profiler_event_callback(benchmark_profiler, 0),
            )

        output_filename = f"{filename_prefix}_{number}.png"
        images[0].save(output_filename)
        logger.info(f"Image saved as {output_filename}")

        logger.info(f"CLIP encoding time: {benchmark_profiler.get_duration('clip_encoding', 0):.2f}s")
        logger.info(f"T5 encoding time: {benchmark_profiler.get_duration('t5_encoding', 0):.2f}s")
        logger.info(f"Total encoding time: {benchmark_profiler.get_duration('encoder', 0):.2f}s")
        logger.info(f"VAE decoding time: {benchmark_profiler.get_duration('vae', 0):.2f}s")
        logger.info(f"Total pipeline time: {benchmark_profiler.get_duration('total', 0):.2f}s")
        avg_step_time = benchmark_profiler.get_duration("denoising", 0) / num_inference_steps
        logger.info(f"Average denoising step time: {avg_step_time:.2f}s")

    if no_prompt:
        for i, prompt in enumerate(prompts):
            run(prompt=prompt, number=i, seed=0)
    else:
        prompt = prompts[0]
        for i in itertools.count():
            new_prompt = input("Enter the input prompt, or q to exit: ")
            if new_prompt:
                prompt = new_prompt
            if prompt[0] == "q":
                break
            run(prompt=prompt, number=i, seed=i)


def _log_hf_checkpoint_location(checkpoint_name) -> None:
    """Log where HuggingFace will look for / resolve the checkpoint files."""
    import huggingface_hub.constants as hf_const
    from huggingface_hub import try_to_load_from_cache

    logger.info(f"Resolved checkpoint_name (passed to from_pretrained): {checkpoint_name}")
    logger.info(f"HF_HOME      = {hf_const.HF_HOME}")
    logger.info(f"HF_HUB_CACHE = {hf_const.HF_HUB_CACHE}")

    # If checkpoint_name is a local path, files load from there directly.
    if os.path.isdir(checkpoint_name):
        logger.info(f"checkpoint_name is a local directory; loading from: {checkpoint_name}")
        return

    # Otherwise it's an HF repo id resolved out of the hub cache. Show the cached file paths.
    for rel in ("transformer/config.json", "model_index.json"):
        cached = try_to_load_from_cache(checkpoint_name, rel)
        logger.info(f"  {rel} -> {cached}")


def test_flux1_dev_checkpoint_load(model_location_generator) -> None:
    """Loads Flux1Checkpoint and verifies key metadata/state are available."""
    checkpoint_name = model_location_generator("black-forest-labs/FLUX.1-dev")
    _log_hf_checkpoint_location(checkpoint_name)
    Flux1Checkpoint(checkpoint_name)


def test_flux1_schnell_checkpoint_load(model_location_generator) -> None:
    """Loads Flux1Checkpoint and verifies key metadata/state are available."""
    checkpoint_name = model_location_generator("black-forest-labs/FLUX.1-schnell")
    _log_hf_checkpoint_location(checkpoint_name)
    Flux1Checkpoint(checkpoint_name)
