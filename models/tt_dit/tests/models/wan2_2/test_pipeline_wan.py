# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import itertools
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np
import PIL
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.events import log_event_section
from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline
from models.tt_dit.pipelines.wan.pipeline_wan_i2v import ImagePrompt, WanPipelineI2V
from models.tt_dit.pipelines.wan.quant_config import QuantConfig, set_quant_config
from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder
from models.tt_dit.utils import vbench_bundle
from models.tt_dit.utils.vbench import assert_vbench_quality

from ....utils.test import (
    REQ_EXACT,
    line_params_req_exact_devices,
    preset_row,
    ring_params_8k_req_exact_devices,
    skip_if_unsupported_num_links,
)
from .common import DEMO_PROMPT, check_first_frame_matches_seed, check_output_sanity, demo_image, vbench_scorer

PROMPTS = {
    "t2v": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    "i2v": DEMO_PROMPT,
}

# I2V runs with the official I2V example's settings (Wan-Video/Wan2.2 README and
# wan/configs/wan_i2v_A14B.py): size, flow shift, boundary and seed. The image is the repo's demo photo
# instead of the example's.
OFFICIAL_FLOW_SHIFT = 5.0
OFFICIAL_BOUNDARY_RATIO = 0.9  # the checkpoint's model_index.json
OFFICIAL_SEED = 0


def official_size(max_area: int, image: PIL.Image.Image) -> tuple[int, int]:
    """Wan's image2video.py: the image's aspect ratio at max_area, in whole latent patches."""
    aspect = image.height / image.width
    lat_h = round(math.sqrt(max_area * aspect) // 8 // 2 * 2)
    lat_w = round(math.sqrt(max_area / aspect) // 8 // 2 * 2)
    return lat_w * 8, lat_h * 8


# Sanity check: the mean CLIP score must clear a floor well below normal output. No timing here: this
# test also runs in the unit legs, under the watcher; timing is gated in test_performance_wan.py.
CLIP_THRESHOLDS = {
    "t2v": 30.0,  # observed ~37
    # Set while the I2V seed image was a synthetic fractal, which dominated the frames; only
    # near-random output fails it.
    "i2v": 15.0,
}

# These thresholds are deliberately loose, they're just to catch a broken pipeline
# (garbage, static or blurry output)
#
# This test runs a single prompt at a single seed, and is therefore too sensitive
# to numeric fluctuation to support strict thresholds; the multi-prompt, multi-seed gate
# is in test_performance_wan.py. RUN_VBENCH=0 skips this one where that gate runs instead.
#
# The clip scores on the device by default (see common.vbench_scorer), after the test has released it;
# VBENCH_EXPORT_DIR instead leaves a bundle per test in a subdirectory of it, for a later
# `vbench_bundle evaluate --bundle DIR/*/` step.
VBENCH_THRESHOLDS = {
    "t2v": {
        720: {
            "subject_consistency": 0.8,
            "background_consistency": 0.8,
            "motion_smoothness": 0.9,
            "dynamic_degree": 1.0,
            "imaging_quality": 0.5,
        },
        480: {
            "subject_consistency": 0.8,
            "background_consistency": 0.8,
            "motion_smoothness": 0.9,
            "dynamic_degree": 1.0,
            "imaging_quality": 0.45,
        },
    },
    # I2V uses ONLY subject_consistency + background_consistency. They measure intra-video feature
    # consistency (does the content stay coherent frame-to-frame), which still catches a pipeline
    # that emits incoherent/garbage output. The other VBench dimensions were dropped while the CI seed
    # was a synthetic fractal, for which `dynamic_degree` (RAFT optical-flow "is it moving") reads ~0
    # and `imaging_quality` (MUSIQ, trained on natural photos) reads ~0.30 regardless of correctness.
    # Floors are provisional: set below one observed i2v run on the fractal seed (subject≈0.75,
    # background≈0.89); tighten/loosen as runs on the official image accrue. Keyed by the
    # parametrized resolution; I2V generates at the official size of about the same area.
    "i2v": {
        720: {
            "subject_consistency": 0.70,
            "background_consistency": 0.80,
        },
        480: {
            "subject_consistency": 0.70,
            "background_consistency": 0.82,
        },
    },
}


@pytest.mark.parametrize(
    "no_prompt",
    [{"1": True, "0": False}.get(os.environ.get("NO_PROMPT"), False)],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, pipeline_config, quant_config_name",
    [
        preset_row(WanPipeline, (2, 2), device=REQ_EXACT, extra=(None,), id="2x2sp0tp1nl2_linear_is_fsdp1"),
        preset_row(
            WanPipeline,
            (2, 4),
            device=REQ_EXACT,
            config={
                "sp_axis": 0,
                "tp_axis": 1,
                "num_links": 1,
                "topology": ttnn.Topology.Linear,
                "is_fsdp": True,
                "dynamic_load": True,
            },
            extra=(None,),
            id="2x4sp0tp1nl1_linear_is_fsdp1",
        ),
        # BH on 2x4 with dynamic_load to avoid init-time DRAM OOM
        preset_row(
            WanPipeline,
            (2, 4),
            device=REQ_EXACT,
            config={
                "sp_axis": 1,
                "tp_axis": 0,
                "num_links": 2,
                "topology": ttnn.Topology.Linear,
                "is_fsdp": False,
                "dynamic_load": True,
            },
            extra=(None,),
            id="2x4sp1tp0nl2_linear_is_fsdp0",
        ),
        preset_row(
            WanPipeline,
            (4, 8),
            device=REQ_EXACT,
            config={
                "sp_axis": 1,
                "tp_axis": 0,
                "num_links": 4,
                "topology": ttnn.Topology.Ring,
                "is_fsdp": True,
                "dynamic_load": False,
            },
            extra=(None,),
            id="4x8sp1tp0nl4_ring_is_fsdp1",
        ),
        preset_row(
            WanPipeline,
            (4, 8),
            device=line_params_req_exact_devices,
            config={
                "sp_axis": 1,
                "tp_axis": 0,
                "num_links": 2,
                "topology": ttnn.Topology.Linear,
                "is_fsdp": False,
                "dynamic_load": False,
            },
            extra=(None,),
            id="4x8sp1tp0nl2_linear_is_fsdp0",
        ),
        preset_row(
            WanPipeline,
            (4, 8),
            device=REQ_EXACT,
            config={
                "sp_axis": 1,
                "tp_axis": 0,
                "num_links": 2,
                "topology": ttnn.Topology.Ring,
                "is_fsdp": False,
                "dynamic_load": False,
            },
            extra=(None,),
            id="4x8sp1tp0nl2_ring_is_fsdp0",
        ),
        preset_row(
            WanPipeline,
            (4, 32),
            device=ring_params_8k_req_exact_devices,
            config={
                "sp_axis": 1,
                "tp_axis": 0,
                "num_links": 2,
                "topology": ttnn.Topology.Ring,
                "is_fsdp": False,
                "dynamic_load": False,
            },
            extra=(None,),
            id="4x32sp1tp0nl2_ring_is_fsdp0",
        ),
        # FSDP on 2x4 with bf8 weights+activations, LoFi linear, bf8 HiFi2 SDPA
        preset_row(
            WanPipeline,
            (2, 4),
            device=REQ_EXACT,
            config={
                "sp_axis": 0,
                "tp_axis": 1,
                "num_links": 1,
                "topology": ttnn.Topology.Linear,
                "is_fsdp": True,
                "dynamic_load": True,
            },
            extra=("all_bf8_lofi",),
            id="2x4sp0tp1nl1_linear_is_fsdp1_bf8_lofi",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    "width, height",
    [
        (832, 480),
        (1280, 720),
    ],
    ids=[
        "resolution_480p",
        "resolution_720p",
    ],
)
@pytest.mark.parametrize("model_type", ["t2v", "i2v"], ids=["t2v", "i2v"])
def test_pipeline_inference(
    vbench_after_device: list,  # first, so it is torn down after mesh_device
    mesh_device,
    pipeline_config,
    width,
    height,
    quant_config_name,
    model_type,
    no_prompt,
    request,
    tmp_path,
):
    mesh_shape = tuple(mesh_device.shape)
    topology = pipeline_config["topology"]
    is_fsdp = pipeline_config["is_fsdp"]

    # The BH 4x8 ring and the bf8 LoFi rows were only brought up for T2V.
    if model_type == "i2v" and (
        quant_config_name is not None or (mesh_shape == (4, 8) and topology == ttnn.Topology.Ring and not is_fsdp)
    ):
        pytest.skip("not brought up for I2V")

    parent_mesh = mesh_device
    mesh_device = parent_mesh.create_submesh(ttnn.MeshShape(*mesh_shape))

    skip_if_unsupported_num_links(mesh_device, pipeline_config["num_links"])

    if (not is_fsdp) and (not ttnn.device.is_blackhole()):
        pytest.skip("FSDP=False unsupported on non-blackhole systems due to memory constraints")

    if tuple(mesh_device.shape) == (2, 2) and height > 480:
        pytest.skip("2x2 lacks the DRAM capacity for 720p")

    run_vbench = os.environ.get("RUN_VBENCH", "1") != "0"
    vbench_export_dir = os.environ.get("VBENCH_EXPORT_DIR")
    scorer = vbench_scorer(export_dir=vbench_export_dir) if run_vbench else None

    num_frames = 81
    num_inference_steps = 40
    resolution = height

    if model_type == "i2v":
        pipeline_cls = WanPipelineI2V
        seed_image = demo_image() if no_prompt else PIL.Image.open("./prompt_image.png").convert("RGB")
        width, height = official_size(width * height, seed_image)
        seed_image = seed_image.resize((width, height))
        image_prompt = [ImagePrompt(image=seed_image, frame_pos=0)]
        guidance_scale, guidance_scale_2 = 3.5, 3.5
        sampler_kwargs = {"flow_shift": OFFICIAL_FLOW_SHIFT, "boundary_ratio": OFFICIAL_BOUNDARY_RATIO}
        default_seed = OFFICIAL_SEED
    else:
        pipeline_cls = WanPipeline
        image_prompt = None
        guidance_scale, guidance_scale_2 = 4.0, 3.0
        sampler_kwargs = {}
        default_seed = 42

    pipeline = pipeline_cls.create_pipeline(
        mesh_device=mesh_device,
        checkpoint_name=(
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers" if model_type == "i2v" else "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
        ),
        height=height,
        width=width,
        num_frames=num_frames,
        pipeline_config=pipeline_config,
    )

    if quant_config_name is not None:
        qc = getattr(QuantConfig, quant_config_name)()
        set_quant_config(pipeline, qc)

    prompt = PROMPTS[model_type]

    def output_filename(number):
        return f"wan_{model_type}_{width}x{height}_{number}.mp4"

    def run(*, prompt, number, seed):
        logger.info(f"Running {model_type} inference with prompt: '{prompt}'")
        logger.info(f"Parameters: {height}x{width}, {num_frames} frames, {num_inference_steps} steps")

        with torch.no_grad():
            frames = pipeline(
                prompts=[prompt],
                image_prompt=image_prompt,
                num_inference_steps=num_inference_steps,
                seed=seed,
                guidance_scale=guidance_scale,
                guidance_scale_2=guidance_scale_2,
                **sampler_kwargs,
                output_type="uint8",
                on_event=log_event_section,
            )

        logger.info(f"Inference completed successfully")
        logger.info(f"  Output shape: {frames.shape if hasattr(frames, 'shape') else 'Unknown'}")
        logger.info(f"  Output type: {type(frames)}")

        if isinstance(frames, np.ndarray):
            logger.info(f"  Video data range: [{frames.min():.3f}, {frames.max():.3f}]")
        elif isinstance(frames, torch.Tensor):
            logger.info(f"  Video data range: [{frames.min().item():.3f}, {frames.max().item():.3f}]")

        # Remove batch dimension
        frames = frames[0]
        if int(ttnn.distributed_context_get_rank()) == 0:
            if model_type == "i2v":
                check_output_sanity(frames, num_frames=num_frames, height=height, width=width)
                check_first_frame_matches_seed(frames, seed_image=seed_image, width=width, height=height)
            try:
                from models.tt_dit.utils.video import export_to_video

                export_to_video(frames, output_filename(number), fps=16)
                logger.info(f"Saved video to: {output_filename(number)}")
            except ImportError:
                logger.info("Could not export video - imageio_ffmpeg not available")
        else:
            logger.info(f"Skipping video export on rank {ttnn.distributed_context_get_rank()}")

        return frames

    def check_output_with_clip(prompt, frames):
        clip_threshold = CLIP_THRESHOLDS[model_type]
        if int(ttnn.distributed_context_get_rank()) == 0:
            # Sample ~8 evenly-spaced frames from the video
            total_frames = frames.shape[0]
            indices = np.linspace(0, total_frames - 1, min(8, total_frames), dtype=int)
            sampled = [frames[i] for i in indices]

            clip_encoder = CLIPEncoder()
            scores = []
            for frame_data in sampled:
                if isinstance(frame_data, torch.Tensor):
                    frame_data = frame_data.numpy()
                pil_img = Image.fromarray(frame_data.astype(np.uint8))
                score = clip_encoder.get_clip_score(prompt, pil_img).item() * 100.0
                scores.append(score)

            clip_min = min(scores)
            clip_max = max(scores)
            clip_mean = sum(scores) / len(scores)
            logger.info(f"CLIP scores: min={clip_min:.2f}, max={clip_max:.2f}, mean={clip_mean:.2f}")

            assert clip_mean >= clip_threshold, (
                f"Mean CLIP score {clip_mean:.2f} is below threshold {clip_threshold:.2f}. "
                f"Per-frame scores: {[f'{s:.2f}' for s in scores]}"
            )

    def check_output_with_vbench(prompt, number, seed):
        if not run_vbench:
            logger.info("RUN_VBENCH=0, skipping VBench quality gate")
            return
        if int(ttnn.distributed_context_get_rank()) != 0:
            return
        thresholds = VBENCH_THRESHOLDS[model_type][resolution]
        if scorer == "cpu":
            assert_vbench_quality(output_filename(number), prompt=prompt, thresholds=thresholds)
            return
        # A one-clip bundle, scored on the device once the test has released it (or exported).
        test_id = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
        base = Path(vbench_export_dir) / test_id if vbench_export_dir else tmp_path / "vbench"
        bundle = base if number == 0 else base.with_name(f"{base.name}_{number}")
        vbench_bundle.create_bundle(bundle)
        shutil.copyfile(output_filename(number), vbench_bundle.clip_path(bundle, 0, seed))
        vbench_bundle.write_manifest(
            bundle,
            prompts=[vbench_bundle.GatePrompt(prompt, thresholds)],
            seeds=[seed],
            **vbench_bundle.device_scorer(),
        )
        if vbench_export_dir:
            logger.info(f"VBench bundle written to {bundle}; scored after pytest")
        else:
            vbench_after_device.append(bundle)

    def check_all(prompt, number, seed, frames):
        # Run every check before failing, so one run reports all of them.
        failures = []
        for check in (
            lambda: check_output_with_clip(prompt, frames),
            lambda: check_output_with_vbench(prompt, number, seed),
        ):
            try:
                check()
            except AssertionError as error:
                failures.append(str(error))
        assert not failures, "\n".join(failures)

    if no_prompt:
        frames = run(prompt=prompt, number=0, seed=default_seed)
        check_all(prompt, 0, default_seed, frames)
    else:
        for i in itertools.count():
            new_prompt = input("Enter the input prompt, or q to exit: ")
            if new_prompt:
                prompt = new_prompt
            if prompt[0] == "q":
                break
            frames = run(prompt=prompt, number=i, seed=i)
            check_all(prompt, i, i, frames)
