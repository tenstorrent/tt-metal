# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image serving: `create_pipeline` with the 4x8 preset and its warmup, then requests through the tt_dit pipeline
API (`run_single_prompt`, as a server calls it): the two spec prompts, a short prompt and the longest allowed one.

- no request compiles a program (the warmup covered every prompt-length shape);
- the spec prompts clear their CLIP floors and are not flat;
- the events give the `encoder`, `denoising`, `vae` and `total` sections and one step section per forward;
- the policy refuses an over-length prompt, an empty prompt and an unserved size.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import ttnn
from models.tt_dit.pipelines.events import SectionTimer
from models.tt_dit.pipelines.ming_image import policy
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from models.tt_dit.tests.models.ming_image.common import (
    CLIP_FLOORS,
    DEVICE_PARAMS,
    MESH_SHAPE,
    PROMPTS,
    Checks,
    weights_dir,
)

MING_OUT = Path(os.environ.get("MING_OUT", "ming_image_out"))
SHORT_PROMPT = "A red apple on a wooden table."
_FILLER = (
    "a sunlit harbor town with pastel houses, fishing boats, gulls over the water, a lighthouse on the cliff, "
    "market stalls with fruit and flowers, children chasing a dog along the pier, clouds over distant hills, "
)


def _longest_prompt(pipe: MingImagePipeline) -> str:
    """The longest prefix of a repeated description within the token limit."""
    text = _FILLER * 16
    assert pipe.count_text_tokens(text) > policy.MING_IMAGE_MAX_TEXT_TOKENS
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pipe.count_text_tokens(text[:mid]) <= policy.MING_IMAGE_MAX_TEXT_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


@pytest.mark.parametrize(
    ("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8sp4tp8"]
)
def test_ming_image_serving(mesh_device: ttnn.MeshDevice) -> None:
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    MING_OUT.mkdir(parents=True, exist_ok=True)
    checks = Checks("serving")
    t = time.time()
    pipe = MingImagePipeline.create_pipeline(mesh_device=mesh_device, weights_dir=weights_dir())
    logger.info(f"create_pipeline with warmup: {time.time() - t:.1f} s (warmup {pipe.warmup_s:.1f} s)")

    longest = _longest_prompt(pipe)
    for what, call in (
        ("over-length prompt", lambda: policy.validate_prompt(longest + " and more" * 8, pipe.count_text_tokens)),
        ("unserved size", lambda: policy.validate_size(mesh_shape=MESH_SHAPE, width=1024, height=1024)),
        ("empty prompt", lambda: policy.validate_prompt("", pipe.count_text_tokens)),
    ):
        with pytest.raises(ValueError):
            call()
        logger.info(f"policy refused the {what}")

    clip = CLIPEncoder()
    programs = mesh_device.num_program_cache_entries()
    requests = [("p0", PROMPTS[0]), ("p1", PROMPTS[1]), ("short", SHORT_PROMPT), ("longest", longest)]
    for name, prompt in requests:
        policy.validate_prompt(prompt, pipe.count_text_tokens)
        timer = SectionTimer(mesh_device)
        t = time.time()
        images = pipe.run_single_prompt(
            prompt=prompt, num_inference_steps=policy.MING_IMAGE_NUM_INFERENCE_STEPS, seed=0, on_event=timer
        )
        request_s = time.time() - t
        assert isinstance(images, list) and len(images) == 1
        image = images[0]
        image.save(MING_OUT / f"serving_{name}.png")

        new_programs = mesh_device.num_program_cache_entries() - programs
        programs += new_programs
        tokens = pipe.count_text_tokens(prompt)
        checks.expect(f"{name} compiles", new_programs == 0, f"{tokens} tokens, {new_programs} new programs")
        sections = {k: round(v, 3) for k, v in timer.durations.items() if not k.startswith("denoising_step_")}
        steps = len(timer.step_ms())
        ok = {"encoder", "denoising", "vae", "total"} <= set(sections) and steps == pipe.last_timings.forwards
        checks.expect(f"{name} events", ok, f"sections {sections}, {steps} step sections")
        logger.info(f"{name}: request {request_s:.2f} s")

        if name in ("p0", "p1"):
            i = int(name[1])
            rgba = np.asarray(image)
            score = clip.get_clip_score(prompt, image).item() * 100.0
            ok = score >= CLIP_FLOORS[i] and rgba.shape == (2048, 2048, 4) and rgba[..., :3].std() > 5.0
            checks.expect(f"{name} image", ok, f"CLIP {score:.2f} (floor {CLIP_FLOORS[i]}), shape {rgba.shape}")
    checks.finish()
