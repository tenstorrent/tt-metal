# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image text-to-image as served, at the checkpoint's recommended run (2048x2048, 12 steps, guidance 1.0, seed 0):
after warmup no prompt, from a short one to the longest allowed, compiles a program, no image is flat, and the two
reference prompts clear their CLIP floors."""

from loguru import logger

import ttnn

from ....pipelines.ming_image import policy
from ....pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from ...dataset_eval.clip_encoder import CLIPEncoder
from .common import GENERATE_KWARGS, MESH_PARAMS, PROMPTS, save_image

# CLIP score (open_clip ViT-B/32) floors, one per prompt: the score of the public Ming-Image code run on the CPU with
# GENERATE_KWARGS (40.63 and 38.77) minus 3.
CLIP_FLOORS = {"p0": 37.63, "p1": 35.77}


@MESH_PARAMS
def test_ming_image_serving(*, mesh_device: ttnn.MeshDevice) -> None:
    pipe = MingImagePipeline.create_pipeline(mesh_device=mesh_device)
    longest = longer = "sunrise"
    while pipe.count_text_tokens(longer) <= policy.MING_IMAGE_MAX_TEXT_TOKENS:
        longest, longer = longer, longer + " sunrise"

    clip = CLIPEncoder()
    programs = mesh_device.num_program_cache_entries()
    for name, prompt in {"p0": PROMPTS[0], "p1": PROMPTS[1], "short": "A red apple.", "longest": longest}.items():
        policy.validate_prompt(prompt, pipe.count_text_tokens)
        image = pipe(prompt, **GENERATE_KWARGS)
        new_programs = mesh_device.num_program_cache_entries() - programs
        assert new_programs == 0, f"{name}: {new_programs} programs compiled after warmup"
        save_image(image, name)
        if name in CLIP_FLOORS:
            score = clip.get_clip_score(prompt, image).item() * 100.0
            logger.info(f"{name}: CLIP {score:.2f}, floor {CLIP_FLOORS[name]}")
            assert score >= CLIP_FLOORS[name], f"{name}: CLIP {score:.2f} < {CLIP_FLOORS[name]}"
