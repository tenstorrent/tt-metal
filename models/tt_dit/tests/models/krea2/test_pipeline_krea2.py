# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Krea-2-Turbo end to end on a BH Galaxy (4, 8): one image from a text prompt, checked for ball-park
correctness with a CLIP score floor (as models/tt_dit/tests/models/wan2_2/test_pipeline_wan.py).

The model's own sampling: 8 steps, CFG off, constant shift mu 1.15, at its 2048 x 2048 production
size (the whole test, load included, fits the 15 min test limit, so the test size is the full size).

Env:
- KREA2_WEIGHTS (required): local Krea-2-Turbo repo (turbo.safetensors, text_encoder/, tokenizer/, vae/).
- TT_DIT_CACHE_DIR (optional): converted-weight cache; the first run writes it.
- KREA2_TEST_TIMEOUT (optional): test timeout in seconds, default 900.
- KREA2_OUT (optional): folder for the image and a JSON summary.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from loguru import logger

import ttnn

from ....pipelines.krea2.pipeline_krea2 import Krea2Pipeline
from ....utils.test import ring_params

PROMPT = (
    "A tiny, russet-brown harvest mouse clings to a slender diagonal branch amid vibrant green lobed leaves "
    "and small round buds."
)
# Reference scores on PROMPT, same seed and noise: CPU bf16 35.24, CPU fp32 33.73; TT scores 33.93, same image on reruns.
CLIP_FLOOR = 33.0


# A first run that builds the weight cache may need longer (KREA2_TEST_TIMEOUT, seconds).
@pytest.mark.timeout(int(os.environ.get("KREA2_TEST_TIMEOUT", "900")))
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params, id="bh_galaxy_4x8")],
    indirect=True,
)
@pytest.mark.parametrize(("width", "height", "steps", "mu", "seed"), [(2048, 2048, 8, 1.15, 0)], ids=["2048_8steps"])
def test_pipeline_krea2(mesh_device: ttnn.MeshDevice, width: int, height: int, steps: int, mu: float, seed: int) -> None:
    weights = os.environ.get("KREA2_WEIGHTS")
    if not weights:
        pytest.skip("KREA2_WEIGHTS is required")
    out_dir = Path(os.environ.get("KREA2_OUT", "krea2_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    pipeline = Krea2Pipeline(mesh_device=mesh_device, weights_dir=weights)
    load_s = time.perf_counter() - start
    logger.info(f"TIMING case=load s={load_s:.1f}")

    image, times = pipeline(PROMPT, width=width, height=height, steps=steps, mu=mu, seed=seed)
    first_s = sum(times.values())
    logger.info(f"TIMING case=first_image s={first_s:.1f} parts={ {k: round(v, 2) for k, v in times.items()} }")
    # Second run: compiled kernels cached, the steady-state time.
    image, times = pipeline(PROMPT, width=width, height=height, steps=steps, mu=mu, seed=seed)
    second_s = sum(times.values())
    logger.info(f"TIMING case=second_image s={second_s:.1f} parts={ {k: round(v, 2) for k, v in times.items()} }")
    path = out_dir / f"krea2_{width}x{height}_{steps}steps_seed{seed}.png"
    image.save(path)
    logger.info(f"saved {path}")

    from ...dataset_eval.clip_encoder import CLIPEncoder

    score = CLIPEncoder().get_clip_score(PROMPT, image).item() * 100.0
    logger.info(f"METRIC case=clip_score value={score:.2f} floor={CLIP_FLOOR}")
    summary = {
        "image": str(path), "clip_score": score, "clip_floor": CLIP_FLOOR, "load_s": load_s,
        "first_image_s": first_s, "second_image_s": second_s, "parts_s": times, "load_parts_s": pipeline.load_s,
        "width": width, "height": height, "steps": steps, "mu": mu, "seed": seed,
    }  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    assert score >= CLIP_FLOOR, f"CLIP score {score:.2f} is below the floor {CLIP_FLOOR}"
