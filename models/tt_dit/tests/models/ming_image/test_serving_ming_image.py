# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image serving: `create_pipeline` with the 4x8 preset, `warmup`, then requests that compile nothing.

The mesh opens with `device_params((4, 8))`, the pipeline comes from `MingImagePipeline.create_pipeline` and is
warmed by hand (to time it). Then it serves, through the tt_dit pipeline API (`run_single_prompt`, as a server
does), the spec's two prompts, a short prompt and the longest allowed one (`policy.MING_IMAGE_MAX_TEXT_TOKENS`).
Checks:
  * no request adds a program-cache entry (warmup covered every prompt-length shape);
  * the two spec prompts clear the stage 2 CLIP floors (reference score minus 3) and are not flat;
  * the pipeline events give the `encoder`, `denoising`, `vae` and `total` sections and one step section per forward;
  * an over-length prompt and an unserved size are refused by the policy;
  * reported only: PSNR of each spec image against MING_SERVE_COMPARE/lossless_p<i>.png (stage 4's final lossless
    output), which the factory and the event plumbing should leave unchanged (inf = identical).

Env: MING_WEIGHTS (checkpoint), MING_OUT (images, report.json), MING_SERVE_COMPARE (optional).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.events import SectionTimer
from models.tt_dit.pipelines.ming_image import policy
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline, device_params

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
MING_OUT = Path(os.environ.get("MING_OUT", "ming_image_serving"))
MING_SERVE_COMPARE = os.environ.get("MING_SERVE_COMPARE")

PROMPTS = [
    'A minimalist e-commerce hero image of a matte white ceramic coffee mug on a pale oak table, soft morning light '
    'from the left, the headline "Slow Mornings" in clean sans-serif type above the mug.',
    "A modern mobile app login screen for a travel company, teal and coral palette, a mountain illustration at the "
    'top, email and password fields, and a rounded "Sign in" button.',
]
CLIP_FLOORS = [37.63, 35.77]  # stage 2: the CPU reference's own CLIP score minus 3
SHORT_PROMPT = "A red apple on a wooden table."
_FILLER = (
    "a sunlit harbor town with pastel houses, fishing boats, gulls over the water, a lighthouse on the cliff, "
    "market stalls with fruit and flowers, children chasing a dog along the pier, clouds over distant hills, "
)
SEED = 0

_PARAMS = {**device_params((4, 8)), "require_exact_physical_num_devices": True}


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


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)


def _result(case: str, what: str, tag: str = "INFO") -> None:
    logger.info(f"RESULT|serving_ming_image|{case}|{what}|{tag}")


@pytest.mark.parametrize(("mesh_device", "device_params"), [((4, 8), _PARAMS)], indirect=True, ids=["4x8sp4tp8"])
def test_ming_image_serving(mesh_device: ttnn.MeshDevice) -> None:
    if not (MING_WEIGHTS / "transformer").exists():
        pytest.skip("MING_WEIGHTS not available")
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    MING_OUT.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    t0 = time.time()
    pipe = MingImagePipeline.create_pipeline(mesh_device=mesh_device, weights_dir=MING_WEIGHTS, run_warmup=False)
    load_s = time.time() - t0
    mllm_lengths, dit_lengths = pipe.warmup_text_lengths()
    warmup_s = pipe.warmup()
    _result("load", f"load_s={load_s:.1f}|warmup_s={warmup_s:.1f}|encode_lengths={mllm_lengths}|image_lengths={dit_lengths}")

    # policy refusals
    longest = _longest_prompt(pipe)
    for what, call in (
        ("over_length_prompt", lambda: policy.validate_prompt(longest + " and more" * 8, pipe.count_text_tokens)),
        ("unserved_size", lambda: policy.validate_size(mesh_shape=(4, 8), width=1024, height=1024)),
        ("empty_prompt", lambda: policy.validate_prompt("", pipe.count_text_tokens)),
    ):
        try:
            call()
            failed.append(f"{what} was accepted")
            _result(what, "accepted", "FAIL")
        except ValueError as e:
            _result(what, f"refused: {e}", "PASS")

    clip = CLIPEncoder()
    programs = mesh_device.num_program_cache_entries()
    requests = [("p0", PROMPTS[0]), ("p1", PROMPTS[1]), ("short", SHORT_PROMPT), ("longest", longest)]
    report = {"load_s": round(load_s, 1), "warmup_s": round(warmup_s, 1), "requests": []}
    for name, prompt in requests:
        tokens = pipe.count_text_tokens(prompt)
        policy.validate_prompt(prompt, pipe.count_text_tokens)
        timer = SectionTimer(mesh_device)
        t = time.time()
        images = pipe.run_single_prompt(
            prompt=prompt, num_inference_steps=policy.MING_IMAGE_NUM_INFERENCE_STEPS, seed=SEED, on_event=timer
        )
        request_s = time.time() - t
        assert isinstance(images, list) and len(images) == 1
        image = images[0]
        image.save(MING_OUT / f"{name}.png")
        new_programs = mesh_device.num_program_cache_entries() - programs
        programs += new_programs
        sections = {k: round(v, 3) for k, v in timer.durations.items() if not k.startswith("denoising_step_")}
        steps = len(timer.step_ms())
        entry = {"name": name, "tokens": tokens, "request_s": round(request_s, 3), "new_programs": new_programs,
                 "sections": sections, "step_sections": steps}
        ok = new_programs == 0
        _result(f"{name}_compiles", f"tokens={tokens}|new_programs={new_programs}|request_s={request_s:.2f}",
                "PASS" if ok else "FAIL")
        if not ok:
            failed.append(f"{name}: {new_programs} programs compiled after warmup")
        ok = {"encoder", "denoising", "vae", "total"} <= set(sections) and steps == len(pipe.last_timings.step_s)
        _result(f"{name}_events", f"sections={sections}|step_sections={steps}", "PASS" if ok else "FAIL")
        if not ok:
            failed.append(f"{name}: events incomplete")
        rgba = np.asarray(image)
        if name in ("p0", "p1"):
            i = int(name[1])
            score = clip.get_clip_score(prompt, image).item() * 100.0
            sane = rgba.shape == (2048, 2048, 4) and rgba[..., :3].std() > 5.0
            ok = score >= CLIP_FLOORS[i] and sane
            entry.update(clip=round(score, 2), clip_floor=CLIP_FLOORS[i], rgb_std=round(float(rgba[..., :3].std()), 1))
            _result(f"{name}_clip", f"score={score:.2f}|floor={CLIP_FLOORS[i]}|rgb_std={rgba[..., :3].std():.1f}",
                    "PASS" if ok else "FAIL")
            if not ok:
                failed.append(f"{name}: CLIP {score:.2f} (floor {CLIP_FLOORS[i]}) or flat image")
            ref = Path(MING_SERVE_COMPARE or "") / f"lossless_p{i}.png"
            if MING_SERVE_COMPARE and ref.exists():
                psnr = _psnr(np.asarray(Image.open(ref).convert("RGBA")), rgba)
                entry["psnr_vs_stage4"] = psnr if math.isfinite(psnr) else "inf"
                _result(f"{name}_vs_stage4", f"psnr_db={psnr:.2f}")
        report["requests"].append(entry)
        logger.info(f"SERVE {json.dumps(entry)}")

    (MING_OUT / "report.json").write_text(json.dumps(report, indent=1))
    _result("total", f"test_s={time.time() - t0:.1f}", "FAIL" if failed else "PASS")
    assert not failed, "; ".join(failed)
