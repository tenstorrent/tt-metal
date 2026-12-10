# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Regression check for the traced prompt encode: device memory allocated after its trace was captured must survive
a replay, and the encode outputs and the image must not change.

A ttnn trace replays its captured intermediates at the addresses they had during capture, which were freed when
capture ended; a buffer allocated afterwards can sit there (a DiT rebuilt in the same process got NaN latents this
way). The pipeline's GuardedTracer recaptures when such a buffer is alive. The check:

1. info: a plain Tracer on the same encode, filler tensors allocated after its capture, one replay -> how many
   fillers the replay overwrote (shows the hazard is real on this build);
2. gate: the pipeline (traced encode) generates an image; fillers are allocated (a stand-in for rebuilding a
   module) and the prompt encoded twice: the fillers are intact and the encode outputs identical to the untraced
   encode; after the fillers are freed the next image is identical to the first; a further generation and encode
   stay identical.

Prints `RESULT|trace_safety|...` lines.
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from models.tt_dit.utils.test import line_params_req_exact_devices
from models.tt_dit.utils.tracing import Tracer

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
PROMPT = (
    'A minimalist e-commerce hero image of a matte white ceramic coffee mug on a pale oak table, soft morning light '
    'from the left, the headline "Slow Mornings" in clean sans-serif type above the mug.'
)
FILLERS = 48  # x 16 MiB bf16 per device
FILL = 3.0

MESH = [pytest.param((4, 8), id="4x8sp4tp8")]
DEVICE_PARAMS = [{**line_params_req_exact_devices, "l1_small_size": 32768, "trace_region_size": 400_000_000}]


def _fillers(mesh_device) -> list[ttnn.Tensor]:
    return [
        ttnn.full([1, 1, 2048, 4096], FILL, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
        for _ in range(FILLERS)
    ]


def _corrupted(fillers: list[ttnn.Tensor]) -> int:
    """How many fillers no longer hold FILL everywhere on every device (min and max reduced on device)."""
    bad = 0
    for f in fillers:
        vals = [ttnn.to_torch(d).float() for r in (ttnn.min(f), ttnn.max(f)) for d in ttnn.get_device_tensors(r)]
        bad += int(not all(torch.all(v == FILL) for v in vals))
    return bad


def _result(what: str, tag: str = "INFO") -> None:
    logger.info(f"RESULT|trace_safety|{what}|{tag}")


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_encode_trace_safety(mesh_device: ttnn.MeshDevice) -> None:
    if not (MING_WEIGHTS / "transformer").exists():
        pytest.skip("MING_WEIGHTS not available")
    pipe = MingImagePipeline(mesh_device=mesh_device, weights_dir=MING_WEIGHTS)
    kwargs = dict(width=2048, height=2048, num_inference_steps=12, guidance_scale=1.0, seed=0)
    failed = []

    ref_feats, ref_feats_2 = pipe.encode_prompt(PROMPT, traced=False)

    # 1. info: the hazard with a plain Tracer
    inputs = pipe.mllm.prepare_inputs(pipe.tokenize(PROMPT))
    args = pipe.mllm.device_inputs(inputs)
    rows = pipe.mllm.text_rows_padded(inputs.text_len, args[0].shape[2])
    plain = Tracer(pipe._encode_device, device=mesh_device, clone_prep_inputs=False)
    plain(*args, directvlm_rows=rows)
    del args
    gc.collect()
    fillers = _fillers(mesh_device)
    plain(*pipe.mllm.device_inputs(inputs), directvlm_rows=rows)
    ttnn.synchronize_device(mesh_device)
    _result(f"plain_tracer_replay_after_alloc|fillers_overwritten={_corrupted(fillers)}/{FILLERS}")
    plain.release_trace()
    del plain, fillers
    gc.collect()

    # 2. gate: the pipeline's guarded encode trace (opt-in; the default encode is untraced)
    pipe.trace_encode = True
    image_1 = pipe(PROMPT, **kwargs)
    latents_1 = pipe.last_latents.clone()
    enc = next(iter(pipe._encode_tracers.values()))
    captures_1 = enc.captures

    # Fillers allocated after the capture (a stand-in for a rebuilt module), then two encodes with them alive. Only
    # the encode runs while the fillers live: the DiT step traces have the same hazard and are not guarded here
    # (a module rebuild releases them).
    fillers = _fillers(mesh_device)
    encs = []
    for _ in range(2):
        t = time.time()
        encs.append((*pipe.encode_prompt(PROMPT), time.time() - t, enc.captures, enc.check_s))
    bad = _corrupted(fillers)
    same_enc = all(torch.equal(f, ref_feats) and torch.equal(f2, ref_feats_2) for f, f2, *_ in encs)
    ok = bad == 0 and same_enc
    _result(
        f"guarded_after_alloc|fillers_overwritten={bad}/{FILLERS}|encode_identical_to_untraced={same_enc}|"
        f"captures={captures_1}->{encs[0][3]}->{encs[1][3]}|encode_s={encs[0][2]:.3f},{encs[1][2]:.3f}|"
        f"check_s={encs[1][4]:.4f}",
        "PASS" if ok else "FAIL",
    )
    if not ok:
        failed.append("guarded encode trace after new allocations")
    del fillers
    gc.collect()

    image_2 = pipe(PROMPT, **kwargs)
    same_img = torch.equal(pipe.last_latents, latents_1) and np.array_equal(np.asarray(image_1), np.asarray(image_2))
    _result(f"image_after|identical_to_first={same_img}|captures={enc.captures}", "PASS" if same_img else "FAIL")
    if not same_img:
        failed.append("image after the fillers differs from the first image")

    # a further generation and encode (recaptured when a buffer allocated since stays alive) stay identical
    image_3 = pipe(PROMPT, **kwargs)
    c = enc.captures
    t = time.time()
    feats_3, _ = pipe.encode_prompt(PROMPT)
    t_encode = time.time() - t
    same = torch.equal(pipe.last_latents, latents_1) and torch.equal(feats_3, ref_feats)
    _result(
        f"steady|identical={same}|recaptured={enc.captures != c}|captures={enc.captures}|encode_s={t_encode:.3f}|"
        f"check_s={enc.check_s:.4f}|image_s={pipe.last_timings.total_s:.3f}",
        "PASS" if same else "FAIL",
    )
    if not same:
        failed.append("steady-state replay")
    del image_3
    assert not failed, "; ".join(failed)
