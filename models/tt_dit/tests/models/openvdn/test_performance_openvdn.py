# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN performance on the Blackhole 4x8 (TP 4 x SP 8), eager and with a traced forward.

- `test_openvdn_block_performance`: one VDN block at the production shape of the t2va 1344x768, 5 s request (37
  latent frames of 24 x 42, 39 prompt and 414 audio rows: packed length 37749), random weights in the released
  checkpoint's shapes. The warm block time is the mean of ITERS forwards, each followed by a device sync; a denoise
  step is 50 of these blocks. Under Tracy one more forward runs between the `start` / `stop` signposts. Opt-in:
  set OPENVDN_RUN_FULL_SIZE=1.
- `test_openvdn_t2va_performance`: the pipeline times after warm-up, via `BenchmarkProfiler`, as
  `test_performance_minimax_h3.py` does for H3; the output is held to the end-to-end test's gates (frame and audio
  sanity, mean CLIP >= 30). Needs the checkpoint (env as in `test_pipeline_openvdn.py`).

Run: pytest models/tt_dit/tests/models/openvdn/test_performance_openvdn.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from models.tt_dit.models.transformers.openvdn.transformer_block_openvdn import OpenVDNTransformerBlock
from models.tt_dit.pipelines.minimax_h3.packing import MINIMAX_H3_FPS, resolve_canvas_size
from models.tt_dit.pipelines.minimax_h3.policy import get_num_frames
from models.tt_dit.pipelines.openvdn.pipeline_openvdn import (
    OPENVDN_NUM_FORWARDS,
    OPENVDN_TRACE_REGION_BYTES,
    OpenVDNPipeline,
)
from models.tt_dit.tests.models.minimax_h3.common import (
    MESH_4X8_RING,
    REAL_BLOCK_CONFIG,
    ROPE_FREQ_DIM,
    ROPE_THETA,
    TT_BLOCK_CONFIG,
    packed_layout,
    randomize_norm_weights,
)
from models.tt_dit.tests.models.minimax_h3.common_av import (
    check_audio_sanity,
    clip_prompt_alignment,
    is_host,
    log_pipeline_perf,
    profiler_event_callback,
    to_uint8_frames,
    warm_quietly,
    write_artifacts,
)
from models.tt_dit.tests.models.openvdn import reference_hybrid_openvdn as ref_h
from models.tt_dit.tests.models.openvdn.common import (
    CHUNK,
    RADIUS,
    Packing,
    bf16,
    layouts,
    parallel,
    randomize_hybrid,
    round_params,
)
from models.tt_dit.tests.models.openvdn.test_pipeline_openvdn import (
    ASPECT_RATIO,
    CLIP_FLOOR,
    DURATION_S,
    NUM_INFERENCE_STEPS,
    PROMPT,
    SEED,
    _required_dir,
)
from models.tt_dit.tests.models.wan2_2.common import check_output_sanity
from models.tt_dit.utils import tensor

try:
    from tracy import signpost
except ImportError:  # not a profiler build

    def signpost(_name: str) -> None:
        pass


_MESH, _DEVICE_PARAMS = MESH_4X8_RING.values
MESHES = pytest.mark.parametrize(
    ("mesh_device", "device_params", "traced"),
    [
        pytest.param(_MESH, _DEVICE_PARAMS, False, id="4x8_eager", marks=MESH_4X8_RING.marks),
        pytest.param(
            _MESH,
            {**_DEVICE_PARAMS, "trace_region_size": OPENVDN_TRACE_REGION_BYTES},
            True,
            id="4x8_traced",
            marks=MESH_4X8_RING.marks,
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

HIDDEN = REAL_BLOCK_CONFIG["hidden_size"]
HEAD_DIM = REAL_BLOCK_CONFIG["attention_head_dim"]
BLOCK_TEXT, BLOCK_AUDIO = 39, 414
BLOCK_FRAMES = 37
BLOCK_GRID = (24, 42)
BLOCK_VIDEO = BLOCK_FRAMES * BLOCK_GRID[0] * BLOCK_GRID[1]
BLOCK_SEQ_LEN = BLOCK_TEXT + BLOCK_AUDIO + BLOCK_VIDEO
ITERS = 3
FULL_SIZE_ENV = "OPENVDN_RUN_FULL_SIZE"

STAGES = ("encoder", "denoising", "vae", "audio", "run")


@pytest.mark.skipif(os.environ.get(FULL_SIZE_ENV) != "1", reason=f"full-size benchmark: set {FULL_SIZE_ENV}=1 to run")
@pytest.mark.timeout(1800)
@MESHES
def test_openvdn_block_performance(mesh_device: ttnn.MeshDevice, traced: bool) -> None:
    pytest.importorskip("diffusers", reason="pinned diffusers reference not installed")
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM, MiniMaxH3RotaryPosEmbed
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock as TorchMiniMaxH3Block

    gen = torch.Generator().manual_seed(8)
    torch.manual_seed(7)
    block = TorchMiniMaxH3Block(**REAL_BLOCK_CONFIG)
    randomize_norm_weights(block)
    block.attn = ref_h.HybridAttention(block.attn, HIDDEN, radius=RADIUS, chunk=CHUNK)
    randomize_hybrid(block.attn, gen)
    state = round_params(block).eval().state_dict()
    del block

    _, layout = layouts(num_text=BLOCK_TEXT, num_audio=BLOCK_AUDIO, num_frames=BLOCK_FRAMES, grid=BLOCK_GRID)
    packing = Packing(mesh_device, layout)
    position_ids, token_tags, timestep_indices = packed_layout(BLOCK_TEXT, BLOCK_AUDIO, BLOCK_VIDEO, grid_hw=BLOCK_GRID)
    cos, sin = MiniMaxH3RotaryPosEmbed(rope_freq_dim=ROPE_FREQ_DIM, rope_theta=ROPE_THETA)(position_ids)
    tt_cos, tt_sin = packing.upload_rope(prepare_rope_tables(cos, sin, HEAD_DIM), mesh_device)
    num_timesteps = int(timestep_indices.max().item()) + 1
    adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags.clamp(min=0)
    x = bf16(torch.randn(BLOCK_SEQ_LEN, HIDDEN, generator=gen))
    temb = torch.randn(num_timesteps, REAL_BLOCK_CONFIG["time_embed_dim"], generator=gen)

    ccl_manager, parallel_config = parallel(mesh_device)
    tt_block = OpenVDNTransformerBlock(
        radius=RADIUS,
        chunk=CHUNK,
        **TT_BLOCK_CONFIG,
        rotary_dim=cos.shape[-1],
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        is_fsdp=False,
        use_persistent_ccl_buffers=traced,
    )
    tt_block.load_torch_state_dict(state)
    tt_block.attn.layout = layout
    inputs = dict(
        spatial_1BND=packing.upload_hidden(x, mesh_device),
        logical_n=tensor.logical_length_tensor(BLOCK_SEQ_LEN, device=mesh_device),
        temb=tensor.from_torch(temb.reshape(1, 1, *temb.shape), device=mesh_device, dtype=ttnn.float32),
        adaln_indices=packing.upload_adaln_indices(adaln_indices, mesh_device),
        rope_cos=tt_cos,
        rope_sin=tt_sin,
    )

    def forward() -> None:
        tt_block(**inputs)
        ttnn.synchronize_device(mesh_device)

    start = time.perf_counter()
    forward()
    logger.info(f"block forward, cold (compile): {(time.perf_counter() - start) * 1e3:.0f} ms")

    if traced:
        forward()  # every cached constant is made before the capture
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        tt_block(**inputs)
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

        def forward() -> None:  # noqa: F811
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)

        forward()

    times = []
    for _ in range(ITERS):
        start = time.perf_counter()
        forward()
        times.append((time.perf_counter() - start) * 1e3)
    warm_ms = sum(times) / len(times)
    logger.info(
        f"block forward, warm ({'traced' if traced else 'eager'}): {warm_ms:.1f} ms "
        f"(runs {[round(t, 1) for t in times]}; x50 layers = {warm_ms * 50 / 1e3:.2f} s/step)"
    )

    signpost("start")
    forward()
    signpost("stop")
    if traced:
        ttnn.release_trace(mesh_device, trace_id)


@pytest.mark.timeout(14400)
@MESHES
def test_openvdn_t2va_performance(mesh_device, traced, reset_seeds):
    weights_dir = _required_dir("OPENVDN_WEIGHTS_DIR")
    checkpoint_dir = _required_dir("OPENVDN_CHECKPOINT_DIR")
    pytest.importorskip("open_clip", reason="the CLIP gate needs open_clip, which is not installed")
    artifacts = Path(os.environ.get("OPENVDN_ARTIFACTS", Path.home() / "openvdn_artifacts"))
    artifacts.mkdir(parents=True, exist_ok=True)

    height, width = resolve_canvas_size(*ASPECT_RATIO)
    num_frames = get_num_frames(DURATION_S)
    stem = f"openvdn_perf_t2va_{width}x{height}_{num_frames}f_{OPENVDN_NUM_FORWARDS}nfe_seed{SEED}"
    pipeline = OpenVDNPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir,
        checkpoint_dir=checkpoint_dir,
        vae_output_type="float",
        trace_denoise=traced,
    )
    request = dict(num_frames=num_frames, height=height, width=width, seed=SEED)
    warm_quietly(pipeline, PROMPT, warmup_steps=3, **request)
    if traced:  # the first full request captures the denoise trace; the measured one replays it
        pipeline(PROMPT, num_inference_steps=NUM_INFERENCE_STEPS, **request)
        ttnn.synchronize_device(mesh_device)
    profiler = BenchmarkProfiler()
    with profiler("run", iteration=0):
        output = pipeline(
            PROMPT,
            num_inference_steps=NUM_INFERENCE_STEPS,
            on_event=profiler_event_callback(profiler, 0),
            **request,
        )
        ttnn.synchronize_device(mesh_device)
    misses = {name: count for name, count in pipeline.last_program_cache_misses.items() if count}
    logger.info(f"measured call program cache misses: {misses or 'none'}")
    log_pipeline_perf(
        profiler,
        label=f"openvdn t2va (warm, {'traced' if traced else 'eager'})",
        pipeline=pipeline,
        num_forwards=OPENVDN_NUM_FORWARDS,
        width=width,
        height=height,
        num_frames=num_frames,
        fps=MINIMAX_H3_FPS,
        aspect_ratio=ASPECT_RATIO,
        num_inference_steps=NUM_INFERENCE_STEPS,
    )
    times = {s: profiler.get_duration(s, 0) for s in STAGES if profiler.contains_step(s, 0)}

    frames = to_uint8_frames(output)
    check_output_sanity(frames, num_frames=num_frames, height=height, width=width)
    check_audio_sanity(output.audio, sampling_rate=output.sampling_rate, expected_seconds=num_frames / MINIMAX_H3_FPS)
    if not is_host():
        return
    paths = write_artifacts(frames, output.audio.cpu().numpy(), output.sampling_rate, artifacts, stem=stem)
    for i in np.linspace(0, frames.shape[0] - 1, 8).astype(int):
        Image.fromarray(frames[i]).save(artifacts / f"{stem}_frame{i:03d}.png")
    alignment = clip_prompt_alignment(frames, PROMPT)
    summary = {
        "traced": traced,
        "times_s": times,
        "denoise_per_step_s": times.get("denoising", float("nan")) / OPENVDN_NUM_FORWARDS,
        "clip_mean": alignment["mean"],
        "files": {k: str(v) for k, v in paths.items()},
    }
    logger.info(f"OpenVDN perf: {json.dumps(summary)}")
    assert alignment["mean"] >= CLIP_FLOOR, f"mean CLIP score {alignment['mean']:.2f} is below the {CLIP_FLOOR} floor"
