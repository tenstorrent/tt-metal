# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 times at the production size (10 s clip) with the real weights. Opt-in: MAGI2_FULL_SIZE=1; measure at 160 W.

Run: MAGI2_FULL_SIZE=1 MAGI2_CKPT=<dir> MAGI2_TEXT_ENCODER=<dir> MAGI2_DIT_CACHE=<dir> MAGI2_REFINER_CACHE=<dir>
     pytest models/tt_dit/tests/models/magi2/test_performance_magi2.py
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, checkpoint_dir
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
    CLIP_FLOOR,
    MESH,
    PROMPT,
    PROMPT2,
    SEED,
    check_frames,
    count_stage_programs,
    log_dram,
    output_dir,
    write_video,
)
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

pytestmark = FULL_SIZE

TEXT_TOKENS = (18, 429)  # the test prompt's and the negative prompt's token counts
VAE_LATENT = (1, 48, 63, 68, 120)  # refined latent of a 10 s clip: 249 frames at 1920x1088
AUDIO_FRAMES = 250  # 10 s at 25 latent frames per second


# The whole run in one process: l1_small as small as the text encoder's conv1d allows (the full-size refiner's K pieces
# need the rest of L1); no trace region (the pipeline runs untraced), its DRAM goes to the models.
MESH_PRODUCTION = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        pytest.param(
            (4, 8),
            {
                **ring_params_8k_req_exact_devices,
                "trace_region_size": 0,
                "l1_small_size": GDN_CONV1D_L1_SMALL_SIZE,
            },
            id="4x8",
        )
    ],
    indirect=True,
)
RUN_PARTS = ("text_encode_s", "preview_denoise_s", "refiner_denoise_s", "vae_decode_s", "audio_decode_s")


def _text_features(gen: torch.Generator) -> list[torch.Tensor]:
    return [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_preview_step_time(mesh_device, low_precision):
    tag = "low_precision" if low_precision else "lossless"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    texts = _text_features(gen)
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    pair = PreviewSequencePair(*seqs)
    pair_rows = model.pair_text_rows([model.prepare_text(s, x) for s, x in zip(seqs, texts)])
    logger.info(f"full size {cfg.seconds} s: latent {(t_len, h, w)}, audio {n_audio}, tokens {[s.n for s in seqs]}")

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        dt = time.time() - t0
        logger.info(f"full-size CFG step {dt:.3f} s (trace {model.trace})")
        return dt, out

    def measure(tag):
        res = {}
        model.trace = False
        model.release_trace()
        res["first_s"] = step()[0]  # compile, plans, per-sequence constants
        res["untraced_s"] = [step()[0] for _ in range(2)]
        ref = step()[1]
        model.trace = True
        res["capture_s"] = step()[0]
        res["traced_s"] = [step()[0] for _ in range(2)]
        out = step()[1]
        res["traced_max_diff"] = [float((a - b).abs().max()) for o1, o2 in zip(ref, out) for a, b in zip(o1, o2)]
        model.trace = False
        model.release_trace()
        logger.info(f"FULL SIZE {tag} {json.dumps(res)}")
        assert all(torch.isfinite(t).all() for o in out for t in o)
        assert max(res["traced_max_diff"]) == 0, res["traced_max_diff"]
        return res

    summary = {"seconds": cfg.seconds, "latent": [t_len, h, w], "audio_tokens": n_audio,
               "tokens": [s.n for s in seqs], tag: measure(tag)}  # fmt: skip
    logger.info(f"FULL SIZE STEP {json.dumps(summary)}")


@MESH_PRODUCTION
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_refiner_pass_time(mesh_device, low_precision):
    tag = "low_precision" if low_precision else "lossless"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_refiner(os.environ.get("MAGI2_REFINER_CACHE"))
    model, cfg = pipe.refiner, pipe.config
    (t_len, _, _), _ = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    texts = _text_features(gen)
    tv = torch.randn(thw[0] * thw[1] * thw[2], cfg.z_dim, generator=gen)
    seqs = [model.sequence(thw, n) for n in TEXT_TOKENS]
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    logger.info(f"refiner full size: latent {thw}, tokens {[s.n for s in seqs]}")

    def cfg_pass():
        """As the pipeline's refiner step: both forwards queued, then both downloaded (host output: synchronous)."""
        t0 = time.time()
        dev = [model.velocity(s, r, tv) for s, r in zip(seqs, rows)]
        outs = [s.download_video(o, cfg.z_dim) for s, o in zip(seqs, dev)]
        for o in dev:
            ttnn.deallocate(o)
        return time.time() - t0, outs

    def measure(tag):
        first, _ = cfg_pass()
        passes = [cfg_pass() for _ in range(2)]
        res = {"first_s": round(first, 3), "cfg_pass_s": [round(p[0], 3) for p in passes]}
        logger.info(f"REFINER CFG PASS {tag} {json.dumps(res)}")
        assert all(torch.isfinite(o).all() for o in passes[-1][1])
        return res

    summary = {"latent_thw": list(thw), tag: measure(tag)}
    logger.info(f"REFINER FULL SIZE {json.dumps(summary)}")


@MESH
@pytest.mark.timeout(900)
def test_text_encode_time(mesh_device):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT], warm_runs=3)
    logger.info(f"DECODERS TIME text {json.dumps({**pipe.timings, 'tokens': [text.shape[0], null_text.shape[0]]})}")


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_vae_decode_time(mesh_device, low_precision):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    pipe.load_vae()
    latent = torch.randn(VAE_LATENT, generator=torch.Generator().manual_seed(0))
    runs = []
    for _ in range(2):
        frames = pipe.decode_video(latent)
        runs.append(pipe.timings["vae_decode_s"])
    res = {"latent": list(VAE_LATENT), "frames": list(frames.shape), "load_s": pipe.timings["vae_load_s"],
           "first_s": runs[0], "warm_s": runs[1:]}  # fmt: skip
    logger.info(f"DECODERS TIME vae {'lp' if low_precision else 'lossless'} {json.dumps(res)}")
    assert frames.shape == (249, 1088, 1920, 3), frames.shape


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_audio_decode_time(mesh_device, low_precision):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), low_precision=low_precision)
    t0 = time.time()
    pipe.load_audio_decoder()
    load_s = time.time() - t0
    latent = torch.randn(1, AUDIO_FRAMES, 64, generator=torch.Generator().manual_seed(1))
    runs = []
    for _ in range(2):
        audio = pipe.decode_audio(latent)
        runs.append(pipe.timings["audio_decode_s"])
    res = {"latent_frames": AUDIO_FRAMES, "samples": list(audio.shape), "load_s": load_s, "first_s": runs[0],
           "warm_s": runs[1:]}  # fmt: skip
    logger.info(f"DECODERS TIME audio {'lp' if low_precision else 'lossless'} {json.dumps(res)}")
    assert torch.isfinite(torch.from_numpy(audio)).all()


@MESH_PRODUCTION
@pytest.mark.timeout(5400)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_pipeline_full_size(mesh_device, low_precision, tmp_path):
    """The production run: 10 s clip, preview 896x512 x 100 steps, refiner 1920x1088 x 5, video and audio decoders.
    Two clips with different prompts in one process: the first loads the models, the second (no loads, programs
    compiled) gives the run's time. Both clips' CLIP scores must clear the floor."""
    tag = "low_precision" if low_precision else "lossless"
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"), low_precision=low_precision)  # fmt: skip
    counts = count_stage_programs(pipe, mesh_device, dram=True)
    for clip, prompt in enumerate((PROMPT, PROMPT2), 1):
        pipe.timings = {}
        result = pipe(prompt, seed=SEED)
        run_s = sum(pipe.timings[k] for k in RUN_PARTS)
        logger.info(f"FULL RUN {tag} clip {clip} {json.dumps({'run_s': run_s, **pipe.timings})}")
        logger.info(f"PROGRAMS {tag} clip {clip}: program cache entries after each stage {counts}")
        log_dram(mesh_device, f"after clip {clip}")
        frames = result["video"]
        assert frames.shape == (249, 1088, 1920, 3), frames.shape
        out_dir = output_dir(tmp_path, f"full_size_{tag}_{clip}")
        write_video(frames, result["fps"], out_dir, result["audio"], result["audio_sample_rate"])
        mean = check_frames(frames, out_dir, prompt)
        assert mean >= CLIP_FLOOR, f"clip {clip}: mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"
    loads = [k for k in pipe.timings if k.endswith("_load_s")]
    assert not loads, f"the second clip loaded {loads}"
