# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 times at the production size (10 s clip; preview 896x512, refiner and video decode 1920x1088) on the 4x8
Galaxy, with the real weights and random inputs (the times do not depend on the values): the preview CFG step, the
refiner CFG pass, the text encoder, TurboVAED and the Oobleck audio decoder. Opt-in (MAGI2_FULL_SIZE=1); each test
well under 15 minutes. Measure at 160 W (TT_METAL_TDP_LIMIT_WATTS=160).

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
from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH, MESH_REFINER, PROMPT, SEED, checkpoint_dir

pytestmark = pytest.mark.skipif(os.environ.get("MAGI2_FULL_SIZE") != "1", reason="set MAGI2_FULL_SIZE=1 (full size)")

TEXT_TOKENS = (18, 429)  # the test prompt's and the negative prompt's token counts
VAE_LATENT = (1, 48, 63, 68, 120)  # refined latent of a 10 s clip: 249 frames at 1920x1088
AUDIO_FRAMES = 250  # 10 s at 25 latent frames per second


def _text_features(gen: torch.Generator) -> list[torch.Tensor]:
    return [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]


@MESH
@pytest.mark.timeout(900)
def test_preview_step_time(mesh_device):
    """One preview CFG step (conditional + unconditional in one forward) at 10 s: untraced and traced after a warm-up,
    lossless, then low precision. Traced and untraced outputs must be identical."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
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
               "tokens": [s.n for s in seqs], "lossless": measure("lossless")}  # fmt: skip
    model.set_low_precision()
    model.prepare_expert_weights()
    summary["low_precision"] = measure("low_precision")
    logger.info(f"FULL SIZE STEP {json.dumps(summary)}")


@MESH_REFINER
@pytest.mark.timeout(1200)
def test_refiner_pass_time(mesh_device):
    """One refiner CFG pass (conditional and unconditional forward) at 10 s (514,080 video tokens): a warm-up pass,
    then two timed passes, lossless, then low precision."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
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
        t0 = time.time()
        outs, fwd_s = [], []
        for s, r in zip(seqs, rows):
            t1 = time.time()
            outs.append(model(s, r, tv))  # host output: synchronous
            fwd_s.append(round(time.time() - t1, 3))
        return time.time() - t0, outs, fwd_s

    def measure(tag):
        first, _, _ = cfg_pass()
        passes = [cfg_pass() for _ in range(2)]
        res = {"first_s": round(first, 3), "cfg_pass_s": [round(p[0], 3) for p in passes], "fwd_s": passes[-1][2]}
        logger.info(f"REFINER CFG PASS {tag} {json.dumps(res)}")
        assert all(torch.isfinite(o).all() for o in passes[-1][1])
        return res

    summary = {"latent_thw": list(thw), "lossless": measure("lossless")}
    model.set_low_precision()
    summary["low_precision"] = measure("low_precision")
    logger.info(f"REFINER FULL SIZE {json.dumps(summary)}")


@MESH
@pytest.mark.timeout(900)
def test_text_encode_time(mesh_device):
    """Prompt + negative prompt: encoder load (weight cache), first encode, fastest of 3 warm encodes."""
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT], warm_runs=3)
    logger.info(f"DECODERS TIME text {json.dumps({**pipe.timings, 'tokens': [text.shape[0], null_text.shape[0]]})}")


@MESH
@pytest.mark.timeout(900)
@pytest.mark.parametrize("low_precision", [False, True], ids=["lossless", "low_precision"])
def test_vae_decode_time(mesh_device, low_precision):
    """TurboVAED on the latent of a refined 10 s clip as decode_video runs it (sliding window, pipelined reads):
    load, first call, warm call."""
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
    """Oobleck on 10 s of audio latent (250 frames), split over the mesh: load, first call, warm call."""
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
