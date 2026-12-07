# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 non-DiT parts at the production size (10 s, refined 1088x1920), timed on the 4x8 Galaxy: the text encoder on
the prompt pair, TurboVAED on a (1, 48, 63, 68, 120) latent (249 frames at 1088x1920) and the Oobleck audio decoder
on 10 s (250 latent frames). Load, first-call and warm times, written to <MAGI2_OUTPUT>/decoders_time.json (one key
per test). Random latents (decode time does not depend on the values). Each test well under 15 minutes.

Run: MAGI2_CKPT=<checkpoint> [MAGI2_TEXT_ENCODER=<dir>] pytest models/tt_dit/tests/models/magi2/test_decoders_time_magi2.py
test_vae_chunk_profile runs only under the profiler (TTNN_OP_PROFILER=1): one decoder chunk, twice.
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch
from loguru import logger

from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH, PROMPT, _ckpt
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

# The pipeline mesh (test_pipeline_magi2.MESH) with one or two command queues: two let the VAE read chunk outputs on
# CQ1 while CQ0 computes (MAGI2_VAE_CQ2_READ); test_cq_full_step checks the DiT step time is unchanged with two open.
_MESH_PARAMS = {**ring_params_8k_req_exact_devices, "l1_small_size": 32768,
                "trace_region_size": int(os.environ.get("MAGI2_TRACE_REGION", 640_000_000))}  # fmt: skip
MESH_CQ = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**_MESH_PARAMS, "num_command_queues": n}, id=f"4x8-cq{n}") for n in (1, 2)],
    indirect=True,
)

VAE_T, VAE_H, VAE_W = 63, 68, 120  # refined latent of a 10 s clip at 1088x1920
AUDIO_FRAMES = 250  # 10 s at 25 latent frames per second


def _record(key: str, value: dict) -> None:
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "decoders_time.json")
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[key] = value
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=str)
    logger.info(f"DECODERS TIME {key} {json.dumps(value, default=str)}")


@MESH
@pytest.mark.timeout(900)
def test_text_encode_time(mesh_device):
    """Prompt + negative prompt: encoder load (weight cache), first encode, warm encodes."""
    pipe = Magi2Pipeline(mesh_device, _ckpt(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT], warm_runs=int(os.environ.get("MAGI2_TEXT_WARM", 3)))
    _record("text", {**pipe.timings, "tokens": pipe.text_tokens})


@MESH
@pytest.mark.timeout(900)
def test_vae_decode_time(mesh_device):
    """TurboVAED on the whole latent of a refined 10 s clip (MAGI2_VAE_T latent frames, default 63), as decode_video
    runs it (sliding window); first call (compiles) then MAGI2_VAE_REPS - 1 warm calls."""
    t_len = int(os.environ.get("MAGI2_VAE_T", VAE_T))
    reps = int(os.environ.get("MAGI2_VAE_REPS", 2))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_vae()
    pipe.vae.sync_stats = True
    cfg = {k: v for k, v in pipe.vae_config.items() if "chunk" in k or "step" in k}
    logger.info(f"TurboVAED chunking {cfg}, load {pipe.timings['vae_load_s']:.1f} s")
    latent = torch.randn(1, 48, t_len, VAE_H, VAE_W, generator=torch.Generator().manual_seed(0))
    # MAGI2_VAE_AB="name:KEY=v+KEY=v;name2:...": configurations in turn (env set, then restored), each decoded
    # MAGI2_VAE_REPS times; frames compared with the first configuration's (identical pixels, PCC).
    spec = os.environ.get("MAGI2_VAE_AB", "base:")
    extra = os.path.join(os.path.dirname(__file__), "vae_ab_extra.txt")  # more configurations for a job already queued
    if os.environ.get("MAGI2_VAE_AB") and os.path.exists(extra):
        with open(extra) as f:
            spec += ";" + ";".join(line.strip() for line in f if ":" in line and not line.startswith("#"))
    configs = [tuple(item.split(":", 1)) for item in spec.split(";") if ":" in item]
    results, ref, reload_next = {}, None, False
    for name, env in configs:
        saved = {}
        for kv in filter(None, env.split("+")):
            k, v = kv.split("=", 1)
            saved[k] = os.environ.get(k)
            os.environ[k] = v
        # blockings and fidelity are fixed when the decoder is built (weights laid out by C_in_block)
        rebuild = any(s in env for s in ("BLK", "LOW_PRECISION", "FIDELITY", "TPAD"))
        if rebuild or reload_next:
            pipe.load_vae()
            pipe.vae.sync_stats = True
        reload_next = rebuild
        runs = []
        for r in range(reps):
            pipe.vae.stats = {}
            frames = pipe.decode_video(latent)
            run = {"decode_s": pipe.timings["vae_decode_s"], "post_s": pipe.timings["vae_post_s"], **pipe.vae.stats,
                   **{k: pipe.timings[k] for k in ("vae_dispatch_s", "vae_device_done_s") if k in pipe.timings}}  # fmt: skip
            logger.info(f"VAE decode [{name}] {r}: {json.dumps(run)}, frames {frames.shape}")
            runs.append(run)
        res = {"env": env, "first": runs[0], "warm": runs[1:], "frame_mean": float(frames.mean())}
        if ref is None:
            ref = frames
        else:
            a, b = torch.from_numpy(ref).float().flatten(), torch.from_numpy(frames).float().flatten()
            res["identical_frac"] = float((a == b).float().mean())
            res["max_abs_diff"] = float((a - b).abs().max())
            res["pcc"] = float(torch.corrcoef(torch.stack([a[::97], b[::97]]))[0, 1])
        results[name] = res
        logger.info(f"AB VAE {name}: {json.dumps(res)}")
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    _record(
        os.environ.get("MAGI2_VAE_RECORD_KEY", "vae"),
        {
            "latent": [1, 48, t_len, VAE_H, VAE_W],
            "frames": list(frames.shape),
            "chunking": cfg,
            "load_s": pipe.timings["vae_load_s"],
            "configs": results,
        },
    )


@MESH
@pytest.mark.timeout(900)
def test_audio_decode_time(mesh_device):
    """Oobleck on 10 s of audio latent (250 frames): load, first call, warm calls (MAGI2_AUDIO_REPS, default 2)."""
    reps = int(os.environ.get("MAGI2_AUDIO_REPS", 2))
    # MAGI2_AUDIO_AB=1: first the whole-mesh time-chunked decoder (MAGI2_AUDIO_CHUNKED=1; it must come first: the
    # one-chip decoder's submesh takes the command queues), then the one-chip default; waveforms compared.
    # MAGI2_AUDIO_HALOS="16,10": the chunked decoder at each halo (latent frames of context per side).
    halos = [h for h in os.environ.get("MAGI2_AUDIO_HALOS", os.environ.get("MAGI2_AUDIO_HALO", "10")).replace(".", ",").split(",") if h]
    chunked = [f"chunked{h}" for h in halos]
    modes = chunked + ["one_chip"] if os.environ.get("MAGI2_AUDIO_AB") == "1" else (
        chunked if os.environ.get("MAGI2_AUDIO_CHUNKED", "1") == "1" else ["one_chip"])
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    latent = torch.randn(1, AUDIO_FRAMES, 64, generator=torch.Generator().manual_seed(1))
    result, waves = {"latent_frames": AUDIO_FRAMES}, {}
    for mode in modes:
        os.environ["MAGI2_AUDIO_CHUNKED"] = "1" if mode.startswith("chunked") else "0"
        # chunked<halo>[z][o]: z = zero-stuffed transposed convs (polyphase is the default), o = no hi/lo fp32 split
        if mode.startswith("chunked"):
            os.environ["MAGI2_AUDIO_HALO"] = mode[len("chunked") :].rstrip("zo")
        os.environ["MAGI2_AUDIO_POLYPHASE"] = "0" if "z" in mode or mode == "one_chip" else "1"
        os.environ["MAGI2_AUDIO_SPLIT"] = "off" if mode.endswith("o") else "kernel"
        pipe.audio_decoder = None
        t0 = time.time()
        pipe.load_audio_decoder()
        load_s = time.time() - t0
        runs = []
        for r in range(reps):
            audio = pipe.decode_audio(latent)
            runs.append({"decode_s": pipe.timings["audio_decode_s"], "resample_s": pipe.timings["audio_resample_s"]})
            logger.info(f"audio decode [{mode}] {r}: {runs[-1]}, samples {audio.shape}")
        waves[mode] = torch.from_numpy(audio).float()
        result[mode] = {"samples": list(audio.shape), "load_s": load_s, "first": runs[0], "warm": runs[1:]}
    if "one_chip" in waves:
        a = waves["one_chip"].flatten()
        for mode in chunked:
            b = waves[mode].flatten()
            result[f"{mode}_vs_one_chip"] = {"pcc": float(torch.corrcoef(torch.stack([a, b]))[0, 1]),
                                             "max_abs_diff": float((a - b).abs().max()),
                                             "rel_rmse": float((a - b).pow(2).mean().sqrt() / a.std())}  # fmt: skip
            logger.info(f"AB AUDIO {mode} {result[f'{mode}_vs_one_chip']}")
    _record("audio", result)


@MESH_CQ
@pytest.mark.timeout(900)
def test_cq_vae(mesh_device, device_params, monkeypatch):
    """MAGI2_CQ_TESTS=1: the pipelined VAE decode with reads on CQ0, and (two queues open) on CQ1; frames compared."""
    if os.environ.get("MAGI2_CQ_TESTS") != "1":
        pytest.skip("set MAGI2_CQ_TESTS=1")
    n = device_params["num_command_queues"]
    ab = "pipe:MAGI2_VAE_PIPELINE=1" + (";cq2:MAGI2_VAE_PIPELINE=1+MAGI2_VAE_CQ2_READ=1" if n == 2 else "")
    monkeypatch.setenv("MAGI2_VAE_AB", ab)
    monkeypatch.setenv("MAGI2_VAE_RECORD_KEY", f"vae_cq{n}")
    test_vae_decode_time(mesh_device)


@MESH_CQ
@pytest.mark.timeout(900)
def test_cq_full_step(mesh_device, device_params, monkeypatch):
    """MAGI2_CQ_TESTS=1: test_full_size_step_time (lossless, untraced unless MAGI2_FULL_TRACE) with one and with two
    command queues open, output in <MAGI2_OUTPUT>/cq<n>/full_step.json."""
    if os.environ.get("MAGI2_CQ_TESTS") != "1":
        pytest.skip("set MAGI2_CQ_TESTS=1")
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import test_full_size_step_time

    n = device_params["num_command_queues"]
    monkeypatch.setenv("MAGI2_FULL_LP", "0")
    monkeypatch.setenv("MAGI2_FULL_TRACE", os.environ.get("MAGI2_FULL_TRACE", "0"))
    monkeypatch.setenv("MAGI2_OUTPUT", os.path.join(os.environ.get("MAGI2_OUTPUT", "magi2_output"), f"cq{n}"))
    test_full_size_step_time(mesh_device)


@MESH
@pytest.mark.timeout(900)
def test_vae_chunk_profile(mesh_device):
    """Under the profiler only: one TurboVAED call on a middle chunk (MAGI2_PROF_VAE_T latent frames, default 9 = a
    7-frame step plus one context frame per side), twice (warm-up, then the profiled call: PROF_PARTS=2)."""
    if os.environ.get("TTNN_OP_PROFILER") != "1":
        pytest.skip("profiler only")
    import ttnn

    t_len = int(os.environ.get("MAGI2_PROF_VAE_T", 9))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_vae()
    pipe.load_audio_decoder()  # whole mesh (MAGI2_AUDIO_CHUNKED default): profiled after the VAE chunk
    z = torch.randn(1, 48, t_len, VAE_H, VAE_W, generator=torch.Generator().manual_seed(0))
    a = torch.randn(1, AUDIO_FRAMES, 64, generator=torch.Generator().manual_seed(1))
    for i in range(2):  # identical halves (PROF_PARTS=2): VAE chunk, then the audio decode
        t0 = time.time()
        pipe.vae(z, is_first_chunk=False, raw=True)
        ttnn.synchronize_device(mesh_device)
        t1 = time.time()
        pipe.decode_audio(a)
        ttnn.synchronize_device(mesh_device)
        logger.info(f"profile pass {i}: VAE chunk {t1 - t0:.2f} s, audio {time.time() - t1:.2f} s")
