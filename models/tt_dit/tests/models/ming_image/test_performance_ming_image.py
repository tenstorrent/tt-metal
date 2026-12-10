# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design performance at the production configuration (2048x2048, 12 steps, guidance 1.0, seed 0) on
one Blackhole Galaxy (4x8: SP 4 on axis 0, TP 8 on axis 1). Run at the 160 W limit (TT_METAL_TDP_LIMIT_WATTS=160).

test_ming_image_performance:
- loads the pipeline, generates the prompt once (compile) and again (warm, measured end to end);
- times every module alone, warm, with device synchronisation: MLLM prefill, connector, caption prep, one DiT
  forward (device-resident inputs), VAE decode;
- prints `PERF|<name>|<seconds>` lines and checks them against generous bars (EXPECTED, slack 1.25) so a regression
  fails;
- saves the warm image to MING_OUT.

With MING_PROFILE=1 (run under `python -m tracy -p -r -v -m pytest ...`), after the warm-up it also records one
signposted window per module (`<name>_start` / `<name>_stop`), draining the device profiler before each:
one DiT main layer, one noise-refiner block, the DiT prologue (time embed, x embed, unify) and epilogue, the context
refiner, the connector, MLLM layers 0 (dense) and 1 (MoE), and the VAE decode.
"""

from __future__ import annotations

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

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
MING_OUT = Path(os.environ.get("MING_OUT", "ming_image_out"))
PROFILE = os.environ.get("MING_PROFILE", "0") == "1"
REPEATS = int(os.environ.get("MING_PERF_REPEATS", "3"))

PROMPT = (
    'A minimalist e-commerce hero image of a matte white ceramic coffee mug on a pale oak table, soft morning light '
    'from the left, the headline "Slow Mornings" in clean sans-serif type above the mug.'
)
PROMPT_2 = (
    "A modern mobile app login screen for a travel company, teal and coral palette, a mountain illustration at the "
    'top, email and password fields, and a rounded "Sign in" button.'
)
WIDTH = HEIGHT = 2048
STEPS = 12
SEED = 0

MESH = [pytest.param((4, 8), id="4x8sp4tp8")]
DEVICE_PARAMS = [{**line_params_req_exact_devices, "l1_small_size": 32768, "trace_region_size": 200_000_000}]

# Generous regression bars (seconds, warm, 4x8 at 160 W); a bar catches a pathology, not a tuned number.
SLACK = 1.25
EXPECTED = {"image": 20.0, "dit_forward": 0.45, "mllm": 7.0, "vae_decode": 0.5}


def _perf(name: str, seconds: float) -> None:
    logger.info(f"PERF|{name}|{seconds:.4f}")


def _timed(fn, sync, repeats: int = REPEATS) -> tuple[float, object]:
    """Median wall time of `fn()` with a device sync after each call (warm: call it once before)."""
    times, out = [], None
    for _ in range(repeats):
        t = time.time()
        out = fn()
        sync()
        times.append(time.time() - t)
    return float(np.median(times)), out


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_ming_image_performance(mesh_device: ttnn.MeshDevice) -> None:
    if not (MING_WEIGHTS / "transformer").exists():
        pytest.skip("MING_WEIGHTS not available")
    MING_OUT.mkdir(parents=True, exist_ok=True)
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731
    logger.info(f"TT_METAL_TDP_LIMIT_WATTS={os.environ.get('TT_METAL_TDP_LIMIT_WATTS')}")

    t = time.time()
    pipe = MingImagePipeline(mesh_device=mesh_device, weights_dir=MING_WEIGHTS)
    _perf("load", time.time() - t)

    if PROFILE:
        # Profile only: no full images or timing loops (they record far more ops than the device profiler holds
        # between drains, and the report then fails with "Device data missing").
        _profile_only(pipe, mesh_device)
        return

    kwargs = dict(width=WIDTH, height=HEIGHT, num_inference_steps=STEPS, guidance_scale=1.0, seed=SEED)
    t = time.time()
    pipe(PROMPT, **kwargs)
    _perf("image_first", time.time() - t)
    first_latents = pipe.last_latents

    t = time.time()
    image = pipe(PROMPT, **kwargs)
    _perf("image", time.time() - t)
    tm = pipe.last_timings
    _perf("image_encode", tm.encode_s)
    _perf("image_caption", tm.caption_s)
    _perf("image_steps", sum(tm.step_s))
    _perf("image_step_median", float(np.median(tm.step_s)))
    _perf("image_decode", tm.decode_s)
    # the warm image replays the encode trace (when traced) after the first image's allocations: it must be the same
    same = torch.equal(first_latents, pipe.last_latents)
    logger.info(f"RESULT|warm image latents identical to the first image's: {same} "
                f"(max abs diff {(first_latents - pipe.last_latents).abs().max().item():.3e})")
    image.save(MING_OUT / "perf_p0.png")
    torch.save(pipe.last_latents, MING_OUT / "perf_p0_latents.pt")

    # ---- modules alone, warm ----
    dit = pipe.dit
    ids = pipe.tokenize(PROMPT)
    mllm_s, out = _timed(lambda: pipe.mllm.encode(ids), sync)
    _perf("mllm", mllm_s)
    q = out.query_states
    q = ttnn.reshape(q, [1, q.shape[-2], q.shape[-1]])
    conn_s, _ = _timed(lambda: pipe.connector.forward(q), sync)
    _perf("connector", conn_s)
    enc_s, (cap_feats, cap_feats_2) = _timed(lambda: pipe.encode_prompt(PROMPT), sync)
    _perf("encode_prompt", enc_s)
    # the second spec prompt (another length) right after: its first encode shows any recompilation
    t = time.time()
    pipe.encode_prompt(PROMPT_2)
    sync()
    _perf("encode_prompt_new_length_first", time.time() - t)
    enc2_s, (traced_2, traced_2b) = _timed(lambda: pipe.encode_prompt(PROMPT_2), sync)
    _perf("encode_prompt_new_length_warm", enc2_s)
    # traced (default) vs untraced encode, both prompts, after the DiT and VAE ran: bit-identical
    for name, prompt, ref in (("p0", PROMPT, (cap_feats, cap_feats_2)), ("p1", PROMPT_2, (traced_2, traced_2b))):
        untraced = pipe.encode_prompt(prompt, traced=False)
        same = all(torch.equal(a, b) for a, b in zip(ref, untraced))
        logger.info(f"RESULT|encode_prompt {name} (trace={pipe.trace_encode}) identical to untraced: {same}")
        assert same, f"encode_prompt {name}: traced and untraced outputs differ"
    enc_untraced_s, _ = _timed(lambda: pipe.encode_prompt(PROMPT, traced=False), sync)
    _perf("encode_prompt_untraced", enc_untraced_s)

    latent_h, latent_w = pipe.latent_size(WIDTH, HEIGHT)
    geometry = dit.prepare_geometry(latent_h=latent_h, latent_w=latent_w, text_len=cap_feats_2.shape[1])
    cap_s, caption = _timed(lambda: dit.prepare_caption(cap_feats, cap_feats_2, geometry), sync)
    _perf("caption_prep", cap_s)

    latents = pipe.initial_latents(latent_h, latent_w, dit.in_channels, SEED)
    x = dit.upload_latents(latents.to(torch.bfloat16))
    t_freq = dit.upload_timestep(torch.tensor([0.5]))
    fwd_s, _ = _timed(lambda: dit.forward(x, t_freq, caption, geometry), sync)
    _perf("dit_forward", fwd_s)
    step_s, _ = _timed(
        lambda: pipe.denoise_step(latents, torch.tensor(500.0), torch.tensor(0.5), torch.tensor(0.4), caption, geometry),
        sync,
    )
    _perf("denoise_step_host", step_s)

    # DiT parts
    adaln = dit.time_embed(t_freq)
    h0 = dit.embed_image(x)
    nr_s, h = _timed(lambda: dit.run_noise_refiner(h0, adaln, geometry), sync)
    _perf("dit_noise_refiner_2", nr_s)
    u0 = dit.unify(h, caption)
    layer_s, _ = _timed(lambda: dit.run_layers(u0, adaln, geometry, caption, 0, 1), sync)
    _perf("dit_main_layer", layer_s)

    vae_s, _ = _timed(lambda: pipe.vae.decode(latents), sync)
    _perf("vae_decode", vae_s)

    failed = [f"{k}: {v:.3f}" for k, v in {"image": tm.total_s, "dit_forward": fwd_s, "mllm": mllm_s, "vae_decode": vae_s}.items()
              if v > EXPECTED[k] * SLACK]
    assert not failed, f"slower than the bars x{SLACK}: {failed}"


def _profile_only(pipe, mesh_device):
    """Build every window's inputs with a profiler drain after each step, then record the windows."""
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    def drain():
        sync()
        ttnn.ReadDeviceProfiler(mesh_device)

    drain()
    dit = pipe.dit
    ids = pipe.tokenize(PROMPT)
    out = pipe.mllm.encode(ids)
    drain()
    q = out.query_states
    q = ttnn.reshape(q, [1, q.shape[-2], q.shape[-1]])
    cond = pipe.connector.forward(q)
    drain()
    from models.tt_dit.utils import tensor as tensor_utils

    cap_feats = tensor_utils.to_torch(cond).float().reshape(1, -1, cond.shape[-1])
    cap_feats_2 = tensor_utils.to_torch(out.directvlm).float().reshape(1, out.text_len, -1)
    latent_h, latent_w = pipe.latent_size(WIDTH, HEIGHT)
    geometry = dit.prepare_geometry(latent_h=latent_h, latent_w=latent_w, text_len=cap_feats_2.shape[1])
    caption = dit.prepare_caption(cap_feats, cap_feats_2, geometry)
    drain()
    latents = pipe.initial_latents(latent_h, latent_w, dit.in_channels, SEED)
    x = dit.upload_latents(latents.to(torch.bfloat16))
    t_freq = dit.upload_timestep(torch.tensor([0.5]))
    drain()
    _profile_windows(pipe, mesh_device, ids, q, cap_feats, cap_feats_2, geometry, caption, x, t_freq, latents, drain)


def _profile_windows(pipe, mesh_device, ids, q, cap_feats, cap_feats_2, geometry, caption, x, t_freq, latents, drain):
    from tracy import signpost

    dit = pipe.dit
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    def window(name, fn):
        drain()
        fn()  # warm (program cache)
        sync()
        ttnn.ReadDeviceProfiler(mesh_device)
        signpost(f"{name}_start")
        out = fn()
        sync()
        signpost(f"{name}_stop")
        ttnn.ReadDeviceProfiler(mesh_device)
        logger.info(f"profiled window {name}")
        return out

    adaln = dit.time_embed(t_freq)
    h0 = dit.embed_image(x)
    h = dit.run_noise_refiner(h0, adaln, geometry)
    u0 = dit.unify(h, caption)
    sync()

    def prologue():
        a = dit.time_embed(t_freq)
        return dit.unify(dit.embed_image(x), caption), a

    window("dit_prologue", prologue)
    window("dit_noise_refiner_block", lambda: dit.noise_refiner[0](h0, cos=geometry["image_rope"][0],
                                                                   sin=geometry["image_rope"][1], adaln_input=adaln,
                                                                   logical_n=geometry["image_len"]))
    window("dit_main_layer", lambda: dit.run_layers(u0, adaln, geometry, caption, 0, 1))
    window("dit_epilogue", lambda: dit.epilogue(u0, adaln))
    window("dit_context_refiner", lambda: dit.prepare_caption(cap_feats, cap_feats_2, geometry))
    window("connector", lambda: pipe.connector.forward(q))

    mllm = pipe.mllm
    inputs = mllm.prepare_inputs(ids)
    tables = mllm.device_tables(inputs)
    hx = mllm.hidden_to_device(inputs.inputs_embeds)
    window("mllm_layer0_dense", lambda: mllm.forward_layers(hx, inputs, layers=[0], tables=tables))
    window("mllm_layer1_moe", lambda: mllm.forward_layers(hx, inputs, layers=[1], tables=tables))
    window("vae_decode", lambda: pipe.vae.decode(latents))
