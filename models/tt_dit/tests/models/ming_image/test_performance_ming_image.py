# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design performance at the production configuration (2048x2048, 12 steps, guidance 1.0, seed 0) on
one Blackhole Galaxy (4x8: SP 4 on axis 0, TP 8 on axis 1). Run at the 160 W limit (TT_METAL_TDP_LIMIT_WATTS=160).

test_ming_image_performance:
- loads the pipeline, generates the prompt once (compile, stage 2 host loop) and then once warm per sampling-loop
  variant (host loop, device loop, traced device loop, traced with caption buckets; `PERF|image...` is the default
  variant MING_PERF_VARIANT, the others carry a `_<variant>` suffix), and compares every variant's final latents with
  the host loop's (`LATENTS|...` lines: bit-exact, max abs, PCC, relative RMSE);
- generates a second prompt (a new prompt length) for the first time, bucketed and not (`PERF|newlen_...`), and
  checks the traced runs against untraced ones after several captures; checks the device Euler step and bf16 cast
  against torch (`ARITH|...`);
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
from models.tt_dit.utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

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
# The 1D ring fabric (the DiT's CCLs then run as rings); MING_FABRIC=line for the line fabric.
# trace region: the traced prompt encode (MLLM + connector) and the traced DiT step share it
FABRIC = line_params_req_exact_devices if os.environ.get("MING_FABRIC", "ring") == "line" else ring_params_req_exact_devices
DEVICE_PARAMS = [{**FABRIC, "l1_small_size": 32768, "trace_region_size": 400_000_000}]

# Sampling-loop variants (MingImagePipeline.__call__ options); BUCKET is the pipeline's default. The DiT step trace
# is off unless MING_TRACE_STEP=1 (a replay overwrites buffers allocated after its capture: see the pipeline), so
# by default TRACED runs untraced and the traced comparisons are plain repeat-determinism checks.
_STEP_TRACED = os.environ.get("MING_TRACE_STEP", "0") == "1"
HOST = dict(loop="host", traced=False, caption_bucket=None)  # the stage 2 loop: the reference
DEVICE = dict(loop="device", traced=False, caption_bucket=None)
TRACED = dict(loop="device", traced=_STEP_TRACED, caption_bucket=None)
BUCKET = dict(loop="device", traced=_STEP_TRACED, caption_bucket=128)
BUCKET_UNTRACED = dict(loop="device", traced=False, caption_bucket=128)

# Generous regression bars (seconds, warm, 4x8 at 160 W); a bar catches a pathology, not a tuned number.
SLACK = 1.25
EXPECTED = {"image": 20.0, "dit_forward": 0.45, "mllm": 7.0, "vae_decode": 0.5}


def _perf(name: str, seconds: float) -> None:
    logger.info(f"PERF|{name}|{seconds:.4f}")


def _compare(name: str, ref: torch.Tensor, out: torch.Tensor) -> None:
    """LATENTS|<name>|bitexact=..|max_abs=..|pcc=..|rrmse=.. (final latents of two runs, same prompt and seed)."""
    a, b = ref.flatten().double(), out.flatten().double()
    a0, b0 = a - a.mean(), b - b.mean()
    pcc = (a0 @ b0 / (a0.norm() * b0.norm())).item()
    rrmse = ((a - b).pow(2).mean().sqrt() / a.std()).item()
    logger.info(
        f"LATENTS|{name}|bitexact={torch.equal(ref, out)}|max_abs={(a - b).abs().max().item():.3e}|"
        f"pcc={pcc:.7f}|rrmse={rrmse * 100:.4f}%"
    )


def _check_euler_arithmetic(pipe: MingImagePipeline, mesh_device: ttnn.MeshDevice) -> None:
    """The device loop's arithmetic vs torch on the same inputs: the fp32 -> bf16 cast of the latents and the fp32
    Euler step latents + dt * -v (v bf16)."""
    from models.tt_dit.utils import tensor as tensor_utils

    g = torch.Generator().manual_seed(1)
    lat = torch.randn(1, 16384, 64, generator=g) * 1.7
    v = (torch.randn(1, 16384, 64, generator=g) * 2.0).to(torch.bfloat16)
    _, sigmas = pipe.schedule.sigmas(STEPS)
    for i in (0, 5, STEPS - 2):
        dt = sigmas[i + 1] - sigmas[i]
        ref = lat + dt * -(v.float())
        d_lat = tensor_utils.from_torch(lat, device=mesh_device, dtype=ttnn.float32)
        d_v = tensor_utils.from_torch(v, device=mesh_device)
        out = ttnn.add(d_lat, ttnn.multiply(ttnn.typecast(d_v, ttnn.float32), -float(dt)))
        got = tensor_utils.to_torch(out).float()
        logger.info(
            f"ARITH|euler_step{i}|bitexact={torch.equal(ref, got)}|mismatches={(ref != got).sum().item()}|"
            f"max_abs={(ref - got).abs().max().item():.3e}"
        )
    cast = tensor_utils.to_torch(ttnn.typecast(tensor_utils.from_torch(lat, device=mesh_device, dtype=ttnn.float32),
                                               ttnn.bfloat16))
    ref = lat.to(torch.bfloat16)
    logger.info(f"ARITH|cast_fp32_bf16|bitexact={torch.equal(ref, cast)}|mismatches={(ref != cast).sum().item()}")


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
    pipe(PROMPT, **kwargs, **HOST)
    _perf("image_first", time.time() - t)
    first_latents = pipe.last_latents

    # Sampling-loop variants, each warm (run once before): the stage 2 host loop (the reference for the others),
    # the device-resident loop, and the traced device loop. Each variant's final latents are compared with the
    # host loop's (LATENTS lines). These sync the device after every step (per-step times); `default` is the
    # pipeline's default configuration (BUCKET, steps not synced one by one), reported as `PERF|image...`.
    variants = {"host": HOST, "device": DEVICE, "traced": TRACED, "bucket": BUCKET, "default": BUCKET}
    default = os.environ.get("MING_PERF_VARIANT", "default")
    latents_of, image = {}, None
    for name, opts in variants.items():
        pipe.sync_steps = name != "default"
        if name not in ("host", "default"):
            pipe(PROMPT, **kwargs, **opts)  # warm-up (compiles; captures the trace)
        t = time.time()
        img = pipe(PROMPT, **kwargs, **opts)
        wall = time.time() - t
        tm = pipe.last_timings
        latents_of[name] = pipe.last_latents
        suffix = "" if name == default else f"_{name}"
        _perf(f"image{suffix}", wall)
        _perf(f"image_encode{suffix}", tm.encode_s)
        _perf(f"image_caption{suffix}", tm.caption_s)
        _perf(f"image_steps{suffix}", sum(tm.step_s) if tm.steps_synced else tm.loop_s)
        _perf(f"image_loop{suffix}", tm.loop_s)
        _perf(f"image_forwards{suffix}", len(tm.step_s))
        _perf(f"image_step_median{suffix}", tm.step_median())
        _perf(f"image_decode{suffix}", tm.decode_s)
        _perf(f"image_vae{suffix}", tm.vae_s)
        img.save(MING_OUT / f"perf_p0_{name}.png")
        torch.save(pipe.last_latents, MING_OUT / f"perf_p0_{name}_latents.pt")
        if name == default:
            image, image_s = img, wall
    _compare("host_first_vs_host", first_latents, latents_of["host"])
    for name in ("device", "traced", "bucket", "default"):
        _compare(f"{name}_vs_host", latents_of["host"], latents_of[name])
    _compare("traced_vs_device", latents_of["device"], latents_of["traced"])
    pipe.sync_steps = True  # per-step times below

    # A new prompt length (the second prompt, never run before): its first image, which compiles (and captures)
    # for the new caption shapes. Bucketed first: the bucket's programs and trace already exist from the first
    # prompt (same bucket), so only the MLLM sees a new length.
    def first_image(name, **opts):
        t = time.time()
        pipe(PROMPT_2, **kwargs, **opts)
        tm = pipe.last_timings
        _perf(f"newlen_{name}_image", time.time() - t)
        _perf(f"newlen_{name}_encode", tm.encode_s)
        _perf(f"newlen_{name}_caption", tm.caption_s)
        _perf(f"newlen_{name}_steps", sum(tm.step_s))
        _perf(f"newlen_{name}_step1", tm.step_s[0])
        return pipe.last_latents

    lat2_bucket_traced = first_image("bucket", **BUCKET)
    pipe(PROMPT_2, **kwargs, **BUCKET_UNTRACED)
    _compare("p1_bucket_traced_vs_bucket_device", pipe.last_latents, lat2_bucket_traced)
    lat2_device = first_image("nobucket_device", **DEVICE)  # MLLM warm for this length by now
    _compare("p1_bucket_vs_nobucket_device", lat2_device, lat2_bucket_traced)
    pipe(PROMPT_2, **kwargs, **TRACED)
    _compare("p1_traced_vs_device", lat2_device, pipe.last_latents)
    # Trace safety across captures: the first prompt again on the traces captured before the second prompt's.
    pipe(PROMPT, **kwargs, **TRACED)
    _compare("p0_traced_after_p1_vs_device", latents_of["device"], pipe.last_latents)
    pipe(PROMPT, **kwargs, **BUCKET)
    _compare("p0_bucket_after_p1_vs_bucket", latents_of["bucket"], pipe.last_latents)
    _check_euler_arithmetic(pipe, mesh_device)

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

    # VAE decode traced (decode_device's Tracer; after this the decoder only runs traced) vs untraced
    ref_img = pipe.vae.decode(latents)
    pipe.vae.decode(latents, traced=True)  # capture
    vae_tr_s, img_tr = _timed(lambda: pipe.vae.decode(latents, traced=True), sync)
    _perf("vae_decode_traced", vae_tr_s)
    _compare("vae_traced_vs_untraced", ref_img, img_tr)

    failed = [f"{k}: {v:.3f}" for k, v in {"image": image_s, "dit_forward": fwd_s, "mllm": mllm_s, "vae_decode": vae_s}.items()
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
