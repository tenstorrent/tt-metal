# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design low-precision sweep (stage 4): DiT precision variants against the lossless output, in one
device session (the MLLM, connector and VAE load once; the DiT is rebuilt per variant).

MING_LOWP_VARIANTS="name:spec;name:spec;..." with `spec` a `MingPrecision.parse` string (a preset name or overrides
such as "mm=HiFi2,w=bf8"). The lossless reference is the "lossless" variant when it is in the list (run it first),
else the images and final latents in MING_LOSSLESS_REF (p<i>_device.png, p<i>_device_latents.pt, as the pipeline
test writes them).

Per variant, at the production configuration (2048x2048, 12 steps, guidance 1.0, seed 0, the default traced
bucketed loop), on both spec prompts:
- `PERF|<name>|image|..` warm image time (prompt 0, its second run) with encode / steps / decode, and
  `PERF|<name>|dit_forward|..` one DiT forward (median, device-synchronised, as test_performance_ming_image);
- `QUALITY|<name>|p<i>|clip=..|clip_lossless=..|dclip=..|latent_pcc=..|latent_rrmse=..|psnr_db=..`: CLIP score
  (ViT-B/32) of the image and of the lossless one, final latents vs the lossless ones, image PSNR vs the lossless one;
- the images go to MING_OUT/<name>_p<i>.png (and latents .pt).
The test fails only on an error; the acceptance bars are applied by the reader (CLIP within 1 point, no artifacts).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.ming_image.pipeline_ming_image import MingImagePipeline
from models.tt_dit.tests.models.ming_image.test_pipeline_ming_image import PROMPTS, _metrics, _psnr
from models.tt_dit.utils.test import line_params_req_exact_devices

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
MING_OUT = Path(os.environ.get("MING_OUT", "ming_image_out"))
MING_LOSSLESS_REF = os.environ.get("MING_LOSSLESS_REF")
REPEATS = int(os.environ.get("MING_PERF_REPEATS", "3"))
# MING_PROFILE=1 (under `python -m tracy -p -r -v -m pytest ...`): no images; per variant one signposted window
# `lowp_<name>_start/_stop` of one DiT main layer (layers.0, production shapes), drained before and after
PROFILE = os.environ.get("MING_PROFILE", "0") == "1"


def _profile_layer(pipe: MingImagePipeline, mesh_device: ttnn.MeshDevice, name: str) -> None:
    from tracy import signpost

    def drain():
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)

    dit = pipe.dit
    drain()
    cap_feats, cap_feats_2 = pipe.encode_prompt(PROMPTS[0])
    drain()
    lh, lw = pipe.latent_size(2048, 2048)
    geometry = dit.prepare_geometry(latent_h=lh, latent_w=lw, text_len=cap_feats_2.shape[1], caption_bucket=pipe.CAPTION_BUCKET)
    caption = dit.prepare_caption(cap_feats, cap_feats_2, geometry)
    drain()
    x = dit.upload_latents(pipe.initial_latents(lh, lw, dit.in_channels, 0).to(torch.bfloat16))
    adaln = dit.time_embed(dit.upload_timestep(torch.tensor([0.5])))
    u0 = dit.unify(dit.run_noise_refiner(dit.embed_image(x), adaln, geometry), caption)
    drain()
    dit.run_layers(u0, adaln, geometry, caption, 0, 1)  # warm
    drain()
    signpost(f"lowp_{name}_start")
    dit.run_layers(u0, adaln, geometry, caption, 0, 1)
    ttnn.synchronize_device(mesh_device)
    signpost(f"lowp_{name}_stop")
    drain()
    logger.info(f"profiled window lowp_{name}")

MESH = [pytest.param((4, 8), id="4x8sp4tp8")]
DEVICE_PARAMS = [{**line_params_req_exact_devices, "l1_small_size": 32768, "trace_region_size": 400_000_000}]
KW = dict(width=2048, height=2048, num_inference_steps=12, guidance_scale=1.0, seed=0)


def _variants() -> list[tuple[str, str, dict[str, str]]]:
    """name:spec[|ENV=VAL,ENV2=VAL]: the environment flags are set while the variant's DiT is built (the blocks read
    their experiment flags, e.g. MING_Q_CHUNK / MING_K_CHUNK, at construction)."""
    out = []
    for item in os.environ.get("MING_LOWP_VARIANTS", "lossless:lossless").split(";"):
        item = item.strip()
        if item:
            name, _, rest = item.partition(":")
            spec, _, flags = rest.partition("|")
            env = dict(kv.split("=", 1) for kv in flags.split(",") if kv)
            out.append((name, spec or name, env))
    return out


class _Env:
    def __init__(self, env: dict[str, str]) -> None:
        self.env, self.old = env, {}

    def __enter__(self):
        for k, v in self.env.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *exc):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.parametrize("mesh_device", MESH, indirect=True)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_ming_image_lowp(mesh_device: ttnn.MeshDevice) -> None:
    if not (MING_WEIGHTS / "transformer").exists():
        pytest.skip("MING_WEIGHTS not available")
    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    MING_OUT.mkdir(parents=True, exist_ok=True)
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731
    logger.info(f"TT_METAL_TDP_LIMIT_WATTS={os.environ.get('TT_METAL_TDP_LIMIT_WATTS')}")
    variants = _variants()
    t0 = time.time()
    with _Env(variants[0][2]):
        pipe = MingImagePipeline(mesh_device=mesh_device, weights_dir=MING_WEIGHTS, precision=variants[0][1])
    logger.info(f"PERF|load|{time.time() - t0:.1f}")
    if len(variants) > 1:
        # rebuilding the DiT under a captured prompt-encode trace corrupts the new DiT (job 269110: a lossless rebuild
        # gave garbage; untraced, rebuilds are bit-exact, job 269123): encode untraced in sweeps
        pipe.trace_encode = False
    clip = CLIPEncoder()

    ref: dict[int, tuple[torch.Tensor, Image.Image, float]] = {}
    if MING_LOSSLESS_REF and all(v[0] != "lossless" for v in variants):
        for i, prompt in enumerate(PROMPTS):
            img = Image.open(Path(MING_LOSSLESS_REF) / f"p{i}_device.png").convert("RGBA")
            lat = torch.load(Path(MING_LOSSLESS_REF) / f"p{i}_device_latents.pt").float()
            ref[i] = (lat, img, clip.get_clip_score(prompt, img).item() * 100.0)
            logger.info(f"QUALITY|lossless_ref|p{i}|clip={ref[i][2]:.2f}")

    for vi, (name, spec, env) in enumerate(variants):
        t_v = time.time()
        if vi > 0:
            with _Env(env):
                pipe.set_precision(spec)
        logger.info(f"VARIANT|{name}|{pipe.precision}|env={env}|built_s={time.time() - t_v:.1f}")
        if PROFILE:
            _profile_layer(pipe, mesh_device, name)
            continue
        for i, prompt in enumerate(PROMPTS):
            runs = 2 if i == 0 else 1  # prompt 0: compile + capture, then warm; prompt 1 reuses the bucket's trace
            for _ in range(runs):
                t = time.time()
                img = pipe(prompt, **KW)
                wall = time.time() - t
            tm = pipe.last_timings
            if i == 0:
                logger.info(
                    f"PERF|{name}|image|{wall:.4f}|encode={tm.encode_s:.4f}|caption={tm.caption_s:.4f}|"
                    f"steps={sum(tm.step_s):.4f}|step_median={np.median(tm.step_s):.4f}|decode={tm.decode_s:.4f}"
                )
            else:
                logger.info(f"PERF|{name}|image_p1|{wall:.4f}|steps={sum(tm.step_s):.4f}")
            img = img.convert("RGBA")
            img.save(MING_OUT / f"{name}_p{i}.png")
            lat = pipe.last_latents.float()
            torch.save(lat, MING_OUT / f"{name}_p{i}_latents.pt")
            score = clip.get_clip_score(prompt, img).item() * 100.0
            if name == "lossless" and i not in ref:
                ref[i] = (lat, img, score)
            if i in ref:
                rlat, rimg, rscore = ref[i]
                pcc, rrmse = _metrics(rlat, lat)
                psnr = _psnr(np.asarray(rimg)[..., :3], np.asarray(img)[..., :3])
                logger.info(
                    f"QUALITY|{name}|p{i}|clip={score:.2f}|clip_lossless={rscore:.2f}|dclip={score - rscore:+.2f}|"
                    f"latent_pcc={pcc:.6f}|latent_rrmse={rrmse * 100:.3f}%|psnr_db={psnr:.2f}|"
                    f"bitexact={torch.equal(rlat, lat)}"
                )
            else:
                logger.info(f"QUALITY|{name}|p{i}|clip={score:.2f}|no lossless reference")

        # one DiT forward alone (device-resident inputs), as test_performance_ming_image's dit_forward
        dit = pipe.dit
        cap_feats, cap_feats_2 = pipe.encode_prompt(PROMPTS[0])
        lh, lw = pipe.latent_size(2048, 2048)
        geometry = dit.prepare_geometry(
            latent_h=lh, latent_w=lw, text_len=cap_feats_2.shape[1], caption_bucket=pipe.CAPTION_BUCKET
        )
        caption = dit.prepare_caption(cap_feats, cap_feats_2, geometry)
        x = dit.upload_latents(pipe.initial_latents(lh, lw, dit.in_channels, 0).to(torch.bfloat16))
        t_freq = dit.upload_timestep(torch.tensor([0.5]))
        dit.forward(x, t_freq, caption, geometry)
        sync()
        times = []
        for _ in range(REPEATS):
            t = time.time()
            dit.forward(x, t_freq, caption, geometry)
            sync()
            times.append(time.time() - t)
        logger.info(f"PERF|{name}|dit_forward|{float(np.median(times)):.4f}")
        logger.info(f"VARIANT|{name}|done_s={time.time() - t_v:.1f}|elapsed_s={time.time() - t0:.1f}")
