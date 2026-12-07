# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks that localize sample artifacts outside the DiT (no device):

- test_reference_decode: saved device latents (MAGI2_LATENTS_LIST, comma- or colon-separated latents.pt of test_pipeline_magi2)
  decoded with the reference TurboVAED (`turbo_vaed.get_turbo_vaed` + `TurboVAED.decode`, imported unmodified from
  $MAGI2_CODE, fp32 on CPU) and the reference's `decode_video` post-processing. Writes the frames next to the device's
  (MAGI2_OUTPUT/refdecode_<i>/) and logs PSNR against the device frames in the latents' directory, and per-channel
  latent statistics.
- test_scheduler_matches_reference: our flow_unipc_scheduler (diffusers UniPC) against the reference
  `sampler.FlowUniPCMultistepScheduler` (shift 7, 100 steps): timesteps, sigmas and a 100-step trajectory with a
  deterministic stand-in model.

Run: MAGI2_CODE=<magi2-code> MAGI2_CKPT=<ckpt> MAGI2_LATENTS_LIST=a.pt,b.pt pytest .../test_reference_decode_magi2.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.magi2.pipeline_magi2 import LATENT_MEAN, LATENT_STD, flow_unipc_scheduler, set_flow_timesteps
from models.tt_dit.tests.models.magi2.reference_shim_vae_magi2 import _code_dir, import_reference
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices


def _reference_turbo_vaed(ckpt: str):
    """get_turbo_vaed on CPU: TurboVAED.__init__ puts its latent mean / std on "cuda"; they are made on CPU instead."""
    turbo_vaed = import_reference("turbo_vaed")
    d = os.path.join(ckpt, "turbo_vae")
    original = torch.tensor

    def cpu_tensor(*a, **k):
        if k.get("device") == "cuda":
            k["device"] = "cpu"
        return original(*a, **k)

    torch.tensor = cpu_tensor
    try:
        vae = turbo_vaed.get_turbo_vaed(os.path.join(d, "TurboV3-Wan22-TinyShallow_7_7.json"),
                                        os.path.join(d, "checkpoint.ckpt"), device="cpu",
                                        weight_dtype=torch.float32)  # fmt: skip
    finally:
        torch.tensor = original
    return vae


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.timeout(900)
def test_reference_decode():
    paths = [p for p in os.environ.get("MAGI2_LATENTS_LIST", "").replace(":", ",").split(",") if p]
    ckpt = os.environ.get("MAGI2_CKPT")
    if not paths or not ckpt:
        pytest.skip("set MAGI2_LATENTS_LIST and MAGI2_CKPT")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    vae = _reference_turbo_vaed(ckpt)
    assert torch.allclose(vae.mean, torch.tensor(LATENT_MEAN)) and torch.allclose(vae.std, torch.tensor(LATENT_STD))
    out_root = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    results = {}
    for i, path in enumerate(paths):
        latent = torch.load(path)["video_latent"].float()
        per_ch = latent[0].flatten(1)
        logger.info(f"{path}: latent {tuple(latent.shape)}, mean {latent.mean():.3f} std {latent.std():.3f} "
                    f"absmax {latent.abs().max():.2f}; per-channel std min {per_ch.std(1).min():.3f} "
                    f"max {per_ch.std(1).max():.3f}, per-channel |mean| max {per_ch.mean(1).abs().max():.3f}")  # fmt: skip
        # inference_engine.decode_video: z = latent.squeeze(0).to(bf16) (unsqueezed back), turbo_vae.decode(z).float()
        z = latent.squeeze(0).to(torch.bfloat16).unsqueeze(0).float()
        with torch.no_grad():
            video = vae.decode(z).float()
        video = video[0].mul(0.5).add(0.5).clamp(0, 1)
        frames = video.permute(1, 2, 3, 0).mul(255).numpy().astype(np.uint8)
        out_dir = os.path.join(out_root, f"refdecode_{i}")
        os.makedirs(out_dir, exist_ok=True)
        psnrs, clip_frac_ref, clip_frac_dev = {}, [], []
        src_dir = os.path.dirname(path)
        for f in range(frames.shape[0]):
            Image.fromarray(frames[f]).save(os.path.join(out_dir, f"ref_frame_{f:03d}.png"))
            dev = os.path.join(src_dir, f"frame_{f:03d}.png")
            if os.path.exists(dev):
                d = np.asarray(Image.open(dev).convert("RGB"))
                psnrs[f] = round(_psnr(frames[f], d), 2)
                clip_frac_ref.append(float(((frames[f] == 0) | (frames[f] == 255)).mean()))
                clip_frac_dev.append(float(((d == 0) | (d == 255)).mean()))
        results[path] = {"frames": list(frames.shape), "psnr_ref_vs_device": psnrs,
                         "saturated_frac_ref": clip_frac_ref, "saturated_frac_device": clip_frac_dev,
                         "latent_std": float(latent.std()), "latent_absmax": float(latent.abs().max()),
                         "pre_clamp_range": [float(video.min()), float(video.max())]}  # fmt: skip
        logger.info(f"REFDECODE {path}: {json.dumps(results[path])}")
    with open(os.path.join(out_root, "refdecode.json"), "w") as f:
        json.dump(results, f, indent=1)


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "l1_small_size": 32768}, id="4x8")],
    indirect=True,
)
@pytest.mark.skipif(os.environ.get("MAGI2_TEXT_REAL") != "1", reason="set MAGI2_TEXT_REAL=1 (27B model on the host)")
@pytest.mark.timeout(900)
def test_text_encoder_real_weights(mesh_device):
    """The pipeline's prompt and negative-prompt features (device, Qwen3.5-27B hidden_states[-3]) against the
    reference `qwen35.Qwen35TextEncoder.encode` path run with HF on CPU in bf16 (real weights): PCC and relative RMSE."""
    from transformers import Qwen3_5TextModel

    from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
    from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import PROMPT

    ckpt = os.environ.get("MAGI2_CKPT")
    if not ckpt or os.environ.get("MAGI2_TEXT_REAL") != "1":
        pytest.skip("set MAGI2_CKPT and MAGI2_TEXT_REAL=1 (loads the 27B model on the host)")
    pipe = Magi2Pipeline(mesh_device, ckpt, text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    prompts = [PROMPT, NEGATIVE_PROMPT]
    dev = pipe.encode_prompts(prompts)
    tok = pipe._tokenizer()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = Qwen3_5TextModel.from_pretrained(pipe.text_encoder_dir, torch_dtype=torch.bfloat16).eval()
    out_root = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_root, exist_ok=True)
    results = {}
    for name, p, d in zip(("prompt", "negative"), prompts, dev):
        inputs = tok([p], return_tensors="pt", padding="longest", max_length=7000, truncation=True)
        with torch.inference_mode():
            hs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                       output_hidden_states=True, return_dict=True).hidden_states  # fmt: skip
        ref = hs[-3][0].float()
        d = d.float().reshape(ref.shape)
        pcc = float(torch.corrcoef(torch.stack([ref.flatten().double(), d.flatten().double()]))[0, 1])
        rel = float((ref - d).pow(2).mean().sqrt() / ref.std())
        per_tok = [round(float(torch.corrcoef(torch.stack([ref[i].double(), d[i].double()]))[0, 1]), 4)
                   for i in range(ref.shape[0])]  # fmt: skip
        results[name] = {"tokens": ref.shape[0], "pcc": pcc, "rel_rmse": rel, "ref_std": float(ref.std()),
                         "dev_std": float(d.std()), "ref_absmax": float(ref.abs().max()),
                         "dev_absmax": float(d.abs().max()), "per_token_pcc_min": min(per_tok),
                         "per_token_pcc_first8": per_tok[:8]}  # fmt: skip
        logger.info(f"TEXT {name}: {json.dumps(results[name])}")
        torch.save({"ref": ref, "dev": d}, os.path.join(out_root, f"text_{name}.pt"))
    with open(os.path.join(out_root, "text_encoder_real.json"), "w") as f:
        json.dump(results, f, indent=1)
    assert all(r["pcc"] > 0.99 for r in results.values())


def _reference_scheduler_class():
    """sampler.FlowUniPCMultistepScheduler: the scheduler section of the reference file (it needs only diffusers);
    the rest of sampler.py imports MAGI's distributed infrastructure."""
    with open(os.path.join(_code_dir(), "inference", "pipeline", "sampler.py")) as f:
        src = f.read()
    marker = "# -----------------------------------------------------------------------------\n# Flow UniPC scheduler"
    ns: dict = {"__name__": "magi2_reference_sampler"}
    exec(compile(src[src.index(marker) :], "sampler.py", "exec"), ns)
    return ns["FlowUniPCMultistepScheduler"]


def test_scheduler_matches_reference():
    ref = _reference_scheduler_class()()
    ref.set_timesteps(100, device="cpu", shift=7.0)  # inference_engine: FlowUniPCMultistepScheduler(), shift at set
    ours = flow_unipc_scheduler(7.0)
    set_flow_timesteps(ours, 100, 7.0)
    logger.info(f"timesteps ref {ref.timesteps[:4].tolist()}..{ref.timesteps[-3:].tolist()} "
                f"ours {ours.timesteps[:4].tolist()}..{ours.timesteps[-3:].tolist()}")  # fmt: skip
    assert torch.equal(ref.timesteps.long(), ours.timesteps.long())
    assert torch.allclose(ref.sigmas.float(), ours.sigmas.float(), atol=1e-6)

    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 48, 4, 8, 8, generator=gen)
    noise = torch.randn(x0.shape, generator=gen)

    def model(x, t):  # a deterministic stand-in velocity
        return noise - x0 + 0.1 * torch.sin(x * 3 + float(t) / 100)

    xr, xo = noise.clone(), noise.clone()
    for tr, to in zip(ref.timesteps, ours.timesteps):
        xr = ref.step(model(xr, tr), tr, xr, return_dict=False)[0]
        xo = ours.step(model(xo, to), to, xo, return_dict=False)[0]
    diff = float((xr - xo).abs().max())
    old = flow_unipc_scheduler(7.0)
    old.set_timesteps(100)  # diffusers' own flow schedule (before set_flow_timesteps)
    xd = noise.clone()
    for t in old.timesteps:
        xd = old.step(model(xd, t), t, xd, return_dict=False)[0]
    logger.info(f"SCHEDULER 100-step trajectory max |ref - ours| {diff:.3e}, final std {xr.std():.3f}; "
                f"diffusers schedule: max |ref - it| {float((xr - xd).abs().max()):.3e}")  # fmt: skip
    assert diff < 1e-4
