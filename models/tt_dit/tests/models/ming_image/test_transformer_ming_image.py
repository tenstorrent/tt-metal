# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image DiT on a 4x8 Blackhole Galaxy (SP 4 x TP 8) with the real weights, against the CPU reference.

- test_dit_blocks: single blocks (noise refiner, context refiner, main layers) at 2048x2048, from the reference's
  own block inputs.
- test_dit_forward: the whole forward at 2048x2048 (scheduler steps 0 and 6), checked stage by stage, plus a
  determinism check and the warm forward time.
- test_dit_forward_512: the whole forward at 512x512 for both spec prompts.

The velocity is the output of 34 bf16 blocks; the bf16 CPU reference itself drifts from the same DiT run in fp32 by
up to ~5 %. So it is gated against the fp32 run: within the stage bars, or no further from it than FLOOR_MARGIN times
the bf16 reference's own distance. Reference tensors: MING_REFERENCE/{cpu, cpu-dit2048, cpu-dit-fp32}.
"""

from __future__ import annotations

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.ming_image.transformer_ming_image import (
    MingImageTransformer,
    MingImageTransformerBlock,
    load_ming_dit_state_dict,
)
from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.ming_image.common import (
    DEVICE_PARAMS,
    MESH_SHAPE,
    PCC_BAR,
    RRMSE_BAR,
    SP_AXIS,
    TP_AXIS,
    Checks,
    load,
    reference_dir,
    weights_dir,
)
from models.tt_dit.utils import tensor as tensor_utils
from models.tt_dit.utils.substate import substate

FLOOR_MARGIN = 1.1
NUM_LINKS = 2
SEQ = [None, SP_AXIS, TP_AXIS]
REPLICATED_SP = [None, None, TP_AXIS]

MESH_PARAMS = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8sp4tp8"]
)


def _setup(mesh_device, *, load_weights: bool = True) -> tuple[MingImageTransformer, dict, dict]:
    parallel = DiTParallelConfig(
        cfg_parallel=ParallelFactor(factor=1, mesh_axis=0),
        tensor_parallel=ParallelFactor(factor=mesh_device.shape[TP_AXIS], mesh_axis=TP_AXIS),
        sequence_parallel=ParallelFactor(factor=mesh_device.shape[SP_AXIS], mesh_axis=SP_AXIS),
    )
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    config, state = load_ming_dit_state_dict(weights_dir() / "transformer")
    model = MingImageTransformer.from_config(
        config, mesh_device=mesh_device, ccl_manager=ccl, parallel_config=parallel
    )
    if load_weights:
        model.load_torch_state_dict(dict(state))
    return model, config, state


def _timed(mesh_device, fn, repeats: int = 1):
    ttnn.synchronize_device(mesh_device)
    t = time.time()
    for _ in range(repeats):
        out = fn()
    ttnn.synchronize_device(mesh_device)
    return out, (time.time() - t) / repeats


def _check_velocity(checks: Checks, case: str, bf16_ref: torch.Tensor, fp32_ref: torch.Tensor, out: torch.Tensor):
    checks(f"{case} vs bf16 reference", bf16_ref, out, gate=False)
    floor_pcc, floor_rrmse = checks(f"{case} floor: bf16 reference vs fp32", fp32_ref, bf16_ref, gate=False)
    checks(
        f"{case} vs fp32",
        fp32_ref,
        out,
        pcc=min(PCC_BAR, 1 - FLOOR_MARGIN * (1 - floor_pcc)),
        rrmse=max(RRMSE_BAR, FLOOR_MARGIN * floor_rrmse),
    )


# (block in the checkpoint, kind, reference input, reference output)
BLOCKS = [
    ("noise_refiner.0", "noise", "p0_s0_noise_refiner_in", "p0_s0_noise_refiner0_out"),
    ("noise_refiner.1", "noise", "p0_s0_noise_refiner0_out", "p0_s0_noise_refiner1_out"),
    ("context_refiner.0", "context", "p0_context_refiner_in", "p0_context_refiner0_out"),
    ("context_refiner.1", "context", "p0_context_refiner0_out", "p0_context_refiner1_out"),
    ("layers.0", "main", "p0_s0_unified_in", "p0_s0_layer00_out"),
    ("layers.1", "main", "p0_s0_layer00_out", "p0_s0_layer01_out"),
    ("layers.29", "main", "p0_s0_layer28_out", "p0_s0_layer29_out"),
]


@MESH_PARAMS
def test_dit_blocks(mesh_device) -> None:
    ref_cpu, ref = reference_dir("cpu"), reference_dir("cpu-dit2048")
    checks = Checks("dit_blocks_2048")
    model, config, state = _setup(mesh_device, load_weights=False)  # geometry and host helpers only

    geo = model.prepare_geometry(latent_h=256, latent_w=256, text_len=load(ref_cpu, "p0_directvlm_out").shape[1])
    image_len, cap_len, uni = geo["image_len"], geo["caption_len"], geo["unified_padded"]

    img_ids, cap_ids = model.position_ids(geo["caption_padded"], 128, 128)
    for name, ids in (("p0_s0_noise_refiner_freqs", img_ids), ("p0_context_refiner_freqs", cap_ids)):
        freqs = load(ref, name)[0]  # view_as_real [n, 64, 2]
        cos, sin = model.rope(ids)
        checks(f"rope cos {name}", freqs[..., 0].repeat_interleave(2, -1), cos, pcc=0.999999, rrmse=1e-5)
        checks(f"rope sin {name}", freqs[..., 1].repeat_interleave(2, -1), sin, pcc=0.999999, rrmse=1e-5)

    adaln = tensor_utils.from_torch(load(ref, "p0_s0_t_emb").float().reshape(1, 1, -1), device=mesh_device)
    for name, kind, src, dst in BLOCKS:
        x_ref, y_ref = load(ref, src).float(), load(ref, dst).float()
        blk = MingImageTransformerBlock(
            dim=config["dim"],
            num_heads=config["n_heads"],
            ffn_dim=int(config["dim"] / 3 * 8),
            norm_eps=config["norm_eps"],
            modulation=kind != "context",
            ring=kind != "context",
            mesh_device=mesh_device,
            ccl_manager=model.ccl_manager,
            parallel_config=model.parallel_config,
            padding_config=model.layers[0].padding_config,
        )
        blk.load_torch_state_dict(substate(state, name))
        if kind == "noise":
            x = tensor_utils.from_torch(x_ref, device=mesh_device, mesh_axes=SEQ)
            cos, sin = geo["image_rope"]
            call = lambda: blk(x, cos=cos, sin=sin, adaln_input=adaln, logical_n=image_len)  # noqa: E731
            valid = image_len
        elif kind == "context":
            x = tensor_utils.from_torch(x_ref, device=mesh_device, mesh_axes=REPLICATED_SP)
            cos, sin = geo["caption_rope"]
            call = lambda: blk(x, cos=cos, sin=sin, attn_bias=geo["caption_bias"])  # noqa: E731
            valid = cap_len
        else:
            xp = torch.nn.functional.pad(x_ref, (0, 0, 0, uni - x_ref.shape[1]))[:, :uni]
            x = tensor_utils.from_torch(xp, device=mesh_device, mesh_axes=SEQ)
            cos, sin = geo["unified_rope"]
            call = lambda: blk(x, cos=cos, sin=sin, adaln_input=adaln, logical_n=image_len + cap_len)  # noqa: E731
            valid = image_len + cap_len
        call()
        out, t_warm = _timed(mesh_device, call)
        y = tensor_utils.to_torch(out, mesh_axes=REPLICATED_SP if kind == "context" else SEQ).float()
        checks(name, y_ref[:, :valid], y[:, :valid])
        logger.info(f"{name}: warm {t_warm * 1000:.1f} ms")
        blk.deallocate_weights()
    checks.finish()


def _forward_checked(checks, model, *, latents, timestep, cond, cond2, geo, ref, prefix, layer_refs) -> torch.Tensor:
    """The forward in stages, each checked against the reference tensors that exist; returns the velocity."""
    image_len, cap_len = geo["image_len"], geo["caption_len"]
    rows = image_len + cap_len

    caption = model.prepare_caption(cond, cond2, geo)
    if f"{prefix}context_refiner1_out" in ref:
        c = tensor_utils.to_torch(caption.unified_rows, mesh_axes=REPLICATED_SP).float()
        checks("context refiner", ref[f"{prefix}context_refiner1_out"][:, :cap_len], c[:, :cap_len])
    t_freq = model.upload_timestep(timestep)
    adaln = model.time_embed(t_freq)
    checks("t_emb", ref[f"{prefix}t_emb"].reshape(1, -1), tensor_utils.to_torch(adaln).float().reshape(1, -1))
    x = model.embed_image(model.upload_latents(latents))
    if f"{prefix}noise_refiner_in" in ref:
        checks("x_embedder", ref[f"{prefix}noise_refiner_in"], tensor_utils.to_torch(x, mesh_axes=SEQ).float())
    x = model.run_noise_refiner(x, adaln, geo)
    if f"{prefix}noise_refiner1_out" in ref:
        checks("noise refiner", ref[f"{prefix}noise_refiner1_out"], tensor_utils.to_torch(x, mesh_axes=SEQ).float())
    u = model.unify(x, caption)
    if f"{prefix}unified_in" in ref:
        uu = tensor_utils.to_torch(u, mesh_axes=SEQ).float()
        checks("unified input", ref[f"{prefix}unified_in"][:, :rows], uu[:, :rows])
    done = 0
    for i, y_ref in layer_refs:  # error growth over depth: reported
        u = model.run_layers(u, adaln, geo, caption, start=done, end=i + 1)
        done = i + 1
        uu = tensor_utils.to_torch(u, mesh_axes=SEQ).float()
        checks(f"layer {i}", y_ref[:, :rows], uu[:, :rows], gate=False)
    u = model.run_layers(u, adaln, geo, caption, start=done)
    out = model.epilogue(u, adaln)
    return model.download_velocity(out, geo, latents.shape[-2], latents.shape[-1])


@MESH_PARAMS
def test_dit_forward(mesh_device) -> None:
    ref_cpu, ref_dir, ref_fp32 = reference_dir("cpu"), reference_dir("cpu-dit2048"), reference_dir("cpu-dit-fp32")
    checks = Checks("dit_forward_2048")
    model, _, _ = _setup(mesh_device)

    cond = load(ref_cpu, "p0_cond_learnable").float()
    cond2 = load(ref_cpu, "p0_directvlm_out").float()
    latents = load(ref_dir, "p0_latents").float()
    geo = model.prepare_geometry(latent_h=256, latent_w=256, text_len=cond2.shape[1])

    for step in (0, 6):
        p = f"p0_s{step}_"
        names = [f"{p}t_emb", f"{p}model_out"]
        if step == 0:
            names += [f"{p}noise_refiner_in", f"{p}noise_refiner1_out", f"{p}unified_in", "p0_context_refiner1_out"]
        ref = {n.replace("p0_context", f"{p}context"): load(ref_dir, n).float() for n in names}
        layer_refs = [(i, load(ref_dir, f"{p}layer{i:02d}_out").float()) for i in ((0, 14, 29) if step == 0 else (29,))]
        checks.test = f"dit_forward_2048_step{step}"
        vel = _forward_checked(
            checks, model, latents=latents, timestep=load(ref_dir, f"{p}timestep"), cond=cond, cond2=cond2, geo=geo,
            ref=ref, prefix=p, layer_refs=layer_refs,
        )  # fmt: skip
        _check_velocity(checks, "velocity", ref[f"{p}model_out"], load(ref_fp32, f"{p}model_out_fp32").float(), vel)

    checks.test = "dit_forward_2048"
    caption = model.prepare_caption(cond, cond2, geo)
    x = model.upload_latents(latents)
    t_freq = model.upload_timestep(load(ref_dir, "p0_s0_timestep"))
    first, _ = _timed(mesh_device, lambda: model(x, t_freq, caption, geo))
    first = model.download_velocity(first, geo, 256, 256)
    warm, t_warm = _timed(mesh_device, lambda: model(x, t_freq, caption, geo), repeats=2)
    warm = model.download_velocity(warm, geo, 256, 256)
    # repeated forwards on the same inputs are bit-identical (a race in a fused collective would show here)
    max_diff = (first - warm).abs().max().item()
    checks.expect("determinism", max_diff == 0.0, f"max abs diff {max_diff:.3e}")
    logger.info(f"DiT forward 2048x2048: warm {t_warm:.3f} s")
    checks.finish()


@MESH_PARAMS
def test_dit_forward_512(mesh_device) -> None:
    ref_cpu, ref_fp32 = reference_dir("cpu"), reference_dir("cpu-dit-fp32")
    checks = Checks("dit_forward_512")
    model, _, _ = _setup(mesh_device)

    for pi in (0, 1):
        p = f"p{pi}_dit512_"
        cond = load(ref_cpu, f"p{pi}_cond_learnable").float()
        cond2 = load(ref_cpu, f"p{pi}_directvlm_out").float()
        geo = model.prepare_geometry(latent_h=64, latent_w=64, text_len=cond2.shape[1])
        names = ["t_emb", "noise_refiner_in", "noise_refiner1_out", "context_refiner1_out", "unified_in", "model_out"]
        ref = {f"{p}{n}": load(ref_cpu, f"{p}{n}").float() for n in names}
        layers = load(ref_cpu, f"{p}layers_out").float()  # [30, rows, 3840]
        checks.test = f"dit_forward_512_p{pi}"
        vel = _forward_checked(
            checks, model, latents=load(ref_cpu, f"{p}latents").float(), timestep=load(ref_cpu, f"{p}timestep"),
            cond=cond, cond2=cond2, geo=geo, ref=ref, prefix=p,
            layer_refs=[(i, layers[i : i + 1]) for i in (0, 9, 19, 29)],
        )  # fmt: skip
        _check_velocity(checks, "velocity", ref[f"{p}model_out"], load(ref_fp32, f"{p}model_out_fp32").float(), vel)
    checks.finish()
