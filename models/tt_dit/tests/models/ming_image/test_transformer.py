# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image DiT module tests on one Blackhole Galaxy (4x8: SP 4 on axis 0, TP 8 on axis 1), real weights, vs the
CPU reference (bf16, the public reference code):

- test_dit_blocks: single blocks at 2048x2048 (16384 image tokens + caption) — noise refiner, context refiner, main
  layers — from the reference's own block inputs; matmuls at HiFi2 and HiFi4 (MING_DIT_MATMUL, default hifi4, is gated).
- test_dit_forward: the whole DiT forward at 2048x2048 (step 0 and step 6), checked stage by stage and at the
  velocity output, with the warm device time of one forward. The velocity is gated against the same DiT run in fp32
  (MING_REF_FP32) with the bf16 reference's own distance from it as the floor; fp32 and bf16 residual variants, only
  the default (fp32) gated.
- test_dit_forward_512: the whole forward at 512x512 for both spec prompts (caption lengths 324 and 319), checked
  after every main layer (error growth) and at the output.

Reference tensors: MING_REF_DIT (2048, `reference/ming_dit_reference.py`) and MING_REF (512 and caption features,
`reference/ming_cpu_reference.py`). Weights: MING_WEIGHTS.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.ming_image.transformer_ming_image import (
    MingImageTransformer,
    MingImageTransformerBlock,
    MingPrecision,
    dit_topology,
    load_ming_dit_state_dict,
)
from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor as tensor_utils
from models.tt_dit.utils.substate import substate
from models.tt_dit.utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

MING_WEIGHTS = Path(os.environ.get("MING_WEIGHTS", "Ming-Image-0.2-Design"))
_REFERENCE = MING_WEIGHTS.parent.parent / "reference"  # <root>/weights/<checkpoint> -> <root>/reference
MING_REF = Path(os.environ.get("MING_REF", _REFERENCE / "cpu"))
MING_REF_DIT = Path(os.environ.get("MING_REF_DIT", _REFERENCE / "cpu-dit2048"))
# the same forwards with the DiT in fp32 (reference/ming_dit_fp32_reference.py): the bf16 floor
MING_REF_FP32 = Path(os.environ.get("MING_REF_FP32", _REFERENCE / "cpu-dit-fp32"))
FLOOR_MARGIN = 1.1

PCC_BAR = 0.9999
RRMSE_BAR = 0.01
MESH = [pytest.param((4, 8), 0, 1, id="4x8sp4tp8")]
# The 1D ring fabric (the DiT CCLs then run as rings, `dit_topology`); MING_FABRIC=line for the line fabric
FABRIC = line_params_req_exact_devices if os.environ.get("MING_FABRIC", "ring") == "line" else ring_params_req_exact_devices
DEVICE_PARAMS = [{**FABRIC, "l1_small_size": 32768}]
NUM_LINKS = 2
FIDELITY = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
MATMUL = os.environ.get("MING_DIT_MATMUL", "hifi4")  # MingPrecision default


# ----------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    a = ref.detach().flatten().to(torch.float64)
    b = out.detach().flatten().to(torch.float64)
    if not torch.isfinite(b).all():
        return float("nan"), float("nan")
    a0, b0 = a - a.mean(), b - b.mean()
    return (a0 @ b0 / (a0.norm() * b0.norm())).item(), ((a - b).pow(2).mean().sqrt() / a.std()).item()


class _Results:
    def __init__(self, test: str) -> None:
        self.test = test
        self.failed: list[str] = []

    def check(self, case, ref, out, *, pcc=PCC_BAR, rrmse=RRMSE_BAR, gate=True) -> tuple[float, float]:
        p, r = _metrics(ref, out)
        ok = p >= pcc and r <= rrmse
        tag = ("PASS" if ok else "FAIL") if gate else "INFO"
        logger.info(
            f"RESULT|{self.test}|{case}|shape={list(ref.shape)}|pcc={p:.6f}|rrmse={r * 100:.3f}%|"
            f"bars=pcc>={pcc},rrmse<={rrmse * 100:.1f}%|{tag}"
        )
        if gate and not ok:
            self.failed.append(f"{case}: pcc={p:.6f} rrmse={r * 100:.3f}%")
        return p, r

    def value(self, case: str, what: str) -> None:
        logger.info(f"RESULT|{self.test}|{case}|{what}|INFO")

    def finish(self) -> None:
        assert not self.failed, f"{self.test}: " + "; ".join(self.failed)


def _check_velocity(
    res: _Results, bf16_ref: torch.Tensor, fp32_name: str, out: torch.Tensor, *, gate: bool = True
) -> None:
    """Velocity output. The bf16 CPU reference drifts from its own fp32 run over the 34 blocks by up to ~5%, so
    when the fp32 run exists the gate is: device vs fp32 within the stage bars, or no worse than FLOOR_MARGIN x the
    bf16 reference's own distance from fp32 (the floor). Without it, the stage bars vs the bf16 reference.
    `gate=False` reports only (non-default precision variants)."""
    f = MING_REF_FP32 / f"{fp32_name}.pt"
    if not f.exists():
        res.check("model_out_vs_bf16_ref", bf16_ref, out, gate=gate)
        return
    fp32 = _load(MING_REF_FP32, fp32_name).float()
    res.check("model_out_vs_bf16_ref", bf16_ref, out, gate=False)
    floor_pcc, floor_rr = res.check("FLOOR_bf16_ref_vs_fp32_ref", fp32, bf16_ref, gate=False)
    pcc_bar = min(PCC_BAR, 1 - FLOOR_MARGIN * (1 - floor_pcc))
    rr_bar = max(RRMSE_BAR, FLOOR_MARGIN * floor_rr)
    res.check("model_out_vs_fp32_ref", fp32, out, pcc=pcc_bar, rrmse=rr_bar, gate=gate)


def _load(folder: Path, name: str) -> torch.Tensor:
    return torch.load(folder / f"{name}.pt", weights_only=True)


def _parallel(mesh_device, sp_axis: int, tp_axis: int) -> DiTParallelConfig:
    shape = tuple(mesh_device.shape)
    return DiTParallelConfig(
        cfg_parallel=ParallelFactor(factor=1, mesh_axis=0),
        tensor_parallel=ParallelFactor(factor=shape[tp_axis], mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=shape[sp_axis], mesh_axis=sp_axis),
    )


_STATE = None


def _state() -> tuple[dict, dict[str, torch.Tensor]]:
    global _STATE
    if _STATE is None:
        if not (MING_WEIGHTS / "transformer").exists():
            pytest.skip("MING_WEIGHTS not available")
        t = time.time()
        _STATE = load_ming_dit_state_dict(MING_WEIGHTS / "transformer")
        logger.info(f"read DiT state dict ({len(_STATE[1])} tensors) in {time.time() - t:.1f}s")
    return _STATE


def _sync_time(mesh_device, fn, repeats: int = 1) -> tuple[object, float]:
    ttnn.synchronize_device(mesh_device)
    t = time.time()
    for _ in range(repeats):
        out = fn()
    ttnn.synchronize_device(mesh_device)
    return out, (time.time() - t) / repeats


def _model(mesh_device, ccl, parallel, precision, *, load: bool = True) -> MingImageTransformer:
    config, state = _state()
    model = MingImageTransformer.from_config(
        config, mesh_device=mesh_device, ccl_manager=ccl, parallel_config=parallel, precision=precision
    )
    if load:
        t = time.time()
        model.load_torch_state_dict(dict(state))
        logger.info(f"loaded DiT weights to the mesh in {time.time() - t:.1f}s")
    return model


def _rope_reference_check(res: _Results, model: MingImageTransformer, freqs: torch.Tensor, ids_rows: torch.Tensor):
    """Host RoPE tables vs the reference's complex freqs (view_as_real [n, 64, 2]) at the same positions."""
    cos, sin = model.rope(ids_rows)
    res.check("rope_cos_vs_reference", freqs[..., 0].repeat_interleave(2, -1), cos, pcc=0.999999, rrmse=1e-5)
    res.check("rope_sin_vs_reference", freqs[..., 1].repeat_interleave(2, -1), sin, pcc=0.999999, rrmse=1e-5)


# ----------------------------------------------------------------------------------------------------------
# 1. single blocks at 2048x2048
# ----------------------------------------------------------------------------------------------------------

# (block name in the checkpoint, kind, reference input, reference output)
BLOCKS = [
    ("noise_refiner.0", "noise", "p0_s0_noise_refiner_in", "p0_s0_noise_refiner0_out"),
    ("noise_refiner.1", "noise", "p0_s0_noise_refiner0_out", "p0_s0_noise_refiner1_out"),
    ("context_refiner.0", "context", "p0_context_refiner_in", "p0_context_refiner0_out"),
    ("context_refiner.1", "context", "p0_context_refiner0_out", "p0_context_refiner1_out"),
    ("layers.0", "main", "p0_s0_unified_in", "p0_s0_layer00_out"),
    ("layers.1", "main", "p0_s0_layer00_out", "p0_s0_layer01_out"),
    ("layers.29", "main", "p0_s0_layer28_out", "p0_s0_layer29_out"),
]


@pytest.mark.parametrize(("mesh_device", "sp_axis", "tp_axis"), MESH, indirect=["mesh_device"])
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_dit_blocks(mesh_device, sp_axis, tp_axis) -> None:
    if not (MING_REF_DIT / "manifest.json").exists():
        pytest.skip(f"no 2048 DiT reference in {MING_REF_DIT}")
    res = _Results("dit_blocks_2048")
    parallel = _parallel(mesh_device, sp_axis, tp_axis)
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=dit_topology())
    model = _model(mesh_device, ccl, parallel, MingPrecision(), load=False)  # host helpers only
    config, state = _state()

    text_len = _load(MING_REF, "p0_directvlm_out").shape[1]
    geo = model.prepare_geometry(latent_h=256, latent_w=256, text_len=text_len)
    keys = ("image_len", "caption_len", "caption_padded", "unified_padded")
    image_len, cap_len, cap_pad, uni = (geo[k] for k in keys)
    res.value("geometry", f"image_len={image_len}|caption_len={cap_len}|caption_padded={cap_pad}|unified_padded={uni}")

    img_ids, cap_ids = model.position_ids(cap_pad, 128, 128)
    _rope_reference_check(res, model, _load(MING_REF_DIT, "p0_s0_noise_refiner_freqs")[0], img_ids)
    _rope_reference_check(res, model, _load(MING_REF_DIT, "p0_context_refiner_freqs")[0], cap_ids)

    adaln_ref = _load(MING_REF_DIT, "p0_s0_t_emb").float()  # [1, 256]
    adaln = tensor_utils.from_torch(adaln_ref.reshape(1, 1, -1), device=mesh_device)
    seq = [None, sp_axis, tp_axis]
    rep_sp = [None, None, tp_axis]

    for matmul in ("hifi2", "hifi4"):
        precision = MingPrecision(matmul=FIDELITY[matmul])
        for name, kind, src, dst in BLOCKS:
            x_ref = _load(MING_REF_DIT, src).float()  # [1, rows, 3840]
            y_ref = _load(MING_REF_DIT, dst).float()
            blk = MingImageTransformerBlock(
                dim=config["dim"],
                num_heads=config["n_heads"],
                ffn_dim=int(config["dim"] / 3 * 8),
                norm_eps=config["norm_eps"],
                modulation=kind != "context",
                ring=kind != "context",
                mesh_device=mesh_device,
                ccl_manager=ccl,
                parallel_config=parallel,
                padding_config=model.layers[0].padding_config,
                precision=precision,
            )
            blk.load_torch_state_dict(substate(state, name))
            if kind == "noise":
                x = tensor_utils.from_torch(x_ref, device=mesh_device, mesh_axes=seq)
                cos, sin = geo["image_rope"]
                call = lambda: blk(x, cos=cos, sin=sin, adaln_input=adaln, logical_n=image_len)  # noqa: E731
                valid = image_len
            elif kind == "context":
                x = tensor_utils.from_torch(x_ref, device=mesh_device, mesh_axes=rep_sp)
                cos, sin = geo["caption_rope"]
                call = lambda: blk(x, cos=cos, sin=sin, attn_bias=geo["caption_bias"])  # noqa: E731
                valid = cap_len
            else:
                xp = torch.nn.functional.pad(x_ref, (0, 0, 0, uni - x_ref.shape[1]))[:, :uni]
                x = tensor_utils.from_torch(xp, device=mesh_device, mesh_axes=seq)
                cos, sin = geo["unified_rope"]
                call = lambda: blk(x, cos=cos, sin=sin, adaln_input=adaln, logical_n=image_len + cap_len)  # noqa: E731
                valid = image_len + cap_len
            out, t_first = _sync_time(mesh_device, call)
            out, t_warm = _sync_time(mesh_device, call, repeats=2)
            y = tensor_utils.to_torch(out, mesh_axes=rep_sp if kind == "context" else seq).float()
            case = f"{name}_{matmul}"
            res.check(case, y_ref[:, :valid], y[:, :valid], gate=(matmul == MATMUL))
            if kind == "main":
                res.check(f"{case}_image_rows", y_ref[:, :image_len], y[:, :image_len], gate=False)
                res.check(f"{case}_caption_rows", y_ref[:, image_len:valid], y[:, image_len:valid], gate=False)
            res.value(case, f"device_time_ms={t_warm * 1000:.1f}|first_call_s={t_first:.1f}")
            blk.deallocate_weights()
    res.finish()


# ----------------------------------------------------------------------------------------------------------
# 2. whole forward at 2048x2048
# ----------------------------------------------------------------------------------------------------------


def _forward_checked(res, model, mesh_device, *, latents, timestep, cond, cond2, geo, ref, prefix, layer_refs):
    """Run the forward in stages, checking each against the reference tensors that exist."""
    sp_axis, tp_axis = model.sp_axis, model.tp_axis
    seq = [None, sp_axis, tp_axis]
    image_len, cap_len = geo["image_len"], geo["caption_len"]

    caption = model.prepare_caption(cond, cond2, geo)
    if f"{prefix}context_refiner1_out" in ref:
        c = tensor_utils.to_torch(caption.unified_rows, mesh_axes=[None, None, tp_axis]).float()
        res.check("context_refiner_out", ref[f"{prefix}context_refiner1_out"][:, :cap_len], c[:, :cap_len])

    t_freq = model.upload_timestep(timestep)
    adaln = model.time_embed(t_freq)
    if f"{prefix}t_emb" in ref:
        a = tensor_utils.to_torch(adaln, mesh_axes=[None, None, None]).float().reshape(1, -1)
        res.check("t_emb", ref[f"{prefix}t_emb"], a)
    x = model.embed_image(model.upload_latents(latents))
    if f"{prefix}noise_refiner_in" in ref:
        res.check("x_embedder", ref[f"{prefix}noise_refiner_in"], tensor_utils.to_torch(x, mesh_axes=seq).float())
    x = model.run_noise_refiner(x, adaln, geo)
    if f"{prefix}noise_refiner1_out" in ref:
        x_host = tensor_utils.to_torch(x, mesh_axes=seq).float()
        res.check("noise_refiner_out", ref[f"{prefix}noise_refiner1_out"], x_host)
    u = model.unify(x, caption)
    if f"{prefix}unified_in" in ref:
        uu = tensor_utils.to_torch(u, mesh_axes=seq).float()
        res.check("unified_in", ref[f"{prefix}unified_in"][:, : image_len + cap_len], uu[:, : image_len + cap_len])
    done = 0
    for i, y_ref in layer_refs:
        u = model.run_layers(u, adaln, geo, caption, start=done, end=i + 1)
        done = i + 1
        uu = tensor_utils.to_torch(u, mesh_axes=seq).float()
        res.check(f"layer{i:02d}_out", y_ref[:, : image_len + cap_len], uu[:, : image_len + cap_len], gate=False)
    u = model.run_layers(u, adaln, geo, caption, start=done)
    out = model.epilogue(u, adaln)
    if f"{prefix}final_out" in ref:
        f = tensor_utils.to_torch(out, mesh_axes=[None, sp_axis, None]).float()
        res.check("final_out_image_rows", ref[f"{prefix}final_out"][:, :image_len], f[:, :image_len], gate=False)
    return model.download_velocity(out, geo, latents.shape[-2], latents.shape[-1])


@pytest.mark.parametrize(("mesh_device", "sp_axis", "tp_axis"), MESH, indirect=["mesh_device"])
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("residual", ["fp32", "bf16"])  # fp32 = MingPrecision default, gated
def test_dit_forward(mesh_device, sp_axis, tp_axis, residual) -> None:
    if not (MING_REF_DIT / "manifest.json").exists():
        pytest.skip(f"no 2048 DiT reference in {MING_REF_DIT}")
    res = _Results(f"dit_forward_2048_{MATMUL}_res{residual}")
    parallel = _parallel(mesh_device, sp_axis, tp_axis)
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=dit_topology())
    model = _model(mesh_device, ccl, parallel, MingPrecision(matmul=FIDELITY[MATMUL], residual_fp32=residual == "fp32"))

    cond = _load(MING_REF, "p0_cond_learnable").float()
    cond2 = _load(MING_REF, "p0_directvlm_out").float()
    latents = _load(MING_REF_DIT, "p0_latents").float()
    geo = model.prepare_geometry(latent_h=256, latent_w=256, text_len=cond2.shape[1])

    for step in (0, 6):
        p = f"p0_s{step}_"
        names = [f"{p}t_emb", f"{p}final_out", f"{p}model_out", f"{p}layer29_out"]
        if step == 0:
            names += [f"{p}noise_refiner_in", f"{p}noise_refiner1_out", f"{p}unified_in", "p0_context_refiner1_out"]
            names += [f"{p}layer{i:02d}_out" for i in (0, 14)]
        ref = {n: _load(MING_REF_DIT, n).float() for n in names if (MING_REF_DIT / f"{n}.pt").exists()}
        ref = {k.replace("p0_context", f"{p}context"): v for k, v in ref.items()}
        layer_refs = [(i, ref[f"{p}layer{i:02d}_out"]) for i in (0, 14, 29) if f"{p}layer{i:02d}_out" in ref]
        timestep = _load(MING_REF_DIT, f"{p}timestep")
        res.test = f"dit_forward_2048_{MATMUL}_res{residual}_step{step}"
        vel = _forward_checked(
            res, model, mesh_device, latents=latents, timestep=timestep, cond=cond, cond2=cond2, geo=geo, ref=ref,
            prefix=p, layer_refs=layer_refs,
        )  # fmt: skip
        _check_velocity(res, ref[f"{p}model_out"], f"p0_s{step}_model_out_fp32", vel, gate=residual == "fp32")

    # warm device time of one forward (caption prepared once per image, outside the step)
    caption = model.prepare_caption(cond, cond2, geo)
    x_in = model.upload_latents(latents)
    t_freq = model.upload_timestep(_load(MING_REF_DIT, "p0_s0_timestep"))
    out_first, t_first = _sync_time(mesh_device, lambda: model(x_in, t_freq, caption, geo))
    out_first = model.download_velocity(out_first, geo, 256, 256)
    out_warm, t_warm = _sync_time(mesh_device, lambda: model(x_in, t_freq, caption, geo), repeats=2)
    out_warm = model.download_velocity(out_warm, geo, 256, 256)
    _, t_cap = _sync_time(mesh_device, lambda: model.prepare_caption(cond, cond2, geo))
    res.test = f"dit_forward_2048_{MATMUL}_res{residual}"
    # repeated forwards on identical inputs must be bit-identical (catches races in fused CCL ops)
    max_diff = (out_first - out_warm).abs().max().item()
    res.value("determinism", f"max_abs_diff_run1_vs_run3={max_diff:.3e}")
    if max_diff != 0.0:
        res.failed.append(f"forward not deterministic: max abs diff {max_diff:.3e}")
    res.value("timing", f"forward_warm_s={t_warm:.3f}|forward_first_s={t_first:.1f}|prepare_caption_s={t_cap:.3f}")
    res.finish()


# ----------------------------------------------------------------------------------------------------------
# 3. whole forward at 512x512, both prompts, every layer
# ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("mesh_device", "sp_axis", "tp_axis"), MESH, indirect=["mesh_device"])
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("residual", ["fp32", "bf16"])  # fp32 = MingPrecision default, gated
def test_dit_forward_512(mesh_device, sp_axis, tp_axis, residual) -> None:
    if not (MING_REF / "p0_dit512_model_out.pt").exists():
        pytest.skip(f"no 512 DiT reference in {MING_REF}")
    res = _Results(f"dit_forward_512_{MATMUL}_res{residual}")
    parallel = _parallel(mesh_device, sp_axis, tp_axis)
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=dit_topology())
    model = _model(mesh_device, ccl, parallel, MingPrecision(matmul=FIDELITY[MATMUL], residual_fp32=residual == "fp32"))

    for pi in (0, 1):
        p = f"p{pi}_dit512_"
        cond = _load(MING_REF, f"p{pi}_cond_learnable").float()
        cond2 = _load(MING_REF, f"p{pi}_directvlm_out").float()
        geo = model.prepare_geometry(latent_h=64, latent_w=64, text_len=cond2.shape[1])
        names = ["t_emb", "noise_refiner_in", "noise_refiner1_out", "context_refiner1_out", "unified_in", "final_out"]
        ref = {f"{p}{n}": _load(MING_REF, f"{p}{n}").float() for n in names}
        ref[f"{p}t_emb"] = ref[f"{p}t_emb"].reshape(1, -1)
        ref[f"{p}noise_refiner_in"] = ref[f"{p}noise_refiner_in"]
        layers = _load(MING_REF, f"{p}layers_out").float()  # [30, rows, 3840]
        layer_refs = [(i, layers[i : i + 1]) for i in range(layers.shape[0])]
        res.test = f"dit_forward_512_{MATMUL}_res{residual}_p{pi}"
        vel = _forward_checked(
            res, model, mesh_device, latents=_load(MING_REF, f"{p}latents").float(),
            timestep=_load(MING_REF, f"{p}timestep"), cond=cond, cond2=cond2, geo=geo, ref=ref, prefix=p,
            layer_refs=layer_refs,
        )  # fmt: skip
        bf16_ref = _load(MING_REF, f"{p}model_out").float()
        _check_velocity(res, bf16_ref, f"{p}model_out_fp32", vel, gate=residual == "fp32")
    res.finish()
