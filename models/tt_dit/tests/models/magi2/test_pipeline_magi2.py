# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 end to end on a 4x8 Blackhole Galaxy: prompt -> Qwen3.5 text encoder -> preview DiT (UniPC, 100 steps, CFG)
-> TurboVAED video and Oobleck audio at 896x512 (the preview resolution; the refiner is not wired in yet).
Ball-park correctness: the mean CLIP score over 8 evenly spaced frames clears a floor, as in test_pipeline_wan.py.

The default test is 1 s of video (4 latent frames, ~7.2k tokens) so it fits in 15 minutes with model load; the 10 s
clip is opt-in (MAGI2_FULL=1). The DiT loads from a tensorbin cache (MAGI2_DIT_CACHE), built once by
test_build_dit_cache (about 14 min from the safetensors checkpoint).

Run: MAGI2_CKPT=<sand-ai/MAGI-2-preview dir> MAGI2_DIT_CACHE=<dir> [MAGI2_OUTPUT=<dir>] [MAGI2_LATENTS=<latents.pt>]
     pytest models/tt_dit/tests/models/magi2/test_pipeline_magi2.py -s
MAGI2_LATENTS skips the text encoder and the DiT and decodes saved latents (from an earlier run's latents.pt).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.magi2.transformer_magi2 import (
    MultiHeadMoELayer,
    PreviewSequencePair,
    Sections,
)
from models.tt_dit.pipelines.magi2.pipeline_magi2 import NEGATIVE_PROMPT, Magi2Pipeline
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

# The model is trained on long structured captions (the reference's prompt-enhancement format: global caption, reference
# bank, shot and audio timelines). A short plain prompt is outside that range and gives oversaturated, speckled frames
# (job 249135); the same model on a structured prompt gives clean frames (job 249419). So the test uses structured
# prompts (prompts/*_t2v.txt, written in that format). MAGI2_PROMPT_FILE picks another file, MAGI2_PROMPT a plain prompt.
PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")
if os.environ.get("MAGI2_PROMPT"):
    PROMPT = os.environ["MAGI2_PROMPT"]
else:
    with open(os.environ.get("MAGI2_PROMPT_FILE", os.path.join(PROMPT_DIR, "fox_t2v.txt"))) as _f:
        PROMPT = _f.read().strip()
# CLIP reads 77 tokens: score against the structured prompt's core caption.
_core = [line.split(":", 1)[1] for line in PROMPT.splitlines() if line.startswith("core_caption:")]
CLIP_TEXT = _core[0].strip() if _core else PROMPT
# Floor for the mean CLIP score (x100). The reference's own score on this prompt is not measured yet (that needs
# MAGI-2 on GPU, stage 3); 30 is the Wan2.2 text-to-video floor (typical 37), low enough to only catch a broken
# pipeline (noise, blank, static or unrelated frames).
CLIP_FLOOR = 30.0
WIDTH, HEIGHT = 896, 512
SEED = int(os.environ.get("MAGI2_SEED", 42))  # other seeds measure the CLIP score's spread over samples
TEST_SECONDS, FULL_SECONDS = 1.0, 10.0
TEXT_TOKENS = (18, 429)  # PROMPT and NEGATIVE_PROMPT token counts (job 246747)

MESH = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    # MAGI2_L1_SMALL=0 for the full-size refiner (stage 1b: its 1024-token K pieces fit L1 only without l1_small)
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices,
                           "l1_small_size": int(os.environ.get("MAGI2_L1_SMALL", 32768)),
                           "trace_region_size": int(os.environ.get("MAGI2_TRACE_REGION", 640_000_000))}, id="4x8")],  # fmt: skip
    indirect=True,
)


# The full-size refiner tests: no l1_small reservation (stage 1b: sparse_ring_sdpa's K pieces at 65,536 rows per device
# fit L1 only without it), so they share a pytest session with the 32 KB tests (the VAE) without MAGI2_L1_SMALL.
MESH_R = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "l1_small_size": 0,
                           "trace_region_size": int(os.environ.get("MAGI2_TRACE_REGION", 640_000_000))}, id="4x8")],  # fmt: skip
    indirect=True,
)


def _ckpt() -> str:
    ckpt = os.environ.get("MAGI2_CKPT")
    if not ckpt:
        pytest.skip("set MAGI2_CKPT to the sand-ai/MAGI-2-preview checkpoint directory")
    return ckpt


def _save_audio(out_dir: str, audio: np.ndarray, sample_rate: int) -> None:
    from scipy.io import wavfile

    wav = os.path.join(out_dir, "magi2_t2v_audio.wav")
    wavfile.write(wav, sample_rate, np.clip(audio, -1, 1).astype(np.float32))
    video = os.path.join(out_dir, "magi2_t2v.mp4")
    if os.path.exists(video):
        muxed = os.path.join(out_dir, "magi2_t2v_av.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", muxed]  # fmt: skip
        subprocess.run(cmd, check=True)


@MESH
@pytest.mark.timeout(3600)
def test_build_dit_cache(mesh_device):
    """Converts the preview checkpoint once and writes the tensorbin cache (a job step of its own, ~14 min)."""
    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not cache:
        pytest.skip("set MAGI2_DIT_CACHE")
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(cache)
    assert pipe.transformer.cache_exists(cache)


def _moes(model) -> list:
    return [layer.mlp.moe_mlp for layer in model.block.layers if isinstance(layer.mlp, MultiHeadMoELayer)]


def _expert_rows(loads: torch.Tensor, hl: int, step: int = 32) -> dict[str, int]:
    """Expert-matmul rows one device runs in a MoE call, from the loads [H, sp, ec] (every device runs the same shapes):
    `equal` every expert padded to the largest load (now); `ranked` each device's experts sorted by load, rank k padded
    to the largest k-th load over the devices; `tiers2` / `tiers3` the same with 2 / 3 capacities over the ranks;
    `pairs` the most routed (token, expert) pairs of a device (the reference's work)."""
    pad = lambda t: -(-int(t) // step) * step  # noqa: E731
    out = dict.fromkeys(("equal", "ranked", "tiers2", "tiers3", "pairs"), 0)
    for hh in range(hl):
        dev = loads[hh::hl].reshape(-1, loads.shape[-1]).long()  # [devices, ec] for local head hh
        caps = [pad(c) for c in dev.sort(dim=-1, descending=True).values.max(dim=0).values]  # non-increasing
        ec = len(caps)
        out["equal"] += ec * caps[0]
        out["ranked"] += sum(caps)
        out["tiers2"] += min(a * caps[0] + (ec - a) * caps[a] for a in range(1, ec))
        out["tiers3"] += min(a * caps[0] + (b - a) * caps[a] + (ec - b) * caps[b]
                             for a in range(1, ec) for b in range(a + 1, ec))  # fmt: skip
        out["pairs"] += int(dev.sum(-1).max())
    return out


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _timed_moes(model, mesh_device, batched_pass) -> float:
    """Mean ms per CoreMultiHeadMoE call (synchronized before and after) over one batched pass."""
    times: list[float] = []
    for m in _moes(model):
        fwd = type(m).forward.__get__(m)

        def timed(*a, _fwd=fwd, **k):
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            o = _fwd(*a, **k)
            ttnn.synchronize_device(mesh_device)
            times.append(time.time() - t0)
            return o

        m.forward = timed
    try:
        batched_pass()
    finally:
        for m in _moes(model):
            m.__dict__.pop("forward", None)
    return round(1000 * sum(times) / max(1, len(times)), 2)


def _fused_ab(model, mesh_device, batched_pass, result: dict) -> None:
    """MAGI2_FUSED_AB=1: CFG-in-one-pass steps with the routed experts as one fused op against the tiered path on the
    same input (host-read loads): pass times, outputs (max |diff|, PCC), synchronized ms per CoreMultiHeadMoE call."""
    tiered_out = [tuple(t.clone() for t in o) for o in batched_pass()[1]]
    result["tiered_core_moe_ms"] = _timed_moes(model, mesh_device, batched_pass)
    for m in _moes(model):
        m.fused_experts = True
    first_s, out = batched_pass()
    result["first_s"] = first_s
    fused_out = [tuple(t.clone() for t in o) for o in out]
    result["max_diff_vs_tiered"] = [float((a - b).abs().max()) for fo, to in zip(fused_out, tiered_out)
                                    for a, b in zip(fo, to)]  # fmt: skip
    result["pcc_vs_tiered"] = [round(_pcc(a, b), 6) for fo, to in zip(fused_out, tiered_out) for a, b in zip(fo, to)]
    result["cfg_pass_s"] = [batched_pass()[0] for _ in range(3)]
    result["core_moe_ms"] = _timed_moes(model, mesh_device, batched_pass)
    for m in _moes(model):
        m.fused_experts = False
    batched_pass()
    result["tiered_cfg_pass_s"] = [batched_pass()[0] for _ in range(3)]


def _low_precision_compare(model, batched_pass) -> dict:
    """MAGI2_LP_COMPARE=1: one CFG-in-one-pass step lossless, then the low-precision configuration
    (MAGI2_LP_* env vars, see Magi2PreviewTransformer.low_precision_env) on the same input: its time and its velocity
    against the lossless one (PCC, relative RMSE). MAGI2_LP_SWEEP="name:KEY=v+KEY=v;name2:..." measures several
    configurations in turn (bf8 weights, once set, stay). Changes the model, so it runs last."""
    # or a file lp_compare.txt next to the test (for a job already queued)
    lp_file = os.path.exists(os.path.join(os.path.dirname(__file__), "lp_compare.txt"))
    if os.environ.get("MAGI2_LP_COMPARE") != "1" and not lp_file:
        return {}
    # "+" separates keys too (sbatch --export splits on commas)
    # lp_sweep_extra.txt next to the test: more sweep items (same format) for a job already queued
    extra = os.path.join(os.path.dirname(__file__), "lp_sweep_extra.txt")
    spec_all = os.environ.get("MAGI2_LP_SWEEP", "env:")
    if os.path.exists(extra):
        spec_all += ";" + open(extra).read().strip()
    sweep = [item.split(":", 1) if ":" in item else (item, item)
             for item in spec_all.replace("+", ",").split(";") if item]  # fmt: skip
    out_all: dict = {}
    try:
        model.speculate, model.trace = False, False
        model.release_trace()
        for m in model.moes():  # the pipeline's routed-expert path (fused unless MAGI2_FUSED_EXPERTS=0)
            m.fused_experts = os.environ.get("MAGI2_FUSED_EXPERTS", "1") == "1"
        # MAGI2_LP_REF_OLDOPS=1: the lossless reference on the fused op + post_combine_reduce (expert / combine
        # kernels off for it only; the low-precision configurations then run with them as set)
        from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

        old_ops = os.environ.get("MAGI2_LP_REF_OLDOPS") == "1"
        saved = (tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"])
        if old_ops:
            tm.EXPERT_KERNEL["on"] = tm.COMBINE_KERNEL["on"] = False
        batched_pass()
        ref =[tuple(t.clone() for t in o) for o in batched_pass()[1]]
        lossless = [batched_pass()[0] for _ in range(2)]
        out_all["lossless_batched_cfg_pass_s" + ("_old_ops" if old_ops else "")] = lossless
        tm.EXPERT_KERNEL["on"], tm.COMBINE_KERNEL["on"] = saved
        if old_ops:
            batched_pass()
            lossless = [batched_pass()[0] for _ in range(2)]
            out_all["lossless_batched_cfg_pass_s"] = lossless
            for m in model.moes():  # the old op's weights (DRAM)
                m._drop_fused()
        from models.tt_dit.models.transformers.magi2 import expert_kernel as expk_mod

        fast_saved = expk_mod.FAST["on"]
        for name, spec in sweep:
            try:
                # a39: EXPK_FAST=0 / 1 in a sweep item sets the expert kernel's FAST preset (not an LP key)
                fast = dict(kv.split("=", 1) for kv in spec.replace("+", ",").split(",") if "=" in kv).get("EXPK_FAST")
                expk_mod.FAST["on"] = fast_saved if fast is None else fast == "1"
                model.set_low_precision(**model.low_precision_env(spec))
                batched_pass()
                lp = [batched_pass()[0] for _ in range(3)]
                out = batched_pass()[1]
                names = ["cond_video", "cond_audio", "uncond_video", "uncond_audio"]
                pairs = [(a, b) for o1, o2 in zip(ref, out) for a, b in zip(o1, o2)]
                quality = {n: {"pcc": round(_pcc(a, b), 6),
                               "rel_rmse": round(float((a - b).pow(2).mean().sqrt() / a.std()), 5)}
                           for n, (a, b) in zip(names, pairs)}  # fmt: skip
                logger.info(f"LOW PRECISION [{name}] {model.low_precision}: {lp} s vs lossless {lossless} s; "
                            f"vs lossless {quality}")  # fmt: skip
                res = {"lp_config": model.low_precision, "lp_batched_cfg_pass_s": lp, "lp_vs_lossless_one_step": quality}
            except Exception as e:  # noqa: BLE001
                logger.warning(f"low-precision [{name}] failed: {type(e).__name__}: {e}")
                res = {"lp_error": str(e)}
            if len(sweep) == 1:
                out_all.update(res)
            else:
                out_all.setdefault("lp_sweep", {})[name] = res
        expk_mod.FAST["on"] = fast_saved
        return out_all
    except Exception as e:  # noqa: BLE001
        logger.warning(f"low-precision comparison failed: {type(e).__name__}: {e}")
        return {**out_all, "lp_error": str(e)}


@MESH
@pytest.mark.timeout(1200)
def test_preview_pass_time(mesh_device):
    """One preview transformer pass (cond and uncond) at the test size with the real weights and random text
    features: cached load time, pass time after a warm-up, and each layer kind's time (synchronized per layer)."""
    seconds = float(os.environ.get("MAGI2_SECONDS", TEST_SECONDS))
    width, height = int(os.environ.get("MAGI2_WIDTH", WIDTH)), int(os.environ.get("MAGI2_HEIGHT", HEIGHT))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate = True  # the speculative MoE path first; host-read passes below on the same node
    # The tiered MoE path for the measurements below (they read its loads and stats); the fused default is measured
    # against it in the same-job A/B (MAGI2_FUSED_AB, on unless 0).
    for m in _moes(model):
        m.fused_experts = False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, width, height)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = [model.sequence((t_len, h, w), n_audio, n) for n in TEXT_TOKENS]
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    logger.info(f"test size {seconds} s: latent {(t_len, h, w)}, tokens {[s.n for s in seqs]}")

    def cfg_pass(video=tv):
        t0 = time.time()
        for s, r in zip(seqs, rows):
            model(s, r, video, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0

    warm = cfg_pass()
    model.timing.clear()
    passes = [cfg_pass() for _ in range(3)]
    phase_s = {k: round(v / 3, 3) for k, v in model.timing.items()}  # per CFG pass
    model.speculate = False
    host_read_passes = [cfg_pass() for _ in range(2)]  # MoE loads read per layer (stage 2's path), same node
    model.speculate = True
    cfg_pass()  # plans again for the speculative path

    # CFG cond + uncond in one pass (PreviewSequencePair): time, and the same outputs as two passes.
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

    def batched_pass(video=tv):
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, video, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    batched_first, batched, batched_phase_s, batch_diff, batched_host_read = None, None, None, None, None
    hot_off_host_read, router_ab = None, None
    fused_ab, fused_ab_result = os.environ.get("MAGI2_FUSED_AB", "1") == "1", {}
    try:
        model.speculate = False  # the pipeline default: MoE loads read per layer
        batched_first = batched_pass()[0]
        batched_pass()
        batched_host_read = [batched_pass()[0] for _ in range(2)]
        logger.info(f"CFG in one pass, host-read MoE loads: {batched_host_read} s")
        if fused_ab:  # same-job A/B: routed experts as one fused op (no host read)
            try:
                _fused_ab(model, mesh_device, batched_pass, fused_ab_result)
            except Exception as e:  # noqa: BLE001 - recorded; the rest still runs on the tiered path
                fused_ab_result["error"] = f"{type(e).__name__}: {e}"
                logger.warning(f"fused experts A/B failed: {fused_ab_result['error']}")
            for m in _moes(model):
                m.__dict__.pop("forward", None)
                m.fused_experts = False
                m._drop_fused()
            logger.info(f"FUSED EXPERTS A/B {json.dumps(fused_ab_result)}")
        # same-job A/B of kernels (MAGI2_AB=router,sumsq): each off, then on again, the others at their defaults
        ab_names = os.environ.get("MAGI2_AB", "router" if os.environ.get("MAGI2_ROUTER_AB") == "1" else "")
        ab_file = os.path.join(os.path.dirname(__file__), "ab_extra.txt")  # more A/B names for a job already queued
        if os.path.exists(ab_file):
            with open(ab_file) as f:
                ab_names = "+".join(n for n in (ab_names, f.read().strip()) if n)
        from models.tt_dit.models.transformers.magi2 import layers_magi2
        from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm_mod

        def _set_router(on):
            for m in _moes(model):
                m.router_kernel = on

        def mm_state():  # the switches and the shapes a blocking was rejected for (those run ttnn's auto config)
            return {**layers_magi2.MM, "rejected": sorted(str(k) for k in layers_magi2._MM_BAD)}

        switches = {
            "router": (_set_router, lambda: _moes(model)[0].router_kernel),
            "sumsq": (lambda on: layers_magi2.SUMSQ.update(on=on), lambda: layers_magi2.SUMSQ["on"]),
            "eltwise": (lambda on: layers_magi2.ELTWISE.update(on=on), lambda: layers_magi2.ELTWISE["on"]),
            "moesum": (lambda on: tm_mod.MOE_SUM_AR.update(on=on), lambda: tm_mod.MOE_SUM_AR["on"]),
            "mhccoef": (lambda on: tm_mod.MHC_COEF.update(on=on), lambda: tm_mod.MHC_COEF["on"]),
            # matmul blockings (MAGI2_MM): both kinds, or one kind with the other at its current setting; measured
            # traced on the fused path (FUSED TRACE below), not in this loop
            "mm": (lambda on: layers_magi2.MM.update(narrow=on, wide=on), mm_state),
            "mm_narrow": (lambda on: layers_magi2.MM.update(narrow=on), mm_state),
            "mm_wide": (lambda on: layers_magi2.MM.update(wide=on), mm_state),
        }
        from models.tt_dit.models.transformers.magi2 import eltwise_kernel as ek_mod

        switches["normwrow"] = (lambda on: ek_mod.WROW.update(on=on), lambda: ek_mod.WROW["on"])
        switches["rope"] = (lambda on: ek_mod.ROPE.update(on=on), lambda: ek_mod.ROPE["on"])
        switches["postexact"] = (lambda on: tm_mod.POST_EXACT.update(on=on), lambda: tm_mod.POST_EXACT["on"])
        # a23: MoE routing weights by all-to-all, MoE output linears as one K-concatenated matmul, RoPE rotation in
        # the RoPE kernel; "a23" = all three together (off vs on)
        switches["a2a"] = (lambda on: tm_mod.MOE_A2A.update(on=on), lambda: tm_mod.MOE_A2A["on"])
        switches["moekcat"] = (lambda on: tm_mod.MOE_KCAT.update(on=on), lambda: tm_mod.MOE_KCAT["on"])
        switches["roperot"] = (lambda on: ek_mod.ROPE_ROT.update(on=on), lambda: ek_mod.ROPE_ROT["on"])
        # fused matmul + reduce-scatter for the row-parallel linears (opt-in MAGI2_MMRS; left at its default after)
        switches["mmrs"] = (lambda on: layers_magi2.MMRS.update(on=on), lambda: layers_magi2.MMRS["on"])
        switches["moeheads"] = (lambda on: tm_mod.MOE_HEADS.update(on=on), lambda: tm_mod.MOE_HEADS["on"])
        switches["cclhyper"] = (lambda on: layers_magi2.CCL_HYPER.update(on=on), lambda: layers_magi2.CCL_HYPER["on"])
        # a38: ttnn.reduce_scatter / ttnn.all_gather instead of the *_async ops (a38rs, a38ag), reduce-scatter workers
        # per link (a38rsw: MAGI2_AB_RSW, default 4, vs the manager's 2), or all of them (a38ccl) vs none
        ccl_ops = layers_magi2.CCL_OPS
        rsw = int(os.environ.get("MAGI2_AB_RSW", "4"))
        switches["a38rs"] = (lambda on: ccl_ops.update(rs=on), lambda: dict(ccl_ops))
        switches["a38ag"] = (lambda on: ccl_ops.update(ag=on), lambda: dict(ccl_ops))
        switches["a38rsw"] = (lambda on: ccl_ops.update(rs_workers=rsw if on else 0), lambda: dict(ccl_ops))
        # a26 / a33: attention gate projection inside the qkv matmul (MAGI2_GQKV)
        switches["gqkv"] = (lambda on: tm_mod.GQKV.update(on=on), lambda: tm_mod.GQKV["on"])
        # a38: router pair kernels with the per-step products as one SFPI pass (MAGI2_ROUTER_SFPI)
        from models.tt_dit.models.transformers.magi2 import router_kernel as rk_mod

        switches["rsfpi"] = (lambda on: rk_mod.SFPI.update(on=on, compact=False), lambda: dict(rk_mod.SFPI))
        switches["rsfd"] = (lambda on: rk_mod.SFPI.update(on=on, compact=False, dmb=on), lambda: dict(rk_mod.SFPI))
        switches["rgc"] = (lambda on: rk_mod.SFPI.update(on=on, compact=False, dmb=on, gc=on, xb16=on),
                           lambda: dict(rk_mod.SFPI))  # fmt: skip
        # a38's default set together (ttnn.reduce_scatter, all-gather hyperparameters, router SFPI + DMB + GC + XB16)
        def _a38all(on):
            ccl_ops.update(rs=on)
            layers_magi2.CCL_HYPER.update(on=on)
            rk_mod.SFPI.update(on=on, compact=False, dmb=on, gc=on, xb16=on)

        switches["a38all"] = (_a38all, lambda: [dict(ccl_ops), layers_magi2.CCL_HYPER["on"], dict(rk_mod.SFPI)])
        switches["rcompact"] = (lambda on: rk_mod.SFPI.update(on=on, compact=on), lambda: dict(rk_mod.SFPI))
        # a42: the router's (head, pair) gate pages resident per core (data movement only)
        switches["rgres"] = (lambda on: rk_mod.SFPI.update(gres=on), lambda: dict(rk_mod.SFPI))
        switches["a38ccl"] = (lambda on: ccl_ops.update(rs=on, ag=on, rs_workers=rsw if on else 0),
                              lambda: dict(ccl_ops))  # fmt: skip
        # a27: the mHC streams split by columns over TP (MAGI2_COLSPLIT); engaged = still on after the passes (a
        # failure switches it off for good with a warning) and every layer applicable
        colsplit_engaged = lambda: [dict(tm_mod.COLSPLIT), all(layer.colsplit_ok() for layer in model.block.layers)]  # noqa: E731
        # (traced=False: "off" must be off in traced passes too, whatever MAGI2_COLSPLIT_TRACED says)
        cs_def = {**{k: v for k, v in tm_mod.COLSPLIT_DEFAULTS.items() if k != "on"}, "traced": False}
        # a31: colsplit = the defaults (TP sum in the stats finish, replicated pre-norm); colsplit_a27 = a27's variant
        # (two tp_sum per stats, pre-norm on the local columns); colsplit_nofin = a27's tp_sum, replicated pre-norm
        switches["colsplit"] = (lambda on: tm_mod.COLSPLIT.update(on=on, **cs_def), colsplit_engaged)
        # MAGI2_COLSPLIT_TRACED: the column-split residual in traced passes only (untraced passes unchanged)
        switches["colsplittr"] = (lambda on: tm_mod.COLSPLIT.update(**{**cs_def, "on": False, "traced": on}),
                                  colsplit_engaged)  # fmt: skip
        # mhc_post_stats direct gather (MAGI2_COLSPLIT_DIRECT): colsplit on, direct auto vs never
        switches["colsplitdirect"] = (lambda on: tm_mod.COLSPLIT.update(**{**cs_def, "on": True, "direct": 1 if on else 0}),
                                      colsplit_engaged)  # fmt: skip
        switches["colsplit_a27"] = (lambda on: tm_mod.COLSPLIT.update(on=on, fin=False, norm_local=True, traced=False),
                                    colsplit_engaged)  # fmt: skip
        switches["colsplit_nofin"] = (lambda on: tm_mod.COLSPLIT.update(on=on, fin=False, norm_local=False,
                                                                        traced=False), colsplit_engaged)  # fmt: skip

        def _set_expk(on):  # expert-parallel routed experts kernel vs the fused op; one path's weights in DRAM
            tm_mod.EXPERT_KERNEL.update(on=on)
            tm_mod.COMBINE_KERNEL.update(on=on)
            for m in _moes(model):
                m._drop_fused()

        switches["expk"] = (_set_expk, lambda: [tm_mod.EXPERT_KERNEL["on"], tm_mod.COMBINE_KERNEL["on"]])
        from models.tt_dit.models.transformers.magi2 import expert_kernel as expk_mod

        # a35: the expert kernel's faster configuration (expert_kernel.FAST) off vs on
        switches["expkfast"] = (lambda on: expk_mod.FAST.update(on=on), lambda: [expk_mod.FAST["on"], expk_mod.cfg()])
        # FAST with the exp_21f SwiGLU exp (~2^-21 relative error in an fp32 intermediate): off = FAST, on = + act 2
        switches["expkact2"] = (lambda on: (expk_mod.FAST.update(on=True), expk_mod.FAST["cfg"].update(act=2 if on else 1)),
                                lambda: [expk_mod.FAST["on"], expk_mod.cfg()])  # fmt: skip
        # a39: FAST vs FAST + DUO (core pairs share the weight reads; rows bit-identical)
        fast_cfg0 = dict(expk_mod.FAST["cfg"])

        def _set_duo(on):
            expk_mod.FAST["on"] = True
            expk_mod.FAST["cfg"].clear()
            expk_mod.FAST["cfg"].update({**fast_cfg0, **(expk_mod.DUO_CFG if on else {})})

        switches["expkduo"] = (_set_duo, lambda: [expk_mod.FAST["on"], expk_mod.cfg()])
        switches["combk"] = (lambda on: tm_mod.COMBINE_KERNEL.update(on=on), lambda: tm_mod.COMBINE_KERNEL["on"])
        # routing index as kernels (bit-identical; a24): off vs on, the expert / combine kernels on
        switches["expidx"] = (lambda on: tm_mod.EXPIDX.update(on=on), lambda: tm_mod.EXPIDX["on"])
        group23 = [switches[k] for k in ("a2a", "moekcat", "roperot", "moeheads")]
        switches["a23"] = (lambda on: [s(on) for s, _ in group23], lambda: [e() for _, e in group23])
        from models.tt_dit.models.transformers.magi2 import mhc_mix as mix_mod

        # a21, everything off (the tip: mix mode 0, row_sumsq + matmul) vs everything on (mix mode 2, mhc_stats,
        # mhc_post_stats); "mixonly": mix mode 2 vs 0 with the stats fusions off
        def _a21(on, mix=True, fuse=True):
            if mix:
                mix_mod.MIX.update(mode=2 if on else 0)
            if fuse:
                tm_mod.LAYERFUSE.update(on=on)

        a21_state = lambda: (mix_mod.MIX["mode"], sorted(mix_mod._BAD_MODES), dict(tm_mod.LAYERFUSE))  # noqa: E731
        switches["a21"] = (lambda on: _a21(on, mix=False), a21_state)  # lossless set (mix mode stays 0)
        switches["mixonly"] = (lambda on: (_a21(False, mix=False), _a21(on, fuse=False)), a21_state)
        # the lossless a21 changes (MAGI2_LAYERFUSE: mhc_stats, mhc_post_stats, head permutes), mix mode as set (0)
        switches["mixfpu"] = (lambda on: _a21(on, mix=False), a21_state)
        # mhc_coef + mhc_hres (the others on); each stays off if its first-call bitwise self-check failed
        switches["coef"] = (lambda on: (_a21(True, mix=False), tm_mod.LAYERFUSE.update(
            coef=on and tm_mod._COEF_CHECKED.get("ok", True) and all(tm_mod._COEF_CHECKED.values()),
            hres=on and all(tm_mod._HRES_CHECKED.values()))), a21_state)  # fmt: skip
        # mhc_post_stats alone (the others on)
        switches["layerfuse"] = (lambda on: (_a21(True, mix=False), tm_mod.LAYERFUSE.update(post=on)), a21_state)

        # a25: the mHC mixes (pre mix, post mix in mhc_post_stats) with one SFPU addcmul per term (bit-identical by
        # construction; stays off if a first-call bitwise self-check failed or the build failed)
        def _fma_ok():
            return (3 not in mix_mod._BAD_MODES and all(mix_mod._FMA_CHECKED.values())
                    and all(v for k, v in tm_mod._POST_CHECKED.items() if k[1]))  # fmt: skip

        switches["mixfma"] = (lambda on: mix_mod.MIX.update(fma=on and _fma_ok()), lambda: [
            mix_mod.MIX["fma"], sorted(mix_mod._BAD_MODES), [int(v) for v in mix_mod._FMA_CHECKED.values()],
            [int(v) for k, v in tm_mod._POST_CHECKED.items() if k[1]]])  # fmt: skip  (keys may carry a 3rd item)
        # a36 layer-chain kernels (bit-identical; each stays off once its first-call self-check failed): qkfuse,
        # swigluk, gatek, coefres, or "a36" = all four together
        from models.tt_dit.models.transformers.magi2 import a36_kernels as a36_mod

        def _a36(names, on):
            for nm in names:
                a36_mod.A36[nm] = on and all(v for (k, _), v in a36_mod.CHECKED.items() if k == nm)

        a36_state = lambda: (dict(a36_mod.A36), {f"{k}{list(s)}": v for (k, s), v in a36_mod.CHECKED.items()})  # noqa: E731
        for sw, nm in (("qkfuse", "qk"), ("swigluk", "swiglu"), ("gatek", "gate"), ("coefres", "coefres"),
                       ("postpair", "postpair"), ("router2", "router2"), ("a36dm", "dm"),
                       ("postv2", "postv2"), ("router4", "router4"), ("nrs", "nrs"), ("hsk", "hsk"),
                       ("skq", "skq"), ("pmss", "pmss"), ("rtw", "rtw"), ("emb", "emb"),
                       ("rte", "rte"), ("fincoef", "fincoef"), ("coef3", "coef3"),
                       ("postv3", "postv3"), ("postdeep", "postdeep"), ("presk", "presk"), ("prev3", "prev3"), ("postv3ss", "postv3ss"), ("postrm", "postrm"),
                       ("postrb", "postrb")):  # fmt: skip
            switches[sw] = (lambda on, nm=nm: _a36([nm], on), a36_state)
        # "a42": a42's whole set (A42_SET: presk, prev3) + the router's rgres vs none
        from models.tt_dit.models.transformers.magi2 import router_kernel as rk42

        switches["a42"] = (lambda on: (_a36(list(a36_mod.A42_SET), on), rk42.SFPI.update(gres=on)),
                           lambda: (a36_state(), rk42.SFPI["gres"]))  # fmt: skip
        # "a36new": the three of a36's second round together (nrs, hsk, skq)
        switches["a36new"] = (lambda on: _a36(list(a36_mod.NEW_SET), on), a36_state)
        # "a36all": every a36 kernel to turn on (ALL_SET + NEW_SET) vs none
        switches["a36all"] = (lambda on: _a36(list(a36_mod.ALL_SET + a36_mod.NEW_SET), on), a36_state)
        # "a36": the set to turn on (dm: no gain in 252018; postpair: superseded by postv2)
        a36_set = list(a36_mod.ALL_SET)
        switches["a36"] = (lambda on: _a36(a36_set, on), a36_state)
        # SDPA chunk sizes (MAGI2_AB=sdpa_q64k256+...): off = the current config, on = q / k chunks as named
        from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_setup

        attns = [layer.attention for layer in model.block.layers]
        sdpa_default = (attns[0].program_config, attns[0].sdpa_compute, attns[0].ccl_offset)
        ring_ccls = {}
        for n in ab_names.replace("+", ",").split(","):
            m_sdpa = re.fullmatch(r"sdpa_q(\d+)k(\d+)(c?)(?:l(\d+))?(?:p(\d+))?(?:w(\d+))?", n)
            if m_sdpa:
                # "c": the CCL cores in a column (worker grid x-1 by y) instead of a row; "l<n>": the ring on n links
                # (its own CCLManager; l0 = all the mesh has); "p<n>": min_blocked_pack_tiles n; "w<n>": worker grid
                # n wide (row reserve)
                qc, kc, links, pack, width = int(m_sdpa[1]), int(m_sdpa[2]), m_sdpa[4], m_sdpa[5], m_sdpa[6]
                reserve = "column" if m_sdpa[3] else "row"
                g = attns[0].layout.mesh_device.compute_with_storage_grid_size()
                worker = (int(width), g.y - 1) if width else None
                alt = sdpa_setup(attns[0].layout.mesh_device, q_chunk=qc, k_chunk=kc, reserve=reserve, worker=worker)
                if pack:
                    alt[0].min_blocked_pack_tiles = int(pack)
                ring_ccl = None
                if links:
                    from models.common.tt_ccl import get_num_links
                    from models.tt_dit.parallel.manager import CCLManager

                    nl = int(links) or get_num_links(attns[0].layout.mesh_device)
                    if nl not in ring_ccls:
                        ring_ccls[nl] = CCLManager(mesh_device=attns[0].layout.mesh_device, num_links=nl,
                                                   topology=attns[0].layout.ccl_manager.topology)  # fmt: skip
                    ring_ccl = ring_ccls[nl]

                def _set_sdpa(on, alt=alt, ring_ccl=ring_ccl):
                    for a in attns:
                        a.program_config, a.sdpa_compute, a.ccl_offset = alt if on else sdpa_default
                        a.ring_ccl = ring_ccl if on else None

                switches[n] = (_set_sdpa, lambda: (str(attns[0].program_config),
                                                   getattr(getattr(attns[0], "ring_ccl", None), "num_links", None)))  # fmt: skip
        # "sdpa_auto[<k chunk>]": Q chunk / worker width per call from the local rows (MAGI2_SDPA=auto[,k]) vs the
        # fixed config
        for n in ab_names.replace("+", ",").split(","):
            m_auto = re.fullmatch(r"sdpa_auto(\d*)", n)
            if m_auto:

                def _set_auto(on, k=int(m_auto[1] or 512)):
                    for a in attns:  # off: the default fixed config (an earlier sdpa_* A/B leaves its "on" config)
                        a.sdpa_auto, a.sdpa_auto_k, a._sdpa_configs = on, k, {}
                        a.program_config, a.sdpa_compute, a.ccl_offset = sdpa_default
                        a.ring_ccl = None

                switches[n] = (_set_auto, lambda: {r: (pc.q_chunk_size, pc.k_chunk_size,
                                                       str(pc.compute_with_storage_grid_size))
                                                   for r, (pc, _) in attns[0]._sdpa_configs.items()})  # fmt: skip
        # eltwise + moesum + mhccoef together (all on vs all off)
        group = [switches[k] for k in ("eltwise", "moesum", "mhccoef")]
        switches["eltwise_all"] = (lambda on: [s(on) for s, _ in group], lambda: [e() for _, e in group])
        ab_list = [n for n in ab_names.replace("+", ",").split(",") if n in switches and not n.startswith("mm")]
        if "eltwise" in ab_list and "mhccoef" not in ab_list:
            ab_list.append("mhccoef")  # the eltwise A/B also measures the mHC coefficient pass
        if "normwrow" in ab_list and "rope" not in ab_list:
            ab_list.append("rope")  # the normwrow A/B also measures the RoPE kernel
        # the A/Bs on the pipeline default MoE path (fused routed experts) unless MAGI2_AB_FUSED=0
        ab_fused = bool(ab_list) and os.environ.get("MAGI2_AB_FUSED", "1") == "1"
        for m in _moes(model) if ab_fused else []:
            m.fused_experts = True
        for name in ab_list:
            setter, engaged = switches[name]
            res = {"engaged_before": engaged()}
            outs = {}
            reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
            if os.environ.get("MAGI2_AB_ALT") == "1":
                # a36: off / on alternated pass by pass (drift hits both), after a warm-up of each
                for on in (False, True):
                    setter(on)
                    batched_pass()
                    outs[on] = [tuple(t.clone() for t in o) for o in batched_pass()[1]]
                res["off"], res["on"] = [], []
                for _ in range(reps):
                    for on in (False, True):
                        setter(on)
                        res["on" if on else "off"].append(batched_pass()[0])
                res["median_off_on"] = [sorted(res["off"])[reps // 2], sorted(res["on"])[reps // 2]]
            else:
                for on in (False, True):
                    setter(on)
                    batched_pass()
                    res["on" if on else "off"] = [batched_pass()[0] for _ in range(reps)]
                    outs[on] = [tuple(t.clone() for t in o) for o in batched_pass()[1]]
            # outputs with the kernel on vs off, same input (cond v, a, uncond v, a): bit-identical means 0
            res["max_diff_on_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[True], outs[False])
                                         for a, b in zip(o1, o2)]  # fmt: skip
            res["pcc_on_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[True], outs[False])
                                    for a, b in zip(o1, o2)]  # fmt: skip
            res["engaged_after"] = engaged()
            res["fused_experts"] = ab_fused
            router_ab = {**(router_ab or {}), name: res}
            logger.info(f"CFG in one pass, {name} kernel A/B: {res}")
        for a in attns:  # the SDPA sweep ends on the default config
            a.program_config, a.sdpa_compute, a.ccl_offset = sdpa_default
            a.ring_ccl = None
            a.sdpa_auto, a.sdpa_auto_k, a._sdpa_configs = tm_mod.SDPA_CHUNKS.startswith("auto"), a.sdpa_auto_k, {}
        if any(n.startswith("colsplit") for n in ab_list):  # opt-in: back to its defaults for the traced runs below
            tm_mod.COLSPLIT.update(tm_mod.COLSPLIT_DEFAULTS)
        if ab_fused:
            for m in _moes(model):
                m.fused_experts = False
                m._drop_fused()
        if os.environ.get("MAGI2_HOT_AB") == "1":  # same-job A/B: every expert on the tiered path
            for m in _moes(model):
                m.hot = False
                m._drop_ranked()
            batched_pass()
            batched_pass()
            hot_off_host_read = [batched_pass()[0] for _ in range(2)]
            logger.info(f"CFG in one pass, hot experts off: {hot_off_host_read} s")
            for m in _moes(model):
                m.hot = True
                m._drop_ranked()
            batched_pass()
            batched_pass()
        model.speculate = True
        batched_pass()
        model.timing.clear()
        batched = [batched_pass()[0] for _ in range(3)]
        batched_phase_s = {k: round(v / 3, 3) for k, v in model.timing.items()}
        batched_out = batched_pass()[1]
        separate_out = [model(s, r, tv, ta, 500.0) for s, r in zip(seqs, rows)]
        batch_diff = [float((a - b).abs().max()) for bo, so in zip(batched_out, separate_out) for a, b in zip(bo, so)]
        batch_diff += [round(_pcc(a, b), 6) for bo, so in zip(batched_out, separate_out) for a, b in zip(bo, so)]  # PCCs
        logger.info(f"CFG in one pass: {batched} s; max |diff| vs two passes (cond v, a, uncond v, a): {batch_diff}")
    except Exception as e:  # noqa: BLE001 - recorded; the rest of the measurements still run
        logger.warning(f"CFG in one pass failed: {type(e).__name__}: {e}")

    # Repeatability of the default path (host-read loads, CFG in one pass): the same input twice, bitwise.
    repeat_diff = None
    if batch_diff is not None:
        model.speculate = False
        r1 = [tuple(t.clone() for t in o) for o in batched_pass()[1]]
        r2 = batched_pass()[1]
        repeat_diff = [float((a - b).abs().max()) for o1, o2 in zip(r1, r2) for a, b in zip(o1, o2)]
        logger.info(f"default path repeated on the same input: max |diff| {repeat_diff}")
        model.speculate = True

    # The batched pass with the 40 layers as a captured trace: time of replays, and the same outputs as untraced.
    traced, traced_capture, trace_diff = None, None, None
    if batch_diff is not None:
        try:
            model.trace = True
            traced_capture = batched_pass()[0]  # captures (preparation run + capture + run)
            traced = [batched_pass()[0] for _ in range(3)]
            traced_out = batched_pass()[1]
            traced_out = [tuple(t.clone() for t in o) for o in traced_out]
            model.trace = False
            model.release_trace()
            untraced_out = batched_pass()[1]
            trace_diff = [float((a - b).abs().max()) for to, uo in zip(traced_out, untraced_out) for a, b in zip(to, uo)]
            logger.info(f"traced CFG pass: capture {traced_capture:.1f} s, replays {traced} s, max |diff| {trace_diff}; "
                        f"captures {model.trace_captures}, traced passes {model.traced_passes}")  # fmt: skip
        except Exception as e:  # noqa: BLE001
            model.trace = False
            logger.warning(f"traced CFG pass failed: {type(e).__name__}: {e}")
    # The pipeline default (fused routed experts: no host read inside the pass) untraced vs traced, same input.
    fused_trace = {}
    if batch_diff is not None:
        try:
            model.release_trace()
            for m in _moes(model):
                m.fused_experts = True
            batched_pass()  # weights and per-n constants, untraced
            fused_trace["untraced_s"] = [batched_pass()[0] for _ in range(3)]
            untraced_out = [tuple(t.clone() for t in o) for o in batched_pass()[1]]
            model.trace = True
            fused_trace["capture_s"] = batched_pass()[0]
            fused_trace["traced_s"] = [batched_pass()[0] for _ in range(3)]
            traced_out = batched_pass()[1]
            fused_trace["max_diff"] = [float((a - b).abs().max()) for to, uo in zip(traced_out, untraced_out)
                                       for a, b in zip(to, uo)]  # fmt: skip
            fused_trace["traced_passes"] = model.traced_passes
            # same-job A/B of the matmul blockings on this path (MAGI2_AB=mm...): off then on, untraced and traced
            # (and any other switch named with a "_traced" suffix, e.g. colsplit_traced: off vs on, untraced and traced)
            traced_ab = [n for n in ab_names.replace("+", ",").split(",")
                         if (n.startswith("mm") and n in switches) or (n.endswith("_traced") and n[:-7] in switches)]  # fmt: skip
            for name in traced_ab:
                setter, engaged = switches[name[:-7] if name.endswith("_traced") else name]
                res, outs = {"engaged_before": engaged()}, {}
                for on in (False, True):
                    tag = "on" if on else "off"
                    model.trace = False
                    model.release_trace()
                    setter(on)
                    batched_pass()
                    res[f"{tag}_untraced"] = [batched_pass()[0] for _ in range(3)]
                    model.trace = True
                    batched_pass()  # capture
                    res[f"{tag}_traced"] = [batched_pass()[0] for _ in range(3)]
                    outs[tag] = [tuple(t.clone() for t in o) for o in batched_pass()[1]]
                res["max_diff_on_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs["on"], outs["off"])
                                             for a, b in zip(o1, o2)]  # fmt: skip
                res["pcc_on_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs["on"], outs["off"])
                                        for a, b in zip(o1, o2)]  # fmt: skip
                res["engaged_after"] = engaged()
                fused_trace[f"ab_{name}"] = res
                logger.info(f"FUSED PATH {name} A/B: {res}")
        except Exception as e:  # noqa: BLE001
            fused_trace["error"] = f"{type(e).__name__}: {e}"
        finally:
            model.trace = False
            model.release_trace()
            tm_mod.COLSPLIT.update(tm_mod.COLSPLIT_DEFAULTS)  # after a colsplit*_traced A/B
            for m in _moes(model):
                m.fused_experts = False
        logger.info(f"FUSED TRACE {json.dumps(fused_trace)}")
    stats = [m.stats[-1] for m in _moes(model)]
    # A CFG pass on new noise: routing changes as much as between two samples (more than between denoising steps).
    regathers = sum(m.regathers for m in _moes(model))
    new_noise_pass = cfg_pass(torch.randn(tv.shape, generator=gen))
    new_noise_regathers = sum(m.regathers for m in _moes(model)) - regathers
    # Speculative MoE capacities against host-read loads on the same input: the outputs must match.
    spec_out = model(seqs[0], rows[0], tv, ta, 500.0)
    model.speculate = False
    exact_out = model(seqs[0], rows[0], tv, ta, 500.0)
    model.speculate = True
    spec_diff = [float((a - b).abs().max()) for a, b in zip(spec_out, exact_out)]
    logger.info(f"speculative vs host-read loads, max |diff| (video, audio): {spec_diff}")

    # Per layer, synchronized (slower than the free-running pass; for the split only).
    times: dict[str, list[float]] = {}
    originals = []
    for layer in model.block.layers:
        kind = "moe" if isinstance(layer.mlp, MultiHeadMoELayer) else "dense"
        fwd = layer.forward

        def timed(*a, _fwd=fwd, _kind=kind, **k):
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            out = _fwd(*a, **k)
            ttnn.synchronize_device(mesh_device)
            times.setdefault(_kind, []).append(time.time() - t0)
            return out

        originals.append((layer, fwd))
        layer.forward = timed
    model(seqs[0], rows[0], tv, ta, 500.0)
    for layer, fwd in originals:
        layer.forward = fwd

    # Per section of the MoE layers, mean ms per MoE layer: synchronized at each section (device + dispatch), and
    # unsynchronized (the host's time to issue the ops; the host read of the expert loads still waits for the device).
    n_moe = len(_moes(model))
    moe_section_ms = {}
    for key, sync in (("synchronized", True), ("host_issue", False)):
        sections = Sections(mesh_device, sync=sync)
        for m in _moes(model):
            m.sections = sections
        model(seqs[0], rows[0], tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        for m in _moes(model):
            m.sections = None
        moe_section_ms[key] = {k: round(v / n_moe, 1) for k, v in sections.ms.items()}

    summary = {
        "seconds": seconds, "latent_thw": [t_len, h, w], "tokens": [s.n for s in seqs],
        "width": width, "height": height,
        "load_s": pipe.timings["preview_load_s"], "first_cfg_pass_s": warm, "cfg_pass_s": passes,
        "new_noise_cfg_pass_s": new_noise_pass, "new_noise_regathers": new_noise_regathers,
        "regathers_before": regathers, "spec_vs_exact_max_diff": spec_diff,
        "spec_redos": sum(m.spec_redos for m in _moes(model)), "spec_replans": sum(m.replans for m in _moes(model)),
        "batched_cfg_pass_s": batched, "batched_first_pass_s": batched_first, "batched_host_read_cfg_pass_s": batched_host_read, "hot_off_host_read_cfg_pass_s": hot_off_host_read, "fused_experts_ab": fused_ab_result, "batched_phase_s": batched_phase_s,
        "batched_vs_separate_max_diff": batch_diff, "traced_cfg_pass_s": traced, "traced_capture_s": traced_capture,
        "traced_vs_untraced_max_diff": trace_diff, "default_repeat_max_diff": repeat_diff, "fused_trace": fused_trace,
        **_low_precision_compare(model, batched_pass),
        "finish_timing_s_total": {k: round(v, 3) for k, v in type(_moes(model)[0]).finish_timing.items()},
        "speculate": model.speculate, "phase_s_per_cfg_pass": phase_s, "host_read_cfg_pass_s": host_read_passes,
        "replan_reasons": {k: sum(m.replan_reasons.get(k, 0) for m in _moes(model))
                           for k in ("new", "ranking", "headroom", "smaller")},  # fmt: skip
        "layer_ms": {k: [round(1000 * min(v), 1), round(1000 * sum(v) / len(v), 1), len(v)] for k, v in times.items()},
        "moe_rows_maxload_rowsrun_pairs": stats,
        "moe_tiers": [m.last_plans for m in _moes(model)],
        "moe_hot_k": [m.ranked["k"] if m.ranked else None for m in _moes(model)],
        "moe_section_ms": moe_section_ms, "fused_swiglu": _moes(model)[0].fused_swiglu, "kernel_ab": router_ab,
        "router_kernel": _moes(model)[0].router_kernel,
        "fused_fma": _moes(model)[0].fused_fma,
        "expert_rows_per_device": [_expert_rows(m.last_loads, m.local_heads) for m in _moes(model)],
        "estimate_100_steps_s": 100 * min(passes),
    }  # fmt: skip
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    torch.save({i: m.last_loads for i, m in enumerate(_moes(model))}, os.path.join(out_dir, "moe_loads.pt"))
    with open(os.path.join(out_dir, "pass_time.json"), "w") as f:
        json.dump(summary, f, indent=1)
    logger.info(f"PASS TIME {json.dumps(summary)}")


@MESH
@pytest.mark.timeout(1200)
def test_preview_layer_profile(mesh_device):
    """Device profile (run under tracy) of one warm dense layer (1) and one warm MoE layer (2) of the real weights at
    the test size, cond pass: a 3-layer model from the DiT cache, two warm-up forwards, then one forward with the
    profiler drained after each layer (signposts `layer1` / `layer2`)."""
    from tracy import signpost

    from models.tt_dit.models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer

    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not cache:
        pytest.skip("set MAGI2_DIT_CACHE")
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    model = Magi2PreviewTransformer(pipe.layout, num_layers=3)
    model.load_cache(cache)
    cfg = pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(TEST_SECONDS, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    text = torch.randn(TEXT_TOKENS[0], 5120, generator=gen) * 0.5
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seq = model.sequence((t_len, h, w), n_audio, TEXT_TOKENS[0])
    rows = model.prepare_text(seq, text)
    model.speculate = False  # host-read MoE loads in both runs: the profiled run compiles nothing new
    if "MAGI2_FUSED_PROF" in os.environ:  # 1: routed experts as one fused op (the default), 0: the tiered path
        for m in _moes(model):
            m.fused_experts = os.environ["MAGI2_FUSED_PROF"] == "1"
    # MAGI2_PROF_AB=a36: the profiled forward twice, the a36 kernels (ALL_SET + NEW_SET) off then on (warm-ups for
    # both first)
    prof_ab = os.environ.get("MAGI2_PROF_AB", "") == "a36"
    if prof_ab:
        from models.tt_dit.models.transformers.magi2 import a36_kernels as a36_mod

        def _a36(on):
            for nm in a36_mod.ALL_SET + a36_mod.NEW_SET:
                a36_mod.A36[nm] = on and all(v for (k, _), v in a36_mod.CHECKED.items() if k == nm)

        _a36(True)
        model(seq, rows, tv, ta, 500.0)
        logger.info(f"PROF AB a36 self-checks: {a36_mod.CHECKED}, switches {a36_mod.A36}")
        model(seq, rows, tv, ta, 500.0)
        _a36(False)
    model(seq, rows, tv, ta, 500.0)
    ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)

    def profiled_forward(prefix: str = ""):
        originals = []
        for i, layer in enumerate(model.block.layers):
            fwd = layer.forward

            def profiled(*a, _fwd=fwd, _i=i, **k):
                ttnn.synchronize_device(mesh_device)
                ttnn.ReadDeviceProfiler(mesh_device)
                if _i:
                    signpost(f"{prefix}layer{_i}_start")
                t0 = time.time()
                out = _fwd(*a, **k)
                ttnn.synchronize_device(mesh_device)
                logger.info(f"PROFILED {prefix}layer {_i}: {1000 * (time.time() - t0):.1f} ms (synchronized)")
                if _i:
                    signpost(f"{prefix}layer{_i}_stop")
                ttnn.ReadDeviceProfiler(mesh_device)
                return out

            originals.append((layer, fwd))
            layer.forward = profiled
        model(seq, rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        for layer, fwd in originals:
            layer.forward = fwd

    profiled_forward()
    if prof_ab:  # a36: the same window again with the layer-chain kernels on
        time.sleep(1.0)
        _a36(True)
        logger.info(f"PROF AB a36 on: {a36_mod.A36}")
        profiled_forward()
    if os.environ.get("MAGI2_PROF_COLSPLIT") == "1":  # a31: the same window with the column-split residual, cs_layer*
        from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm_mod

        saved = dict(tm_mod.COLSPLIT)
        tm_mod.COLSPLIT.update(on=True)
        model(seq, rows, tv, ta, 500.0)  # compile / first-call self-checks
        model(seq, rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        profiled_forward("cs_")
        logger.info(f"PROFILED colsplit {dict(tm_mod.COLSPLIT)}")
        tm_mod.COLSPLIT.update(saved)
    # MAGI2_PROF_LP=1: the same window again in the low-precision configuration (MAGI2_LP_* / MAGI2_LP_SPEC), lp_layer*
    # (PROF_WINDOWS="layer1 layer2 lp_layer1 lp_layer2")
    if os.environ.get("MAGI2_PROF_LP") == "1":
        model.set_low_precision(**model.low_precision_env())
        model(seq, rows, tv, ta, 500.0)  # compile / bf8 expert weights
        model(seq, rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        time.sleep(1.0)
        profiled_forward("lp_")
        logger.info(f"PROFILED low precision {model.low_precision}")


@MESH
@pytest.mark.timeout(1200)
def test_preview_layer_profile_full(mesh_device):
    """a46: device profile (run under tracy) at the full clip length (MAGI2_SECONDS, default 10 s), both CFG sequences
    in one pass as the pipeline runs them (forward_cfg): a MAGI2_PROF_LAYERS-layer model (default 4: layers 0, 1
    dense, 2, 3 MoE, so the profiled MoE layer 2 has a next layer as in the full model) from the DiT cache, two warm-up
    passes, then one pass with the profiler drained after each layer (the C++ report splits it at those gaps).
    MAGI2_PROF_LP=1: the same again in the low-precision configuration."""
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer

    cache = os.environ.get("MAGI2_DIT_CACHE")
    if not cache:
        pytest.skip("set MAGI2_DIT_CACHE")
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    model = Magi2PreviewTransformer(pipe.layout, num_layers=int(os.environ.get("MAGI2_PROF_LAYERS", "4")))
    model.load_cache(cache)
    model.speculate, model.trace = False, False
    cfg = pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    logger.info(f"profile full size {seconds} s: tokens {[s.n for s in seqs]}, local rows {pair.local}")

    def run():
        model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)

    def profiled_pass(prefix: str):
        originals = []
        for i, layer in enumerate(model.block.layers):
            fwd = layer.forward

            def profiled(*a, _fwd=fwd, _i=i, **k):
                ttnn.synchronize_device(mesh_device)
                ttnn.ReadDeviceProfiler(mesh_device)
                t0 = time.time()
                out = _fwd(*a, **k)
                ttnn.synchronize_device(mesh_device)
                logger.info(f"PROFILED {prefix}layer {_i}: {1000 * (time.time() - t0):.1f} ms (synchronized)")
                ttnn.ReadDeviceProfiler(mesh_device)
                return out

            originals.append((layer, fwd))
            layer.forward = profiled
        try:
            run()
            ttnn.ReadDeviceProfiler(mesh_device)
        finally:
            for layer, fwd in originals:
                layer.forward = fwd

    for _ in range(2):
        run()
    ttnn.ReadDeviceProfiler(mesh_device)
    profiled_pass("")
    if os.environ.get("MAGI2_PROF_LP") == "1":
        model.set_low_precision(**model.low_precision_env())
        model.prepare_expert_weights()
        for _ in range(2):
            run()
        ttnn.ReadDeviceProfiler(mesh_device)
        time.sleep(1.0)
        profiled_pass("lp_")
        logger.info(f"PROFILED low precision {model.low_precision}")


@MESH
@pytest.mark.timeout(900)
def test_full_size_step_time(mesh_device):
    """One CFG step (cond + uncond in one pass, the pipeline's default path) at the model's full clip length
    (MAGI2_SECONDS, default 10 s) with the real weights and random text features: untraced and traced time after a
    warm-up, lossless, then the low-precision configuration (MAGI2_FULL_LP=0 skips it). Writes full_step.json."""
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    traced_too = os.environ.get("MAGI2_FULL_TRACE", "1") == "1"
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    logger.info(f"full size {seconds} s: latent {(t_len, h, w)}, audio {n_audio}, tokens {[s.n for s in seqs]}")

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
        res["first_s"] = step()[0]  # compile, plans, per-n constants
        res["untraced_s"] = [step()[0] for _ in range(2)]
        if traced_too:
            try:
                ref = [tuple(t.clone() for t in o) for o in step()[1]]
                model.trace = True
                res["capture_s"] = step()[0]
                res["traced_s"] = [step()[0] for _ in range(2)]
                out = step()[1]
                res["traced_max_diff"] = [float((a - b).abs().max()) for o1, o2 in zip(ref, out) for a, b in zip(o1, o2)]
            except Exception as e:  # noqa: BLE001 - recorded; the untraced numbers stand
                res["trace_error"] = f"{type(e).__name__}: {e}"
                logger.warning(f"full-size traced step failed: {res['trace_error']}")
            model.trace = False
            model.release_trace()
        logger.info(f"FULL SIZE {tag} {json.dumps(res)}")
        return res

    summary = {"seconds": seconds, "latent": [t_len, h, w], "audio_tokens": n_audio, "tokens": [s.n for s in seqs],
               "lossless": measure("lossless")}  # fmt: skip
    if os.environ.get("MAGI2_FULL_LP", "1") == "1":
        try:
            model.set_low_precision(**model.low_precision_env())
            model.prepare_expert_weights()
            summary["low_precision_config"] = model.low_precision
            summary["low_precision"] = measure("low_precision")
        except Exception as e:  # noqa: BLE001
            summary["lp_error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"full-size low precision failed: {summary['lp_error']}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "full_step.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    logger.info(f"FULL SIZE STEP {json.dumps(summary, default=str)}")


@MESH
@pytest.mark.timeout(1200)
def test_moe_r2_step_time(mesh_device):
    """a58: same-job A/B of the ring2 MoE block (transformer_magi2.R2) at the full clip length: one CFG step (cond +
    uncond, untraced) per config in MAGI2_R2_AB (default "off,r2,r2nb,off,r2,r2nb": off = the tip's MoE path, r2 =
    ring2 with the per-call balance, r2nb = ring2 without it), each after a warm-up step (weights made on a switch),
    MAGI2_R2_AB_STEPS timed steps. Outputs vs off: PCC and max diff. Writes r2_ab.json."""
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tmod

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    n_steps = int(os.environ.get("MAGI2_R2_AB_STEPS", "2"))

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, out

    res, outs = {"tokens": [s.n for s in seqs]}, {}
    ab = os.environ.get("MAGI2_R2_AB", "off,r2,r2nb,off,r2,r2nb")
    ab_file = os.path.join(os.path.dirname(__file__), "a67_ab.txt")  # a67: a queued job's list, set at sync time
    if os.path.exists(ab_file):
        ab = open(ab_file).read().strip()
    res["ab"] = ab

    def _mr_apply(name):
        """a70 s23: "r2mring[c<k>][p<k>][f<k>][b<k>][s<k>][g<k>]" = the MoE as one token-and-accumulator ring program
        (moe_ring): combine columns, accumulator parts per direction, per-hop deals without a search, sender bank KB,
        split senders, expert deal groups (hop mask, 170 = 0xAA). Sets moe_ring.MR; True if the name is one."""
        import re

        from models.tt_dit.models.transformers.magi2 import moe_ring as mrmod

        _mm = re.search(r"mring((?:[cpfbsgemtdlrwyqhkzoauijvnx]\d+)*)$", name)
        mrmod.MR["on"] = _mm is not None
        if _mm:
            _opts = dict((k, int(v)) for k, v in re.findall(r"([cpfbsgemtdlrwyqhkzoauijvnx])(\d+)", _mm.group(1)))
            mrmod.MR["wswc"] = _opts.get("x", 24)  # ringx x<k>: ws affinity weight cost per piece (row tiles)
            mrmod.MR["ws"] = _opts.get("n", -1)  # ringx n<k>: weight-resident experts, k resident blocks per core
            mrmod.MR["rot"] = _opts.get("i", 0)  # ringx i1: per-core rotated weight read order
            mrmod.MR["wbuf"] = _opts.get("j", 0)  # ringx j<k>: weight blocks buffered
            mrmod.MR["wcost"] = _opts.get("u", 0)  # ringx u<k>: whole-expert deals (planner weight cost k, no wauto)
            mrmod.MR["stag"] = _opts.get("a", 0)  # ringx a1: staggered two-hop windows per expert class
            mrmod.MR["dyn"] = _opts.get("o", 0)  # a70 s24 o1: combine items of both directions in arrival order
            mrmod.MR["cfid"] = _opts.get("z", 4)  # a70 s24 z2: combine at HiFi2
            mrmod.MR["mlast"] = _opts.get("k", 0)  # a70 s24 k1: accumulators end at their owner (no final hop)
            mrmod.MR["rsplit"] = _opts.get("h", 0)  # a70 s24 h1: combine y reads split over both RISCs
            mrmod.MR["psplit"] = _opts.get("q", 0)  # a70 s24 q1: split combine (P per hop, then P + sum)
            mrmod.MR["crows"] = _opts.get("y", 0)  # a70 s24 y<k>: separate cores, combine on grid rows below k
            mrmod.MR["pslow"] = _opts.get("w", 0)  # a70 s24 w<pct>: with r<k>, those rows' expert budget in %
            mrmod.MR["prow0"] = _opts.get("r", 0)  # a70 s24 r<k>: merged, grid rows below k without experts
            mrmod.MR["lag"] = _opts.get("l", 1)  # a70 s24 l<k>: merged combine of deal k - lag after deal k
            mrmod.MR["merged"] = int(bool(_opts.get("m", 0)))  # m1: merged work cores (mt from m<k> if k > 1)
            mrmod.MR["mt"] = _opts["m"] if _opts.get("m", 0) > 1 else 8
            mrmod.MR["ne"] = _opts.get("e", 0)  # e<k>: k expert cores
            mrmod.MR["emt"] = _opts.get("t", 0)  # a70 s24 t<k>: expert row tiles per unit (any mode)
            mrmod.MR["cbuf"] = _opts.get("d", 1)  # a70 s24 d<k>: merged combine buffers
            mrmod.MR["split"] = _opts.get("s", 0)
            mrmod.MR["hopg"] = _opts.get("g", 0xFE)
            mrmod.MR["ccols"] = _opts.get("c", 2)
            mrmod.MR["parts"] = _opts.get("p", 2)
            mrmod.MR["fast"] = _opts.get("f", 0)
            mrmod.MR["bank"] = _opts.get("b", 32) * 1024
        return _mm is not None

    if os.environ.get("MAGI2_RINGX_LP", "0") == "1":  # ringx: the whole A/B list in the low-precision configuration
        from models.tt_dit.models.transformers.magi2 import moe_ring as _mrlp

        model.set_low_precision(**model.low_precision_env())
        _mrlp.MR["lp"] = 1
        for m in model.moes():
            m._drop_fused()
        model.prepare_expert_weights()
        res["lp"] = True
    for name in ab.split(","):
        # ringx: "<config>_mt<k>" = the config with the expert kernel's row tiles per unit k (expert_kernel.CFG["mt"])
        import re as _re0
        from models.tt_dit.models.transformers.magi2 import expert_kernel as _ek

        _mtm = _re0.search(r"_mt(\d+)$", name)
        _ek.CFG["mt"] = int(_mtm.group(1)) if _mtm else int(os.environ.get("MAGI2_EXPK_MT", "12"))
        full_name, name = name, _re0.sub(r"_mt\d+$", "", name)
        if (name != "off") != tmod.R2["on"]:  # switch: drop every layer's routed-expert weights, make the new ones
            for m in model.moes():
                m._drop_fused()
            tmod.R2["on"] = name != "off"
            model.prepare_expert_weights()
        # a67: "r2[x<k>][f]" = ring2 with the balance, x untilized before the all-gather with k rows per page
        # (R2X xrm k; none: 0) and the fast scan / combine loops (f: ring2.FAST on; none: off). "r2" = a58's path.
        from models.tt_dit.models.transformers.magi2 import ring2 as r2mod

        a67 = name.startswith("r2") and name != "r2nb"
        tmod.R2["on"], tmod.R2["balance"] = name != "off", a67
        if a67:
            rest = name[2:]
            r2mod.FAST["on"] = rest.endswith("f")
            rest = rest.rstrip("f")
            tmod.R2X["xrm"] = int(rest[1:]) if rest.startswith("x") and rest[1:].isdigit() else 0
        # a70: "r2ring" = ring2 with the x all-gather inside the expert program (ring_x)
        from models.tt_dit.models.transformers.magi2 import ring_x as rxmod

        rxmod.RING["on"] = "ring" in name
        rxmod.RING["wauto"] = 0 if "ringw0" in name else -1  # a70: "ringw0" = one budget search per hop deal
        import re as _re

        _mf = _re.search(r"ringf(\d+)", name)  # a70: "ringf<k>" = per-hop deals without a search (slack k - 1)
        rxmod.RING["fast"] = int(_mf.group(1)) if _mf else 0
        _ml = _re.search(r"ring\w*?l(\d+)", name)  # a70: "...l<k>" = experts of <= k row tiles whole in the last hop
        rxmod.RING["late"] = int(_ml.group(1)) if _ml else 0
        _mg = _re.search(r"ring\w*?g(\d+)", name)  # a70: "...g<mask>" = hop groups (ring_x.RING["hopg"])
        rxmod.RING["hopg"] = int(_mg.group(1)) if _mg else 0xFE
        _mn = _re.search(r"ring\w*?n(\d+)", name)  # a70: "...n<k>" = k x sender cores per link and direction
        rxmod.SEND["workers"] = int(_mn.group(1)) if _mn else 1
        _mq = _re.search(r"ring\w*?q(\d+)", name)  # a70: "...q<k>" = ring_x sender pages per bank (default 4)
        rxmod.SEND["k"] = int(_mq.group(1)) if _mq else 4
        # a70: "ring[options]v" = split x sender (v right after the ring options; "rsv" is ring_rs's)
        rxmod.SEND["split"] = int(bool(_re.search(r"ring(?:[gflqn]\d+|w0)*v", name)))
        # a70: "...rs" = ring2's combine + reduce-scatter as one ring program (ring_rs)
        from models.tt_dit.models.transformers.magi2 import ring_rs as rsmod

        import re

        mrs = re.search(r"rs(t?)(v?)(?:p(\d+))?(?:k(\d+))?(?:w(\d+))?$", name) if "ring" in name or name.startswith("r2rs") else None
        rsmod.RS["on"] = mrs is not None  # "...rs[t][p<parts>][k<send_k>]": t = tile output, parts per direction
        if mrs:
            rsmod.RS["tile"] = 1 if mrs.group(1) else 0
            rsmod.RS["split"] = 1 if mrs.group(2) else 0  # a70 s22: "...rsv" = split rs sender
            rsmod.RS["parts"] = int(mrs.group(3)) if mrs.group(3) else 4
            rsmod.RS["send_k"] = int(mrs.group(4)) if mrs.group(4) else 2
            rsmod.RS["workers"] = int(mrs.group(5)) if mrs.group(5) else 1
        # a70 s23: "r2mring[c<k>][p<k>][f<k>][b<k>]" = the MoE as one token-and-accumulator ring program (moe_ring):
        # combine columns, accumulator parts per direction, per-hop deals without a search, sender bank KB
        if _mr_apply(name):
            rsmod.RS["on"] = False
        name = full_name
        calls = tmod.R2["calls"]
        try:  # a70 s24: a config that cannot build (e.g. L1) is logged and skipped
            _, out = step()  # warm-up (compile, weights on a switch)
        except Exception as e:  # noqa: BLE001
            res[f"{name}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            logger.warning(f"R2 AB {name} failed: {res[f'{name}_error']}")
            continue
        res.setdefault(name, []).extend(step()[0] for _ in range(n_steps))
        res.setdefault(f"{name}_engaged", tmod.R2["calls"] > calls)
        outs.setdefault(name, [tuple(t.clone() for t in o) for o in out])
        logger.info(f"R2 AB {name}: {res[name][-n_steps:]}")
        # ringx bench (MAGI2_RINGX_BENCH=1, once per config): one more step with host-synchronized op times: the
        # expert kernel and the combine on the r2 path; moe_ring's program and its diagnostic variants
        # (MAGI2_RINGX_DIAGS, moe_ring.MR["diag"] bits: 1 no weight reads, 2 no matmuls, 4 no x-arrival wait)
        if os.environ.get("MAGI2_RINGX_BENCH", "0") == "1" and f"bench_{name}" not in res:
            from models.tt_dit.models.transformers.magi2 import moe_ring as _mrb

            tmod.R2["time_ex"], tmod.R2["ex_log"] = True, []
            tmod.R2["ex_diags"] = [int(v) for v in os.environ.get("MAGI2_RINGX_EXDIAGS", "").replace("+", ",").split(",") if v]
            _mrb.BENCH["on"], _mrb.BENCH["log"] = int(_mrb.MR["on"]), []
            _mrb.BENCH["diags"] = [int(v) for v in os.environ.get("MAGI2_RINGX_DIAGS", "1,2,3,4").replace("+", ",").split(",") if v]
            try:
                step()
                bl = {}
                for k_, us in tmod.R2["ex_log"]:
                    bl.setdefault(k_, []).append(us)
                for dg, us in _mrb.BENCH["log"]:
                    bl.setdefault(f"mring_diag{dg}", []).append(us)
                summ = {k_: {"n": len(v), "median_us": round(float(torch.tensor(v).median()), 1),
                             "mean_us": round(float(torch.tensor(v).mean()), 1)} for k_, v in bl.items()}
                res[f"bench_{name}"] = summ
                logger.info(f"RINGX BENCH {name} {json.dumps(summ)}")
            except Exception as e:  # noqa: BLE001 - diagnostics only
                res[f"bench_{name}"] = f"{type(e).__name__}: {str(e)[:300]}"
                logger.warning(f"RINGX BENCH {name} failed: {res[f'bench_{name}']}")
            tmod.R2["time_ex"], _mrb.BENCH["on"] = False, 0
    # a70 s23: the moe_ring hop timeline: one more step of the last mring config with the gate's event stamps (per MoE
    # call and device: X hop k arrived, hop k's y written, accumulator parts arrived, end; us at 1.35 GHz from the
    # gate's start), medians / max over devices and MoE layers
    mr_names = [nm for nm in dict.fromkeys(ab.split(",")) if "mring" in nm and nm in outs]
    for mr_name in mr_names:
        from models.tt_dit.models.transformers.magi2 import moe_ring as mrst

        _mr_apply(mr_name)
        mrst.MR["on"], mrst.MR["stamp"], mrst.MR["stamps"] = True, 1, []
        import re as _re2

        _mv = _re2.search(r"mring\w*?v(\d+)", mr_name)  # ringx v<k>: the stamped step only with MR["diag"] = k
        mrst.MR["diag"] = int(_mv.group(1)) if _mv else 0
        mrst.MR["cstamp"], mrst.MR["cstamps"] = 1, []
        try:
            step()
            rows_st = []
            for t in mrst.MR["stamps"]:
                v = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).to(torch.int64)
                v = v.reshape(-1, 128) & 0xFFFFFFFF
                rows_st.append((v - v[:, :1]) % (1 << 32))
                ttnn.deallocate(t)
            st = torch.cat(rows_st).double() / 1350.0  # [calls * devices, 128] us
            nap = 8 * mrst.MR["parts"]
            ev = {"x_arrived": list(range(1, 8)), "y_written": list(range(8, 16)),
                  "a_fwd_arrived": list(range(16, 16 + nap)), "a_bwd_arrived": list(range(48, 48 + nap)), "end": [127]}
            tl = {}
            for k_, idx in ev.items():
                tl[k_ + "_median_us"] = [round(float(st[:, i].median()), 1) for i in idx]
                tl[k_ + "_max_us"] = [round(float(st[:, i].max()), 1) for i in idx]
            tl["calls_x_devices"] = int(st.shape[0])
            tl["end_mean_us"] = round(float(st[:, 127].mean()), 1)
            res[f"mring_timeline_{mr_name}"] = tl
            logger.info(f"R2 AB mring timeline {mr_name} {json.dumps(tl)}")
            if mrst.MR["cstamps"]:  # a70 s24: merged work cores, per core: deal k's experts E(k), combine C(k)
                g_ = mesh_device.compute_with_storage_grid_size()
                ncores = g_.x * g_.y
                gy_ = g_.y
                ylast_ = gy_ - 2 * 2 - int(bool(mrst.MR["split"]))  # (links 2: 4 senders in the last column)
                merged_ = bool(mrst.MR["merged"])
                crows_ = 0 if merged_ else mrst.MR["crows"]
                if merged_:  # the work cores: ids below the senders
                    ids = list(range(ncores - (gy_ - ylast_)))
                elif crows_:  # experts on the rows from crows
                    ids = [i for i in range(ncores) if i % gy_ >= crows_ and (i // gy_ < g_.x - 1 or i % gy_ < ylast_)]
                else:
                    ids = list(range(mrst.MR["ne"] or (g_.x - 1 - mrst.MR["ccols"]) * gy_))
                ne_ = len(ids)
                hopg = mrst.MR["hopg"] & 0xFE
                nd = 1 + bin(hopg).count("1")
                cs = []
                for t in mrst.MR["cstamps"]:
                    v = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).to(torch.int64)
                    v = (v.reshape(-1, ncores, 64)[:, ids] & 0xFFFFFFFF).reshape(-1, 64)
                    cs.append((v - v[:, :1]) % (1 << 32))
                    ttnn.deallocate(t)
                c_ = torch.cat(cs).double() / 1350.0  # [calls * devices * cores, 64] us from the writer's start
                y_ = c_[:, 1:1 + nd]
                cb_ = c_[:, 17:17 + nd] if merged_ else y_  # (separate cores: no combine, C = 0)
                # compute order with lag L: E0 .. E(L-1), then E(k), C(k-L) for k >= L, then the last L combines
                lag_ = max(1, mrst.MR["lag"])
                order = [("E", k) for k in range(min(lag_, nd))]
                for k in range(lag_, nd):
                    order += [("E", k), ("C", k - lag_)]
                order += [("C", k) for k in range(max(0, nd - lag_), nd)]
                if not merged_:
                    order = [("E", k) for k in range(nd)] + [("C", k) for k in range(nd)]
                e_d, c_d = [None] * nd, [None] * nd
                prev = torch.zeros(c_.shape[0], dtype=c_.dtype)
                for kind, k in order:
                    t_ = y_[:, k] if kind == "E" else cb_[:, k]
                    (e_d if kind == "E" else c_d)[k] = t_ - prev
                    prev = t_
                # per core id (median over calls x devices): the slowest cores' expert / combine busy time
                per_core_e = sum(e_d).reshape(-1, ne_).median(dim=0).values
                per_core_c = sum(c_d).reshape(-1, ne_).median(dim=0).values
                slow = torch.argsort(per_core_e, descending=True)[:12].tolist()
                row_of = torch.tensor([i % gy_ for i in ids])
                per_row = {int(rw): round(float(per_core_e[row_of == rw].median()), 1) for rw in sorted(set(row_of.tolist()))}
                ct = {"deals": nd, "rows": int(c_.shape[0]), "lag": lag_, "expert_cores": ne_,
                      "row_E_median_us": per_row,
                      "slowest_cores_E_us": {int(ids[i]): round(float(per_core_e[i]), 1) for i in slow},
                      "core_E_median_quartiles_us": [round(float(per_core_e.quantile(q)), 1) for q in (0.0, 0.25, 0.5, 0.75, 1.0)],
                      "core_C_median_quartiles_us": [round(float(per_core_c.quantile(q)), 1) for q in (0.0, 0.25, 0.5, 0.75, 1.0)],
                      "E_median_us": [round(float(x.median()), 1) for x in e_d],
                      "E_mean_us": [round(float(x.mean()), 1) for x in e_d],
                      "E_max_us": [round(float(x.max()), 1) for x in e_d],
                      "C_median_us": [round(float(x.median()), 1) for x in c_d],
                      "C_max_us": [round(float(x.max()), 1) for x in c_d],
                      "y_done_median_us": [round(float(y_[:, k].median()), 1) for k in range(nd)],
                      "c_done_median_us": [round(float(cb_[:, k].median()), 1) for k in range(nd)],
                      "end_median_us": round(float(cb_[:, nd - 1].median()), 1),
                      "end_max_us": round(float(cb_[:, nd - 1].max()), 1),
                      "busy_E_mean_us": round(float(sum(x.mean() for x in e_d)), 1),
                      "busy_C_mean_us": round(float(sum(x.mean() for x in c_d)), 1)}
                res[f"mring_cores_{mr_name}"] = ct
                logger.info(f"R2 AB mring cores {mr_name} {json.dumps(ct)}")
        except Exception as e:  # noqa: BLE001 - diagnostics only
            res[f"mring_timeline_error_{mr_name}"] = f"{type(e).__name__}: {e}"
            logger.warning(f"mring timeline failed: {res[f'mring_timeline_error_{mr_name}']}")
        mrst.MR["stamp"], mrst.MR["stamps"], mrst.MR["on"], mrst.MR["diag"] = 0, [], False, 0
        mrst.MR["cstamp"], mrst.MR["cstamps"] = 0, []
    # one untimed step each with ring2's per-device pairs read back: busiest / mean device per MoE layer
    from models.tt_dit.models.transformers.magi2 import ring_rs as rsmod2, ring_x as rxmod2

    rxmod2.RING["on"], rsmod2.RS["on"] = False, False  # (a70: the debug read is on the plain ring2 path)
    from models.tt_dit.models.transformers.magi2 import moe_ring as mrmod2

    mrmod2.MR["on"] = False
    for name in ("r2nb", "r2"):
        tmod.R2["on"], tmod.R2["balance"], tmod.R2["debug"], tmod.R2["debug_log"] = True, name == "r2", True, []
        step()
        ratios = []
        for e in tmod.R2["debug_log"]:
            p = torch.tensor(e["pairs_run"], dtype=torch.float64)
            ratios.append(float(p.max() / p.mean()))
        res[f"{name}_busiest_over_mean"] = [round(min(ratios), 3), round(sum(ratios) / len(ratios), 3), round(max(ratios), 3)]
        logger.info(f"R2 AB {name}: busiest / mean device pairs per MoE call min / mean / max {res[f'{name}_busiest_over_mean']}")
    tmod.R2["debug"] = False
    if os.environ.get("MAGI2_R2_AB_LP", "1") == "1":  # the low-precision configuration: lp_off / lp_r2 alternated
        model.set_low_precision(**model.low_precision_env())
        tmod.R2["on"] = False
        for m in model.moes():
            m._drop_fused()
        model.prepare_expert_weights()
        for name in ("lp_off", "lp_r2") * 3:
            on = name == "lp_r2"
            if on != tmod.R2["on"]:
                for m in model.moes():
                    m._drop_fused()
                tmod.R2["on"], tmod.R2["balance"] = on, True
                model.prepare_expert_weights()
            calls = tmod.R2["calls"]
            _, out = step()
            res.setdefault(name, []).extend(step()[0] for _ in range(n_steps))
            res.setdefault(f"{name}_engaged", tmod.R2["calls"] > calls)
            outs.setdefault(name, [tuple(t.clone() for t in o) for o in out])
            logger.info(f"R2 AB {name}: {res[name][-n_steps:]}")
        res["pcc_lp_r2_vs_lp_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs["lp_r2"], outs["lp_off"])
                                      for a, b in zip(o1, o2)]  # fmt: skip
        res["pcc_lp_off_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs["lp_off"], outs["off"])
                                    for a, b in zip(o1, o2)]  # fmt: skip
        res["pcc_lp_r2_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs["lp_r2"], outs["off"])
                                   for a, b in zip(o1, o2)]  # fmt: skip
    for name in outs:
        if name.startswith("r2") and name not in ("r2", "r2nb") and "r2" in outs:  # a67: bit-identical to r2 expected
            res[f"maxdiff_{name}_vs_r2"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[name], outs["r2"])
                                            for a, b in zip(o1, o2)]  # fmt: skip
            res[f"pcc_{name}_vs_r2"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[name], outs["r2"])
                                        for a, b in zip(o1, o2)]  # fmt: skip
        first = ab.split(",")[0]  # a70: every config vs the list's first (the baseline)
        if name != first and first in outs and not name.startswith("lp"):
            res[f"maxdiff_{name}_vs_{first}"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[name], outs[first])
                                                 for a, b in zip(o1, o2)]  # fmt: skip
            res[f"pcc_{name}_vs_{first}"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[name], outs[first])
                                             for a, b in zip(o1, o2)]  # fmt: skip
        if name != "off" and "off" in outs and not name.startswith("lp"):
            res[f"pcc_{name}_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[name], outs["off"])
                                         for a, b in zip(o1, o2)]  # fmt: skip
            res[f"maxdiff_{name}_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[name], outs["off"])
                                             for a, b in zip(o1, o2)]  # fmt: skip
    for name in list(res):
        if isinstance(res[name], list) and res[name] and isinstance(res[name][0], float) and not name.startswith(("pcc", "max")):
            res[f"{name}_min"] = min(res[name])
    tmod.R2["on"] = False
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "r2_ab.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    logger.info(f"R2 AB SUMMARY {json.dumps(res, default=str)}")


@MESH
@pytest.mark.timeout(1200)
def test_full_size_lp_ab(mesh_device):
    """a64: same-job A/B of low-precision configurations at full size (test_full_size_step_time's CFG step, untraced):
    lossless first (warm-up + MAGI2_AB_REPS timed steps, its output the reference), then each configuration of
    MAGI2_LP_AB ("name:KEY=v+KEY=v;name2:...", keys as low_precision_env's MAGI2_LP_* without the prefix; the first
    is the LP reference; irreversible ones such as BF4 last) warmed up once, then MAGI2_AB_REPS rounds over all
    configurations in turn (alternated). Per configuration: step times, and the output's PCC / relative RMSE vs
    lossless and vs the first LP configuration. Writes lp_ab.json."""
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
    specs = [tuple(s.split(":", 1)) for s in os.environ.get("MAGI2_LP_AB", "default:").split(";") if ":" in s]
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return round(time.time() - t0, 4), [tuple(t.clone().float() for t in o) for o in out]

    def compare(outs, ref):
        res = []
        for o1, o2 in zip(outs, ref):
            for a, b in zip(o1, o2):
                a, b = a.double().flatten(), b.double().flatten()
                pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
                res.append({"pcc": round(pcc, 6), "rel_rmse": round(float((a - b).pow(2).mean().sqrt() / b.std()), 5)})
        return res

    res = {"tokens": [s.n for s in seqs], "lossless": {"times": []}}
    step()  # warm-up
    for _ in range(reps):
        dt, ref = step()
        res["lossless"]["times"].append(dt)
    logger.info(f"LP AB lossless {res['lossless']}")

    def apply(spec):
        model.set_low_precision(**model.low_precision_env(spec))
        model.prepare_expert_weights()

    outs = {}
    irreversible = lambda s: "BF4=" in s  # noqa: E731  (bf4 weights stay: measured after the alternated rounds)

    def warm(name, spec):
        try:
            apply(spec)
            res[name] = {"spec": spec, "config": dict(model.low_precision), "times": [], "first_s": step()[0]}
            return True
        except Exception as e:  # noqa: BLE001 - recorded, the others still run
            res[name] = {"spec": spec, "error": f"{type(e).__name__}: {e}"}
            logger.warning(f"LP AB {name} failed: {res[name]['error']}")
            return False

    live = [(n, s) for n, s in specs if not irreversible(s) and warm(n, s)]
    for _ in range(reps):
        for name, spec in live:
            apply(spec)
            dt, outs[name] = step()
            res[name]["times"].append(dt)
            logger.info(f"LP AB {name}: {dt:.4f} s")
    for name, spec in specs:
        if irreversible(spec) and warm(name, spec):
            for _ in range(reps):
                dt, outs[name] = step()
                res[name]["times"].append(dt)
                logger.info(f"LP AB {name}: {dt:.4f} s")
            live.append((name, spec))
    for name, _ in live:
        r = res[name]
        r["mean_s"] = round(sum(r["times"]) / len(r["times"]), 4)
        r["vs_lossless"] = compare(outs[name], ref)
        r["vs_first_lp"] = compare(outs[name], outs[live[0][0]])
        logger.info(f"LP AB {name}: mean {r['mean_s']} s, vs lossless {r['vs_lossless']}")
    res["lossless"]["mean_s"] = round(sum(res["lossless"]["times"]) / reps, 4)
    logger.info(f"LP AB {json.dumps(res, default=str)}")
    with open(os.path.join(out_dir, "lp_ab.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)


@MESH
@pytest.mark.timeout(900)
def test_full_size_router_ab(mesh_device):
    """a60: same-job A/B of the router logits route at full size (test_full_size_step_time's lossless CFG step,
    untraced): the exact SFPU kernel (MAGI2_ROUTER_FPU off) vs the matrix-unit route (router_fpu.py), alternated
    MAGI2_AB_REPS times (default 3) after a warm-up of each; outputs on vs off compared. Writes router_ab.json."""
    from models.tt_dit.models.transformers.magi2 import router_fpu as rf

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
    rf.RCMP["n"] = 0  # (the comparison hook would add host time to the timed steps)
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

    def step(on):
        rf.FPU["on"] = on
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, [tuple(t.clone() for t in o) for o in out]

    res = {"off": [], "on": []}
    outs = {False: step(False)[1], True: step(True)[1]}  # warm-up (compile) of both
    step(False)
    for _ in range(reps):
        for on in (False, True):
            dt, outs[on] = step(on)
            res["on" if on else "off"].append(round(dt, 4))
            logger.info(f"ROUTER AB fpu={on}: {dt:.4f} s")
    rf.FPU["on"] = os.environ.get("MAGI2_ROUTER_FPU", "1") == "1"
    cmp = []
    for o1, o2 in zip(outs[False], outs[True]):
        for a, b in zip(o1, o2):
            a, b = a.double().flatten(), b.double().flatten()
            cmp.append({"pcc": float(torch.corrcoef(torch.stack([a, b]))[0, 1]), "max_diff": float((a - b).abs().max())})
    res.update(mean_off=sum(res["off"]) / reps, mean_on=sum(res["on"]) / reps, outputs_on_vs_off=cmp,
               tokens=[s.n for s in seqs])  # fmt: skip
    logger.info(f"ROUTER AB {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "router_ab.json"), "w") as f:
        json.dump(res, f, indent=1)


@MESH
@pytest.mark.timeout(900)
def test_sdpa_ab_step_time(mesh_device):
    """Same-job A/B of the ring SDPA config: one CFG step (cond + uncond in one pass, untraced) at each clip length in
    MAGI2_AB_SECONDS (default "1,10": test and full size), real weights, random text features; the fixed config
    (MAGI2_SDPA unset: 128 / 256) vs auto (sdpa_auto_chunks, k MAGI2_AB_SDPA_K, default 512), off / on / off.
    Outputs on vs off: PCC and max diff. Writes sdpa_ab.json."""
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    attns = [layer.attention for layer in model.block.layers]
    k_auto = int(os.environ.get("MAGI2_AB_SDPA_K", "512"))

    def set_auto(on):
        for a in attns:
            a.sdpa_auto, a.sdpa_auto_k, a._sdpa_configs = on, k_auto, {}

    summary = {}
    for seconds in [float(s) for s in os.environ.get("MAGI2_AB_SECONDS", "1,10").split(",") if s]:
        (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
        gen = torch.Generator().manual_seed(SEED)
        texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
        tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
        ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
        seqs = [model.sequence((t_len, h, w), n_audio, n) for n in TEXT_TOKENS]
        rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
        pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)

        def step():
            t0 = time.time()
            out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
            ttnn.synchronize_device(mesh_device)
            return time.time() - t0, out

        res, outs = {"tokens": [s.n for s in seqs], "off": [], "on": []}, {}
        for on in (False, True, False):
            set_auto(on)
            step()  # compile
            res["on" if on else "off"] += [step()[0] for _ in range(2)]
            outs.setdefault(on, [tuple(t.clone() for t in o) for o in step()[1]])
            if on:
                res["configs"] = {r: [pc.q_chunk_size, pc.k_chunk_size, str(pc.compute_with_storage_grid_size)]
                                  for r, (pc, _) in attns[0]._sdpa_configs.items()}  # fmt: skip
        res["pcc_on_vs_off"] = [round(_pcc(a, b), 7) for o1, o2 in zip(outs[True], outs[False]) for a, b in zip(o1, o2)]
        res["max_diff_on_vs_off"] = [float((a - b).abs().max()) for o1, o2 in zip(outs[True], outs[False])
                                     for a, b in zip(o1, o2)]  # fmt: skip
        res["off_min_s"], res["on_min_s"] = min(res["off"]), min(res["on"])
        summary[str(seconds)] = res
        logger.info(f"SDPA AB {seconds} s {json.dumps(res, default=str)}")
    set_auto(False)
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sdpa_ab.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    logger.info(f"SDPA AB SUMMARY {json.dumps(summary, default=str)}")


@MESH
@pytest.mark.timeout(900)
def test_text_encoder_time(mesh_device):
    """Text encoder load (from its weight cache) and encode time for the test prompts: part of the pipeline test's
    time budget."""
    t0 = time.time()
    pipe = Magi2Pipeline(mesh_device, _ckpt(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    logger.info(f"TEXT ENCODER TIME {json.dumps({**pipe.timings, 'total_s': time.time() - t0})}")


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_magi2(mesh_device):
    _pipeline(mesh_device, PROMPT, CLIP_TEXT, os.environ.get("MAGI2_OUTPUT", "magi2_output"))


@MESH
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("prompt_name", ["fox_t2v", "apple_t2v"])
@pytest.mark.parametrize("lp_name, lp_spec", [  # MAGI2_LP_PIPE_SPECS="name:KEY=v+KEY=v;name2:...": configurations in turn
    tuple(item.split(":", 1)) for item in os.environ.get("MAGI2_LP_PIPE_SPECS", "default:").split(";") if ":" in item])
def test_pipeline_magi2_low_precision(mesh_device, prompt_name, lp_name, lp_spec, monkeypatch):
    """The pipeline test in the low-precision configuration (MAGI2_LOW_PRECISION=1, MAGI2_LP_* knobs, or each
    MAGI2_LP_PIPE_SPECS entry) on prompts/<prompt_name>.txt, output in <MAGI2_OUTPUT>_lp_<prompt_name>[_<lp_name>]:
    a same-job A/B with test_pipeline_magi2."""
    monkeypatch.setenv("MAGI2_LOW_PRECISION", "1")
    monkeypatch.setenv("MAGI2_LP_SPEC", lp_spec)
    with open(os.path.join(PROMPT_DIR, f"{prompt_name}.txt")) as f:
        prompt = f.read().strip()
    core = [line.split(":", 1)[1] for line in prompt.splitlines() if line.startswith("core_caption:")]
    suffix = "" if lp_name == "default" else f"_{lp_name}"
    out_dir = f"{os.environ.get('MAGI2_OUTPUT', 'magi2_output')}_lp_{prompt_name}{suffix}"
    _pipeline(mesh_device, prompt, core[0].strip() if core else prompt, out_dir)


def _pipeline(mesh_device, prompt: str, clip_text: str, out_dir: str) -> None:
    PROMPT, CLIP_TEXT = prompt, clip_text  # noqa: N806 - the module-level names, per call
    ckpt = _ckpt()
    t_start = time.time()
    full = os.environ.get("MAGI2_FULL") == "1"
    seconds = FULL_SECONDS if full else float(os.environ.get("MAGI2_SECONDS", TEST_SECONDS))
    steps = int(os.environ.get("MAGI2_STEPS", "100"))
    os.makedirs(out_dir, exist_ok=True)

    pipe = Magi2Pipeline(mesh_device, ckpt, text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    saved = os.environ.get("MAGI2_LATENTS")
    if saved:
        latents = torch.load(saved)
        latent, audio_latent, steps = latents["video_latent"], latents["audio_latent"], latents.get("steps", steps)
    else:
        text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
        logger.info(f"TEXT TOKENS prompt / negative: {text.shape[-2]} / {null_text.shape[-2]}")
        pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
        latent, audio_latent = pipe.sample(text, null_text, seconds=seconds, width=WIDTH, height=HEIGHT,
                                           num_inference_steps=steps, seed=SEED)  # fmt: skip
        torch.save({"video_latent": latent, "audio_latent": audio_latent, "steps": steps},
                   os.path.join(out_dir, "latents.pt"))  # fmt: skip
        moe_stats = [m.stats[-1] for m in _moes(pipe.transformer) if m.stats]  # none on the fused path
        logger.info(f"MoE (rows, max expert load, rows run, pairs), last call per layer: {moe_stats}")
        regathers = [m.regathers for m in _moes(pipe.transformer)]
        logger.info(f"MoE expert re-rankings (weight gathers) per layer over {2 * steps} calls: {regathers}")
        moes = _moes(pipe.transformer)
        logger.info(f"MoE speculative capacities: {moes[0].spec_redos} passes run again after an overflow, "
                    f"{sum(m.replans for m in moes)} replans over all layers")  # fmt: skip
        pipe.transformer.deallocate_weights()
    pipe.load_vae()
    frames = pipe.decode_video(latent)
    logger.info(f"video {frames.shape}, timings {pipe.timings}")
    try:
        from models.tt_dit.utils.video import export_to_video

        export_to_video(frames, os.path.join(out_dir, "magi2_t2v.mp4"), fps=int(round(pipe.config.fps)))
    except Exception as e:  # noqa: BLE001
        logger.warning(f"video export failed: {e}")
    try:
        pipe.load_audio_decoder()
        _save_audio(out_dir, pipe.decode_audio(audio_latent), pipe.audio_sample_rate)
    except Exception as e:  # noqa: BLE001 - audio is not part of the CLIP check; recorded, not asserted
        logger.warning(f"audio decode failed: {type(e).__name__}: {e}")
    total = time.time() - t_start

    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    indices = np.linspace(0, frames.shape[0] - 1, min(8, frames.shape[0]), dtype=int)
    clip = CLIPEncoder()
    scores = []
    for i in indices:
        img = Image.fromarray(frames[i])
        img.save(os.path.join(out_dir, f"frame_{i:03d}.png"))
        scores.append(clip.get_clip_score(CLIP_TEXT, img).item() * 100.0)
    mean = sum(scores) / len(scores)
    # Per-frame health (flicker, saturation): mean RGB, fraction of clipped channels per output frame; latent std
    # and mean per latent frame.
    f32 = frames.astype(np.float32)
    lat = latent.float()
    while lat.dim() > 4:  # [C, T, H, W]
        lat = lat[0]
    frame_stats = {
        "rgb_mean": f32.mean(axis=(1, 2)).round(2).tolist(),
        "clipped_frac": ((frames == 0) | (frames == 255)).mean(axis=(1, 2, 3)).round(4).tolist(),
        "latent_std_per_t": [round(lat[:, t].std().item(), 4) for t in range(lat.shape[1])],
        "latent_mean_per_t": [round(lat[:, t].mean().item(), 4) for t in range(lat.shape[1])],
    }
    summary = {"prompt": PROMPT, "clip_text": CLIP_TEXT, "seconds": seconds, "width": WIDTH, "height": HEIGHT, "steps": steps,
               "frames": list(frames.shape), "frame_indices": indices.tolist(), "clip_scores": scores,
               "clip_mean": mean, "clip_floor": CLIP_FLOOR, "timings": pipe.timings, "frame_stats": frame_stats,
               "pipeline_s_after_device_open": total}  # fmt: skip
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    logger.info(f"CLIP scores {[round(s, 2) for s in scores]}, mean {mean:.2f} (floor {CLIP_FLOOR}); {total:.0f} s")
    assert mean >= CLIP_FLOOR, f"mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"


@MESH
@pytest.mark.timeout(2400)
def test_preview_real_velocity(mesh_device):
    """The whole preview DiT as the pipeline runs it (tensorbin cache, single passes and the batched CFG pass) on the
    inputs of test_preview_real_step (MAGI2_REAL_DIR/velocity_<cond|uncond><step>.pt, step MAGI2_REAL_VEL_STEP,
    default 0), vs that test's CPU reference velocity. Recorded, not asserted; skipped until both passes exist."""
    d, step = os.environ.get("MAGI2_REAL_DIR"), os.environ.get("MAGI2_REAL_VEL_STEP", "0")
    paths = [os.path.join(d or "", f"velocity_{k}{step}.pt") for k in ("cond", "uncond")]
    done = os.path.join(d or "", f"model_velocity_{step}.json")
    if not d or not all(os.path.exists(p) for p in paths) or os.path.exists(done):
        pytest.skip("needs test_preview_real_step's cond and uncond velocities (and not done yet)")
    cond, uncond = (torch.load(p) for p in paths)
    inp = cond["inputs"]
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model = pipe.transformer
    seqs = [model.sequence(tuple(inp["thw"]), inp["audio"].shape[0], r["inputs"]["text"].shape[0]) for r in (cond, uncond)]
    rows = [model.prepare_text(s, r["inputs"]["text"]) for s, r in zip(seqs, (cond, uncond))]
    out = {}
    single = [model(s, r, inp["video"], inp["audio"], inp["t"]) for s, r in zip(seqs, rows)]
    pair = PreviewSequencePair(*seqs)
    batched = model.forward_cfg(pair, model.pair_text_rows(rows), inp["video"], inp["audio"], inp["t"])
    for mode, res in (("single", single), ("batched", batched)):
        for (v, a), ref, k in zip(res, (cond, uncond), ("cond", "uncond")):
            out[f"{mode}_{k}_video"] = _pcc(v, ref["video_ref"])
            out[f"{mode}_{k}_audio"] = _pcc(a, ref["audio_ref"])
            out[f"{mode}_{k}_video_vs_chain"] = _pcc(v, ref["video_chain"])
        (vc, _), (vu, _) = res
        out[f"{mode}_cfg_video"] = _pcc(vu + 5.0 * (vc - vu),
                                        uncond["video_ref"] + 5.0 * (cond["video_ref"] - uncond["video_ref"]))  # fmt: skip
        out[f"{mode}_std_video_cond"] = float(vc.std())
    out["ref_std_video_cond"] = float(cond["video_ref"].std())
    # Repeated batched calls on the same input (as the pipeline's later steps reuse the MoE plans / weights): the same
    # velocity, and sane MoE loads, every time (the lead saw degenerate loads after the first pipeline steps).
    for r in range(3):
        (vc, _), (vu, _) = model.forward_cfg(pair, model.pair_text_rows(rows), inp["video"], inp["audio"], inp["t"])
        out[f"repeat{r}_cond_vs_first"] = _pcc(vc, batched[0][0])
        out[f"repeat{r}_finite"] = bool(torch.isfinite(vc).all() and torch.isfinite(vu).all())
        out[f"repeat{r}_moe_stats_first3"] = [str(m.stats[-1]) for m in _moes(model)[:3] if m.stats]
        try:
            out[f"repeat{r}_max_expert_load"] = max(int(m.stats[-1][1]) for m in _moes(model))
        except (TypeError, ValueError, IndexError):
            pass
    logger.info(f"REAL MODEL VELOCITY step {step}: {json.dumps(out)}")
    with open(done, "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------- refiner (opt-in 1088x1920 stage)


def _refiner_cache() -> str | None:
    return os.environ.get("MAGI2_REFINER_CACHE")


@MESH
@pytest.mark.timeout(2700)
def test_build_refiner_cache(mesh_device):
    """Converts the refiner checkpoint (`refiner/`, 13 GB) once and writes its tensorbin cache (MAGI2_REFINER_CACHE)."""
    cache = _refiner_cache()
    if not cache:
        pytest.skip("set MAGI2_REFINER_CACHE")
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_refiner(cache)
    assert pipe.refiner.cache_exists(cache)


@MESH_R
@pytest.mark.timeout(1200)
def test_refiner_pass_time(mesh_device):
    """One refiner CFG pass (cond and uncond) at the refined test size (1 s: 7 latent frames at 68x120, 57,120 video
    tokens) with the real weights and random text features: load time, first pass, warm passes, and each layer kind
    (multi-modality / single) synchronized."""
    seconds = float(os.environ.get("MAGI2_SECONDS", TEST_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_refiner(_refiner_cache())
    model = pipe.refiner
    (t_len, _, _), _ = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(thw[0] * thw[1] * thw[2], pipe.config.z_dim, generator=gen)
    t0 = time.time()
    seqs = [model.sequence(thw, n) for n in TEXT_TOKENS]
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    setup_s = time.time() - t0
    logger.info(f"refiner test size {seconds} s: latent {thw}, tokens {[s.n for s in seqs]}, "
                f"rows per device {seqs[0].rows.rows_per_shard}, k chunk {seqs[0].k_chunk}")  # fmt: skip

    def cfg_pass():
        t0 = time.time()
        outs = [model(s, r, tv) for s, r in zip(seqs, rows)]
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, outs

    first, outs = cfg_pass()
    passes = [cfg_pass()[0] for _ in range(2)]
    finite = all(bool(torch.isfinite(o).all()) for o in outs)

    times: dict[str, list[float]] = {}
    originals = []
    for i, layer in enumerate(model.layers):
        fwd = layer.forward

        def timed(*a, _fwd=fwd, _kind="mm" if i in (0, 1, 28, 29) else "single", **k):
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            out = _fwd(*a, **k)
            ttnn.synchronize_device(mesh_device)
            times.setdefault(_kind, []).append(time.time() - t0)
            return out

        originals.append((layer, fwd))
        layer.forward = timed
    model(seqs[0], rows[0], tv)
    for layer, fwd in originals:
        layer.forward = fwd

    summary = {
        "seconds": seconds, "latent_thw": list(thw), "tokens": [s.n for s in seqs],
        "rows_per_device": seqs[0].rows.rows_per_shard, "k_chunk": seqs[0].k_chunk,
        "load_s": pipe.timings["refiner_load_s"], "sequence_setup_s": setup_s, "first_cfg_pass_s": first,
        "cfg_pass_s": passes, "outputs_finite": finite, "velocity_std": [float(o.std()) for o in outs],
        "layer_ms": {k: [round(1000 * min(v), 1), round(1000 * sum(v) / len(v), 1), len(v)] for k, v in times.items()},
        "estimate_5_steps_s": 5 * min(passes),
    }  # fmt: skip
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "refiner_pass_time.json"), "w") as f:
        json.dump(summary, f, indent=1)
    logger.info(f"PASS TIME refiner {json.dumps(summary)}")
    assert finite


def _refiner_state():
    """a51: the module-level refiner switches (RF, rows IO, MM_BIG table, gather buffers), to restore after an A/B:
    ending on _refiner_switch('base') left later tests of the same session (the refined pipeline) on the stage-2
    path."""
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as om
    from models.tt_dit.models.transformers.magi2 import refiner_rows as rr
    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as rm

    saved = [(d, dict(d)) for d in (rm.RF, rr.IO, lm.MM_BIG_CFG, lm.MMRS, om.GATHER_BUFFERS, om.SIDE_CFG, lm.LIN_FID)]
    env = {k: os.environ.get(k) for k in ("MAGI2_RF_TIMING", "TT_SPARSE_RING_KV_CHAINS", "TT_SPARSE_RING_GQA_SHARE",
                                         "TT_SPARSE_RING_SIDE_REMOTE", "TT_SPARSE_RING_BALANCE_L1",
                                         "TT_SPARSE_RING_DIAG", "TT_SPARSE_RING_KV_ONEBAR")}

    def restore():
        for d, v in saved:
            d.clear()
            d.update(v)
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return restore


def _refiner_switch(cfg: str, model=None) -> None:
    """a45 refiner A/B configurations: '+'-joined tokens. base (all off), rf (MAGI2_RF fast layer), hpc<N> (q heads
    per sparse_ring_sdpa call), mmrs (fused matmul + reduce-scatter), mm (minimal_matmul), addss (fused residual
    add + sumsq), rows (row-split layout); lp2 / lp0 (low precision, bf8 weights, HiFi2 / LoFi linears and
    attention; irreversible: put them last); hifi4 (a74: the lossless linears at HiFi4 instead of the HiFi2 default;
    unknown tokens such as r1 / r2 are ignored: repeats of a configuration for an alternated A/B)."""
    toks0 = set(cfg.split("+"))
    if model is not None and not (toks0 & {"lp2", "lp0"}) and getattr(model, "low_precision", None) is None:
        from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm0

        lm0.set_linear_fidelity(model, "hifi4" in toks0 or os.environ.get("MAGI2_HIFI4", "0") == "1")
    if model is not None and (toks0 & {"lp2", "lp0"}):
        f = ttnn.MathFidelity.LoFi if "lp0" in toks0 else ttnn.MathFidelity.HiFi2
        # a64: lpax (approximate exp in the window attention), lpbf4 (MLP weights bf4), lpbf4all (all linears bf4;
        # bf4 is irreversible: put it last)
        ax = "lpax" in toks0
        bf4 = ["up_gate_proj", "down_proj"] if "lpbf4" in toks0 else (["linear", "proj"] if "lpbf4all" in toks0 else [])
        lp = getattr(model, "low_precision", None)
        if (lp is None or lp.get("fidelity") != str(f) or lp.get("sdpa_approx", False) != ax
                or (bf4 and lp.get("bf4_linears", []) != bf4)):  # fmt: skip
            model.set_low_precision(fidelity=f, sdpa_fidelity=f, bf8_weights=True, sdpa_approx=ax, bf4_linears=bf4)
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as rm

    toks = set(cfg.split("+"))
    rm.RF["on"] = "rf" in toks
    rm.RF["hpc"] = next((int(t[3:]) for t in toks if t.startswith("hpc")), 4)
    rm.RF["mm"] = "mm" in toks
    rm.RF["addss"] = "addss" in toks
    rm.RF["rows"] = "rows" in toks
    rm.RF["nochain"] = "nochain" in toks
    rm.RF["syncattn"] = "syncattn" in toks
    # a51: gqa (sparse_ring_sdpa on the unrepeated kv heads; one call of 8 heads unless hpc<N>), bs128 (sparse block
    # 128 = Q chunk 128; sequences are rebuilt by test_refiner_ab)
    rm.RF["gqa"] = "gqa" in toks
    if rm.RF["gqa"] and not any(t.startswith("hpc") for t in toks):
        rm.RF["hpc"] = 8
    rm.RF["bs"] = 128 if "bs128" in toks else 64
    rm.RF["spread"] = "spread" in toks
    rm.RF["share"] = "share" in toks
    rm.RF["qkva2a"] = "qkva2a" in toks
    rm.RF["kv8"] = "kv8" in toks  # a51 (low precision): K / V of the attention in bfloat8_b
    rm.RF["mmsplit"] = "mmsplit" in toks  # a51: multi-modality linears split (sequences rebuilt by test_refiner_ab)
    rm.RF["side"] = "side" in toks  # a63: text queries as split-key side queries (sequences rebuilt by test_refiner_ab)
    rm.RF["gexp"] = "gexp" in toks  # a66: compact gate + gate multiply with the per-head broadcast in its reader
    rm.RF["swfuse"] = "swfuse" in toks  # a66: up/gate linear + swiglu7 in one minimal_matmul
    rm.RF["srem"] = "srem" in toks  # a66: cross-device load balancing with side queries
    rm.RF["bal"] = "bal" in toks  # a66: load balancing with the balance scratch in L1 (on at full size)
    rm.RF["sbal"] = "sbal" in toks  # a66: window rows swapped between shards for equal attention work
    # a73: band<N> (windows in bands of N rows, column-major; sequences rebuilt by test_refiner_ab)
    rm.RF["band"] = next((int(t[4:]) for t in toks if t.startswith("band") and t[4:].isdigit()), 0)
    os.environ["TT_SPARSE_RING_DIAG"] = "1" if "diagnokv" in toks else "0"  # a73 diagnosis (wrong output)
    rm.RF["kv1"] = "kv1" in toks  # a73: K and V reads of a piece under one barrier
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as om

    # a73: wsplit (cores get equal attention work, GQA share only), wcap<N> (at most N units per core)
    om.WSPLIT["on"] = "wsplit" in toks
    om.NEED["on"] = "need" in toks  # a73: first pass waits only for the K/V shards a device reads
    om.WSPLIT["cap"] = next((int(t[4:]) for t in toks if t.startswith("wcap") and t[4:].isdigit()), 48)
    from models.tt_dit.models.transformers.magi2 import a36_kernels as a36k_

    a36k_.A36["qkrmg"] = "qkrmg" in toks  # a73: qk_norm_rope row-tile-major with GQA k (cos / sin read once)
    a36k_.A36["gexpc"] = "gexpc" in toks  # a73: gate_mul_g's gate tile copied in L1 per head (with gexp)

    om.GATHER_BUFFERS["own"] = "sharedbuf" not in toks
    om.SIDE_CFG["fuse"] = "sidefuse" in toks  # a66: side stats inline + one merge kernel
    from models.tt_dit.models.transformers.magi2 import refiner_rows as rr

    rr.IO["rm"] = "tileio" not in toks
    rr.IO["vio"] = "vio" in toks  # a51
    rr.MMFILL["on"] = "mmfill" in toks  # a73: mmsplit text products written in place (no slices / concat)
    rr.set_mm_big("mmbig" in toks)  # a51
    if "timing" in toks:
        os.environ["MAGI2_RF_TIMING"] = "1"
    else:
        os.environ.pop("MAGI2_RF_TIMING", None)
    rm.RF["kc"] = next((int(t[2:]) for t in toks if t.startswith("kc") and t[2:].isdigit()), 0)
    g = next((t[4:] for t in toks if t.startswith("grid")), "")  # grid10x10
    rm.RF["grid"] = tuple(int(v) for v in g.split("x")) if g else None
    if model is not None and hasattr(model, "_seq_kc"):  # layer-level tests call the layers directly
        model._set_k_chunk(rm.RF["kc"] or model._seq_kc, rm.RF["bs"])
    lm.MMRS["on"] = "mmrs" in toks


@MESH_R
@pytest.mark.timeout(1200)
def test_refiner_ab(mesh_device):
    """Same-job A/B of refiner configurations (MAGI2_RF_AB, comma-separated, see _refiner_switch; the first is the
    reference) at MAGI2_SECONDS (default 10 s): per configuration one warm-up CFG pass, then MAGI2_AB_PASSES timed CFG
    passes (cond + uncond), and the velocity's PCC / max diff vs the first configuration."""
    spec = os.environ.get("MAGI2_RF_AB", "base:rf")  # ':' also (sbatch --export splits ',')
    # a queued job's list can be replaced by <stage>/workers/a45-refiner/ab_configs.txt (stage = MAGI2_OUTPUT/../..)
    # (a51: MAGI2_AB_WORKER names the worker folder, default a45-refiner)
    ab_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.environ.get("MAGI2_OUTPUT", ".")))),
                           "workers", os.environ.get("MAGI2_AB_WORKER", "a45-refiner"), "ab_configs.txt")  # fmt: skip
    if os.path.exists(ab_file) and os.environ.get("MAGI2_RF_AB_NOFILE") != "1":
        spec = open(ab_file).read().strip() or spec
    configs = re.split(r"[,:]", spec)
    n_pass = int(os.environ.get("MAGI2_AB_PASSES", "2"))
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_refiner(_refiner_cache())
    model = pipe.refiner
    (t_len, _, _), _ = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(thw[0] * thw[1] * thw[2], pipe.config.z_dim, generator=gen)
    seqs = [model.sequence(thw, n) for n in TEXT_TOKENS]
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    logger.info(f"refiner A/B {configs} at {seconds} s: latent {thw}, tokens {[s.n for s in seqs]}, "
                f"rows per device {seqs[0].rows.rows_per_shard}")  # fmt: skip

    fwd_times: list = []  # a51: per-forward (cond, uncond) wall times of the last pass

    def cfg_pass():
        t0 = time.time()
        outs = []
        fwd_times.clear()
        for s, r in zip(seqs, rows):
            t1 = time.time()
            outs.append(model(s, r, tv))  # host output: synchronous
            fwd_times.append(round(time.time() - t1, 3))
        ttnn.synchronize_device(mesh_device)
        return time.time() - t0, outs

    # A hang ends the job fast: a watchdog thread exits the process after MAGI2_AB_STALL s (default 240) without
    # progress (each layer of a configuration's first pass is synchronized and logged; each pass counts too).
    import threading

    beat = {"t": time.time(), "what": "start"}
    stall = float(os.environ.get("MAGI2_AB_STALL", "240"))

    def watchdog():
        while not beat.get("done"):  # a63: ends with the test (later tests of the session may run long)
            time.sleep(10)
            if not beat.get("done") and time.time() - beat["t"] > stall:
                logger.error(f"REFINER AB STALL: no progress for {stall:.0f} s after {beat['what']}; exiting")
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()

    def first_pass(cfg):
        """cfg_pass with each layer synchronized and logged (memory / hang diagnosis at full size)."""
        originals = []
        for i, layer in enumerate(model.layers):
            fwd = layer.forward

            def logged(*a, _fwd=fwd, _i=i, **k):
                out = _fwd(*a, **k)
                ttnn.synchronize_device(mesh_device)
                beat.update(t=time.time(), what=f"{cfg} layer {_i}")
                if _i in (0, 1, 2, 29):
                    logger.info(f"REFINER AB progress {cfg}: layer {_i} done")
                return out

            originals.append((layer, fwd))
            layer.forward = logged
        from models.tt_dit.models.transformers.magi2 import refiner_rows as rr

        rows_fwd = rr.layer_forward_rows

        def rows_logged(layer, *a, **k):
            out = rows_fwd(layer, *a, **k)
            ttnn.synchronize_device(mesh_device)
            beat.update(t=time.time(), what=f"{cfg} rows layer")
            return out

        rr.layer_forward_rows = rows_logged
        try:
            return cfg_pass()
        finally:
            rr.layer_forward_rows = rows_fwd
            for layer, fwd in originals:
                layer.forward = fwd

    results, ref_out = {}, None
    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as rm_

    restore = _refiner_state()
    for cfg in configs:
        _refiner_switch(cfg, model)
        # a51: the block size and the text spread fix the row layout: new sequences
        want_parts = pipe.layout.tp if (rm_.RF["spread"] and rm_.RF.get("mmsplit")) else 1
        if (seqs[0].rows.block, seqs[0].rows.spread_tail, seqs[0].rows.spread_parts,
                getattr(seqs[0].rows, "side", False), getattr(seqs[0].rows, "balance_shards", False),
                getattr(seqs[0].rows, "band", 0)) != (
                rm_.RF["bs"], rm_.RF["spread"], want_parts, bool(rm_.RF.get("side")),
                bool(rm_.RF.get("sbal")), rm_.RF.get("band", 0) if rm_.RF.get("band", 0) > 1 else 0):  # fmt: skip
            # a66: the old sequences' device tensors freed first (256064: DRAM out of memory with both sets alive)
            import gc

            seqs = rows = None
            gc.collect()
            seqs = [model.sequence(thw, n) for n in TEXT_TOKENS]
            rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
        beat.update(t=time.time(), what=f"{cfg} switch")
        try:
            first, outs = first_pass(cfg)
            beat.update(t=time.time(), what=f"{cfg} first pass")
            times = []
            if "once" in cfg.split("+"):  # one (per-layer synchronized) pass only: its time is the measurement
                times = [first]
            for _ in range(0 if times else n_pass):
                times.append(cfg_pass()[0])
                beat.update(t=time.time(), what=f"{cfg} timed pass")
        except Exception as e:  # noqa: BLE001 - one configuration failing does not stop the others
            logger.exception(f"REFINER AB {cfg} failed")
            results[cfg] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "finite": True}
            continue
        res = {"first_s": round(first, 3), "cfg_pass_s": [round(t, 3) for t in times],
               "finite": all(bool(torch.isfinite(o).all()) for o in outs), "fwd_s": list(fwd_times)}  # fmt: skip
        if ref_out is None:
            ref_out = outs
        else:
            for i, (a, b) in enumerate(zip(outs, ref_out)):
                a, b = a.double().flatten(), b.double().flatten()
                ac, bc = a - a.mean(), b - b.mean()
                res[f"pcc{i}"] = round(float((ac @ bc) / (ac.norm() * bc.norm() + 1e-300)), 6)
                res[f"maxdiff{i}"] = round(float((a - b).abs().max()), 4)
        results[cfg] = res
        logger.info(f"REFINER AB {cfg}: {json.dumps(res)}")
    beat["done"] = True
    restore()  # a51: back to the session's switches (was _refiner_switch("base"))
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "refiner_ab.json"), "w") as f:
        json.dump({"seconds": seconds, "latent_thw": list(thw), "results": results}, f, indent=1)
    logger.info(f"REFINER AB SUMMARY {json.dumps(results)}")
    assert all(r["finite"] for r in results.values())


@MESH_R
@pytest.mark.timeout(1500)
def test_refiner_attn_bench(mesh_device):
    """a45: the refiner's window attention (sparse_ring_sdpa) alone at MAGI2_SECONDS (default 10 s), random q / k / v
    (cond sequence's geometry), per variant in MAGI2_ATTN_VARIANTS / <stage>/workers/a45-refiner/attn_variants.txt
    (';'-separated, each 'k=v,...': h heads per call, gx / gy worker grid, bm blocks-per-shard multiple, kc K chunk,
    qbp q_blocks_per_pass): time per call and PCC vs the first variant (outputs compared in token order)."""
    import math

    from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_setup
    from models.tt_dit.models.transformers.magi2.ops_magi2 import SPARSE_BLOCK, RefinerWindowLayout
    from models.tt_dit.utils import tensor
    from models.tt_dit.models.transformers.magi2.reference_magi2 import RefinerWindowGeometry
    from models.tt_dit.models.transformers.magi2.transformer_magi2_refiner import BLOCK_SIZES, RADIUS

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    lay = pipe.layout
    (t_len, _, _), _ = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    thw = pipe.refiner_latent_shape(t_len)
    g = RefinerWindowGeometry(tuple(thw), BLOCK_SIZES, RADIUS, TEXT_TOKENS[0])
    spec = os.environ.get("MAGI2_ATTN_VARIANTS", "h=4,gx=8,gy=8,bm=8")
    wdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.environ.get("MAGI2_OUTPUT", ".")))),
                        "workers")  # fmt: skip
    for who in (os.environ.get("MAGI2_ATTN_WORKER", "a51-refiner"), "a45-refiner"):
        vf = os.path.join(wdir, who, "attn_variants.txt")
        if os.path.exists(vf):
            spec = open(vf).read().strip() or spec
            break
    variants = [dict(kv.split("=") for kv in v.split(",")) for v in spec.split(";") if v.strip()]
    H = 8
    data: dict = {}

    def inputs(tx: int):
        # a51: k / v from 2 kv heads repeated x4 (the refiner's GQA): MHA variants take the repeated heads, GQA
        # variants (kvh=2) the kv heads themselves, so every variant computes the same attention. a63: per text
        # length (tx: 18 cond, 429 uncond)
        if tx not in data:
            gx_ = RefinerWindowGeometry(tuple(thw), BLOCK_SIZES, RADIUS, tx)
            gen = torch.Generator().manual_seed(SEED)
            q_ = torch.randn(H, gx_.n_tokens, HEAD_DIM_T, generator=gen)
            k_, v_ = (torch.randn(2, gx_.n_tokens, HEAD_DIM_T, generator=gen) for _ in range(2))
            data[tx] = (gx_, q_, k_, v_, *(t.repeat_interleave(H // 2, dim=0) for t in (k_, v_)))
        return data[tx]

    ccl = lay.ccl_manager
    refs, results = {}, []
    cpu: dict = {}

    def text_ref(tx: int) -> torch.Tensor:
        # a63: the text queries' attention over every key (fp64 on CPU, bf16 inputs as uploaded): [H, tx, D]
        if tx not in cpu:
            g_, q_, k_, v_ = inputs(tx)[:4]
            qt = q_[:, g_.n_video:].bfloat16().double()
            kk, vv = k_.bfloat16().double(), v_.bfloat16().double()
            outs = []
            for hq in range(H):
                sc = (qt[hq] @ kk[hq // (H // 2)].T) * HEAD_DIM_T**-0.5
                outs.append(torch.softmax(sc, dim=-1) @ vv[hq // (H // 2)])
            cpu[tx] = torch.stack(outs)
        return cpu[tx]
    for var in variants:
        tx = int(var.get("tx", TEXT_TOKENS[0]))
        g, q_t, k_kv, v_kv, k_t, v_t = inputs(tx)
        h, gx, gy = int(var.get("h", 4)), int(var.get("gx", 8)), int(var.get("gy", 8))
        bm = int(var.get("bm", 8))
        bs = int(var.get("bs", SPARSE_BLOCK))  # a45: block size (Q chunk); 128 = one block per window
        natural = RefinerWindowLayout(g, lay.sp, block=bs).bps
        # a63: sp (text spread, spp parts as with mmsplit), side (text queries as split-key side queries)
        side_on = var.get("side") == "1"
        rows = RefinerWindowLayout(g, lay.sp, blocks_per_shard=bm * math.ceil(natural / bm), block=bs,
                                   spread_tail=var.get("sp") == "1", spread_parts=int(var.get("spp", 1)),
                                   side=side_on, balance_shards=var.get("sbal") == "1",
                                   band=int(var.get("band", 0)))  # fmt: skip
        if getattr(rows, "shard_work", None):
            logger.info(f"ATTN BENCH sbal shard work (relative): {rows.shard_work}")
        kc = int(var.get("kc", 0)) or max(SPARSE_BLOCK, math.ceil(rows.rows_per_shard / 64 / 64) * 64)
        qbp = int(var["qbp"]) if "qbp" in var else None
        tag = ",".join(f"{a}={b}" for a, b in var.items())
        os.environ["TT_SPARSE_RING_KV_CHAINS"] = var.get("ch", "1")  # a45 op switch (keyed in the program hash)
        os.environ["TT_SPARSE_RING_GQA_SHARE"] = var.get("sh", "0")  # a51: GQA K/V sharing (with kvh < h)
        os.environ["TT_SPARSE_RING_SIDE_REMOTE"] = var.get("srem", "0")  # a66: cross-device balancing with side
        os.environ["TT_SPARSE_RING_BALANCE_L1"] = var.get("bal", "0")  # a66: balancing on at full size
        os.environ["TT_SPARSE_RING_DIAG"] = var.get("diag", "0")  # a73: 1 = no K/V DRAM reads (timing only)
        os.environ["TT_SPARSE_RING_KV_ONEBAR"] = var.get("kv1", "0")  # a73: K and V reads under one barrier
        try:
            routing = rows.upload(mesh_device, h, lay.sp_axis)
            pc, comp, off = sdpa_setup(mesh_device, q_chunk=bs, k_chunk=kc, reserve="column", worker=(gx, gy))
            if var.get("lofi") == "1":  # a51: the low-precision attention fidelity
                comp = ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                              math_approx_mode=False, fp32_dest_acc_en=False)  # fmt: skip
            kvh = int(var.get("kvh", h))  # a51: kv heads per call (GQA when < h; q head i uses kv head i // (h / kvh))
            assert kvh == h or h // kvh == H // 2, (h, kvh)  # GQA: the refiner's group of 4
            # a73: ws=1 (cores get equal work, GQA share only), wcap (units per core at most)
            cu = ""
            if var.get("ws") == "1" and kvh < h and var.get("sh") == "1":
                cu = rows.core_units(h, h // kvh, gx * gy, int(var.get("wcap", 42))) or ""
                logger.info(f"ATTN BENCH wsplit {tag}: shard 0 units {cu.split(';')[0] if cu else 'none'}")
            os.environ["TT_SPARSE_RING_CORE_UNITS"] = cu
            # a73: need=1 (the first pass waits only for the shards this device reads)
            os.environ["TT_SPARSE_RING_SHARD_NEED"] = rows.shard_need() if var.get("need") == "1" else ""
            if var.get("need") == "1":
                logger.info(f"ATTN BENCH need {tag}: {os.environ['TT_SPARSE_RING_SHARD_NEED']}")
            dev = []
            for t, nh in ((q_t, h), (k_t if kvh == h else k_kv, kvh), (v_t if kvh == h else v_kv, kvh)):
                host = rows.to_rows(t[:nh].to(torch.bfloat16))  # [sp, nh, rps, D]
                dev.append(tensor.from_torch(host, device=mesh_device, dtype=ttnn.bfloat16,
                                             mesh_axes=[lay.sp_axis, None, None, None]))  # fmt: skip
            if var.get("kv8") == "1":  # a51: K / V in bfloat8_b (the low-precision option)
                dev[1], dev[2] = (ttnn.typecast(t, ttnn.bfloat8_b) for t in dev[1:3])
            kv_dt = dev[1].dtype
            kw = dict(persistent_output_buffer_k=ccl.get_ag_ping_pong_buffer(dev[1].shape, 2, lay.sp_axis,
                                                                              dtype=kv_dt),
                      persistent_output_buffer_v=ccl.get_ag_ping_pong_buffer(dev[2].shape, 2, lay.sp_axis,
                                                                              dtype=kv_dt),
                      logical_n=rows.padded_len, program_config=pc, compute_kernel_config=comp, dim=2,
                      multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(lay.sp_axis),
                      num_links=ccl.num_links, cluster_axis=lay.sp_axis, mesh_device=mesh_device,
                      topology=ccl.topology, subdevice_id=ccl.ccl_sub_device_id, ccl_core_grid_offset=off,
                      use_column_major_ccl=True, block_counts=routing["block_counts"], block_size=bs)  # fmt: skip
            if qbp is not None:
                kw["q_blocks_per_pass"] = qbp
            if side_on:
                from models.tt_dit.models.transformers.magi2 import ops_magi2 as om

                om.SIDE_CFG["ag"] = var.get("sag", "1") == "1"  # a63: side gathers by ttnn.all_gather (1) / CCL manager
                brk = var.get("brk") == "1"  # a63: synchronized time of each part (side inputs, op, merge)
                parts: dict = {}

                def lap(name, t0):
                    if brk:
                        ttnn.synchronize_device(mesh_device)
                        parts.setdefault(name, []).append(round(1000 * (time.time() - t0), 2))
                    return time.time()

                fixed: dict = {}
                fixed_m: dict = {}

                def call():
                    t0 = time.time()
                    if var.get("fixq") == "1" and fixed:  # the first call's side inputs again
                        skw = fixed
                    else:
                        skw = om.side_inputs(dev[0], routing["side"], ccl, lay.sp_axis)
                        if var.get("fixq") == "1":
                            fixed.update(skw)
                    t0 = lap("inputs", t0)
                    o = ttnn.transformer.sparse_ring_sdpa(dev[0], dev[1], dev[2], routing["block_mask"], **kw, **skw)
                    if var.get("fixq") != "1":
                        ttnn.deallocate(skw["side_q"])
                    t0 = lap("op", t0)
                    if var.get("nomerge") == "1" and fixed_m:
                        return o, None
                    m = om.side_merge(skw["side_out"], skw["side_stats"], ccl, lay.sp_axis, HEAD_DIM_T ** -0.5)
                    t0 = lap("merge", t0)
                    if var.get("wh") == "1":  # the merged rows written on device (side_write_heads)
                        om.side_write_heads(o, m, routing["side"], lay.sp_axis)
                        lap("write", t0)
                    if var.get("nomerge") == "1":
                        fixed_m["m"] = m
                    return o, m

            else:
                call = lambda: (ttnn.transformer.sparse_ring_sdpa(dev[0], dev[1], dev[2], routing["block_mask"],  # noqa: E731
                                                                  **kw), None)  # fmt: skip
            out, merged = call()
            ttnn.synchronize_device(mesh_device)
            times = []
            side_drift = 0.0
            for _ in range(int(var.get("reps", 3))):
                t0 = time.time()
                o2, m2 = call()
                ttnn.synchronize_device(mesh_device)
                times.append(time.time() - t0)
                if m2 is not None and merged is not None:  # a63: every call's merged rows as the first's
                    d = (ttnn.to_torch(ttnn.get_device_tensors(m2)[0]).float()
                         - ttnn.to_torch(ttnn.get_device_tensors(merged)[0]).float()).abs().max()  # fmt: skip
                    side_drift = max(side_drift, float(d))
                ttnn.deallocate(o2)
                if m2 is not None:
                    ttnn.deallocate(m2)
            y = tensor.to_torch(out, mesh_axes=[lay.sp_axis, None, None, None]).float()  # [sp, h, rps, D]
            if merged is not None and var.get("wh") != "1":  # a63: the merged text rows into the text shard's rows
                mt = ttnn.to_torch(ttnn.get_device_tensors(merged)[0]).float()[0]  # [h, Ts, D]
                sd = routing["side"]
                for j, b in enumerate(sd["local"]):
                    y[sd["shard"], :, b * bs:(b + 1) * bs] = mt[:, j * bs:(j + 1) * bs]
                ttnn.deallocate(merged)
            y = rows.from_rows(y)  # [h, n, D]
            res = {"variant": tag, "kc": kc, "bps": rows.bps, "ms": [round(1000 * t, 1) for t in times]}
            if side_on and parts:
                res["parts_ms"] = parts
            if side_on:
                res["side_drift"] = side_drift
            ref = refs.get(tx)
            if ref is None:
                refs[tx] = y
            else:
                hh = min(ref.shape[0], y.shape[0])
                a, b = y[:hh].double().flatten(), ref[:hh].double().flatten()
                ac, bc = a - a.mean(), b - b.mean()
                res["pcc"] = round(float((ac @ bc) / (ac.norm() * bc.norm())), 6)
            # a63: the text rows (every key) vs a CPU reference: PCC and RMSE / std
            yt = y[:h, g.n_video:].double()
            ct = text_ref(tx)[:h]
            a, b = yt.flatten(), ct.flatten()
            ac, bc = a - a.mean(), b - b.mean()
            res["pcct_cpu"] = round(float((ac @ bc) / (ac.norm() * bc.norm())), 6)
            res["rmse_t"] = round(float((a - b).pow(2).mean().sqrt() / b.std()), 5)
            for t in dev + [out]:
                ttnn.deallocate(t)
        except Exception as e:  # noqa: BLE001
            logger.exception(f"ATTN BENCH {tag} failed")
            res = {"variant": tag, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        results.append(res)
        logger.info(f"ATTN BENCH {json.dumps(res)}")
    logger.info(f"ATTN BENCH SUMMARY {json.dumps(results)}")


HEAD_DIM_T = 128


@MESH_R
@pytest.mark.timeout(1500)
def test_refiner_mm_sweep(mesh_device):
    """a51: minimal_matmul blockings for the row-split refiner linears (16,384 rows per device at 10 s, random bf16
    inputs and weights, HiFi4 fp32 accumulation): ms per call of the current path and each candidate, PCC vs the
    current path. MAGI2_MM_SHAPES 'K:N;...' (default qkv, proj, up_gate, down)."""
    import math

    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm

    rows = int(os.environ.get("MAGI2_MM_ROWS", "16384"))
    spec = os.environ.get("MAGI2_MM_SHAPES", "4096:6144;4096:4096;4096:22016;11008:4096")
    shapes = [tuple(int(v) for v in s.split(":")) for s in spec.split(";") if s]
    lay = Magi2Pipeline(mesh_device, _ckpt()).layout
    # a64 MAGI2_MM_LP=1: the refiner's low-precision linears (bfloat8_b weights, LoFi, fp32 accumulation)
    lp = os.environ.get("MAGI2_MM_LP") == "1"
    compute = (ttnn.init_device_compute_kernel_config(mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                      math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
               if lp else lm.hifi4(mesh_device))  # fmt: skip
    wdt = ttnn.bfloat8_b if lp else ttnn.bfloat16
    if lp:
        from models.tt_dit.models.transformers.magi2 import refiner_rows as rr_

        rr_.set_mm_big(True)  # "current" = the refiner's path (MM_BIG minimal_matmul blockings)
    g = mesh_device.compute_with_storage_grid_size()
    grids = sorted({(g.x, g.y), (12, 10), (11, 10)} & {(x, y) for x in range(1, g.x + 1) for y in range(1, g.y + 1)})
    blocks = [(8, 8, 8, 2, 2), (16, 8, 8, 4, 2), (8, 8, 16, 2, 4), (16, 8, 16, 2, 4), (16, 16, 8, 4, 2),
              (8, 16, 8, 2, 2), (16, 4, 16, 2, 4), (8, 4, 8, 2, 2), (16, 8, 4, 4, 1), (4, 8, 16, 1, 4)]  # fmt: skip
    if lp:  # larger K / N blocks (bf8 weights: half the L1 per weight block)
        blocks += [(8, 16, 16, 2, 4), (16, 16, 16, 4, 1), (8, 32, 8, 2, 2), (16, 32, 8, 4, 2), (8, 32, 16, 2, 4),
                   (4, 16, 16, 1, 4), (16, 16, 4, 4, 1), (32, 8, 8, 4, 2)]  # fmt: skip
    cands = [(gx, gy, *b) for gx, gy in grids for b in blocks]
    gen = torch.Generator().manual_seed(SEED)
    reps = 4
    results = []
    for k, n in shapes:
        x = lay.replicated(torch.randn(1, 1, rows, k, generator=gen), dtype=ttnn.bfloat16)
        w = lay.replicated(torch.randn(1, 1, k, n, generator=gen) / math.sqrt(k), dtype=wdt)

        def timed(fn):
            y = fn()
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            for _ in range(reps):
                ttnn.deallocate(y)
                y = fn()
            ttnn.synchronize_device(mesh_device)
            return (time.time() - t0) / reps * 1000, y

        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().flatten()  # noqa: E731
        cur_ms, ref = timed(lambda: lm.matmul(x, w, compute=compute, dtype=ttnn.bfloat16))
        ref_h = host(ref)
        ttnn.deallocate(ref)
        res = {"k": k, "n": n, "current_ms": round(cur_ms, 2), "cands": []}
        for c in cands:
            gx, gy, mb, kb, nb, sh, sw = c
            try:
                mc = ttnn.MinimalMatmulConfig(M_block_size=mb, K_block_size=kb, N_block_size=nb, subblock_h=sh,
                                              subblock_w=sw, compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy))  # fmt: skip
                ms, y = timed(lambda: ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=mc,
                                                                       compute_kernel_config=compute,
                                                                       dtype=ttnn.bfloat16))  # fmt: skip
                yh = host(y)
                ttnn.deallocate(y)
                a, b = yh.double() - yh.double().mean(), ref_h.double() - ref_h.double().mean()
                res["cands"].append([list(c), round(ms, 2), round(float((a @ b) / (a.norm() * b.norm())), 6)])
            except Exception as e:  # noqa: BLE001
                res["cands"].append([list(c), None, f"{type(e).__name__}: {str(e)[:80]}"])
        best = min((r for r in res["cands"] if r[1] is not None), key=lambda r: r[1], default=None)
        res["best"] = best
        logger.info(f"MM SWEEP refiner {json.dumps(res)}")
        results.append(res)
        ttnn.deallocate(x)
        ttnn.deallocate(w)
    logger.info(f"MM SWEEP refiner SUMMARY {json.dumps([(r['k'], r['n'], r['current_ms'], r['best']) for r in results])}")


@MESH_R
@pytest.mark.timeout(1500)
def test_refiner_op_times(mesh_device):
    """Without tracy (a45 diagnosis): one warm refiner layer (single-modality layer 2 of a 3-layer model, cond
    sequence) at MAGI2_SECONDS (default 10 s), every ttnn op synchronized and timed on the host, summed per op name;
    per configuration in MAGI2_PROF_CFGS / prof_configs.txt (_refiner_switch tokens)."""
    from collections import defaultdict

    from models.tt_dit.models.transformers.magi2 import refiner_rows as rr
    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as rm
    from models.tt_dit.models.transformers.magi2.transformer_magi2_refiner import Magi2RefinerTransformer

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    model = Magi2RefinerTransformer(pipe.layout, num_layers=3)
    model.load_cache(_refiner_cache())
    (t_len, _, _), _ = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    text = torch.randn(TEXT_TOKENS[0], 5120, generator=gen) * 0.5
    seq = model.sequence(thw, TEXT_TOKENS[0])
    model._set_k_chunk(seq.k_chunk, seq.rows.block)
    model._seq_kc = seq.k_chunk
    rows = model.prepare_text(seq, text)
    tv = torch.randn(thw[0] * thw[1] * thw[2], 48, generator=gen)
    x = torch.zeros(seq.n, model.pre_adapter.channels[0])
    x[: seq.n_video, :48] = tv[seq.video_order]
    h0 = ttnn.add(ttnn.multiply(model.pre_adapter.video_embedder(seq.to_device(x), dtype=ttnn.float32),
                                seq.masks[0]), rows)  # fmt: skip
    spec = os.environ.get("MAGI2_PROF_CFGS", "base")
    cfg_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.environ.get("MAGI2_OUTPUT", ".")))),
                            "workers", os.environ.get("MAGI2_AB_WORKER", "a45-refiner"), "prof_configs.txt")  # fmt: skip
    if os.path.exists(cfg_file):
        spec = open(cfg_file).read().strip() or spec
    h_rs = {}

    def run_layer(i):
        if rm.RF["rows"]:
            if "x" not in h_rs:
                rseq = seq._rows = rr.RowSeq(seq)
                h_rs["seq"] = rseq
                h_rs["x"] = ttnn.multiply(model.pre_adapter.video_embedder(rseq.upload(x), dtype=ttnn.float32),
                                          rseq.masks[0])  # fmt: skip
            return rr.layer_forward_rows(model.layers[i], h_rs["x"], seq, h_rs["seq"], rm.RF)
        return model.layers[i](h0, seq.rope, seq.masks, seq.routing, seq.rows.padded_len)

    # the op entry points the refiner layer uses
    targets = [(ttnn, n) for n in ("matmul", "linear", "add", "multiply", "typecast", "slice", "permute", "reshape",
                                    "concat", "sum", "rsqrt", "sigmoid", "clamp", "repeat_interleave", "generic_op",
                                    "reduce_scatter", "all_gather")]  # fmt: skip
    targets += [(ttnn.experimental, n) for n in ("nlp_create_qkv_heads", "nlp_concat_heads", "minimal_matmul",
                                                  "all_to_all_async_generic", "reduce_scatter_minimal_async",
                                                  "all_gather_async", "minimal_matmul_strided_reduce_scatter_async")]
    targets += [(ttnn.transformer, "sparse_ring_sdpa")]
    targets = [(m, n) for m, n in targets if hasattr(m, n)]

    restore = _refiner_state()
    for cfg in re.split(r"[,:]", spec):
        _refiner_switch(cfg, model)
        try:
            for _ in range(2):  # compile, warm
                ttnn.deallocate(run_layer(2))
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            ttnn.deallocate(run_layer(2))
            ttnn.synchronize_device(mesh_device)
            plain = time.time() - t0
        except Exception:  # noqa: BLE001
            logger.exception(f"OP TIMES {cfg} failed")
            continue
        acc = defaultdict(lambda: [0.0, 0])
        saved = []
        for mod, name in targets:
            fn = getattr(mod, name)

            def timed(*a, _fn=fn, _name=name, **k):
                ttnn.synchronize_device(mesh_device)
                t1 = time.time()
                out = _fn(*a, **k)
                ttnn.synchronize_device(mesh_device)
                acc[_name][0] += time.time() - t1
                acc[_name][1] += 1
                return out

            saved.append((mod, name, fn))
            setattr(mod, name, timed)
        try:
            ttnn.synchronize_device(mesh_device)
            t0 = time.time()
            ttnn.deallocate(run_layer(2))
            ttnn.synchronize_device(mesh_device)
            synced = time.time() - t0
        finally:
            for mod, name, fn in saved:
                setattr(mod, name, fn)
        table = sorted(((n, round(1000 * v[0], 1), v[1]) for n, v in acc.items()), key=lambda r: -r[1])
        logger.info(f"OP TIMES {cfg}: layer {1000 * plain:.1f} ms (synchronized per op: {1000 * synced:.1f} ms); "
                    f"per op name [name, ms, calls]: {table}")  # fmt: skip
    restore()


@MESH_R
@pytest.mark.timeout(1200)
def test_refiner_layer_profile(mesh_device):
    """Device profile (run under tracy) of warm refiner layers at MAGI2_SECONDS (default 10 s: 63x68x120, the
    production size), cond sequence: a 3-layer refiner from MAGI2_REFINER_CACHE (layers 0, 1 multi-modality, 2
    single); one warm-up call of layer 2 and layer 1, then the profiled calls (layer 2, then layer 1), each drained
    from the profiler and synchronized (signposts `rlayer2` / `rlayer1`; PROF_PARTS=2 keeps the profiled calls)."""
    from tracy import signpost

    from models.tt_dit.models.transformers.magi2.transformer_magi2_refiner import Magi2RefinerTransformer

    cache = _refiner_cache()
    if not cache:
        pytest.skip("set MAGI2_REFINER_CACHE")
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    model = Magi2RefinerTransformer(pipe.layout, num_layers=3)
    model.load_cache(cache)
    (t_len, _, _), _ = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    thw = pipe.refiner_latent_shape(t_len)
    gen = torch.Generator().manual_seed(SEED)
    text = torch.randn(TEXT_TOKENS[0], 5120, generator=gen) * 0.5
    seq = model.sequence(thw, TEXT_TOKENS[0])
    model._set_k_chunk(seq.k_chunk, seq.rows.block)
    model._seq_kc = seq.k_chunk
    rows = model.prepare_text(seq, text)
    tv = torch.randn(thw[0] * thw[1] * thw[2], 48, generator=gen)
    x = torch.zeros(seq.n, model.pre_adapter.channels[0])
    x[: seq.n_video, :48] = tv[seq.video_order]
    v = model.pre_adapter.video_embedder(seq.to_device(x), dtype=ttnn.float32)
    h0 = ttnn.add(ttnn.multiply(v, seq.masks[0]), rows)  # fp32 residual, as after layer 0
    logger.info(f"refiner profile {seconds} s: latent {thw}, tokens {seq.n}, rows per device "
                f"{seq.rows.rows_per_shard}, k chunk {seq.k_chunk}")  # fmt: skip
    order = [2, 1]
    # configurations to profile in turn (a45, _refiner_switch tokens): MAGI2_PROF_CFGS or
    # <stage>/workers/a45-refiner/prof_configs.txt, default base
    spec = os.environ.get("MAGI2_PROF_CFGS", "base")
    cfg_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(os.environ.get("MAGI2_OUTPUT", ".")))),
                            "workers", os.environ.get("MAGI2_AB_WORKER", "a45-refiner"), "prof_configs.txt")  # fmt: skip
    if os.path.exists(cfg_file):
        spec = open(cfg_file).read().strip() or spec
    from models.tt_dit.models.transformers.magi2 import refiner_rows as rr
    from models.tt_dit.models.transformers.magi2 import transformer_magi2_refiner as rm

    h_rs = None

    def call(i, tag=None):
        nonlocal h_rs
        ttnn.synchronize_device(mesh_device)
        ttnn.ReadDeviceProfiler(mesh_device)
        if tag:
            signpost(f"{tag}_start")
        t0 = time.time()
        if rm.RF["rows"]:
            if h_rs is None:
                rseq = seq._rows = rr.RowSeq(seq)
                h_rs = (rseq, ttnn.multiply(model.pre_adapter.video_embedder(rseq.upload(x), dtype=ttnn.float32),
                                            rseq.masks[0]))  # fmt: skip
            out = rr.layer_forward_rows(model.layers[i], h_rs[1], seq, h_rs[0], rm.RF)
        else:
            out = model.layers[i](h0, seq.rope, seq.masks, seq.routing, seq.rows.padded_len)
        ttnn.synchronize_device(mesh_device)
        ms = 1000 * (time.time() - t0)
        if tag:
            signpost(f"{tag}_stop")
        ttnn.ReadDeviceProfiler(mesh_device)
        ttnn.deallocate(out)
        return ms

    restore = _refiner_state()
    for cfg in re.split(r"[,:]", spec):
        _refiner_switch(cfg, model)
        try:
            warm = [call(i) for i in order]
        except Exception:  # noqa: BLE001 - the other configurations still get profiled
            logger.exception(f"refiner profile {cfg} failed")
            continue
        logger.info(f"refiner {cfg} warm-up layers {order}: {[round(t, 1) for t in warm]} ms")
        time.sleep(1.0)
        prof = [call(i, f"{cfg}_rlayer{i}") for i in order]
        logger.info(f"PROFILED refiner {cfg} layers {order}: {[round(t, 1) for t in prof]} ms (synchronized)")
    restore()


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_magi2_refined(mesh_device):
    """Opt-in refined pipeline (MAGI2_REFINE=1): preview latent -> refiner (1920x1088, 5 steps, CFG 2) -> TurboVAED
    at 25 fps; mean CLIP over 8 frames >= CLIP_FLOOR. 1 s clip (7 refined latent frames, 25 frames). MAGI2_LATENTS
    (a latents.pt of test_pipeline_magi2, or this test's refiner_inputs.pt which also holds the text features) skips
    the preview DiT (and the text encoder). The refiner loads from MAGI2_REFINER_CACHE."""
    if os.environ.get("MAGI2_REFINE") != "1":
        pytest.skip("set MAGI2_REFINE=1 (opt-in refiner stage)")
    ckpt = _ckpt()
    t_start = time.time()
    seconds = float(os.environ.get("MAGI2_SECONDS", TEST_SECONDS))
    steps = int(os.environ.get("MAGI2_STEPS", "100"))
    out_dir = os.path.join(os.environ.get("MAGI2_OUTPUT", "magi2_output"), "refined")
    os.makedirs(out_dir, exist_ok=True)

    pipe = Magi2Pipeline(mesh_device, ckpt, text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"))
    saved = os.environ.get("MAGI2_LATENTS")
    inputs = torch.load(saved) if saved else {}
    if "text" in inputs:
        text, null_text = inputs["text"], inputs["null_text"]
    else:
        text, null_text = pipe.encode_prompts([PROMPT, NEGATIVE_PROMPT])
    if "video_latent" in inputs:
        latent = inputs["video_latent"]
        steps = inputs.get("steps", steps)
    else:
        pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
        latent, _ = pipe.sample(text, null_text, seconds=seconds, width=WIDTH, height=HEIGHT,
                                num_inference_steps=steps, seed=SEED)  # fmt: skip
        pipe.transformer.deallocate_weights()
    torch.save({"video_latent": latent, "steps": steps, "text": text, "null_text": null_text},
               os.path.join(out_dir, "refiner_inputs.pt"))  # fmt: skip

    pipe.load_refiner(_refiner_cache())
    refined = pipe.refine(latent, text, null_text, seed=SEED)
    torch.save({"refined_latent": refined}, os.path.join(out_dir, "refined_latent.pt"))
    logger.info(f"refined latent {tuple(refined.shape)}: mean {refined.mean():.3f} std {refined.std():.3f} "
                f"(preview latent std {latent.std():.3f})")  # fmt: skip
    pipe.refiner.deallocate_weights()
    pipe.load_vae()
    frames = pipe.decode_video(refined)
    fps = 2 * pipe.config.fps
    logger.info(f"video {frames.shape}, timings {pipe.timings}")
    try:
        from models.tt_dit.utils.video import export_to_video

        export_to_video(frames, os.path.join(out_dir, "magi2_t2v_refined.mp4"), fps=int(round(fps)))
    except Exception as e:  # noqa: BLE001
        logger.warning(f"video export failed: {e}")
    total = time.time() - t_start

    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    indices = np.linspace(0, frames.shape[0] - 1, min(8, frames.shape[0]), dtype=int)
    clip = CLIPEncoder()
    scores = []
    for i in indices:
        img = Image.fromarray(frames[i])
        img.save(os.path.join(out_dir, f"frame_{i:03d}.png"))
        scores.append(clip.get_clip_score(CLIP_TEXT, img).item() * 100.0)
    mean = sum(scores) / len(scores)
    rc = pipe.refiner_config
    summary = {"prompt": PROMPT, "seconds": seconds, "preview_steps": steps, "preview_latent": list(latent.shape),
               "refined_latent": list(refined.shape), "width": rc.width, "height": rc.height,
               "refiner_steps": rc.num_inference_steps, "fps": fps, "frames": list(frames.shape),
               "frame_indices": indices.tolist(), "clip_scores": scores, "clip_mean": mean, "clip_floor": CLIP_FLOOR,
               "timings": pipe.timings, "pipeline_s_after_device_open": total}  # fmt: skip
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    logger.info(f"CLIP scores {[round(s, 2) for s in scores]}, mean {mean:.2f} (floor {CLIP_FLOOR}); {total:.0f} s")
    assert mean >= CLIP_FLOOR, f"mean CLIP {mean:.2f} below floor {CLIP_FLOOR}"
