# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 operations on device vs the CPU reference (`reference_magi2.py`, copied from SandAI-org/MAGI-2-preview).

Every check compares PCC and relative RMS error (RMSE / std of the reference). fp32 operations (mHC Sinkhorn, fp32
swiglu7) must reach PCC >= 0.99999 and RMSE/std <= 0.5 %; bf16 ones (MoE, bf16 swiglu7) PCC >= 0.9999 and
RMSE/std <= 1 %; long-sequence attention a lowered PCC >= 0.9998 and RMSE/std <= 2 % (ATTN_PCC, reason there). Shapes are the model's: preview 512x896 (57,344 video + 250 audio + 512 text tokens, CFG batch 2 for
the mHC), refiner 1088x1920 latent (63, 68, 120) with 8x4x4 windows of radius 2 and 512 text tokens. Weights and
activations are synthetic, scaled like the trained model's (unit-RMS activations, 1/sqrt(fan_in) weights).

Set MAGI2_CHECKS=<file> to append one JSON line per check.

Run: pytest models/tt_dit/tests/models/magi2/test_ops_magi2.py -s --tb=short (one-chip tests on any Blackhole;
the attention tests need a 4x8 Galaxy).
"""

from __future__ import annotations

import json
import math
import os
import re

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
from models.tt_dit.models.transformers.magi2 import reference_magi2 as ref
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import vsa_k_chunk_size
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.padding import get_padded_vision_seq_len
from models.tt_dit.utils.test import ring_params_8k_req_exact_devices

FP32_PCC, FP32_RMSE = 0.99999, 0.005
BF16_PCC, BF16_RMSE = 0.9999, 0.01

PREVIEW_TOKENS = 57344 + 250 + 512  # video (32 x 32 x 56) + audio + text
HEAD_DIM = 128

ONE_CHIP = pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    # No l1_small reservation: the refiner's 65,344 rows per device need sparse_ring_sdpa's 1024-token K piece (at
    # most 64 pieces per shard), whose buffers miss L1 by 26 KB with MiniMax-H3's 64 KB l1_small.
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
SP_AXIS, TP_AXIS, NUM_LINKS = 1, 0, 2


def _record(**record) -> None:
    path = os.environ.get("MAGI2_CHECKS")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = expected.detach().flatten().double()
    b = out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    rmse = (torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item()
    return pcc, rmse


def _check(name: str, out, expected, *, pcc: float, rmse: float, asserted: bool = True, **details) -> bool:
    pcc_found, rmse_found = _metrics(out, expected)
    passed = not math.isnan(pcc_found) and pcc_found >= pcc and rmse_found <= rmse
    logger.info(f"{name}: PCC {pcc_found:.7f} (>= {pcc}), RMSE/std {rmse_found:.2e} (<= {rmse}) {details}")
    for metric, value, threshold in (("pcc", pcc_found, pcc), ("rel_rmse", rmse_found, rmse)):
        _record(name=name, metric=metric, value=value, threshold=threshold, passed=passed, asserted=asserted, **details)
    if asserted:
        assert passed, f"{name}: PCC {pcc_found:.7f} < {pcc} or RMSE/std {rmse_found:.2e} > {rmse}"
    return passed


# ---------------------------------------------------------------- mHC Sinkhorn


@ONE_CHIP
@pytest.mark.parametrize(
    ("tokens", "spread"),
    [
        pytest.param(4096, 1.0, id="4096-unit"),
        pytest.param(4096, 6.0, id="4096-sharp"),
        pytest.param(2 * PREVIEW_TOKENS, 1.0, id="preview-cfg2"),
    ],
)
@pytest.mark.parametrize("fused", [False, True], ids=["ttnn", "fused"])
def test_mhc_sinkhorn(mesh_device, tokens, spread, fused):
    """20 Sinkhorn iterations on per-token 4x4 matrices; `spread` is the std of the affine logits h. fused: the
    normalisations as one generic_op; also compared with the ttnn-op sequence (same tile sequence: equal up to the
    rounding of the fp32 divide)."""
    gen = torch.Generator().manual_seed(1)
    alpha, matmul_scale = 0.8, 12288**-0.5
    x = torch.randn(tokens, 4, 4, generator=gen) * spread / (alpha * matmul_scale)
    bias = 0.5 * torch.randn(4, 4, generator=gen)
    expected = ref.sinkhorn_knopp_affine(x, alpha, bias, matmul_scale)

    op = ops.MHCSinkhorn(mesh_device, alpha, bias, matmul_scale)
    x_tt = tensor.from_torch(x.reshape(1, 1, tokens, 16), device=mesh_device, dtype=ttnn.float32)
    out = tensor.to_torch(op(x_tt, fused=fused)).reshape(tokens, 4, 4)
    logger.info(f"max column-sum error {(out.sum(-2) - 1).abs().max():.2e}, row {(out.sum(-1) - 1).abs().max():.2e}")
    name = f"mhc_sinkhorn[{tokens}x4x4, h std {spread}{', fused' if fused else ''}]"
    if fused:
        plain = tensor.to_torch(op(x_tt)).reshape(tokens, 4, 4)
        same = (out == plain).float().mean().item()
        rel = ((out - plain).abs().max() / plain.abs().max()).item()
        logger.info(f"{name}: equal to the ttnn sequence on {same:.6f} of entries, max rel diff {rel:.2e}")
        _check(f"{name} vs ttnn", out, plain, pcc=FP32_PCC, rmse=FP32_RMSE)
    _check(name, out, expected, pcc=FP32_PCC, rmse=FP32_RMSE)


# ---------------------------------------------------------------- swiglu7


@ONE_CHIP
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_swiglu7(mesh_device, dtype):
    """Expert / dense-MLP activation; inputs of std 4 so the clamps at +-7 are hit."""
    gen = torch.Generator().manual_seed(2)
    torch_dtype = getattr(torch, dtype)
    gate = (4 * torch.randn(1, 1, 1024, 2560, generator=gen)).to(torch_dtype)
    up = (4 * torch.randn(1, 1, 1024, 2560, generator=gen)).to(torch_dtype)
    expected = ref.swiglu7_split(gate, up)
    tt_dtype = ttnn.float32 if dtype == "float32" else ttnn.bfloat16
    out = tensor.to_torch(
        ops.swiglu7(
            tensor.from_torch(gate, device=mesh_device, dtype=tt_dtype),
            tensor.from_torch(up, device=mesh_device, dtype=tt_dtype),
        )
    )
    bars = dict(pcc=FP32_PCC, rmse=FP32_RMSE) if dtype == "float32" else dict(pcc=BF16_PCC, rmse=BF16_RMSE)
    _check(f"swiglu7[{dtype}]", out.float(), expected, **bars)


# ---------------------------------------------------------------- multi-head MoE


@ONE_CHIP
@pytest.mark.parametrize("tokens", [2048])
def test_mh_moe(mesh_device, tokens):
    """The preview's CoreMultiHeadMoE at its real shape: 12 heads x 256 experts (3072), top-6, 256 -> 1280 -> 256,
    sigmoid router with bias, L1-normalised, x4.9. All 3072 experts on one chip (6 GB of bf16 weights).

    Gates: the device's top-6 sets equal the fp32 reference's for >= 99.9 % of (token, head); the MoE output matches
    the reference fed the device's expert choice. The fully independent comparison (reference routing) is recorded."""
    h, e, d, inter, k, scale = 12, 256, 256, 1280, 6, 4.9
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(tokens, h * d, generator=gen).bfloat16()
    gate = torch.randn(h, e, d, generator=gen) / math.sqrt(d)
    bias = 0.02 * torch.randn(h, e, generator=gen)
    w_gate = (torch.randn(h * e, d, inter, generator=gen) / math.sqrt(d)).bfloat16()
    w_up = (torch.randn(h * e, d, inter, generator=gen) / math.sqrt(d)).bfloat16()
    w_down = (torch.randn(h * e, inter, d, generator=gen) / math.sqrt(inter)).bfloat16()

    moe = ops.MultiHeadMoEDense(mesh_device, gate, bias, w_gate, w_up, w_down, top_k=k, route_scale=scale)
    debug = {}
    out_tt, idx_tt = moe(
        tensor.from_torch(x.view(1, 1, tokens, h * d), device=mesh_device), return_indices=True, debug=debug
    )
    out = tensor.to_torch(out_tt).float().view(tokens, h * d)
    idx_dev = tensor.to_torch(idx_tt).view(h, tokens, k).long()

    x_heads = x.view(tokens, h, d)
    probs_ref, idx_ref, selection = ref.mh_moe_route(x_heads, gate, bias, k, scale)
    logits_ref = torch.einsum("shd,hed->hse", x_heads.float(), gate.float())
    for name, expected in (("logits", logits_ref), ("scores", torch.sigmoid(logits_ref)), ("selection", selection)):
        got = tensor.to_torch(debug[name]).float().view(h, tokens, e)
        logger.info(f"router {name}: max |device - fp32| {(got - expected).abs().max():.3e}, "
                    f"mean {(got - expected).abs().mean():.3e}")  # fmt: skip
    # Matmul product precision: bf16 x bf16 -> fp32 at HiFi4 against the exact product (both operands exact).
    g0 = gate[0].T.bfloat16()
    exact = x_heads[:, 0].double() @ g0.double()
    probe = ttnn.matmul(
        tensor.from_torch(x_heads[:, 0].reshape(1, 1, tokens, d), device=mesh_device),
        tensor.from_torch(g0.reshape(1, 1, d, e), device=mesh_device),
        dtype=ttnn.float32,
        compute_kernel_config=moe.router_compute,
    )
    probe_err = (tensor.to_torch(probe).double().view(tokens, e) - exact).abs()
    logger.info(f"bf16 x bf16 matmul at HiFi4 vs exact: max {probe_err.max():.3e}, mean {probe_err.mean():.3e}")
    # Order-statistic gap between the 6th and 7th biased score: how close the ties are.
    top7 = selection.topk(k + 1, dim=-1).values
    logger.info(f"6th-7th selection gap: median {(top7[..., k - 1] - top7[..., k]).median():.3e}")
    # The same selection rule on the device's own selection scores, on host: isolates ttnn.topk.
    sel_dev = tensor.to_torch(debug["selection"]).float().view(h, tokens, e)
    idx_host_topk = sel_dev.topk(k, dim=-1).indices
    topk_agree = (idx_dev.sort(-1).values == idx_host_topk.sort(-1).values).all(-1).float().mean().item()
    logger.info(f"ttnn.topk vs torch.topk on the same device scores: {topk_agree:.5f} of (head, token) agree")
    agreement = (idx_dev.sort(-1).values == idx_ref.sort(-1).values).all(-1).float().mean().item()
    logger.info(f"top-{k} sets equal to the fp32 reference for {agreement:.5f} of (head, token)")
    _record(name="mh_moe_router_agreement", metric="fraction", value=agreement, threshold=0.999,
            passed=agreement >= 0.999, asserted=True)  # fmt: skip

    scores = selection - bias.view(h, 1, e)
    probs_given = torch.nn.functional.normalize(scores.gather(-1, idx_dev), p=1, dim=-1, eps=1e-12) * scale
    given = ref.mh_moe_experts(x_heads, probs_given, idx_dev, w_gate, w_up, w_down).view(tokens, h * d)
    independent = ref.mh_moe_experts(x_heads, probs_ref, idx_ref, w_gate, w_up, w_down).view(tokens, h * d)
    _check("mh_moe_independent", out, independent, pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False, tokens=tokens)
    _check("mh_moe_given_routing", out, given, pcc=BF16_PCC, rmse=BF16_RMSE, tokens=tokens)
    assert agreement >= 0.999, agreement


# ---------------------------------------------------------------- ring attention with sinks


FIDELITY = {"hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
# Attention inputs. "structured" (asserted): tokens carry low-rank features shared by q, k and v, so a query attends
# to similar tokens whose values are similar, as in a trained model; q and k unit-RMS as after the QK RMSNorm,
# logits of std ~2. "random" (recorded only): i.i.d. q, k, v. With i.i.d. values the output is an average of
# thousands of unrelated vectors, close to zero, and bf16 rounding of the softmax weights is several % of it: run
# 246413 measured RMSE/std 2.5-4.6 % at 58k tokens for ring SDPA and sparse SDPA alike, at HiFi2 and HiFi4 alike,
# with or without the sink.
ATTENTION_CASES = pytest.mark.parametrize("inputs", ["structured", "random"])
# LOWERED, for long-sequence bf16 SDPA (ring and sparse alike). On structured inputs ttnn SDPA reaches PCC 0.99985-
# 0.99988 and RMSE/std 1.66-1.78 % against fp32 at 8k-514k tokens (run 246457, no sink), the same at HiFi2 and HiFi4
# (run 246413), so the error is not matmul fidelity; it is consistent with the bf16 attention scores (logits up to
# ~11 here, bf16 step 0.06). The rules' floor: PCC 0.9998, RMSE/std 2 %.
ATTN_PCC, ATTN_RMSE = 0.9998, 0.02
# Checkpoint sinks, sand-ai/MAGI-2-preview @ 2dea51b, block.layers.0.attention.sinks (fp32, 24 heads; layers 2 and 20
# are in the same range, -0.27 ... 0.78): small next to a 58k-token log-sum-exp (~11), so they take ~0.01 % of the
# softmax mass.
CHECKPOINT_SINKS = torch.tensor([
    -0.06590030, 0.1253242, 0.3061591, 0.01749577, -0.04655045, 0.8606202, 0.3219478, -0.3950484,
    -0.08864328, 0.4867969, 0.2643530, 0.1675264, 0.2405415, -0.01418168, 0.1901614, 0.8447623,
    0.01598095, 0.9814782, 1.550647, 0.1444187, 0.04791060, 0.03102668, -0.02251153, -0.06439154,
])  # fmt: skip


def _attention_inputs(kind: str, hq: int, hkv: int, n: int, gen: torch.Generator, rank: int = 32, noise: float = 0.3):
    """q [hq, n, D], k / v [hkv, n, D] bf16 (q head i reads kv head i // (hq / hkv))."""
    if kind == "random":
        return tuple(torch.randn(h, n, HEAD_DIM, generator=gen).bfloat16() for h in (hq, hkv, hkv))
    rms = lambda t: t / t.pow(2).mean(-1, keepdim=True).sqrt()
    z = torch.randn(n, rank, generator=gen) / math.sqrt(rank)
    qs, ks, vs = [], [], []
    for _ in range(hkv):
        base = z @ torch.randn(rank, HEAD_DIM, generator=gen)
        ks.append(rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)))
        vs.append(z @ torch.randn(rank, HEAD_DIM, generator=gen) + 0.5 * torch.randn(n, HEAD_DIM, generator=gen))
        qs += [rms(base + noise * torch.randn(n, HEAD_DIM, generator=gen)) for _ in range(hq // hkv)]
    return tuple(torch.stack(t).bfloat16() for t in (qs, ks, vs))


def _sdpa_setup(mesh_device, q_chunk: int, k_chunk: int, reserve: str, fidelity: str, worker=None):
    grid = mesh_device.compute_with_storage_grid_size()
    if reserve == "row":
        worker, offset = worker or (grid.x, grid.y - 1), (0, grid.y - 1)
    else:
        worker, offset = worker or (grid.x - 1, grid.y), (grid.x - 1, 0)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*worker),
        q_chunk_size=q_chunk,
        k_chunk_size=k_chunk,
        exp_approx_mode=False,
    )
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=FIDELITY[fidelity], math_approx_mode=False, fp32_dest_acc_en=False
    )
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    return program_config, compute, ccl_manager, offset


def _reference_lse_attention(q, k, v, scale, chunk=256):
    """q [1, H, R, D] (sampled rows), k / v [1, H, N, D] -> (out [1, H, R, D], lse [1, H, R]) in fp32."""
    outs, lses = [], []
    for i in range(0, q.shape[2], chunk):
        o, l = ref.attention_with_sink(q[:, :, i : i + chunk], k, v, torch.full((q.shape[1],), -math.inf), scale)
        outs.append(o)
        lses.append(l)
    return torch.cat(outs, 2), torch.cat(lses, 2)


@GALAXY
@ATTENTION_CASES
@pytest.mark.parametrize("tokens", [pytest.param(8192, id="8k"), pytest.param(PREVIEW_TOKENS, id="preview")])
def test_ring_attention_sink(mesh_device, tokens, inputs):
    """Preview attention: 24 heads x 128, full non-causal attention over the whole sequence, sequence-parallel 8,
    heads over 4, with one learned sink logit per head, HiFi2. Two sink sets: the checkpoint's (asserted, lowered bar
    ATTN_PCC / ATTN_RMSE), and stress sinks around each head's mean log-sum-exp (-3 ... +3), which take 5 % to 95 %
    of the softmax mass so a wrong correction cannot hide (recorded, with the no-sink error as its floor)."""
    heads = 24
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    scale = HEAD_DIM**-0.5
    gen = torch.Generator().manual_seed(4)
    q, k, v = (t.unsqueeze(0) for t in _attention_inputs(inputs, heads, heads, tokens, gen))
    name = f"{tokens},{inputs}"
    asserted = inputs == "structured"
    rows = torch.randperm(tokens, generator=gen)[:2048].sort().values
    out_nosink, lse_ref = _reference_lse_attention(q[:, :, rows], k, v, scale)
    with_sink = lambda s: out_nosink * torch.sigmoid(lse_ref - s.view(1, -1, 1)).unsqueeze(-1)
    stress = lse_ref.mean(dim=(0, 2)) + torch.linspace(-3, 3, heads)

    padded = get_padded_vision_seq_len(tokens, sp)
    pad = lambda t: torch.nn.functional.pad(t, (0, 0, 0, padded - tokens))
    axes = [None, TP_AXIS, SP_AXIS, None]
    tq, tk, tv = (tensor.from_torch(pad(t), device=mesh_device, mesh_axes=axes) for t in (q, k, v))
    # MAGI2_SDPA "<q>,<k>[,<pack>[,<width>]]" (the model's switch): test that config instead of 256 / 512
    grid = mesh_device.compute_with_storage_grid_size()
    env = os.environ.get("MAGI2_SDPA", "")
    if env.startswith("auto"):  # what the model's auto mode picks for these rows
        from models.tt_dit.models.transformers.magi2.layers_magi2 import sdpa_auto_chunks

        k_auto = int(env.split(",")[1]) if "," in env else 512
        q_auto, w_auto = sdpa_auto_chunks(padded // sp, heads // tp, grid.x, grid.y - 1, k_auto)
        env = f"{q_auto},{k_auto},0,{w_auto or 0}"
    sdpa_env = [int(x) for x in env.split(",") if x]
    qc, kc = (sdpa_env[0], sdpa_env[1]) if sdpa_env else (256, 512)
    worker = (sdpa_env[3], grid.y - 1) if len(sdpa_env) > 3 and sdpa_env[3] else None
    program_config, compute, ccl_manager, offset = _sdpa_setup(mesh_device, qc, kc, "row", "hifi2", worker)
    if len(sdpa_env) > 2 and sdpa_env[2]:
        program_config.min_blocked_pack_tiles = sdpa_env[2]
    # MAGI2_SDPA_EXP=1 (the model's switch, a43): exp_ring_joint SDPA where exp_sdpa_config has a config
    exp = (ops.exp_sdpa_config(padded // sp, heads // tp, grid.x, grid.y)
           if os.environ.get("MAGI2_SDPA_EXP", "0") == "1" else None)  # fmt: skip
    logger.info(f"ring attention sink test: q {qc} k {kc}, worker {worker or 'full'}, exp {exp}")
    run = lambda s, cfg=compute: tensor.to_torch(
        ops.ring_attention_with_sink(
            tq, tk, tv, s, ccl_manager=ccl_manager, sp_axis=SP_AXIS, logical_n=tokens, scale=scale,
            program_config=program_config, compute_kernel_config=cfg, ccl_core_grid_offset=offset, exp=exp,
        ),
        mesh_axes=axes,
    ).float()[:, :heads, rows]  # fmt: skip

    _check(f"ring_sdpa_no_sink[{name}]", run(None), out_nosink, pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False)
    fp32_acc = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True
    )
    try:
        _check(f"ring_sdpa_no_sink_fp32_dest_acc[{name}]", run(None, fp32_acc), out_nosink, pcc=BF16_PCC,
               rmse=BF16_RMSE, asserted=False)  # fmt: skip
    except RuntimeError as e:
        logger.info(f"fp32_dest_acc probe not run: {str(e).splitlines()[0]}")
    out = run(ops.sink_tensor(stress, scale, mesh_device, TP_AXIS))
    # The sink as the op sees it (bf16 sink / scale): separates the sink's bf16 rounding from the kernel's error.
    stress_bf16 = (stress / scale).bfloat16().float() * scale
    _check(f"ring_sdpa_stress_sink_as_bf16[{name}]", out, with_sink(stress_bf16), pcc=BF16_PCC, rmse=BF16_RMSE,
           asserted=False)  # fmt: skip
    _check(f"ring_sdpa_stress_sink[{name}]", out, with_sink(stress), pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False)
    out = run(ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS))
    _check(f"ring_sdpa_checkpoint_sink[{name}]", out, with_sink(CHECKPOINT_SINKS), pcc=ATTN_PCC, rmse=ATTN_RMSE,
           asserted=asserted, heads=heads, sp=sp, tp=tp, lowered=True)  # fmt: skip


# ---------------------------------------------------------------- refiner block-window attention


@GALAXY
@ATTENTION_CASES
@pytest.mark.parametrize(
    ("latent", "n_tail", "blocks_per_shard", "worker"),
    [
        pytest.param((16, 16, 24), 100, None, None, id="quick"),
        # 65,344 rows per device need 1024-token K pieces (<= 64 per shard), so one Q block per core per pass, and
        # then every core must hold the same count: 4 heads x 1024 blocks over an 8x8 worker grid.
        pytest.param((63, 68, 120), 512, 1024, (8, 8), id="refiner-1088x1920"),
    ],
)
def test_refiner_window_attention(mesh_device, latent, n_tail, blocks_per_shard, worker, inputs):
    """Refiner attention: 8x4x4 windows, radius 2 windows per axis, plus the text tail (tail queries attend
    everything). GQA 4:1 as the model's 32:8 (4 q heads and 1 kv head per device, replicated over the TP axis),
    sequence-parallel 8. Reference: dense SDPA over each window's key set, on sampled windows (corners,
    edges, random) and every tail query."""
    hq, hkv = 4, 1
    sp = tuple(mesh_device.shape)[SP_AXIS]
    scale = HEAD_DIM**-0.5
    name = f"{latent}+{n_tail},{inputs}"
    asserted = inputs == "structured"
    geometry = ref.RefinerWindowGeometry(latent, (8, 4, 4), (2, 2, 2), n_tail)
    layout = ops.RefinerWindowLayout(geometry, sp, blocks_per_shard)
    density = layout.mask[:, 0].float().mean().item()
    logger.info(
        f"{geometry.n_video} video + {n_tail} tail tokens, {geometry.n_windows} windows {geometry.grid}, "
        f"{layout.rows_per_shard} rows/device, nb_pad {layout.nb_pad}, mask density {density:.4f}"
    )

    gen = torch.Generator().manual_seed(5)
    q, k, v = _attention_inputs(inputs, hq, hkv, geometry.n_tokens, gen)
    axes = [SP_AXIS, None, None, None]
    tq, tk, tv = (tensor.from_torch(layout.to_rows(t), device=mesh_device, mesh_axes=axes) for t in (q, k, v))
    routing = layout.upload(mesh_device, hq, SP_AXIS)

    program_config, compute, ccl_manager, offset = _sdpa_setup(
        mesh_device, ops.SPARSE_BLOCK, vsa_k_chunk_size(layout.rows_per_shard), "column", "hifi2", worker
    )
    run = lambda r: layout.from_rows(
        tensor.to_torch(
            ops.refiner_window_attention(
                tq, tk, tv, r, ccl_manager=ccl_manager, sp_axis=SP_AXIS, logical_n=layout.padded_len,
                program_config=program_config, compute_kernel_config=compute, ccl_core_grid_offset=offset,
            ),
            mesh_axes=axes,
        ).float()
    )  # fmt: skip
    out = run(routing)

    nw = geometry.n_windows
    edges = {0, nw - 1, geometry.grid[2] - 1, nw // 2, nw - geometry.grid[2]}
    windows = sorted(edges | set(torch.randint(0, nw, (min(48, nw),), generator=gen).tolist()))
    rows, expected = ref.refiner_window_attention(q, k, v, geometry, windows, True, scale)

    # Diagnostics (logged): error by row group and the worst windows, then the op with every real block kept vs
    # dense attention, i.e. the op's own floor on these inputs.
    is_tail = rows >= geometry.n_video
    for label, sel in (("video rows", ~is_tail), ("tail rows", is_tail)):
        if sel.any():
            _check(f"refiner_window_attention[{name}] {label}", out[:, rows[sel]], expected[:, sel],
                   pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False)  # fmt: skip
    row_err = (out[:, rows] - expected).pow(2).mean(dim=(0, 2)).sqrt() / expected.std()
    worst = row_err.topk(min(8, row_err.numel()))
    logger.info(f"worst rows (token, rel err): {list(zip(rows[worst.indices].tolist(), worst.values.tolist()))}")
    if geometry.n_tokens <= 20000:
        real = (layout.counts > 0).to(torch.int32)
        dense = {"block_mask": None, "block_counts": routing["block_counts"]}
        dense_mask = (layout.mask.clone() * 0 + real.view(1, 1, 1, -1)) * (layout.mask.sum(-1, keepdim=True) > 0)
        mapper_dims = [None, None]
        mapper_dims[SP_AXIS] = 0
        dense["block_mask"] = ttnn.from_torch(
            dense_mask.expand(-1, hq, -1, -1).contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mapper_dims),
        )  # fmt: skip
        out_dense = run(dense)
        kr = torch.arange(geometry.n_tokens)
        expected_dense = torch.nn.functional.scaled_dot_product_attention(
            q[:, rows].float(), k.repeat_interleave(hq // hkv, 0)[:, kr].float(),
            v.repeat_interleave(hq // hkv, 0)[:, kr].float(), scale=scale,
        )  # fmt: skip
        _check(f"sparse_ring_sdpa_all_blocks_kept[{name}]", out_dense[:, rows], expected_dense,
               pcc=BF16_PCC, rmse=BF16_RMSE, asserted=False)  # fmt: skip

    _check(f"refiner_window_attention[{name}]", out[:, rows], expected, pcc=ATTN_PCC, rmse=ATTN_RMSE,
           asserted=asserted, windows=len(windows), sp=sp, lowered=True)  # fmt: skip


# ---------------------------------------------------------------- ring attention speed (stage 4)

# The preview DiT's attention at the test size (1 s, 896x512): cond 7,211 tokens (7,424 padded, 928 rows per device),
# uncond 7,622 (7,680, 960 rows); 24 heads over TP 4 (6 per device), sequence over 8.
PERF_CASES = {"cond": (7211, 7424), "uncond": (7622, 7680),  # test size (1 s)
              "full_cond": (57612, 57856), "full_uncond": (58023, 58112)}  # full size (10 s); fmt: skip
# label -> (kind, q chunk, k chunk, reserve, case, heads); kinds: ring = ring_attention_with_sink (the model's op),
# local = plain SDPA of the local Q rows against the whole (replicated) K / V, no ring: the compute floor of the grid;
# ag = all-gather of K and V over the ring axis alone: the transport floor.
PERF_VARIANTS = {
    "ring_q128k256": ("ring", 128, 256, "row", "cond", 24),
    "ring_q64k256": ("ring", 64, 256, "row", "cond", 24),
    "ring_q32k256": ("ring", 32, 256, "row", "cond", 24),
    "ring_q64k128": ("ring", 64, 128, "row", "cond", 24),
    "ring_q128k128": ("ring", 128, 128, "row", "cond", 24),
    "ring_q128k512": ("ring", 128, 512, "row", "cond", 24),
    "ring_q64k512": ("ring", 64, 512, "row", "cond", 24),
    "ring_q256k512": ("ring", 256, 512, "row", "cond", 24),
    "ring_q128k256_col": ("ring", 128, 256, "column", "cond", 24),
    "ring_q64k256_col": ("ring", 64, 256, "column", "cond", 24),
    "ring_q128k256_unc": ("ring", 128, 256, "row", "uncond", 24),
    "ring_q128k256_h48": ("ring", 128, 256, "row", "cond", 48),
    "ring_q64k256_h48": ("ring", 64, 256, "row", "cond", 48),
    "local_q128k256": ("local", 128, 256, "none", "cond", 24),
    "local_q64k256": ("local", 64, 256, "none", "cond", 24),
    "local_q256k512": ("local", 256, 512, "none", "cond", 24),
    "ag_kv": ("ag", 0, 0, "row", "cond", 24),
    # a 7th element: options; links = the ring's link count (0: all the mesh has; the 4x8 Galaxy has 2),
    # pack = SDPAProgramConfig.min_blocked_pack_tiles (Blackhole default 2)
    "ag_kv_l1": ("ag", 0, 0, "row", "cond", 24, {"links": 1}),
    "ring_q128k256_p1": ("ring", 128, 256, "row", "cond", 24, {"pack": 1}),
    "ring_q128k256_p4": ("ring", 128, 256, "row", "cond", 24, {"pack": 4}),
    "ring_q128k256_p8": ("ring", 128, 256, "row", "cond", 24, {"pack": 8}),
    "ring_q64k256_p1": ("ring", 64, 256, "row", "cond", 24, {"pack": 1}),
    "ring_q64k256_p4": ("ring", 64, 256, "row", "cond", 24, {"pack": 4}),
    "ring_q64k256_p8": ("ring", 64, 256, "row", "cond", 24, {"pack": 8}),
    # worker grid width = Q chunks per head (one Q chunk per core): every head's cores are one gap-free row, so the
    # op multicasts each head's K / V along the row instead of the store-and-forward chain (head_chain_mcast)
    "ring_q128k256_w8": ("ring", 128, 256, "row", "cond", 24, {"width": 8}),
    "ring_q128k512_w8": ("ring", 128, 512, "row", "cond", 24, {"width": 8}),
    "ring_q96k256_w10": ("ring", 96, 256, "row", "cond", 24, {"width": 10}),
    "ring_q96k512_w10": ("ring", 96, 512, "row", "cond", 24, {"width": 10}),
    "ring_q160k256_w6": ("ring", 160, 256, "row", "cond", 24, {"width": 6}),
    "ring_q96k256": ("ring", 96, 256, "row", "cond", 24),
    "ring_q128k256_w8_unc": ("ring", 128, 256, "row", "uncond", 24, {"width": 8}),
    "ring_q96k256_w10_unc": ("ring", 96, 256, "row", "uncond", 24, {"width": 10}),
}


def _timed(mesh_device, fn, n: int, trace: bool) -> float:
    """Microseconds per call of `fn` (returns a tensor or a tuple of tensors): `n` calls captured in one trace and
    replayed (min of 3 replays), or untraced with one synchronize at the end."""
    import time

    def drop(o):
        for t in o if isinstance(o, (tuple, list)) else (o,):
            if isinstance(t, ttnn.Tensor) and t.is_allocated():
                ttnn.deallocate(t)

    for _ in range(2):
        drop(fn())
    ttnn.synchronize_device(mesh_device)
    times = []
    if trace:
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        outs = [fn() for _ in range(n)]
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        for _ in range(3):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            times.append(time.perf_counter() - t0)
        ttnn.release_trace(mesh_device, tid)
        for o in outs:
            drop(o)
    else:
        for _ in range(2):
            t0 = time.perf_counter()
            outs = [fn() for _ in range(n)]
            ttnn.synchronize_device(mesh_device)
            times.append(time.perf_counter() - t0)
            for o in outs:
                drop(o)
    return min(times) / n * 1e6


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "l1_small_size": 32768, "trace_region_size": 64_000_000},
                  id="4x8")],  # fmt: skip
    indirect=True,
)
def test_ring_sdpa_perf(mesh_device):
    """Time per call of the preview's ring attention at the test size for several program configs (MAGI2_SDPA_SWEEP:
    comma-separated labels of PERF_VARIANTS, default all), against the plain-SDPA compute floor and the K / V
    all-gather alone. MAGI2_SDPA_TRACE=0: untraced (the profiler run). Outputs of ring variants vs the first ring
    variant of the same case and heads: PCC (online-softmax order only)."""
    trace = os.environ.get("MAGI2_SDPA_TRACE", "1") == "1"
    n = int(os.environ.get("MAGI2_SDPA_ITERS", "10"))
    # "," or "+" separated ("+" passes through sbatch --export)
    labels = [s for s in os.environ.get("MAGI2_SDPA_SWEEP", ",".join(PERF_VARIANTS)).replace("+", ",").split(",") if s]
    extra_file = os.path.join(os.path.dirname(__file__), "sdpa_sweep_extra.txt")  # more labels for a queued job
    if os.path.exists(extra_file):
        with open(extra_file) as f:
            labels += [s for s in f.read().replace("+", ",").replace("\n", ",").split(",") if s.strip()]
        labels = [s.strip() for s in labels]
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    scale = HEAD_DIM**-0.5
    gen = torch.Generator().manual_seed(6)
    class _Inputs(dict):  # made on first use (the full-size cases are large)
        def __missing__(self, case):
            tokens, padded = PERF_CASES[case]
            g = torch.Generator().manual_seed(6 + list(PERF_CASES).index(case))
            q, k, v = (torch.nn.functional.pad(t, (0, 0, 0, padded - tokens)).unsqueeze(0)
                       for t in _attention_inputs("structured", 24, 24, tokens, g))  # fmt: skip
            self[case] = (q, k, v, tokens)
            return self[case]

    inputs = _Inputs()
    sinks = CHECKPOINT_SINKS
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)
    axes = [None, TP_AXIS, SP_AXIS, None]
    dev = {}  # (case, heads) -> device tensors

    def device_inputs(case, heads):
        if (case, heads) not in dev:
            q, k, v, _ = inputs[case]
            rep = heads // 24
            q, k, v = (t.repeat(1, rep, 1, 1) for t in (q, k, v))
            tq, tk, tv = (tensor.from_torch(t, device=mesh_device, mesh_axes=axes) for t in (q, k, v))
            full = [tensor.from_torch(t, device=mesh_device, mesh_axes=[None, TP_AXIS, None, None]) for t in (k, v)]
            sink = ops.sink_tensor(sinks.repeat(rep), scale, mesh_device, TP_AXIS)
            dev[(case, heads)] = (tq, tk, tv, full, sink)
        return dev[(case, heads)]

    managers = {NUM_LINKS: ccl_manager}

    def manager(links):
        if links == 0:
            from models.common.tt_ccl import get_num_links

            links = get_num_links(mesh_device)
            logger.info(f"SDPA_PERF mesh links: {links}")
        if links not in managers:
            managers[links] = CCLManager(mesh_device=mesh_device, num_links=links, topology=ttnn.Topology.Ring)
        return managers[links]

    def variant(label):
        """PERF_VARIANTS entry, or parsed from
        ring|local_q<q>k<k>[_w<width>][_p<pack>][_l<links>][_col][_full][_unc][_h<heads>] (full: the full-size case),
        exp_q<q>k<k>_c<columns>_r<rows>[_n<workers per link>][_b<buffers>][_fix][_full][_unc] (a43: exp_ring_joint
        SDPA, no sink; _fix: + the sink applied from its LSE on device) or agx_w<workers>_b<buffers>_c<chunks per
        sync>[_full][_unc] (a43: the K / V all-gather with these hyperparameters)."""
        if label in PERF_VARIANTS:
            return PERF_VARIANTS[label]
        m = re.fullmatch(r"exp_q(\d+)k(\d+)_c(\d+)_r(\d+)((?:_(?:n\d+|b\d+|fix|sink|full|unc))*)", label)
        if m:
            parts = [p for p in m[5].split("_") if p]
            opts = {"cols": int(m[3]), "rows": int(m[4]), "fix": "fix" in parts, "sink": "sink" in parts}
            opts.update({{"n": "workers", "b": "buffers"}[p[0]]: int(p[1:]) for p in parts if p[0] in "nb"})
            case = ("full_" if "full" in parts else "") + ("uncond" if "unc" in parts else "cond")
            return ("exp", int(m[1]), int(m[2]), "none", case, 24, opts)
        m = re.fullmatch(r"agx_w(\d+)_b(\d+)_c(\d+)((?:_(?:full|unc))*)", label)
        if m:
            case = ("full_" if "full" in m[4] else "") + ("uncond" if "unc" in m[4] else "cond")
            return ("agx", 0, 0, "row", case, 24, {"workers": int(m[1]), "buffers": int(m[2]), "chunks": int(m[3])})
        m = re.fullmatch(r"(ring|local)_q(\d+)k(\d+)((?:_(?:w\d+|p\d+|l\d+|col|full|unc|h\d+))*)", label)
        assert m, f"unknown SDPA perf label {label}"
        parts = [p for p in m[4].split("_") if p]
        opts = {{"w": "width", "p": "pack", "l": "links"}[p[0]]: int(p[1:]) for p in parts if p[0] in "wpl"}
        heads = next((int(p[1:]) for p in parts if p[0] == "h"), 24)
        reserve = "none" if m[1] == "local" else ("column" if "col" in parts else "row")
        case = ("full_" if "full" in parts else "") + ("uncond" if "unc" in parts else "cond")
        return (m[1], int(m[2]), int(m[3]), reserve, case, heads, opts)

    results, base_out = {}, {}
    for label in labels:
        kind, qc, kc, reserve, case, heads, *extra = variant(label)
        opts = extra[0] if extra else {}
        tq, tk, tv, (fk, fv), sink = device_inputs(case, heads)
        try:
            ccl_manager = manager(opts.get("links", NUM_LINKS))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SDPA_PERF {label}: no CCL manager: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            results[label] = None
            continue
        tokens = inputs[case][3]
        grid = mesh_device.compute_with_storage_grid_size()
        if kind == "ring":
            worker = (opts["width"], grid.y - 1) if "width" in opts else None
            program_config, compute, _, offset = _sdpa_setup(mesh_device, qc, kc, reserve, "hifi2", worker)
            if "pack" in opts:
                program_config.min_blocked_pack_tiles = opts["pack"]
            fn = lambda: ops.ring_attention_with_sink(
                tq, tk, tv, sink, ccl_manager=ccl_manager, sp_axis=SP_AXIS, logical_n=tokens, scale=scale,
                program_config=program_config, compute_kernel_config=compute, ccl_core_grid_offset=offset,
            )  # fmt: skip
        elif kind == "local":
            program_config, compute, _, _ = _sdpa_setup(mesh_device, qc, kc, "row", "hifi2", (grid.x, grid.y))
            fn = lambda: ttnn.transformer.scaled_dot_product_attention(
                tq, fk, fv, is_causal=False, scale=scale, program_config=program_config, compute_kernel_config=compute
            )  # fmt: skip
        elif kind == "exp":
            program_config, compute, _, _ = _sdpa_setup(mesh_device, qc, kc, "row", "hifi2",
                                                         (opts["cols"] + 1, opts["rows"]))  # fmt: skip
            raw_sink = (sinks.repeat(heads // 24) if heads > 24 else sinks).float()
            sink_dev = tensor.from_torch(raw_sink.view(1, -1, 1, 1), device=mesh_device,
                                         mesh_axes=[None, TP_AXIS, None, None])  # fmt: skip
            exp_call = lambda: ttnn.transformer.exp_ring_joint_scaled_dot_product_attention(
                tq, tk, tv, persistent_output_buffer_k=ccl_manager.get_ag_ping_pong_buffer(tk.shape, 2, SP_AXIS),
                persistent_output_buffer_v=ccl_manager.get_ag_ping_pong_buffer(tv.shape, 2, SP_AXIS),
                joint_strategy="rear", logical_n=tokens, program_config=program_config, scale=scale,
                compute_kernel_config=compute, dim=2,
                multi_device_global_semaphore=ccl_manager.get_exp_ring_ping_pong_semaphore(SP_AXIS),
                num_links=ccl_manager.num_links, cluster_axis=SP_AXIS, mesh_device=mesh_device,
                topology=ccl_manager.topology, subdevice_id=ccl_manager.ccl_sub_device_id,
                num_workers_per_link=opts.get("workers", max(1, opts["rows"] // 2)),
                num_buffers_per_channel=opts.get("buffers", 32),
                **({"attention_sink": sink} if opts["sink"] else {}),
            )  # fmt: skip

            def exp_fn(fix=opts["fix"]):
                out, joint, lse = exp_call()
                if joint is not None and joint.is_allocated():
                    ttnn.deallocate(joint)
                if not fix:
                    ttnn.deallocate(lse)
                    return out
                # sink: out * S / (S + e^s) = out * sigmoid(lse - s), lse = log S of the scaled logits
                w = ttnn.sigmoid(ttnn.subtract(lse, sink_dev))
                ttnn.deallocate(lse)
                fixed = ttnn.multiply(out, w, dtype=ttnn.bfloat16)
                ttnn.deallocate(w)
                ttnn.deallocate(out)
                return fixed

            fn = exp_fn
            try:  # LSE layout / meaning, once per label: host-side sink fix vs the ring op with the sink
                out, _, lse = exp_call()
                o = tensor.to_torch(out, mesh_axes=axes).float()[:, :, :tokens]
                l = tensor.to_torch(lse, mesh_axes=axes).float()
                logger.info(f"SDPA_PERF {label}: lse shape {list(lse.shape)} (device), {list(l.shape)} (host), "
                            f"sample {l[0, 0, :3, :2].tolist()}")  # fmt: skip
                key = (case, heads)
                if key in base_out:
                    ref_o = base_out[key][1]
                    s = raw_sink.view(1, -1, 1, 1)
                    for name, lv in (("lse", l[..., :tokens, :1]), ("lse*scale", l[..., :tokens, :1] * scale)):
                        fixed = o * torch.sigmoid(lv - s)
                        pcc, rmse = _metrics(fixed, ref_o)
                        logger.info(f"SDPA_PERF {label}: host fix with {name}: vs {base_out[key][0]}: PCC {pcc:.7f}, "
                                    f"RMSE/std {rmse:.2e}")  # fmt: skip
                    pcc, rmse = _metrics(o, ref_o)
                    logger.info(f"SDPA_PERF {label}: no fix vs {base_out[key][0]}: PCC {pcc:.7f}, RMSE/std {rmse:.2e}")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SDPA_PERF {label}: lse check failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
        elif kind == "agx":
            ag_kw = dict(num_workers_per_link=opts["workers"], num_buffers_per_channel=opts["buffers"],
                         chunks_per_sync=opts["chunks"])  # fmt: skip
            fn = lambda: tuple(
                ttnn.experimental.all_gather_async(
                    t, persistent_output_buffer=ccl_manager.get_ag_ping_pong_buffer(t.shape, 2, SP_AXIS), dim=2,
                    multi_device_global_semaphore=ccl_manager.get_ag_ping_pong_semaphore(SP_AXIS),
                    num_links=ccl_manager.num_links, topology=ccl_manager.topology, cluster_axis=SP_AXIS, **ag_kw)
                for t in (tk, tv)
            ) and ()  # fmt: skip
        else:
            # returns nothing: the outputs are the manager's persistent buffers, which the timer must not free
            fn = lambda: (
                ccl_manager.all_gather(tk, dim=2, mesh_axis=SP_AXIS, use_hyperparams=False, use_persistent_buffer=True),
                ccl_manager.all_gather(tv, dim=2, mesh_axis=SP_AXIS, use_hyperparams=False, use_persistent_buffer=True),
            ) and ()  # fmt: skip
        try:
            us = _timed(mesh_device, fn, n, trace)
        except Exception as e:  # noqa: BLE001 - a config the op refuses: recorded, the sweep goes on
            logger.warning(f"SDPA_PERF {label}: failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            results[label] = None
            continue
        flops = 4 * heads // tp * (inputs[case][3] / sp) * tokens * HEAD_DIM
        detail = ""
        if kind == "ring":
            out = tensor.to_torch(fn(), mesh_axes=axes).float()[:, :, :tokens]
            key = (case, heads)
            if key not in base_out:
                base_out[key] = (label, out)
            else:
                pcc, rmse = _metrics(out, base_out[key][1])
                detail = f", vs {base_out[key][0]}: PCC {pcc:.7f}, RMSE/std {rmse:.2e}"
        results[label] = us
        logger.info(f"SDPA_PERF {label}: {us:.1f} us per call, {flops / us / 1e6:.1f} TFLOP/s per device "
                    f"({kind}, q {qc} k {kc}, {reserve}, {case}, {heads} heads{', traced' if trace else ''}){detail}")  # fmt: skip
        _record(name=f"sdpa_perf[{label}]", metric="us_per_call", value=us, threshold=None, passed=True, asserted=False)
    logger.info(f"SDPA_PERF summary: {json.dumps({k: (round(v, 1) if v else None) for k, v in results.items()})}")


# ---------------------------------------------------------------- collectives speed (stage 4, a38)

# The preview DiT's collectives per layer at R local rows (1888: CFG cond + uncond in one pass; 928: one sequence):
#   ar  TP all-reduce of a row-parallel linear's output [1, 1, R, 3072] bf16 (reduce-scatter + all-gather, TP 4)
#   ag  MoE input all-gather over SP of the local heads [1, 3, R, 256] bf16 (dim 2, SP 8)
#   rs  MoE output reduce-scatter over SP of the combined expert rows [1, 3, 8 R, 256] bf16 (dim 2, SP 8)
#   rsf the same bytes as rs with the rows outermost [1, 1, 8 R, 768] (contiguous chunks)
#   mp  attention output projection x [1, 1, R, 768] @ w [768, 3072] + TP all-reduce (matmul inputs)
#   mk  MoE output K-concat x [1, 1, R, 2048] @ w [2048, 3072] + TP all-reduce
CCL_CASES = {"ar": ("tp", [1, 1, 1, 3072], 2), "ag": ("sp", [1, 3, 1, 256], 2), "rs": ("sp", [1, 3, 8, 256], 2),
             "rsf": ("sp", [1, 1, 8, 768], 2), "mp": ("tp", [1, 1, 1, 768], 2),
             "mk": ("tp", [1, 1, 1, 2048], 2)}  # fmt: skip


def _ccl_label(label: str):
    """<case><rows>:<impl>[:<opts>]: impl rsag (reduce-scatter + all-gather, ar only), rs, ag, direct
    (reduce_scatter_minimal_direct; ar: + all-gather), allreduce (ttnn.all_reduce, ar only); opts comma-separated:
    rw<n> / rc<n> / rb<n> (reduce-scatter workers per link / chunks per sync / buffers per channel), aw / ac / ab (the
    all-gather's), lin (reduce-scatter Linear topology), bc (all-gather use_broadcast), l<n> (links)."""
    parts = label.split(":")
    m = re.fullmatch(r"([a-z]+)(\d+)", parts[0])
    assert m and m[1] in CCL_CASES, label
    opts = {}
    for o in (parts[2].split(",") if len(parts) > 2 else []):
        mm = re.fullmatch(r"([a-z]+)(\d*)", o)
        assert mm, label
        opts[mm[1]] = int(mm[2]) if mm[2] else True
    return m[1], int(m[2]), parts[1], opts


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**ring_params_8k_req_exact_devices, "trace_region_size": 64_000_000}, id="4x8")],
    indirect=True,
)
def test_ccl_perf(mesh_device):
    """Time per call (traced, MAGI2_CCL_TRACE=0 untraced) of the preview's collectives with several hyperparameter /
    op choices (MAGI2_CCL_SWEEP: labels as `_ccl_label`, "+" separated); outputs vs the first label of the same case
    and rows (max diff: bf16 sum order of the reduce-scatter only)."""
    trace = os.environ.get("MAGI2_CCL_TRACE", "1") == "1"
    n = int(os.environ.get("MAGI2_CCL_ITERS", "20"))
    default = ("ar1888:rsag+ar1888:rsag:rw4,rc8+ar1888:rsag:rw4,rc4+ar1888:rsag:rw1+ar1888:rsag:rc8+ar1888:rsag:rc1"
               "+ar1888:rsag:aw4,ac16+ar1888:rsag:aw3,ac16,ab2+ar1888:rsag:lin+ar1888:direct+ar1888:allreduce"
               "+ag1888:ag+ag1888:ag:aw3,ac16,ab2+ag1888:ag:aw4,ac32+ag1888:ag:aw4,ac8+ag1888:ag:bc"
               "+rs1888:rs+rs1888:rs:rw4,rc8+rs1888:rs:rw4,rc2+rs1888:rs:rw2,rc8+rs1888:rs:rw1+rs1888:rs:lin"
               "+rs1888:direct+rsf1888:rs+rsf1888:rs:rw4,rc8")  # fmt: skip
    labels = [s for s in os.environ.get("MAGI2_CCL_SWEEP", default).replace(",+", "+").split("+") if s]
    extra_file = os.path.join(os.path.dirname(__file__), "ccl_sweep_extra.txt")
    if os.path.exists(extra_file):
        with open(extra_file) as f:
            labels += [s.strip() for s in f.read().replace("\n", "+").split("+") if s.strip()]
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    managers = {}

    def manager(links, lin=False):
        key = (links, lin)
        if key not in managers:
            managers[key] = CCLManager(mesh_device=mesh_device, num_links=links, topology=ttnn.Topology.Ring,
                                       reduce_scatter_topology=ttnn.Topology.Linear if lin else None)  # fmt: skip
        return managers[key]

    inputs = {}

    def device_input(case, rows):
        if (case, rows) not in inputs:
            axis, shape, _ = CCL_CASES[case]
            shape = list(shape)
            shape[2] *= rows
            g = torch.Generator().manual_seed(11 + rows)
            # per device a different [shape]: the mesh holds [tp, 1, sp * rows, C] split over both axes
            full = torch.randn([tp * shape[0], shape[1], sp * shape[2], shape[3]], generator=g)
            inputs[(case, rows)] = tensor.from_torch(full, device=mesh_device, dtype=ttnn.bfloat16,
                                                     mesh_axes=[TP_AXIS, None, SP_AXIS, None])  # fmt: skip
        return inputs[(case, rows)]

    def rs(ccl, x, axis, o):
        params = {**ccl.get_rs_hyperparams(x.shape)}
        for k, name in (("rw", "num_workers_per_link"), ("rc", "chunks_per_sync"), ("rb", "num_buffers_per_channel")):
            if k in o:
                params[name] = o[k]
        return ttnn.experimental.reduce_scatter_minimal_async(
            x, persistent_output_buffers=None, barrier_semaphore=ccl.get_barrier_semaphore(axis),
            dim=CCL_AXIS_DIM[axis], multi_device_global_semaphore=ccl.get_rs_ping_pong_semaphore(axis),
            num_links=ccl.num_links, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ccl.reduce_scatter_topology,
            cluster_axis=axis, **params,
        )  # fmt: skip

    def ag(ccl, x, axis, o):
        params = {}
        for k, name in (("aw", "num_workers_per_link"), ("ac", "chunks_per_sync"), ("ab", "num_buffers_per_channel")):
            if k in o:
                params[name] = o[k]
        return ttnn.experimental.all_gather_async(
            x, persistent_output_buffer=None, barrier_semaphore=ccl.get_barrier_semaphore(axis),
            dim=CCL_AXIS_DIM[axis], multi_device_global_semaphore=ccl.get_ag_ping_pong_semaphore(axis),
            num_links=ccl.num_links, topology=ccl.topology, cluster_axis=axis, use_broadcast=bool(o.get("bc")), **params,
        )  # fmt: skip

    def rs2(ccl, x, axis, o):  # ttnn.reduce_scatter (tiled intermediate, op-owned semaphores)
        params = {}
        for k, name in (("rw", "num_workers_per_link"), ("rc", "chunks_per_sync"), ("rb", "num_buffers_per_channel")):
            if k in o:
                params[name] = o[k]
        return ttnn.reduce_scatter(x, CCL_AXIS_DIM[axis], cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   num_links=ccl.num_links, topology=ccl.reduce_scatter_topology, **params)  # fmt: skip

    def ag2(ccl, x, axis, o):  # ttnn.all_gather
        params = {}
        for k, name in (("aw", "num_workers_per_link"), ("ac", "chunks_per_sync"), ("ab", "num_buffers_per_channel")):
            if k in o:
                params[name] = o[k]
        return ttnn.all_gather(x, CCL_AXIS_DIM[axis], cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               num_links=ccl.num_links, topology=ccl.topology, **params)  # fmt: skip

    def direct(x, axis, o):
        return ttnn.experimental.reduce_scatter_minimal_direct(
            x, CCL_AXIS_DIM[axis], cluster_axis=axis, num_links=o.get("l", NUM_LINKS),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )  # fmt: skip

    CCL_AXIS_DIM = {TP_AXIS: 3, SP_AXIS: 2}
    results, base = {}, {}
    for label in labels:
        case, rows, impl, o = _ccl_label(label)
        axis = TP_AXIS if CCL_CASES[case][0] == "tp" else SP_AXIS
        x = device_input(case, rows)
        try:
            ccl = manager(o.get("l", NUM_LINKS), bool(o.get("lin")))
            if case in ("mp", "mk"):
                # mm: the matmul alone (the model's blocking); mmar: + the TP all-reduce (opt t: ttnn.reduce_scatter);
                # mmrs: fused matmul + reduce-scatter (MMRS) + all-gather
                from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm

                k = CCL_CASES[case][1][3]
                if ("w", k) not in inputs:
                    wt = torch.randn(k, 3072, generator=torch.Generator().manual_seed(k)) / k**0.5
                    inputs[("w", k)] = tensor.from_torch(wt, device=mesh_device, dtype=ttnn.bfloat16)
                w = inputs[("w", k)]
                lay = lm.MeshLayout(mesh_device, ccl, SP_AXIS, TP_AXIS)
                cfg = lm.hifi4(mesh_device)
                mmf = lambda: lm.matmul(x, w, compute=cfg, dtype=ttnn.bfloat16)  # noqa: E731

                def mmar(t=bool(o.get("t"))):
                    lm.CCL_OPS["rs"] = t
                    try:
                        return lay.all_reduce(mmf())
                    finally:
                        lm.CCL_OPS["rs"] = False

                fn = {"mm": mmf, "mmar": mmar, "mmrs": lambda: lay.matmul_all_reduce(x, w, cfg)}[impl]
            elif impl == "rsag":
                fn = lambda: ag(ccl, rs(ccl, x, axis, o), axis, o)  # noqa: E731
            elif impl == "rsag2":
                fn = lambda: ag2(ccl, rs2(ccl, x, axis, o), axis, o)  # noqa: E731
            elif impl == "rs2ag":
                fn = lambda: ag(ccl, rs2(ccl, x, axis, o), axis, o)  # noqa: E731
            elif impl == "rsag2b":
                fn = lambda: ag2(ccl, rs(ccl, x, axis, o), axis, o)  # noqa: E731
            elif impl == "rs2":
                fn = lambda: rs2(ccl, x, axis, o)  # noqa: E731
            elif impl == "ag2":
                fn = lambda: ag2(ccl, x, axis, o)  # noqa: E731
            elif impl == "rs":
                fn = lambda: rs(ccl, x, axis, o)  # noqa: E731
            elif impl == "ag":
                fn = lambda: ag(ccl, x, axis, o)  # noqa: E731
            elif impl == "direct":
                fn = (lambda: ag(ccl, direct(x, axis, o), axis, o)) if case == "ar" else (lambda: direct(x, axis, o))  # noqa: E731
            elif impl == "allreduce":
                fn = lambda: ttnn.all_reduce(x, cluster_axis=axis, num_links=ccl.num_links, topology=ttnn.Topology.Ring,
                                             memory_config=ttnn.DRAM_MEMORY_CONFIG)  # noqa: E731  # fmt: skip
            else:
                raise ValueError(impl)
            out = tensor.to_torch(fn(), mesh_axes=[TP_AXIS, None, SP_AXIS, None]).float()
            us_u = _timed(mesh_device, fn, n, False)
            us = us_u
            if trace:
                try:
                    us = _timed(mesh_device, fn, n, True)
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"CCL_PERF {label}: trace failed ({type(e).__name__}): untraced only")
                    trace = False
        except Exception as e:  # noqa: BLE001 - a config the op refuses: recorded, the sweep goes on
            logger.warning(f"CCL_PERF {label}: failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
            results[label] = None
            continue
        key = (case, rows)
        detail = ""
        if key not in base:
            base[key] = (label, out)
        elif base[key][1].shape == out.shape:
            d = (out - base[key][1]).abs().max().item()
            pcc, _ = _metrics(out, base[key][1])
            detail = f", vs {base[key][0]}: max diff {d:.3g}, PCC {pcc:.7f}"
        results[label] = us
        logger.info(f"CCL_PERF {label}: {us:.1f} us per call{' traced' if trace else ''}, untraced {us_u:.1f}{detail}")
    logger.info(f"CCL_PERF summary: {json.dumps({k: (round(v, 1) if v else None) for k, v in results.items()})}")


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), ring_params_8k_req_exact_devices, id="4x8")],
    indirect=True,
)
def test_router_sfpi(mesh_device):
    """a38: router logits pair kernels (router2 / router4, with and without the a36 sigmoid + bias epilogue) with the
    per-step products as one SFPI pass (router_kernel.SFPI) vs the tile calls: bit-identical outputs, time per call
    (untraced, 10 calls) at 928 and 1888 rows per device."""
    import time

    from models.tt_dit.models.transformers.magi2 import router_kernel as rk

    h, d, e = 3, 256, 256
    gen = torch.Generator().manual_seed(5)
    tp = tuple(mesh_device.shape)[TP_AXIS]
    # a different gate per TP device (heads over TP, as in the model): checks the compact-g per-device placement
    gate = tensor.from_torch(torch.randn(tp * h, d, e, generator=gen) / 16, device=mesh_device, dtype=ttnn.float32,
                             mesh_axes=[TP_AXIS, None, None])  # fmt: skip
    bias = tensor.from_torch(torch.randn(1, h, 1, e, generator=gen) * 0.01, device=mesh_device, dtype=ttnn.float32)
    ok = True
    if os.environ.get("MAGI2_ROUTER_DIAG") == "1":  # timing only: SFPI kernel without SFPU / unpacks / both
        x = tensor.from_torch(torch.randn(1, h, 1888, d, generator=gen), device=mesh_device, dtype=ttnn.bfloat16)
        for pair in (True, 4):
            for diag in (0, 2, 3, 4, 5):
                rk.SFPI.update(on=True, compact=False, diag=diag, dmb=True)
                fn = lambda: rk.router_logits(x, gate, 16, pair=pair)  # noqa: E731
                fn()
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                for _ in range(10):
                    fn()
                ttnn.synchronize_device(mesh_device)
                logger.info(f"A38 router diag pair {pair} RT_DIAG {max(diag - 1, 0)}: "
                            f"{(time.perf_counter() - t0) * 1e5:.1f} us per call")  # fmt: skip
        rk.SFPI.update(on=False, compact=False, diag=0)
        return
    for rows in (928, 1888):
        x = tensor.from_torch(torch.randn(1, h, rows, d, generator=gen), device=mesh_device, dtype=ttnn.bfloat16)
        for pair in (True, 4):
            for b in (None, bias):
                res, outs = {}, {}
                for mode in ("off", "sfpi_dmb_gc", "sfpi_dmb_gc16"):
                    rk.SFPI.update(on=mode.startswith("sfpi"), compact=False, dmb="dmb" in mode, b4="b4" in mode,
                                   gc="gc" in mode, xb16="gc16" in mode)  # fmt: skip
                    fn = lambda: rk.router_logits(x, gate, 16, pair=pair, bias=b)  # noqa: E731
                    try:
                        o = fn()
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f"A38 router {mode} failed: {type(e).__name__}: {str(e)[:2000]}")
                        ok = False
                        continue
                    # every device's output (the gate differs over TP)
                    outs[mode] = [ttnn.to_torch(dt) for t in (o if isinstance(o, tuple) else (o,))
                                  for dt in ttnn.get_device_tensors(t)]  # fmt: skip
                    ttnn.synchronize_device(mesh_device)
                    t0 = time.perf_counter()
                    for _ in range(10):
                        fn()
                    ttnn.synchronize_device(mesh_device)
                    res[mode] = (time.perf_counter() - t0) * 1e5
                for mode in ("sfpi_dmb_gc", "sfpi_dmb_gc16"):
                    if mode not in outs:
                        continue
                    same = all(torch.equal(a, c) for a, c in zip(outs["off"], outs[mode]))
                    diff = max((a - c).abs().max().item() for a, c in zip(outs["off"], outs[mode]))
                    ok = ok and same
                    logger.info(f"A38 router {mode} rows {rows} pair {pair} epi {b is not None}: bitwise {same} "
                                f"(max diff {diff:.3g}), us per call off {res['off']:.1f} {mode} {res[mode]:.1f}")  # fmt: skip
    rk.SFPI.update(on=False, compact=False, dmb=False, b4=False, gc=False, xb16=False)
    assert ok
