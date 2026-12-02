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
    program_config, compute, ccl_manager, offset = _sdpa_setup(mesh_device, 256, 512, "row", "hifi2")
    run = lambda s, cfg=compute: tensor.to_torch(
        ops.ring_attention_with_sink(
            tq, tk, tv, s, ccl_manager=ccl_manager, sp_axis=SP_AXIS, logical_n=tokens, scale=scale,
            program_config=program_config, compute_kernel_config=cfg, ccl_core_grid_offset=offset,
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


@ONE_CHIP
def test_fused_experts_op_time(mesh_device):
    """Timing of unified_routed_expert_moe (precise mode) at one device's MAGI-2 MoE shape: 3 local heads x 32 local
    experts (96), 256 -> 1280 -> 256, swiglu7, x indexed by x_row_index, row-major output. Synchronized wall time per
    call over several expert-count / row-count cases, to split the op's time into a fixed cost per expert and a cost
    per routed row. Timing only (correctness: test_preview_moe_layer)."""
    import time

    from models.tt_dit.models.transformers.magi2.layers_magi2 import hifi4

    g_count, d, inter, n = 96, 256, 1280, 7232  # n: region rows per expert (the cond pass's all-gathered rows)
    dev, rm = mesh_device, ttnn.ROW_MAJOR_LAYOUT
    gen = torch.Generator().manual_seed(5)

    def u32(t):
        return ttnn.from_torch(t.to(torch.int32), dtype=ttnn.uint32, layout=rm, device=dev)

    def weights(rows, cols):
        return [ttnn.from_torch((torch.randn(1, rows, cols, generator=gen) / math.sqrt(rows)).bfloat16(),
                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(g_count)]  # fmt: skip

    w_g, w_u, w_d = weights(d, inter), weights(d, inter), weights(inter, d)
    x_rm = ttnn.from_torch(torch.randn(3 * n, d, generator=gen).bfloat16(), dtype=ttnn.bfloat16, layout=rm, device=dev)
    idx_table = u32(torch.arange(g_count).view(1, g_count))
    offsets = u32((torch.arange(g_count) * n).view(1, g_count))
    x_row_index = u32(torch.randint(0, 3 * n, (1, g_count * n), generator=gen))
    lofi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi,
                                                  fp32_dest_acc_en=False, packer_l1_acc=True)  # fmt: skip

    # Op variants (env switches read at the call; part of the program cache key), each timed on every case below:
    # the default, the down matmul as one K-block per grid column, the writer's output drain not deferred past the
    # next chunk's weight feed, no prefetch of the next chunk's gate/up weights, neither (the tip's kernel).
    # MAGI2_FUSED_OP_VARIANTS adds more ("name:ENV=1+ENV2=1,...").
    variants = {
        "": {},
        " per-column down": {"UNIFIED_ROUTED_EXPERT_PER_COLUMN_DOWN": "1"},
        " no pipe": {"UNIFIED_ROUTED_EXPERT_NO_PIPE": "1"},
        " no prefetch": {"UNIFIED_ROUTED_EXPERT_NO_PREFETCH": "1"},
        " neither": {"UNIFIED_ROUTED_EXPERT_NO_PIPE": "1", "UNIFIED_ROUTED_EXPERT_NO_PREFETCH": "1"},
    }
    for spec in filter(None, os.environ.get("MAGI2_FUSED_OP_VARIANTS", "").split(",")):
        vname, envs = spec.split(":", 1)
        variants[f" {vname}"] = dict(e.split("=", 1) for e in envs.split("+"))
    same_w = ([w_g[0]] * g_count, [w_u[0]] * g_count, [w_d[0]] * g_count)  # every expert on expert 0's weights

    def run(counts: list[int], cfg, env: dict | None = None, keep: bool = False, weights_=None):
        c = u32(torch.tensor(counts).view(1, g_count))
        wg, wu, wd = weights_ or (w_g, w_u, w_d)
        env = env or {}
        os.environ.update(env)

        def call():
            return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                x_rm, offsets, c, idx_table, wg, wu, wd, n, compute_kernel_config=cfg,
                activation=ttnn.RoutedExpertActivation.SwiGluOai, x_row_index=x_row_index, output_row_major=True,
            )  # fmt: skip

        try:
            for _ in range(2):
                ttnn.deallocate(call())
            ttnn.synchronize_device(dev)
            reps = 10
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.deallocate(call())
            ttnn.synchronize_device(dev)
            ms = 1000 * (time.perf_counter() - t0) / reps
            out = ttnn.to_torch(call()).float().view(g_count, n, d) if keep else None
        finally:
            for k in env:
                os.environ.pop(k, None)
        ttnn.deallocate(c)
        return (ms, out) if keep else ms

    # Every variant against the default on the same input, valid rows only (the rest of each expert region is never
    # written): uniform 169-row experts, and a skewed mix with multi-chunk and empty experts.
    result = {}
    for check_name, counts_check in {"uniform": [169] * 96,
                                     "skewed": [3000, 0, 1500, 800, 0] + [120, 7, 0, 333] * 22 + [64, 65, 1]}.items():  # fmt: skip
        _, ref = run(counts_check, hifi4(dev), keep=True)
        rows = torch.cat([ref[e, :k].flatten() for e, k in enumerate(counts_check)])
        assert torch.isfinite(rows).all()
        for vname, env in list(variants.items())[1:]:
            _, out = run(counts_check, hifi4(dev), env=env, keep=True)
            other = torch.cat([out[e, :k].flatten() for e, k in enumerate(counts_check)])
            pcc = float(torch.corrcoef(torch.stack([rows.double(), other.double()]))[0, 1])
            max_diff = float((rows - other).abs().max())
            logger.info(f"{check_name}: default vs{vname}: PCC {pcc:.7f}, max |diff| {max_diff:.3e}")
            result[f"{check_name} default vs{vname} pcc"] = round(pcc, 7)
            result[f"{check_name} default vs{vname} max_diff"] = max_diff
            assert pcc >= 0.99999, (check_name, vname, pcc, max_diff)

    for vname, env in variants.items():
        result[f"96x169 same weights{vname}"] = round(run([169] * 96, hifi4(dev), env=env, weights_=same_w), 3)

    cases = {
        "96x169 (cond mean)": [169] * 96,
        "96x338 (CFG mean)": [338] * 96,
        "96x32": [32] * 96,
        "96x1": [1] * 96,
        "48x338 + 48 empty": [338] * 48 + [0] * 48,
        "24x338 + 72 empty": [338] * 24 + [0] * 72,
        "12x1352 + 84 empty": [1352] * 12 + [0] * 84,
        "1x7200 + 95 empty": [7200] + [0] * 95,
        "all empty": [0] * 96,
        "skewed (3000, 1500, 800, 93x120)": [3000, 1500, 800] + [120] * 93,
    }
    for name, counts in cases.items():
        for vname, env in variants.items():
            result[f"{name}{vname}"] = round(run(counts, hifi4(dev), env=env), 3)
        logger.info(f"FUSED OP TIME {name} ({sum(counts)} rows): "
                    + ", ".join(f"{result[name + v]} ms{v or ' default'}" for v in variants))  # fmt: skip
    try:
        result["96x169 LoFi bf16-dest"] = round(run([169] * 96, lofi), 3)
    except Exception as e:  # noqa: BLE001
        result["96x169 LoFi bf16-dest"] = f"{type(e).__name__}: {e}"[:200]
    logger.info(f"FUSED OP TIMES {json.dumps(result)}")
    _record(name="fused_experts_op_time", **result)


def _profiler_zones(path: str) -> tuple[float, dict]:
    """The newest run's device-profiler zones in profile_log_device.csv: (MHz, {(core_x, core_y, risc): [(name, start
    cycle, end cycle), ...]})."""
    import csv

    with open(path) as f:
        first = f.readline()
        mhz = float(first.split("CHIP_FREQ[MHz]:")[1].split(",")[0]) if "CHIP_FREQ" in first else 1350.0
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    col = {name: head.index(name) for name in head}
    t_col = next(i for i, h in enumerate(head) if h.startswith("time["))
    run_col = col.get("run host ID", col.get("run ID"))
    body = [r for r in rows[1:] if len(r) == len(head)]
    if run_col is not None:
        last = max(int(r[run_col]) for r in body)
        body = [r for r in body if int(r[run_col]) == last]
    open_zones, zones = {}, {}
    for r in sorted(body, key=lambda r: int(r[t_col])):
        name, kind = r[col["zone name"]].strip(), r[col["type"]].strip()
        key = (int(r[col["core_x"]]), int(r[col["core_y"]]), r[col["RISC processor type"]].strip())
        if kind == "ZONE_START":
            open_zones.setdefault((key, name), []).append(int(r[t_col]))
        elif kind == "ZONE_END" and open_zones.get((key, name)):
            zones.setdefault(key, []).append((name, open_zones[(key, name)].pop(), int(r[t_col])))
    return mhz, zones


@ONE_CHIP
def test_fused_experts_op_zones(mesh_device):
    """With TT_METAL_DEVICE_PROFILER=1: device-profiler zones of the fused routed-expert op (precise mode, the MAGI-2
    shape of test_fused_experts_op_time) on 6 experts x 169 rows (the rest empty), for the default kernel and the
    tip's ("neither": no output pipelining, no gate/up prefetch): per zone and RISC the mean duration over cores and
    chunks, and the zone timeline of one weight-sender core and one receiver core in its column."""
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        pytest.skip("needs TT_METAL_DEVICE_PROFILER=1")

    from models.tt_dit.models.transformers.magi2.layers_magi2 import hifi4

    g_count, d, inter, n = 96, 256, 1280, 7232
    dev, rm = mesh_device, ttnn.ROW_MAJOR_LAYOUT
    gen = torch.Generator().manual_seed(5)

    def u32(t):
        return ttnn.from_torch(t.to(torch.int32), dtype=ttnn.uint32, layout=rm, device=dev)

    def weights(rows, cols):
        return [ttnn.from_torch((torch.randn(1, rows, cols, generator=gen) / math.sqrt(rows)).bfloat16(),
                                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(g_count)]  # fmt: skip

    w_g, w_u, w_d = weights(d, inter), weights(d, inter), weights(inter, d)
    x_rm = ttnn.from_torch(torch.randn(3 * n, d, generator=gen).bfloat16(), dtype=ttnn.bfloat16, layout=rm, device=dev)
    idx_table = u32(torch.arange(g_count).view(1, g_count))
    offsets = u32((torch.arange(g_count) * n).view(1, g_count))
    x_row_index = u32(torch.randint(0, 3 * n, (1, g_count * n), generator=gen))
    counts = u32(torch.tensor([169] * 6 + [0] * (g_count - 6)).view(1, g_count))

    roots = {os.getcwd(), os.environ.get("TT_METAL_HOME", os.getcwd())}
    variants = {"default": {}, "neither": {"UNIFIED_ROUTED_EXPERT_NO_PIPE": "1", "UNIFIED_ROUTED_EXPERT_NO_PREFETCH": "1"}}
    result = {}
    for vname, env in variants.items():
        os.environ.update(env)
        try:
            for _ in range(2):
                ttnn.deallocate(ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
                    x_rm, offsets, counts, idx_table, w_g, w_u, w_d, n, compute_kernel_config=hifi4(dev),
                    activation=ttnn.RoutedExpertActivation.SwiGluOai, x_row_index=x_row_index, output_row_major=True))  # fmt: skip
                ttnn.synchronize_device(dev)
                ttnn.ReadDeviceProfiler(dev)
        finally:
            for k in env:
                os.environ.pop(k, None)
        # os.walk, not glob: the log sits in the hidden generated/profiler/.logs, which ** skips
        dirs = [os.path.join(r, "generated", "profiler") for r in roots] + [os.environ.get("TT_METAL_PROFILER_DIR", "")]
        paths = sorted({os.path.join(w, f) for dd in dirs if dd and os.path.isdir(dd) for w, _, fs in os.walk(dd)
                        for f in fs if f == "profile_log_device.csv"}, key=os.path.getmtime)  # fmt: skip
        assert paths, "no profile_log_device.csv"
        mhz, zones = _profiler_zones(paths[-1])
        us = lambda c: round(c / mhz, 2)  # noqa: E731
        starts = [s for zs in zones.values() for _, s, _ in zs]
        t0 = min(starts) if starts else 0
        ends = [e for zs in zones.values() for _, _, e in zs]
        stats = {}
        for (x, y, risc), zs in zones.items():
            for name, s, e in zs:
                stats.setdefault(f"{risc}/{name}", []).append(e - s)
        summary = {k: {"n": len(v), "mean_us": us(sum(v) / len(v)), "max_us": us(max(v))} for k, v in sorted(stats.items())}
        senders = sorted({(x, y) for (x, y, r), zs in zones.items() if any(z[0] == "R-mcdone" for z in zs)})
        receivers = sorted({(x, y) for (x, y, r), zs in zones.items() if any(z[0] == "R-in1valid" for z in zs)})
        timelines = {}
        if senders:
            sx, sy = senders[min(1, len(senders) - 1)]
            same_col = [c for c in receivers if c[0] == sx] or receivers
            for core in [(sx, sy)] + same_col[-1:]:
                for (x, y, risc), zs in sorted(zones.items()):
                    if (x, y) == core:
                        timelines[f"{x},{y} {risc}"] = [(nm, us(s - t0), us(e - s)) for nm, s, e in sorted(zs, key=lambda z: z[1])][:40]  # fmt: skip
        result[vname] = {"span_us": us(max(ends) - t0) if ends else None, "zones": summary,
                         "senders": len(senders), "receivers": len(receivers)}  # fmt: skip
        logger.info(f"FUSED OP ZONES {vname}: {json.dumps(result[vname])}")
        for k, v in timelines.items():
            logger.info(f"FUSED OP TIMELINE {vname} {k}: {v}")
    _record(name="fused_experts_op_zones", **result)
