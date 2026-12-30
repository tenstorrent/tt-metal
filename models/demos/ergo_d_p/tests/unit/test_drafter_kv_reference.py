# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The drafter window K/V prefill computes, on the host, against an independent torch reference from the checkpoint.

The taps are the 218-token reference trace's target decoder outputs (layers 1/16/31/46/61, residual after the layer),
placed at two position ranges: the prompt's own [0, 218) and the last 218 positions of a 100K prompt, where RoPE
angles are large. The weights come through the production loader (``DsparkConfig``, ``dspark_tensors``) and the
host layouts the device uploads (``drafter_weights``).

- Reference: the HF formula straight from the checkpoint, ``hidden_norm(fc(cat(taps)))`` then per drafter layer
  ``k_norm(k_proj(h))`` with rotate_half RoPE (theta from the config) and ``v_proj(h)``, in float64, keys then
  permuted to ``pair_order`` as decode's cache holds them.
- Prefill side: each tap split over TP as the TP-sharded residual stream holds it, each chip's row-parallel fc
  partial summed over the taps, the partials summed over chips (the all-reduce), then the pair-ordered k_proj, k_norm
  and the adjacent-pair RoPE on ``ergo_cos_sin``, the table ``build_indexed_rope`` uploads. Run once in float64
  (exact: the split, sum and key order reproduce the reference; keys only up to the table's fp32 inverse frequencies,
  an angle error that grows with position) and once rounded as the device rounds: bf16
  residual and weights, fp32 partials, bf16 all-reduce summed chip by chip, bf16 op outputs, then the cache's bfp8
  (ttnn's host bfp8 packing).

Run (no device; the conftest is not needed):
    pytest --noconftest models/demos/ergo_d_p/tests/unit/test_drafter_kv_reference.py
"""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ergo_d_p.tests.common import TRACE_DIR, num_tokens, trace_streams
from models.demos.ergo_d_p.tt.config import DsparkConfig
from models.demos.ergo_d_p.tt.drafter import drafter_weights, dspark_tensors, pair_order
from models.demos.ergo_d_p.tt.rope import ergo_cos_sin

DSPARK_DIR = Path(os.environ.get("ERGO_DSPARK_PATH", "/mnt/weka/model-cache/scratch/amazon-fmr/Ergo-dspark"))
TP = 8
# Last 218 positions of a 102,400-token prompt.
LATE_END = 102400
# Exact: float64 on both sides, but the RoPE table's inverse frequencies are fp32.
EXACT_PCC, EXACT_MAX_ABS = 0.999999, 1e-9
# Device rounding: below the lowest measured (0.999992 bf16, 0.999963 bfp8).
DEVICE_PCC, BFP8_PCC = 0.99995, 0.9998


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def reference_kv(state, config: DsparkConfig, taps: torch.Tensor, positions: torch.Tensor):
    """Per drafter layer ``(k, v)`` [positions, kv heads, head_dim] from the checkpoint, keys in pair_order."""
    d = torch.float64
    hd, heads = config.head_dim, config.num_key_value_heads
    h = rms_norm(taps.to(d) @ state["fc.weight"].to(d).T, state["hidden_norm.weight"].to(d), config.rms_norm_eps)
    inv_freq = 1.0 / config.rope_theta ** (torch.arange(0, hd, 2, dtype=d) / hd)
    angles = positions.to(d)[:, None] * inv_freq
    cos, sin = (torch.cat([f(angles)] * 2, dim=-1)[:, None] for f in (torch.cos, torch.sin))
    out = []
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}.self_attn"
        k = (h @ state[f"{prefix}.k_proj.weight"].to(d).T).reshape(-1, heads, hd)
        k = rms_norm(k, state[f"{prefix}.k_norm.weight"].to(d), config.rms_norm_eps)
        rotated = torch.cat([-k[..., hd // 2 :], k[..., : hd // 2]], dim=-1)
        k = k * cos + rotated * sin
        v = (h @ state[f"{prefix}.v_proj.weight"].to(d).T).reshape(-1, heads, hd)
        out.append((k[..., pair_order(hd)], v))
    return out


def bfp8(x: torch.Tensor) -> torch.Tensor:
    """ttnn's host bfp8 packing of ``x`` [positions, heads, head_dim], tiled per head as the cache is."""
    rows = x.shape[0]
    padded = torch.nn.functional.pad(x.transpose(0, 1).float(), (0, 0, 0, -rows % ttnn.TILE_SIZE))
    packed = ttnn.from_torch(padded, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(packed).float()[:, :rows].transpose(0, 1)


def prefill_kv(weights, config: DsparkConfig, taps: list[torch.Tensor], positions: torch.Tensor, device_rounding):
    """Per drafter layer ``(k, v)`` from the prefill-side split and the uploaded layouts, rounded as the device
    rounds (bf16 outputs, bf16 all-reduce) when ``device_rounding``, else in float64."""
    io = torch.bfloat16 if device_rounding else torch.float64
    acc = torch.float32 if device_rounding else torch.float64
    hd, heads, hidden = config.head_dim, config.num_key_value_heads, config.hidden_size
    shard = hidden // TP

    def matmul(x, w, out):
        return (x.to(io).to(acc) @ w.to(io).to(acc)).to(out)

    partials = []
    for chip in range(TP):
        rows = slice(chip * shard, (chip + 1) * shard)
        total = None
        for layer, tap in zip(config.target_layer_ids, taps):
            part = matmul(tap[:, rows], weights[f"fc_{layer}"][0, 0, rows], acc)
            total = part if total is None else total + part
        partials.append(total.to(io))
    summed = partials[0]
    for part in partials[1:]:
        summed = (summed.to(acc) + part.to(acc)).to(io)

    h = rms_norm(summed.to(acc), weights["hidden_norm"][0, 0, 0].to(io).to(acc), config.rms_norm_eps).to(io)
    cos, sin = (t[positions].to(acc)[:, None] for t in ergo_cos_sin(hd, int(positions.max()) + 1, config.rope_theta))
    out = []
    for layer in range(config.num_hidden_layers):
        k = matmul(h, weights[f"k_proj_{layer}"][0, 0], io).reshape(-1, heads, hd)
        k = rms_norm(k.to(acc), weights[f"k_norm_{layer}"][0, 0, 0].to(io).to(acc), config.rms_norm_eps).to(io)
        swapped = torch.stack([-k[..., 1::2], k[..., 0::2]], dim=-1).flatten(-2)
        k = (k.to(acc) * cos + swapped.to(acc) * sin).to(io)
        v = matmul(h, weights[f"v_proj_{layer}"][0, 0], io).reshape(-1, heads, hd)
        out.append((k, v))
    return out


def compare(reference: torch.Tensor, output: torch.Tensor) -> tuple[float, float]:
    a, b = reference.double().flatten(), output.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm())), float((reference.double() - output.double()).abs().max())


@pytest.fixture(scope="module")
def drafter():
    config = DsparkConfig.from_model_dir(DSPARK_DIR)
    state = dspark_tensors(config)
    return config, state, drafter_weights(state, config)


@pytest.fixture(scope="module")
def taps(drafter):
    config, _, _ = drafter
    streams = trace_streams(TRACE_DIR, [f"decoder_output_layer_{layer}" for layer in config.target_layer_ids])
    return [streams[f"decoder_output_layer_{layer}"].float() for layer in config.target_layer_ids]


def test_drafter_checkpoint_loads_through_the_production_loader(drafter):
    config, state, weights = drafter
    assert config.target_layer_ids == (1, 16, 31, 46, 61) and config.num_hidden_layers == 5
    assert (config.hidden_size, config.num_key_value_heads, config.head_dim) == (8192, 8, 128)
    assert (config.rope_theta, config.rms_norm_eps, config.sliding_window) == (1e6, 1e-12, 32768)
    assert state["fc.weight"].shape == (8192, 5 * 8192)
    assert weights["fc_1"].shape == (1, 1, 8192, 8192) and weights["k_proj_0"].shape == (1, 1, 8192, 1024)


@pytest.mark.parametrize("end", [None, LATE_END], ids=["prompt-positions", "late-positions"])
def test_prefill_drafter_kv_matches_the_checkpoint_reference(drafter, taps, end):
    config, state, weights = drafter
    n = num_tokens(TRACE_DIR)
    positions = torch.arange(n) if end is None else torch.arange(end - n, end)
    reference = reference_kv(state, config, torch.cat(taps, dim=-1), positions)
    exact = prefill_kv(weights, config, taps, positions, device_rounding=False)
    rounded = prefill_kv(weights, config, taps, positions, device_rounding=True)
    rows = []
    for layer, ((ref_k, ref_v), (k, v), (dev_k, dev_v)) in enumerate(zip(reference, exact, rounded)):
        for name, ref, out, dev in (("K", ref_k, k, dev_k), ("V", ref_v, v, dev_v)):
            exact_pcc, exact_abs = compare(ref, out)
            dev_pcc, dev_abs = compare(ref, dev)
            bfp8_pcc, bfp8_abs = compare(ref, bfp8(dev))
            rows.append((layer, name, exact_pcc, exact_abs, dev_pcc, dev_abs, bfp8_pcc, bfp8_abs, ref.abs().max()))
    logger.info("layer kv | exact pcc, max abs | bf16 pcc, max abs | bfp8 pcc, max abs | ref max")
    for layer, name, *values, peak in rows:
        pairs = " | ".join(f"{p:.6f}, {a:.4g}" for p, a in zip(values[::2], values[1::2]))
        logger.info(f"{layer} {name} | {pairs} | {float(peak):.4g}")
    # fp32 inverse frequencies: angle error up to ~2 ulp of the position.
    rope_bound = 2 * torch.finfo(torch.float32).eps * int(positions.max())
    for layer, name, exact_pcc, exact_abs, dev_pcc, _, bfp8_pcc, _, peak in rows:
        bound = float(peak) * (rope_bound if name == "K" else EXACT_MAX_ABS)
        assert exact_pcc >= EXACT_PCC and exact_abs <= bound, (layer, name, exact_pcc, exact_abs, bound)
        assert dev_pcc >= DEVICE_PCC and bfp8_pcc >= BFP8_PCC, (layer, name, dev_pcc, bfp8_pcc)
