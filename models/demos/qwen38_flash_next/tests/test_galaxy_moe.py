# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next expert-parallel MoE on Galaxy (8, 4) vs the official HF Qwen4ExpTextSparseMoeBlock
(random weights, real Flash-Next dims; num_experts reducible for speed).

Each mesh row gets its own tokens; every chip's output must match its row's reference.
The expert choice is checked on its own (test_moe_router_selects_hf_experts): bf16 logits may legitimately swap experts whose
logits tie within rounding, so the MoE output check routes the HF block to the experts the device chose.
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE
from models.demos.qwen38_flash_next.tt.sparse_moe import (
    SPARSE_MIN_TOKENS_PER_ROW,
    SPARSE_TOKEN_MULTIPLE,
    deepseek_expert_ids,
    to_deepseek_ids,
)

# Tokens per row: 1 (decode) and 32 (prefill).
TOKENS, TOKEN_IDS = [1, 32], ["decode", "prefill32"]
# Prefill sizes the sparse experts take: the smallest two (multiples of SPARSE_TOKEN_MULTIPLE from the threshold).
SPARSE_TOKENS = [SPARSE_MIN_TOKENS_PER_ROW, SPARSE_MIN_TOKENS_PER_ROW + SPARSE_TOKEN_MULTIPLE]


def column0_worst_case_experts(rows, cols, experts_per_device, top_k):
    """top_k Flash-Next experts that fill the chips of mesh column 0 from row 0 on: chip (0, 0) holds
    min(top_k, epd) of them, so it receives the worst-case dispatch volume (every token of the column)."""
    devices = [r * cols for r in range(rows)]  # Flash-Next device r * cols + c is chip (r, c)
    experts = [d * experts_per_device + j for d in devices for j in range(experts_per_device)]
    return experts[:top_k]


# Mean of every hidden element in the skewed-routing input; the forced experts' router logits grow with it.
SKEW_INPUT_OFFSET = 2.0


def _skew_router(hf_moe, experts):
    """Route every token to `experts` with equal weights: their router rows become the all-ones direction (logit
    sum(x) / sqrt(H), ~SKEW_INPUT_OFFSET * sqrt(H) for the offset input), the other rows shrink to ~0."""
    w = hf_moe.gate.weight
    h = w.shape[1]
    with torch.no_grad():
        w.mul_(0.01)
        w[experts] = h**-0.5


def _setup(mesh_device, n_experts, tokens, seed=0, sparse_prefill=False, skew_to_experts=None):
    rows = mesh_device.shape[0]
    cfg = ref.text_config(num_experts=n_experts)
    hf_moe = ref.moe(cfg, seed=seed)
    if skew_to_experts is not None:
        _skew_router(hf_moe, skew_to_experts)
    moe = Qwen38MoE(
        mesh_device,
        MoEConfig(
            hidden=cfg.hidden_size,
            n_experts=n_experts,
            top_k=cfg.num_experts_per_tok,
            inter=cfg.moe_intermediate_size,
            shared_inter=cfg.shared_expert_intermediate_size,
            norm_topk_prob=cfg.norm_topk_prob,
            sparse_prefill=sparse_prefill,
        ),
        ref.state_dict(hf_moe),
    )
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(rows, tokens, cfg.hidden_size, generator=g)
    if skew_to_experts is not None:
        x += SKEW_INPUT_OFFSET
    x = x.to(torch.bfloat16)
    x_tt = to_rows(mesh_device, x[:, None])
    return cfg, hf_moe, moe, x, x_tt


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", TOKENS, ids=TOKEN_IDS)
def test_moe_router_selects_hf_experts(mesh_device, n_experts, tokens):
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens)
    k = cfg.num_experts_per_tok
    idx_tt, w_tt = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()  # [rows, cols, N, k]
    w = per_device(mesh_device, w_tt)
    rows, cols = mesh_device.shape
    checked = 0
    for r in range(rows):
        logits, w_ref, idx_ref = ref.router(hf_moe, x[r])
        top = logits.sort(-1, descending=True).values
        decisive = (top[:, k - 1] - top[:, k]) > 0.05  # k-th vs (k+1)-th logit gap above bf16 noise
        for c in range(cols):
            for n in torch.nonzero(decisive).flatten().tolist():
                got = idx[r, c, n]
                assert set(got.tolist()) == set(idx_ref[n].tolist()), f"row {r} col {c} token {n}: expert set differs"
                torch.testing.assert_close(w[r, c, n][got.argsort()], w_ref[n][idx_ref[n].argsort()], atol=1e-2, rtol=0)
                checked += 1
    assert checked > 0.5 * rows * cols * tokens, f"only {checked} decisive tokens checked"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", TOKENS, ids=TOKEN_IDS)
def test_moe_block_matches_hf(mesh_device, n_experts, tokens):
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()
    out = per_device(mesh_device, moe.forward(x_tt))  # [rows, cols, N, H]
    rows = mesh_device.shape[0]
    # Columns of a row route identically (same replicated input and weights); use column 0's choice.
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(out, reference, 0.99, f"MoE E={n_experts} N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", SPARSE_TOKENS)
def test_sparse_prefill_moe_matches_hf(mesh_device, n_experts, tokens):
    """Prefill through the sparse experts (DeepSeek's prefill ops) vs the HF block."""
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, sparse_prefill=True)
    assert moe.uses_sparse_experts(tokens)
    rows, cols = mesh_device.shape
    epd = n_experts // (rows * cols)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()  # [rows, cols, N, k]
    # The on-device id map gives every picked expert its DeepSeek id.
    ds = per_device(mesh_device, ttnn.typecast(to_deepseek_ids(idx_tt, rows, cols, epd), ttnn.uint32)).long()
    assert torch.equal(ds, deepseek_expert_ids(rows, cols, epd)[idx])
    out = per_device(mesh_device, moe.forward(x_tt))
    # Columns of a row route identically; use column 0's choice.
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(out, reference, 0.99, f"sparse MoE E={n_experts} N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("n_experts", [64, 512])
def test_sparse_prefill_moe_skewed_routing_matches_hf(mesh_device, n_experts):
    """Worst-case routing: every token of every row picks experts on the chips of mesh column 0, so chip (0, 0)
    receives rows * N * min(top_k, epd) rows (the full dispatch buffer); no routed row may be dropped."""
    tokens = SPARSE_MIN_TOKENS_PER_ROW
    rows, cols = mesh_device.shape
    epd = n_experts // (rows * cols)
    cfg = ref.text_config(num_experts=n_experts)
    forced = column0_worst_case_experts(rows, cols, epd, cfg.num_experts_per_tok)
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, sparse_prefill=True, skew_to_experts=forced)
    assert moe.uses_sparse_experts(tokens)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()  # [rows, cols, N, k]
    assert set(idx.unique().tolist()) == set(forced), "the router did not pick the forced experts"
    out = per_device(mesh_device, moe.forward(x_tt))
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(out, reference, 0.99, f"sparse MoE skewed routing E={n_experts} N={tokens}")


class _NoReads(dict):
    """A state dict that fails on any tensor lookup: proves the weights came from the device cache."""

    def __getitem__(self, key):
        raise AssertionError(f"checkpoint tensor {key!r} read although its device cache exists")


@torch.no_grad()
@parametrize_galaxy()
def test_moe_loads_weights_from_device_cache(mesh_device, tmp_path):
    n_experts, tokens = 64, 32
    cfg, hf_moe, _, x, x_tt = _setup(mesh_device, n_experts, tokens)
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=n_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
    )
    first = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(hf_moe), cache_dir=tmp_path)
    cached = Qwen38MoE(mesh_device, moe_cfg, _NoReads(), cache_dir=tmp_path)
    out_first = per_device(mesh_device, first.forward(x_tt))
    out_cached = per_device(mesh_device, cached.forward(x_tt))
    torch.testing.assert_close(out_cached, out_first, rtol=0, atol=0)
