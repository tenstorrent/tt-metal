# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next expert-parallel MoE on Galaxy (8, 4) vs the official HF Qwen4ExpTextSparseMoeBlock
(random weights, real Flash-Next dims; num_experts reducible for speed).

Each mesh row gets its own tokens; every chip's output must match its row's reference.
The expert choice is checked on its own (test_moe_router_selects_hf_experts): bf16 logits may legitimately swap experts whose
logits tie within rounding, so the MoE output check routes the HF block to the experts the device chose.
"""

import dataclasses
import math

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.moe import (
    COMPUTE_HIFI2,
    EXPERT_WEIGHTS,
    ROUTER_FUSED_TAIL,
    MoEConfig,
    Qwen38MoE,
    split_experts,
)
from models.demos.qwen38_flash_next.tt.sparse_moe import (
    COMBINE_FWD_REDUCTION,
    NUM_LINKS,
    SPARSE_MIN_TOKENS_PER_ROW,
    SPARSE_TOKEN_MULTIPLE,
    Fabric2dBuffers,
    deepseek_expert_ids,
    fabric2d_router_config,
    to_deepseek_ids,
)

# Tokens per row: 1 (decode) and 32 (prefill).
TOKENS, TOKEN_IDS = [1, 32], ["decode", "prefill32"]
SPARSE_TOKENS = [
    SPARSE_MIN_TOKENS_PER_ROW,
    SPARSE_MIN_TOKENS_PER_ROW + SPARSE_TOKEN_MULTIPLE,
]


def column0_worst_case_experts(rows, cols, experts_per_device, top_k):
    devices = [r * cols for r in range(rows)]
    experts = [d * experts_per_device + j for d in devices for j in range(experts_per_device)]
    return experts[:top_k]


SKEW_INPUT_OFFSET = 2.0


def _skew_router(hf_moe, experts):
    w = hf_moe.gate.weight
    h = w.shape[1]
    with torch.no_grad():
        w.mul_(0.01)
        w[experts] = h**-0.5


ROUTER_CASES = [
    pytest.param(False, id="standard"),
    pytest.param(True, id="multicore"),
]
MOE_CASES = [
    pytest.param(64, 1, id="E64-decode"),
    pytest.param(64, 32, id="E64-prefill32"),
    pytest.param(512, 1, id="E512-decode"),
    pytest.param(512, 4, id="E512-slot-decode"),  # one user per chip: a row's 4 users, one token each
    pytest.param(512, 32, id="E512-prefill32"),
    pytest.param(64, 2048, id="E64-prefill2048"),
    pytest.param(512, 2048, id="E512-prefill2048"),
]
FUSED_SHARED_CASES = [
    pytest.param(False, id="composed-shared"),
    pytest.param(True, id="fused-shared"),
]
# Fused vs separate shared expert: gate / up keep their bf8_b weights, only the scale logit drops from bf16 to bf8_b.
FUSED_SHARED_MIN_PCC = 0.999
# Decode matmul configs vs the default program: same weights and math, only the K blocking and the core split change.
DECODE_CONFIGS_MIN_PCC = 0.999


def _moe_config(
    cfg,
    n_experts,
    sparse_prefill=False,
    sparse_fabric2d=False,
    multicore_router=False,
    fused_shared_expert=False,
    decode_l1=False,
    decode_glue=False,
    expert_weights="bf8",
    expert_lofi=False,
    batch_post_combine=False,
):
    expert_dtype, expert_down_dtype = EXPERT_WEIGHTS[expert_weights]
    return MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=n_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        sparse_prefill=sparse_prefill,
        sparse_fabric2d=sparse_fabric2d,
        multicore_router=multicore_router,
        fused_shared_expert=fused_shared_expert,
        decode_l1=decode_l1,
        decode_glue=decode_glue,
        expert_dtype=expert_dtype,
        expert_down_dtype=expert_down_dtype,
        expert_lofi=expert_lofi,
        batch_post_combine=batch_post_combine,
    )


def _setup(
    mesh_device,
    n_experts,
    tokens,
    seed=0,
    sparse_prefill=False,
    sparse_fabric2d=False,
    skew_to_experts=None,
    multicore_router=False,
    fused_shared_expert=False,
    decode_l1=False,
    decode_glue=False,
    expert_weights="bf8",
    expert_lofi=False,
    batch_post_combine=False,
):
    rows = mesh_device.shape[0]
    cfg = ref.text_config(num_experts=n_experts)
    hf_moe = ref.moe(cfg, seed=seed)
    if skew_to_experts is not None:
        _skew_router(hf_moe, skew_to_experts)
    moe = Qwen38MoE(
        mesh_device,
        _moe_config(
            cfg,
            n_experts,
            sparse_prefill,
            sparse_fabric2d,
            multicore_router,
            fused_shared_expert,
            decode_l1,
            decode_glue,
            expert_weights,
            expert_lofi,
            batch_post_combine=batch_post_combine,
        ),
        ref.state_dict(hf_moe),
    )
    input_seed = seed + (2 if n_experts == 512 and tokens == 1 else 1)
    g = torch.Generator().manual_seed(input_seed)
    x = torch.randn(rows, tokens, cfg.hidden_size, generator=g)
    if skew_to_experts is not None:
        x += SKEW_INPUT_OFFSET
    x = x.to(torch.bfloat16)
    x_tt = to_rows(mesh_device, x[:, None])
    return cfg, hf_moe, moe, x, x_tt


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("multicore_router", ROUTER_CASES)
@pytest.mark.parametrize("n_experts,tokens", MOE_CASES)
def test_moe_router_selects_hf_experts(mesh_device, n_experts, tokens, multicore_router):
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, multicore_router=multicore_router)
    k = cfg.num_experts_per_tok
    idx_tt, w_tt = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()  # [rows, cols, N, k]
    w = per_device(mesh_device, w_tt)
    rows, cols = mesh_device.shape
    checked = 0
    ambiguous_checked = 0
    exact_matches = 0

    for r in range(rows):
        logits, w_ref, idx_ref = ref.router(hf_moe, x[r])
        top = logits.sort(-1, descending=True).values
        gaps = top[:, k - 1] - top[:, k]

        # BF16 spacing near the TopK cutoff, including small logits.
        cutoff_bf16 = top[:, k - 1].to(torch.bfloat16)
        upper = torch.nextafter(
            cutoff_bf16,
            torch.full_like(cutoff_bf16, float("inf")),
        ).float()
        lower = torch.nextafter(
            cutoff_bf16,
            torch.full_like(cutoff_bf16, float("-inf")),
        ).float()
        ulp = torch.maximum(
            upper - cutoff_bf16.float(),
            cutoff_bf16.float() - lower,
        )
        tolerances = 2.0 * ulp

        for c in range(cols):
            for n in range(tokens):
                got = idx[r, c, n]
                expected = idx_ref[n]
                exact = set(got.tolist()) == set(expected.tolist())
                exact_matches += int(exact)
                tolerance = tolerances[n]
                cutoff = top[n, k - 1]

                if gaps[n].item() > tolerance.item():
                    assert set(got.tolist()) == set(expected.tolist()), f"row {r} col {c} token {n}: expert set differs"
                    checked += 1
                else:
                    selected = logits[n, got.long()]
                    assert torch.all(selected >= cutoff - tolerance), (
                        f"row {r} col {c} token {n}: " "selected expert is below tolerated cutoff"
                    )
                    assert len(set(got.tolist())) == k, f"row {r} col {c} token {n}: duplicate experts"
                    ambiguous_checked += 1

                # Validate weights in both branches, using the actual
                # selected experts and their original FP32 logits.
                selected_logits = logits[n, got.long()].float()
                expected_weights = torch.softmax(selected_logits, dim=-1)

                if cfg.norm_topk_prob:
                    expected_weights = expected_weights / expected_weights.sum()

                torch.testing.assert_close(
                    w[r, c, n].float(),
                    expected_weights,
                    atol=1e-2,
                    rtol=0,
                )

    total = rows * cols * tokens
    print(
        f"Router diagnostic: strict={checked}/{total}, "
        f"ambiguous={ambiguous_checked}/{total}, "
        f"exact={exact_matches}/{total}",
        flush=True,
    )
    print(
        f"Router validation: {checked}/{total} strict, " f"{ambiguous_checked}/{total} tolerance-aware",
        flush=True,
    )

    assert checked + ambiguous_checked == total

    # Report strict coverage per token. All Galaxy columns share the same
    # reference logits for a given row, so ambiguous tokens are replicated.
    strict_tokens = 0
    total_tokens = 0
    for r in range(rows):
        logits, _, _ = ref.router(hf_moe, x[r])
        top = logits.sort(-1, descending=True).values
        cutoff_bf16 = top[:, k - 1].to(torch.bfloat16)
        upper = torch.nextafter(cutoff_bf16, torch.full_like(cutoff_bf16, float("inf"))).float()
        lower = torch.nextafter(cutoff_bf16, torch.full_like(cutoff_bf16, float("-inf"))).float()
        ulp = torch.maximum(
            upper - cutoff_bf16.float(),
            cutoff_bf16.float() - lower,
        )
        strict_tokens += int(((top[:, k - 1] - top[:, k]) > 2.0 * ulp).sum().item())
        total_tokens += tokens

    print(
        f"Router strict token coverage: {strict_tokens}/{total_tokens}",
        flush=True,
    )
    # Each Galaxy column replicates the same routing decisions for its row.
    # Count decisive decisions independently of whether selection was correct.
    cols = mesh_device.shape[1]
    decisive_total = strict_tokens * cols
    decisive_wrong = decisive_total - checked

    assert decisive_total > 0, "No decisive routing cases were evaluated"
    assert decisive_wrong >= 0, (
        f"Inconsistent strict accounting: checked={checked}, " f"decisive_total={decisive_total}"
    )

    decisive_accuracy = checked / decisive_total

    print(
        f"Router decisive accuracy: {checked}/{decisive_total} "
        f"({decisive_accuracy:.2%}); "
        f"decisive_wrong={decisive_wrong}; "
        f"strict tokens={strict_tokens}/{total_tokens}",
        flush=True,
    )

    assert checked > 0.9 * decisive_total, (
        f"Insufficient decisive router accuracy: "
        f"{checked}/{decisive_total} ({decisive_accuracy:.2%}); "
        f"decisive_wrong={decisive_wrong}"
    )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("multicore_router", ROUTER_CASES)
@pytest.mark.parametrize("n_experts,tokens", MOE_CASES)
def test_moe_block_matches_hf(mesh_device, n_experts, tokens, multicore_router):
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, multicore_router=multicore_router)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()
    out = per_device(mesh_device, moe.forward(x_tt))  # [rows, cols, N, H]
    rows = mesh_device.shape[0]
    # Columns of a row route identically (same replicated input and weights); use column 0's choice.
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(out, reference, 0.99, f"MoE E={n_experts} N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "decode_l1, decode_glue",
    [
        pytest.param(True, False, id="l1"),
        pytest.param(False, True, id="glue"),
        pytest.param(True, True, id="l1-glue"),
    ],
)
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(1, id="decode"),  # 8 dispatched rows: L1, k-sum matmul, slices (not one full tile row)
        pytest.param(4, id="slot-decode"),  # 32 dispatched rows: L1, k-sum matmul, the expert split as a view
        # A speculative verify step's k + 1 rows per user (L1 up to 128 dispatched rows since 2026-11-26, slices):
        pytest.param(8, id="verify-k1"),  # 64 dispatched rows
        pytest.param(16, id="verify-k3"),  # 128 dispatched rows
        pytest.param(32, id="decode32"),  # 256 dispatched rows: DRAM, k-sum matmul, slices
    ],
)
def test_moe_decode_paths_match_hf(mesh_device, tokens, decode_l1, decode_glue):
    """The decode MoE's L1 placement (decode_l1) and its fewer-op glue (decode_glue) against the HF block, as
    test_moe_block_matches_hf checks the default path."""
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, 512, tokens, decode_l1=decode_l1, decode_glue=decode_glue)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()
    out = per_device(mesh_device, moe.forward(x_tt))  # [rows, cols, N, H]
    rows = mesh_device.shape[0]
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(out, reference, 0.99, f"MoE decode N={tokens} l1={decode_l1} glue={decode_glue}")


def each_device(mesh_device, t):
    """t read back as [rows, cols, *per-device shape], one device at a time (per_device needs per-device dims 0/1 of
    size 1)."""
    rows, cols = mesh_device.shape
    chips = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]  # row-major over the mesh
    return torch.stack(chips).reshape(rows, cols, *chips[0].shape[1:])


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("memory", ["dram", "l1"])
@pytest.mark.parametrize("inputs", [1, 2, 4])
def test_expert_split_view_matches_slice_concat(mesh_device, memory, inputs):
    """decode_glue's expert split (views of the gate/up activation, one per tile row of dispatched tokens; at more
    than one tile row, row slices + views + one concat) against the expert column slices + concat split: the split
    tensors and the down projection on them are bit-identical, and the split matches torch's per-expert column
    blocks. inputs per user: 1 (a slot decode step: 4 tokens per row, m = 32 dispatched rows per chip), 2 and 4 (a
    verify step of k = 1 and 3: m = 64, 128)."""
    cfg, _, moe, _, _ = _setup(mesh_device, 512, mesh_device.shape[1])
    epd, inter = moe.experts_per_device, cfg.moe_intermediate_size
    n = inputs * mesh_device.shape[1]
    m = n * moe.ep_size
    assert m == inputs * ttnn.TILE_SIZE
    mem = ttnn.L1_MEMORY_CONFIG if memory == "l1" else ttnn.DRAM_MEMORY_CONFIG
    rows = mesh_device.shape[0]
    act_torch = torch.randn(rows, 1, m, epd * inter).to(torch.bfloat16)

    def split_and_down(as_view):
        act = to_rows(mesh_device, act_torch, memory_config=mem)
        split, owner = split_experts(act, epd, inter, mem, as_view=as_view)
        down = ttnn.matmul(
            split,
            moe.w_down,
            program_config=moe._down_config(split, n, m),
            compute_kernel_config=COMPUTE_HIFI2,
            memory_config=mem,
        )
        result = each_device(mesh_device, split), each_device(mesh_device, down)
        ttnn.deallocate(down)
        ttnn.deallocate(owner)
        return result

    view_split, view_down = split_and_down(as_view=True)
    concat_split, concat_down = split_and_down(as_view=False)
    expected = torch.stack(act_torch.split(inter, dim=-1), dim=2).squeeze(1).float()  # [rows, epd, m, I]
    for c in range(mesh_device.shape[1]):
        assert torch.equal(view_split[:, c], expected), f"view split differs from torch on column {c}"
    assert torch.equal(view_split, concat_split), "view split differs from slice + concat"
    assert view_down.shape == concat_down.shape == (rows, mesh_device.shape[1], epd, m, cfg.hidden_size)
    assert torch.isfinite(view_down).all()
    assert torch.equal(view_down, concat_down), "down projection differs between the view and slice + concat splits"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [1, 32, 128, 2048], ids=["decode", "decode32", "prefill128", "prefill2048"])
def test_fused_shared_expert_matches_composed(mesh_device, tokens):
    """Shared expert as one linear over [gate | up | scale | 0], sliced, vs the three separate linears: every chip's
    own TP partial, same weights and input."""
    _, hf_moe, composed, _, x_tt = _setup(mesh_device, 64, tokens)
    fused = Qwen38MoE(mesh_device, dataclasses.replace(composed.cfg, fused_shared_expert=True), ref.state_dict(hf_moe))
    expected = per_device(mesh_device, composed._shared_partial(x_tt))  # [rows, cols, N, H]
    actual = per_device(mesh_device, fused._shared_partial(x_tt))
    assert torch.isfinite(actual).all(), f"fused shared expert N={tokens}: non-finite output"
    rows, cols = mesh_device.shape
    worst = min((pcc(actual[r, c], expected[r, c]), r, c) for r in range(rows) for c in range(cols))
    print(f"fused shared expert N={tokens}: worst PCC {worst[0]:.6f} on chip (row {worst[1]}, col {worst[2]})")
    assert worst[0] >= FUSED_SHARED_MIN_PCC, (
        f"fused shared expert N={tokens}: PCC {worst[0]:.6f} < {FUSED_SHARED_MIN_PCC} "
        f"on chip (row {worst[1]}, col {worst[2]})"
    )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "decode_l1, decode_glue",
    [pytest.param(False, False, id="dram-slices"), pytest.param(True, True, id="l1-view")],
)
@pytest.mark.parametrize("tokens", [1, 4], ids=["decode1", "decode4"])
def test_decode_matmul_configs_match_default(mesh_device, tokens, decode_l1, decode_glue):
    """QWEN38_DECODE_MATMUL_CONFIGS: the MoE with the decode matmul configs (tt/matmul_configs.py) vs the HF block
    and vs the same MoE on the default matmul program. 512 experts (16 per chip, the serving shape); 4 tokens per row
    is the serving decode (one user per chip). l1-view is the serving placement (QWEN38_MOE_DECODE_L1 and
    QWEN38_MOE_DECODE_GLUE, on by default): the routed down projection reads a view of the gate / up activation in L1
    and writes L1. Also prints how many tokens' expert choice differs between the two (the selection itself is checked
    on real weights by test_galaxy_decode_matmul_configs.py)."""
    cfg, hf_moe, default, x, x_tt = _setup(mesh_device, 512, tokens, decode_l1=decode_l1, decode_glue=decode_glue)
    tuned = Qwen38MoE(mesh_device, dataclasses.replace(default.cfg, decode_matmul_configs=True), ref.state_dict(hf_moe))
    idx_tt, _ = tuned.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()
    idx_default_tt, _ = default.route(x_tt)
    idx_default = per_device(mesh_device, ttnn.typecast(idx_default_tt, ttnn.uint32)).long()
    # The columns of a mesh row route the same tokens: column 0. A token row = one token's top-k set.
    chosen, chosen_default = idx[:, 0].sort(-1).values, idx_default[:, 0].sort(-1).values
    differing = int((chosen != chosen_default).any(-1).sum())
    expected = per_device(mesh_device, default.forward(x_tt))
    actual = per_device(mesh_device, tuned.forward(x_tt))
    rows, cols = mesh_device.shape
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    what = f"N={tokens} l1={decode_l1} glue={decode_glue}"
    assert_rows_match(actual, reference, 0.99, f"MoE decode configs {what}")
    worst = min((pcc(actual[r, c], expected[r, c]), r, c) for r in range(rows) for c in range(cols))
    print(
        f"decode configs vs default {what}: worst PCC {worst[0]:.6f}, identical {torch.equal(actual, expected)}, "
        f"router: {differing} of {chosen.numel() // chosen.shape[-1]} tokens choose other experts"
    )
    assert worst[0] >= DECODE_CONFIGS_MIN_PCC, f"decode configs {what}: PCC {worst[0]:.6f} vs the default program"


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", SPARSE_TOKENS)
@pytest.mark.parametrize("fabric2d", [False, True], ids=["ring", "fabric2d"])
def test_sparse_prefill_moe_matches_hf(mesh_device, n_experts, tokens, fabric2d):
    """Prefill through the capacity-bounded sparse experts (DeepSeek's prefill ops) vs the HF block, with the Ring
    dispatch / combine or the fabric-2D ones."""
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, sparse_prefill=True, sparse_fabric2d=fabric2d)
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
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("fabric2d", [False, True], ids=["ring", "fabric2d"])
def test_sparse_prefill_moe_skewed_routing_matches_hf(mesh_device, n_experts, fabric2d):
    """Worst-case routing: every token of every row picks experts on the chips of mesh column 0, so chip (0, 0)
    receives rows * N * min(top_k, epd) rows (the full dispatch buffer); no routed row may be dropped."""
    tokens = SPARSE_MIN_TOKENS_PER_ROW
    rows, cols = mesh_device.shape
    epd = n_experts // (rows * cols)
    cfg = ref.text_config(num_experts=n_experts)
    forced = column0_worst_case_experts(rows, cols, epd, cfg.num_experts_per_tok)
    cfg, hf_moe, moe, x, x_tt = _setup(
        mesh_device, n_experts, tokens, sparse_prefill=True, sparse_fabric2d=fabric2d, skew_to_experts=forced
    )
    assert moe.uses_sparse_experts(tokens)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()  # [rows, cols, N, k]
    assert set(idx.unique().tolist()) == set(forced), "the router did not pick the forced experts"
    out = per_device(mesh_device, moe.forward(x_tt))
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(
        out, reference, 0.99, f"sparse MoE skewed routing E={n_experts} N={tokens} {'fabric2d' if fabric2d else 'ring'}"
    )


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", SPARSE_TOKENS)
def test_sparse_fabric2d_matches_ring(mesh_device, n_experts, tokens):
    """The fabric-2D dispatch / combine only move tokens differently: the sparse MoE output must be bit-identical to
    the Ring dispatch / combine's for the same weights and input."""
    cfg, hf_moe, ring_moe, x, x_tt = _setup(mesh_device, n_experts, tokens, sparse_prefill=True)
    fabric2d_moe = Qwen38MoE(
        mesh_device, _moe_config(cfg, n_experts, sparse_prefill=True, sparse_fabric2d=True), ref.state_dict(hf_moe)
    )
    ring = per_device(mesh_device, ring_moe.forward(x_tt))
    fabric2d = per_device(mesh_device, fabric2d_moe.forward(x_tt))
    assert torch.equal(fabric2d, ring), f"max abs diff {(fabric2d.float() - ring.float()).abs().max()}"


# Device trace region of the alternating-prefill test: one traced fabric-2D sparse MoE forward.
MOE_TRACE_REGION_BYTES = 64 << 20


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config(), trace_region_size=MOE_TRACE_REGION_BYTES)
def test_sparse_fabric2d_alternating_prefill_lengths(mesh_device, expect_error):
    """Prefills of alternating length share the fabric-2D dispatch buffers allocated up front for the longest one
    (MoEConfig.sparse_max_tokens): eager 2048 / 1024 / 2048-token passes and a traced 1024-token pass replayed after a
    2048-token one all match the Ring transport bit for bit, the buffers never move, and a longer pass is refused."""
    n_experts, short, long = 64, SPARSE_MIN_TOKENS_PER_ROW, 2 * SPARSE_MIN_TOKENS_PER_ROW
    rows = mesh_device.shape[0]
    cfg, hf_moe, ring_moe, _, _ = _setup(mesh_device, n_experts, SPARSE_MIN_TOKENS_PER_ROW, sparse_prefill=True)
    state_dict = ref.state_dict(hf_moe)
    fabric2d_cfg = dataclasses.replace(
        _moe_config(cfg, n_experts, sparse_prefill=True, sparse_fabric2d=True), sparse_max_tokens=long
    )
    fabric2d_moe = Qwen38MoE(mesh_device, fabric2d_cfg, state_dict)
    buffers = fabric2d_moe.sparse.fabric2d_buffers
    assert buffers is not None, "sparse_max_tokens must allocate the fabric-2D buffers when the MoE is built"
    addresses = [buffer.buffer_address() for buffer in buffers.tensors]

    g = torch.Generator().manual_seed(7)
    x = {n: torch.randn(rows, n, cfg.hidden_size, generator=g).to(torch.bfloat16) for n in (short, long)}
    x_tt = {n: to_rows(mesh_device, x[n][:, None]) for n in x}
    ring = {n: per_device(mesh_device, ring_moe.forward(x_tt[n])) for n in x}

    for n in (long, short, long):
        out = fabric2d_moe.forward(x_tt[n])
        assert torch.equal(per_device(mesh_device, out), ring[n]), f"eager N={n}"
        ttnn.deallocate(out)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = fabric2d_moe.forward(x_tt[short])
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        out = fabric2d_moe.forward(x_tt[long])  # every program of this length is cached: no compile while traced
        assert torch.equal(per_device(mesh_device, out), ring[long]), "eager N=long between trace replays"
        ttnn.deallocate(out)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        assert torch.equal(per_device(mesh_device, traced), ring[short]), "trace replay N=short after N=long"
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    ttnn.deallocate(traced)

    assert fabric2d_moe.sparse.fabric2d_buffers is buffers
    assert [buffer.buffer_address() for buffer in buffers.tensors] == addresses, "the fabric-2D buffers moved"

    too_long = to_rows(mesh_device, torch.zeros(rows, 1, long + SPARSE_TOKEN_MULTIPLE, cfg.hidden_size))
    with expect_error(ValueError, "sparse_max_tokens"):
        fabric2d_moe.forward(too_long)
    ttnn.deallocate(too_long)
    for t in x_tt.values():
        ttnn.deallocate(t)


def _dram_allocated(mesh_device):
    """DRAM bytes allocated per chip (every bank of the mesh's lockstep allocator)."""
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return view.num_banks * view.total_bytes_allocated_per_bank


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
def test_sparse_fabric2d_layers_share_one_buffer_set(mesh_device):
    """Two MoE layers share the model's Fabric2dBuffers (as Qwen38FlashNextModel passes them): both match the Ring
    transport bit for bit at two token counts, and warming those counts leaves no per-count DRAM behind (combine's
    forwarding buffer is passed in, not allocated by each cached program)."""
    n_experts, short, long = 64, SPARSE_MIN_TOKENS_PER_ROW, 2 * SPARSE_MIN_TOKENS_PER_ROW
    rows = mesh_device.shape[0]
    cfg, hf_moe, ring_moe, _, _ = _setup(mesh_device, n_experts, short, sparse_prefill=True)
    fabric2d_cfg = dataclasses.replace(
        _moe_config(cfg, n_experts, sparse_prefill=True, sparse_fabric2d=True), sparse_max_tokens=long
    )
    shared = Fabric2dBuffers.for_config(mesh_device, fabric2d_cfg)
    layers = [Qwen38MoE(mesh_device, fabric2d_cfg, ref.state_dict(hf_moe), fabric2d_buffers=shared) for _ in range(2)]
    assert all(layer.sparse.fabric2d_buffers is shared for layer in layers)

    g = torch.Generator().manual_seed(11)
    x_tt = {
        n: to_rows(mesh_device, torch.randn(rows, 1, n, cfg.hidden_size, generator=g).to(torch.bfloat16))
        for n in (short, long)
    }
    ring = {n: per_device(mesh_device, ring_moe.forward(x_tt[n])) for n in x_tt}

    def run_all():
        for n in (short, long):
            for i, layer in enumerate(layers):
                out = layer.forward(x_tt[n])
                assert torch.equal(per_device(mesh_device, out), ring[n]), f"layer {i} N={n}"
                ttnn.deallocate(out)

    before = _dram_allocated(mesh_device)
    run_all()  # compiles (caches) one program per op and token count
    warmed = _dram_allocated(mesh_device)
    run_all()
    after = _dram_allocated(mesh_device)
    mib = 1 << 20
    print(f"DRAM allocated per chip: before {before / mib:.1f} MiB, warmed {warmed / mib:.1f}, again {after / mib:.1f}")
    assert after == warmed, "a second pass of warm token counts allocated DRAM"
    # Less than the one combine forwarding buffer the short count would take (UINT32 pages, the same on every chip):
    # no cached program keeps its own.
    probe = ttnn.experimental.deepseek_prefill.combine_fabric2d_buffers(
        mesh_device,
        emb_dim=cfg.hidden_size,
        seq_len_per_chip=short,
        experts_per_chip=layers[0].sparse.experts_per_device,
        num_experts_per_tok=cfg.num_experts_per_tok,
        cluster_axis=0,
        num_links=NUM_LINKS,
        fwd_reduction=COMBINE_FWD_REDUCTION,
    )
    one_buffer = probe.logical_volume() * 4
    ttnn.deallocate(probe)
    print(f"one combine forwarding buffer at N={short}: {one_buffer / mib:.1f} MiB per chip")
    assert warmed - before < one_buffer, f"warming kept {(warmed - before) / mib:.1f} MiB per chip"
    for t in x_tt.values():
        ttnn.deallocate(t)
    shared.deallocate()


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config(), trace_region_size=MOE_TRACE_REGION_BYTES)
def test_sparse_fabric2d_buffers_rebind_and_teardown(mesh_device):
    """The lifetime of shared Fabric2dBuffers against cached programs and traces, every output bit-identical to Ring:
    set A runs eagerly and in a captured trace (replayed, then released); set B, allocated while A is alive (other
    addresses), runs the same shapes: a program-cache hit (no new program) with another forwarding buffer, so the
    cached program must rebind it; then A again, then A is freed (its trace already released) and B still runs."""
    n_experts, tokens = 64, SPARSE_MIN_TOKENS_PER_ROW
    rows = mesh_device.shape[0]
    cfg, hf_moe, ring_moe, _, _ = _setup(mesh_device, n_experts, tokens, sparse_prefill=True)
    fabric2d_cfg = dataclasses.replace(
        _moe_config(cfg, n_experts, sparse_prefill=True, sparse_fabric2d=True), sparse_max_tokens=2 * tokens
    )
    g = torch.Generator().manual_seed(13)
    x_tt = to_rows(mesh_device, torch.randn(rows, 1, tokens, cfg.hidden_size, generator=g).to(torch.bfloat16))
    ring = per_device(mesh_device, ring_moe.forward(x_tt))

    def check(moe, what):
        out = moe.forward(x_tt)
        assert torch.equal(per_device(mesh_device, out), ring), what
        ttnn.deallocate(out)

    set_a = Fabric2dBuffers.for_config(mesh_device, fabric2d_cfg)
    moe_a = Qwen38MoE(mesh_device, fabric2d_cfg, ref.state_dict(hf_moe), fabric2d_buffers=set_a)
    check(moe_a, "set A, eager (compiles)")
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = moe_a.forward(x_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
    assert torch.equal(per_device(mesh_device, traced), ring), "set A, trace replay"
    ttnn.release_trace(mesh_device, trace_id)
    ttnn.deallocate(traced)

    set_b = Fabric2dBuffers.for_config(mesh_device, fabric2d_cfg)
    addresses = lambda bufs: [t.buffer_address() for t in bufs.tensors]  # noqa: E731
    assert not set(addresses(set_a)) & set(addresses(set_b)), "set B must live at other addresses than set A"
    moe_b = Qwen38MoE(mesh_device, fabric2d_cfg, ref.state_dict(hf_moe), fabric2d_buffers=set_b)
    programs = mesh_device.num_program_cache_entries()
    check(moe_b, "set B on set A's cached programs")
    assert mesh_device.num_program_cache_entries() == programs, "set B compiled new programs: not a cache hit"
    check(moe_a, "set A again after set B")
    set_a.deallocate()  # its trace is released: nothing refers to it any more
    check(moe_b, "set B after set A is freed")
    set_b.deallocate()
    ttnn.deallocate(x_tt)


class _NoReads(dict):
    """A state dict that fails on any tensor lookup: proves the weights came from the device cache."""

    def __getitem__(self, key):
        raise AssertionError(f"checkpoint tensor {key!r} read although its device cache exists")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("fused_shared_expert", FUSED_SHARED_CASES)
def test_moe_loads_weights_from_device_cache(mesh_device, tmp_path, fused_shared_expert):
    n_experts, tokens = 64, 32
    cfg, hf_moe, _, x, x_tt = _setup(mesh_device, n_experts, tokens)
    moe_cfg = MoEConfig(
        hidden=cfg.hidden_size,
        n_experts=n_experts,
        top_k=cfg.num_experts_per_tok,
        inter=cfg.moe_intermediate_size,
        shared_inter=cfg.shared_expert_intermediate_size,
        norm_topk_prob=cfg.norm_topk_prob,
        fused_shared_expert=fused_shared_expert,
    )
    first = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(hf_moe), cache_dir=tmp_path)
    cached = Qwen38MoE(mesh_device, moe_cfg, _NoReads(), cache_dir=tmp_path)
    out_first = per_device(mesh_device, first.forward(x_tt))
    out_cached = per_device(mesh_device, cached.forward(x_tt))
    torch.testing.assert_close(out_cached, out_first, rtol=0, atol=0)


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("n_experts", [64, 512])
@pytest.mark.parametrize("tokens", [1024, 1025, 1056, 1087, 1088])
@pytest.mark.parametrize("fabric2d", [False, True], ids=["ring", "fabric2d"])
def test_sparse_moe_sparse_padding_matches_hf(mesh_device, n_experts, tokens, fabric2d):
    """Sparse MoE padding matches HF on both Ring and Fabric2D paths."""

    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, sparse_prefill=True, sparse_fabric2d=fabric2d)

    # Verify automatic sparse execution, including unaligned token counts.
    assert moe.uses_sparse_experts(tokens)

    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()

    actual = per_device(mesh_device, moe.forward(x_tt))

    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(mesh_device.shape[0])])

    assert_rows_match(
        actual,
        reference,
        0.99,
        f"Sparse MoE padded sparse E={n_experts} N={tokens} {'fabric2d' if fabric2d else 'ring'}",
    )


def _allocated_per_bank(mesh_device):
    """(L1, DRAM) bytes allocated per bank."""
    return tuple(
        ttnn.get_memory_view(mesh_device, b).total_bytes_allocated_per_bank
        for b in (ttnn.BufferType.L1, ttnn.BufferType.DRAM)
    )


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("fabric2d", [False, True], ids=["ring", "fabric2d"])
def test_sparse_moe_padding_memory_stability(mesh_device, fabric2d):
    """Repeated non-aligned sparse prefill must not retain temporary buffers."""
    tokens = 1087
    n_experts = 64

    _, _, moe, _, x_tt = _setup(
        mesh_device,
        n_experts,
        tokens,
        sparse_prefill=True,
        sparse_fabric2d=fabric2d,
    )

    assert moe.uses_sparse_experts(tokens)

    # Warm up programs and persistent buffers.
    for _ in range(2):
        out = moe.forward(x_tt)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)

    baseline = _allocated_per_bank(mesh_device)
    print(f"Sparse MoE memory baseline: {baseline}", flush=True)

    for iteration in range(5):
        out = moe.forward(x_tt)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)

        current = _allocated_per_bank(mesh_device)
        print(
            f"Sparse MoE memory iteration {iteration}: " f"baseline={baseline}, current={current}",
            flush=True,
        )

        assert current == baseline, (
            f"Iteration {iteration}: allocations left behind: " f"baseline={baseline}, current={current}"
        )

    ttnn.deallocate(x_tt)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=MOE_TRACE_REGION_BYTES)
@pytest.mark.parametrize("decode_l1", [True, False], ids=["l1", "dram"])
@pytest.mark.parametrize("decode_glue", [True, False], ids=["view-split", "slice-concat"])
def test_routed_decode_frees_intermediates_in_trace(mesh_device, decode_glue, decode_l1):
    """Ownership of the routed decode's intermediates (the expert split aliases act through a view, or concat makes
    a new tensor): the slot decode step (m = 32), eager three times, then captured in a trace and replayed 3 x 10
    times.
    - nothing persists: L1 and DRAM allocated per bank are back to the baseline after each eager call (output freed)
      and after the trace is released;
    - nothing is freed early: the output matches the default path (decode_l1 / decode_glue off) to PCC 0.999, and
      every replay reproduces the eager output bit for bit (a buffer reused while still read would differ);
    - the weight selectors (decode_glue) are built in __init__ for the decode token counts, none later."""
    cols = mesh_device.shape[1]
    _, hf_moe, moe, _, x_tt = _setup(mesh_device, 512, cols, decode_l1=decode_l1, decode_glue=decode_glue)
    default = Qwen38MoE(
        mesh_device, dataclasses.replace(moe.cfg, decode_l1=False, decode_glue=False), ref.state_dict(hf_moe)
    )
    # The weight selectors of the decode token counts (1, one per user of a row) exist before any call or capture.
    prebuilt = {1, cols} if decode_glue else set()
    assert set(moe._weight_selectors) == prebuilt
    # Their DRAM per chip: the tiles they hold, and what the allocator reserves (rebuilt to measure it).
    payload = sum(
        math.prod(tuple(t.padded_shape)) * t.element_size() for ts in moe._weight_selectors.values() for t in ts
    )
    for ts in moe._weight_selectors.values():
        for t in ts:
            ttnn.deallocate(t)
    moe._weight_selectors.clear()
    dram = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    before = dram.total_bytes_allocated_per_bank
    for n in sorted(prebuilt):
        moe._weight_selector(n)
    reserved = (_allocated_per_bank(mesh_device)[1] - before) * dram.num_banks
    print(
        f"weight selectors n={sorted(prebuilt)}: {payload} B of tiles, {reserved} B of DRAM reserved, per chip per layer"
    )
    indices, weights = moe.route(x_tt)
    out = default._routed_partial(x_tt, indices, weights)
    expected = per_device(mesh_device, out)
    ttnn.deallocate(out)
    ttnn.deallocate(moe._routed_partial(x_tt, indices, weights))  # anything the module builds once, built now

    baseline = _allocated_per_bank(mesh_device)
    eager = None
    for call in range(3):
        out = moe._routed_partial(x_tt, indices, weights)
        result = per_device(mesh_device, out)
        ttnn.deallocate(out)
        assert _allocated_per_bank(mesh_device) == baseline, f"eager call {call}: allocations left behind"
        if eager is None:
            eager = result
        assert torch.equal(result, eager), f"eager call {call} differs from the first"
    rows = mesh_device.shape[0]
    worst = min(pcc(eager[r, c], expected[r, c]) for r in range(rows) for c in range(cols))
    assert worst >= 0.999, f"routed partial vs the default path: PCC {worst:.6f}"

    ttnn.synchronize_device(mesh_device)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = moe._routed_partial(x_tt, indices, weights)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for round_ in range(3):
            for _ in range(10):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            assert torch.equal(per_device(mesh_device, out), eager), f"replay round {round_} differs from eager"
    finally:
        ttnn.deallocate(out)
        ttnn.release_trace(mesh_device, trace_id)
    assert _allocated_per_bank(mesh_device) == baseline, "allocations left behind after the trace"
    assert set(moe._weight_selectors) == prebuilt, "a weight selector was built after startup"


# The decode router tail as one program (tt/fused/router_tail.py, MoEConfig.fused_router_tail). The fused tail
# picks the top-k of the FP32 softmax probabilities, so near-tied experts (logit gap below FUSED_TAIL_TIE) may swap
# against HF; every other token must pick HF's set exactly.
FUSED_TAIL_TIE = 1e-3
FUSED_TAIL_WEIGHTS_MIN_PCC = 0.999


def _serving_decode_setup(mesh_device, tokens, **overrides):
    """The serving decode MoE (multicore router, fused shared expert, decode L1 / glue), and the same MoE with the fused
    router tail."""
    cfg, hf_moe, default, x, x_tt = _setup(
        mesh_device, 512, tokens, multicore_router=True, fused_shared_expert=True, decode_l1=True, decode_glue=True
    )
    fused = Qwen38MoE(
        mesh_device, dataclasses.replace(default.cfg, fused_router_tail=True, **overrides), ref.state_dict(hf_moe)
    )
    return cfg, hf_moe, default, fused, x, x_tt


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [1, 4], ids=["decode1", "slot-decode"])
def test_fused_router_tail_matches_hf(mesh_device, tokens):
    """The fused router tail's ids and weights vs the HF router, and the MoE block on them vs HF."""
    cfg, hf_moe, default, fused, x, x_tt = _serving_decode_setup(mesh_device, tokens)
    k = cfg.num_experts_per_tok
    idx_tt, w_tt = fused.route(x_tt)
    assert fused.router_calls[ROUTER_FUSED_TAIL] == 1, "the decode route did not take the fused tail"
    assert idx_tt.layout == ttnn.ROW_MAJOR_LAYOUT and idx_tt.dtype == ttnn.uint16, "ids not in the dispatch's form"
    idx = per_device(mesh_device, idx_tt).long()  # [rows, cols, N, k]
    w = per_device(mesh_device, w_tt)
    rows, cols = mesh_device.shape
    swapped = 0
    for r in range(rows):
        logits, _w_ref, idx_ref = ref.router(hf_moe, x[r])
        top = logits.sort(-1, descending=True).values
        probs = logits.softmax(-1)
        # The device router matmul's logits differ from HF's FP32 ones by the bf16 input rounding: near the top-k cutoff
        # the same 2 bf16 ulp tolerance as test_moe_router_selects_hf_experts, at least FUSED_TAIL_TIE.
        cutoff_bf16 = top[:, k - 1].to(torch.bfloat16)
        ulp = (
            torch.nextafter(cutoff_bf16, torch.full_like(cutoff_bf16, float("inf"))).float() - cutoff_bf16.float()
        ).abs()
        tolerances = torch.clamp(2.0 * ulp, min=FUSED_TAIL_TIE)
        for c in range(cols):
            assert torch.equal(idx[r, c], idx[r, 0]), f"row {r}: column {c} routes differently"
        for n in range(tokens):
            got = idx[r, 0, n]
            assert got.unique().numel() == k and int(got.max()) < cfg.num_experts, f"row {r} token {n}: bad ids {got}"
            tol = tolerances[n]
            if top[n, k - 1] - top[n, k] > tol:
                assert set(got.tolist()) == set(idx_ref[n].tolist()), f"row {r} token {n}: expert set differs from HF"
            else:
                swapped += int(set(got.tolist()) != set(idx_ref[n].tolist()))
                assert torch.all(logits[n, got] >= top[n, k - 1] - tol), f"row {r} token {n}: not a top-k"
            expected = probs[n, got] / probs[n, got].sum()
            assert pcc(w[r, 0, n], expected) >= FUSED_TAIL_WEIGHTS_MIN_PCC, f"row {r} token {n}: weights"
    actual = per_device(mesh_device, fused.forward(x_tt))
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    assert_rows_match(actual, reference, 0.99, f"MoE with the fused router tail N={tokens}")
    print(f"TEN102_ROUTER_TAIL N={tokens}: near-tied tokens with another expert set than HF: {swapped}")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=MOE_TRACE_REGION_BYTES)
def test_fused_router_tail_in_trace(mesh_device):
    """The MoE with the fused router tail captured in a trace and replayed equals the eager call, and the default
    selection's MoE within the bf16 rounding of the weights."""
    tokens = 4
    _cfg, _hf, default, fused, _x, x_tt = _serving_decode_setup(mesh_device, tokens)
    eager = per_device(mesh_device, fused.forward(x_tt))
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = fused.forward(x_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        assert torch.equal(per_device(mesh_device, traced), eager), "trace replay differs from the eager call"
    ttnn.release_trace(mesh_device, trace_id)
    ttnn.deallocate(traced)
    baseline = per_device(mesh_device, default.forward(x_tt))
    rows, cols = mesh_device.shape
    worst = min(pcc(eager[r, c], baseline[r, c]) for r in range(rows) for c in range(cols))
    print(f"TEN102_ROUTER_TAIL trace: replay == eager; vs the multicore router worst PCC {worst:.6f}")
    assert worst >= 0.99, f"fused tail vs the multicore router: PCC {worst:.6f}"


# The routed experts' weights in bfp4_b (tt/moe.py EXPERT_WEIGHTS, QWEN38_MOE_EXPERT_WEIGHTS). Random weights:
# the bound is a floor for the quantisation on random data, set below the bf8_b paths' 0.99; the accuracy on the real
# checkpoint is decided by the model evaluations. Each case prints its PCC against HF, the bf8 path's PCC against HF,
# and the PCC between the two, as BFP4_EXPERTS lines:
#
#   pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe.py -k bfp4 -s | grep BFP4_EXPERTS
BFP4_MIN_PCC = 0.97
BFP4_FORMATS = ["bfp4", "bfp4-gate-up"]


def _worst_pcc(actual, reference):
    """Worst PCC over the chips of actual [rows, cols, ...] against reference [rows, ...] or [rows, cols, ...]."""
    rows, cols = actual.shape[:2]
    per_chip = reference.dim() == actual.dim()
    return min(
        pcc(actual[r, c], reference[r, c] if per_chip else reference[r]) for r in range(rows) for c in range(cols)
    )


def _forward_with_reference(mesh_device, n_experts, tokens, **kw):
    """(device output [rows, cols, N, H], HF reference [rows, N, H] routed to the device's experts)."""
    cfg, hf_moe, moe, x, x_tt = _setup(mesh_device, n_experts, tokens, **kw)
    idx_tt, _ = moe.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()
    out = per_device(mesh_device, moe.forward(x_tt))
    rows = mesh_device.shape[0]
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    return out, reference


def _report_bfp4(what, weights, tokens, out, out_bf8, reference):
    pcc_hf, pcc_hf_bf8, pcc_vs_bf8 = (
        _worst_pcc(out, reference),
        _worst_pcc(out_bf8, reference),
        _worst_pcc(out, out_bf8),
    )
    print(
        f"BFP4_EXPERTS path={what} weights={weights} tokens={tokens} pcc_hf={pcc_hf:.6f} "
        f"pcc_hf_bf8={pcc_hf_bf8:.6f} pcc_vs_bf8={pcc_vs_bf8:.6f}",
        flush=True,
    )
    return pcc_hf


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("weights", BFP4_FORMATS)
@pytest.mark.parametrize(
    "tokens",
    [
        pytest.param(1, id="decode"),
        pytest.param(4, id="slot-decode"),  # one user per chip, the serving decode
        pytest.param(32, id="decode32"),
    ],
)
def test_bfp4_experts_decode_matches_hf(mesh_device, tokens, weights):
    """The dense decode path with the serving switches (decode_l1, decode_glue) on bfp4_b expert weights vs HF, next to
    the bf8_b path on the same weights and inputs (the router weights do not change, so both route alike)."""
    kw = dict(decode_l1=True, decode_glue=True)
    out, reference = _forward_with_reference(mesh_device, 512, tokens, expert_weights=weights, **kw)
    out_bf8, _ = _forward_with_reference(mesh_device, 512, tokens, expert_weights="bf8", **kw)
    pcc_hf = _report_bfp4("decode", weights, tokens, out, out_bf8, reference)
    assert torch.isfinite(out).all()
    assert pcc_hf >= BFP4_MIN_PCC, f"bfp4 experts ({weights}) decode N={tokens}: PCC {pcc_hf:.6f} < {BFP4_MIN_PCC}"


@torch.no_grad()
@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("weights", BFP4_FORMATS)
@pytest.mark.parametrize("tokens", SPARSE_TOKENS)
def test_bfp4_experts_sparse_prefill_matches_hf(mesh_device, tokens, weights):
    """The sparse prefill experts (unified_routed_expert_moe, LoFi, fabric-2D transport as served) read the same bfp4_b
    weights as the decode: one format, no second copy."""
    kw = dict(sparse_prefill=True, sparse_fabric2d=True)
    out, reference = _forward_with_reference(mesh_device, 512, tokens, expert_weights=weights, **kw)
    out_bf8, _ = _forward_with_reference(mesh_device, 512, tokens, expert_weights="bf8", **kw)
    pcc_hf = _report_bfp4("sparse-prefill", weights, tokens, out, out_bf8, reference)
    assert torch.isfinite(out).all()
    assert pcc_hf >= BFP4_MIN_PCC, f"bfp4 experts ({weights}) sparse N={tokens}: PCC {pcc_hf:.6f} < {BFP4_MIN_PCC}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("weights", ["bf8"] + BFP4_FORMATS)
@pytest.mark.parametrize("tokens", [pytest.param(4, id="slot-decode"), pytest.param(32, id="decode32")])
def test_expert_lofi_matches_hifi2(mesh_device, tokens, weights):
    """MoEConfig.expert_lofi: the dense routed matmuls in LoFi against HiFi2 on the same weights (the fidelity
    check of the bfp4_b weights). Prints both against HF and their max abs difference (BFP4_EXPERTS path=lofi lines)."""
    kw = dict(decode_l1=True, decode_glue=True, expert_weights=weights)
    hifi2, reference = _forward_with_reference(mesh_device, 512, tokens, **kw)
    lofi, _ = _forward_with_reference(mesh_device, 512, tokens, expert_lofi=True, **kw)
    pcc_lofi, pcc_hifi2 = _worst_pcc(lofi, reference), _worst_pcc(hifi2, reference)
    print(
        f"BFP4_EXPERTS path=lofi weights={weights} tokens={tokens} pcc_hf_lofi={pcc_lofi:.6f} "
        f"pcc_hf_hifi2={pcc_hifi2:.6f} pcc_lofi_vs_hifi2={_worst_pcc(lofi, hifi2):.6f} "
        f"max_abs_diff={(lofi - hifi2).abs().max().item():.6g}",
        flush=True,
    )
    assert pcc_lofi >= (0.99 if weights == "bf8" else BFP4_MIN_PCC)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("weights", BFP4_FORMATS)
def test_bfp4_experts_load_from_device_cache(mesh_device, tmp_path, weights):
    """A bfp4 format writes its own cache files (the dtype is in the name) next to the bf8_b ones, and a second build
    loads them without reading the checkpoint, bit-identical."""
    n_experts, tokens = 64, 32
    cfg, hf_moe, _, _, x_tt = _setup(mesh_device, n_experts, tokens)
    gate_up_dtype, down_dtype = EXPERT_WEIGHTS[weights]
    moe_cfg = _moe_config(cfg, n_experts, expert_weights=weights)
    Qwen38MoE(mesh_device, _moe_config(cfg, n_experts), ref.state_dict(hf_moe), cache_dir=tmp_path)  # bf8 files
    first = Qwen38MoE(mesh_device, moe_cfg, ref.state_dict(hf_moe), cache_dir=tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    for name, dtype in (("experts_gate_packed", gate_up_dtype), ("experts_up_packed", gate_up_dtype)):
        assert f"{name}_dtype_{dtype.name}_layout_TILE.tensorbin" in names
        assert f"{name}_dtype_BFLOAT8_B_layout_TILE.tensorbin" in names
    assert f"experts_down_dtype_{down_dtype.name}_layout_TILE.tensorbin" in names
    cached = Qwen38MoE(mesh_device, moe_cfg, _NoReads(), cache_dir=tmp_path)
    assert cached.w_gate.dtype == gate_up_dtype and cached.w_down.dtype == down_dtype
    out_first = per_device(mesh_device, first.forward(x_tt))
    out_cached = per_device(mesh_device, cached.forward(x_tt))
    torch.testing.assert_close(out_cached, out_first, rtol=0, atol=0)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("expert_weights", ["bfp4", "bfp4-gate-up"])
def test_decode_matmul_configs_bfp4_match_default(mesh_device, expert_weights):
    """The tuned decode matmul configs (swept on bf8_b) on the bfp4_b expert weights: the serving decode (4 tokens per
    row, l1-view) with the configs vs the same MoE on the default program, and vs HF at the bfp4 floor."""
    cfg, hf_moe, default, x, x_tt = _setup(
        mesh_device, 512, 4, decode_l1=True, decode_glue=True, expert_weights=expert_weights
    )
    tuned = Qwen38MoE(mesh_device, dataclasses.replace(default.cfg, decode_matmul_configs=True), ref.state_dict(hf_moe))
    idx_tt, _ = tuned.route(x_tt)
    idx = per_device(mesh_device, ttnn.typecast(idx_tt, ttnn.uint32)).long()
    expected = per_device(mesh_device, default.forward(x_tt))
    actual = per_device(mesh_device, tuned.forward(x_tt))
    rows, cols = mesh_device.shape
    reference = torch.stack([ref.run_moe(hf_moe, x[r], indices=idx[r, 0]) for r in range(rows)])
    worst = min((pcc(actual[r, c], expected[r, c]), r, c) for r in range(rows) for c in range(cols))
    hf = min(pcc(actual[r, c], reference[r]) for r in range(rows) for c in range(cols))
    print(
        f"BFP4_DECODE_CONFIGS weights={expert_weights}: vs default worst PCC {worst[0]:.6f} "
        f"identical {torch.equal(actual, expected)}, vs HF worst PCC {hf:.4f}"
    )
    assert worst[0] >= DECODE_CONFIGS_MIN_PCC, f"{expert_weights}: PCC {worst[0]:.6f} vs the default program"
    assert hf >= BFP4_MIN_PCC, f"{expert_weights}: PCC {hf:.4f} vs HF"


# The routed experts' cache files perf/prebuild_expert_cache.py writes, and their checkpoint tensors.
ROUTED_EXPERT_CACHE_FILES = ("experts_gate_packed", "experts_up_packed", "experts_down")
ROUTED_EXPERT_TENSORS = ("experts.gate_up_proj", "experts.down_proj")


class _NoRoutedExpertReads:
    """A layer's MoE state dict whose routed-expert tensors may not be read (the build must take them from its cache);
    every other tensor reads through."""

    def __init__(self, sd):
        self._sd = sd

    def __getitem__(self, key):
        if key in ROUTED_EXPERT_TENSORS:
            raise AssertionError(f"read the checkpoint's {key}: a prebuilt routed-expert cache file was not used")
        return self._sd[key]


@torch.no_grad()
@parametrize_galaxy()
def test_prebuilt_expert_cache_matches_checkpoint(mesh_device, tmp_path):
    """The bfp4 expert cache files perf/prebuild_expert_cache.py writes on the host (mock mesh) load into the same MoE
    as weights read from the checkpoint: layer 0 of the real model, built once from QWEN38_PREBUILT_CACHE (the prebuilt
    layers.0/mlp) and once from the checkpoint into an empty cache, decode of the slot layout, bit-identical outputs."""
    import os
    from pathlib import Path

    from models.demos.qwen38_flash_next.tt.weight_mapping import Qwen4ExpCheckpoint

    prebuilt, model = os.environ.get("QWEN38_PREBUILT_CACHE"), os.environ.get("HF_MODEL")
    if not prebuilt or not model or not Path(model).is_dir():
        pytest.skip("needs QWEN38_PREBUILT_CACHE (a prebuilt layers.0/mlp dir) and HF_MODEL (a local checkpoint dir)")
    sd = Qwen4ExpCheckpoint(model).layer(0).sub("layers.0.mlp.")
    cfg = ref.text_config()
    moe_cfg = _moe_config(cfg, cfg.num_experts, decode_l1=True, decode_glue=True, expert_weights="bfp4")
    for name in ROUTED_EXPERT_CACHE_FILES:
        assert (Path(prebuilt) / f"{name}_dtype_BFLOAT4_B_layout_TILE.tensorbin").is_file(), f"no prebuilt {name}"
    # The prebuilt build must take every routed-expert weight from the prebuilt files: a read of the routed experts'
    # checkpoint tensors would regenerate a missing file and still match. The other weights (router, shared expert)
    # are not prebuilt and come from the checkpoint.
    guarded = _NoRoutedExpertReads(sd)
    from_cache = Qwen38MoE(mesh_device, moe_cfg, guarded, cache_dir=Path(prebuilt))
    from_ckpt = Qwen38MoE(mesh_device, moe_cfg, sd, cache_dir=tmp_path)
    rows, tokens = mesh_device.shape[0], mesh_device.shape[1]
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens, cfg.hidden_size).to(torch.bfloat16))
    a, b = per_device(mesh_device, from_cache.forward(x)), per_device(mesh_device, from_ckpt.forward(x))
    print(f"BFP4_EXPERT_CACHE prebuilt vs checkpoint: max_abs_diff={(a - b).abs().max().item():.3g}", flush=True)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


# The decode MoE's weighted sum over k as one program (tt/fused/moe_ksum.py, MoEConfig.fused_ksum).
@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("cols_per_core", [1, 2, 4, 8], ids=lambda c: f"c{c}")
@pytest.mark.parametrize("tokens", [1, 4, 32])
def test_fused_ksum_matches_glue(mesh_device, tokens, cols_per_core):
    """moe_ksum.weighted_k_sum vs weighted_sum_over_k (the decode_glue path) on the same combine output [k, 1, N, H]
    (ROW_MAJOR, L1) and routing weights [1, 1, N, k] (TILE): the same selector matmul, so the same values within the
    fp32 accumulation order."""
    from models.demos.qwen38_flash_next.tt.fused import moe_ksum
    from models.demos.qwen38_flash_next.tt.moe import weight_selector_constants, weighted_sum_over_k

    cfg = ref.text_config()
    k, hidden = cfg.num_experts_per_tok, cfg.hidden_size
    mem = ttnn.L1_MEMORY_CONFIG
    g = torch.Generator().manual_seed(5)

    def put(t, layout):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=layout,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    combined_t = torch.randn(k, 1, tokens, hidden, generator=g).to(torch.bfloat16)
    weights_t = torch.rand(1, 1, tokens, k, generator=g).to(torch.bfloat16)
    combined, weights = put(combined_t, ttnn.ROW_MAJOR_LAYOUT), put(weights_t, ttnn.TILE_LAYOUT)
    expand, mask = (put(c, ttnn.TILE_LAYOUT) for c in weight_selector_constants(k, tokens))
    fused = per_device(mesh_device, moe_ksum.weighted_k_sum(combined, weights, mem, cols_per_core=cols_per_core))
    glue = per_device(mesh_device, weighted_sum_over_k(combined, weights, expand, mask, mem))
    reference = torch.einsum("tj,jth->th", weights_t[0, 0].float(), combined_t[:, 0].float())
    rows, cols = mesh_device.shape
    worst_glue = min(pcc(fused[r, c], glue[r, c]) for r in range(rows) for c in range(cols))
    worst_ref = min(pcc(fused[r, c], reference) for r in range(rows) for c in range(cols))
    max_diff = (fused - glue).abs().max().item()
    print(
        f"TEN102_KSUM N={tokens} cols_per_core={cols_per_core}: vs glue worst PCC {worst_glue:.6f} max abs diff {max_diff:.3g} identical "
        f"{torch.equal(fused, glue)}; vs torch worst PCC {worst_ref:.6f}"
    )
    assert worst_glue >= 0.9999, f"fused k-sum vs the glue path: PCC {worst_glue:.6f}"
    assert worst_ref >= 0.999, f"fused k-sum vs torch: PCC {worst_ref:.6f}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("cols_per_core", [1, 8], ids=lambda c: f"c{c}")
def test_fused_ksum_rows_bitwise_across_token_counts(mesh_device, cols_per_core):
    """A token's row of the fused k-sum is bitwise the same whatever the row's token count N (plain decode's 4, the
    verify step's 8 .. 16, 32): its k terms sit one per K tile at its own row for every N. The first 4 tokens get the
    same combine rows and routing weights at every N; their output rows must be identical."""
    from models.demos.qwen38_flash_next.tt.fused import moe_ksum

    cfg = ref.text_config()
    k, hidden = cfg.num_experts_per_tok, cfg.hidden_size
    mem = ttnn.L1_MEMORY_CONFIG
    g = torch.Generator().manual_seed(11)
    common = 4
    slots = torch.randn(k, 1, 32, hidden, generator=g).to(torch.bfloat16)
    w = torch.rand(1, 1, 32, k, generator=g).to(torch.bfloat16)

    def put(t, layout):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=layout,
            memory_config=mem,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    rows = {}
    for n in (4, 8, 12, 16, 32):
        combined, weights = put(slots[:, :, :n].contiguous(), ttnn.ROW_MAJOR_LAYOUT), put(w[:, :, :n], ttnn.TILE_LAYOUT)
        out = per_device(mesh_device, moe_ksum.weighted_k_sum(combined, weights, mem, cols_per_core=cols_per_core))
        rows[n] = out[..., :common, :]
    for n, r in rows.items():
        assert torch.equal(r, rows[4]), f"rows of the first {common} tokens differ between N=4 and N={n}"
    print(f"TEN102_KSUM bitwise rows across N = {sorted(rows)} (cols_per_core={cols_per_core}): identical")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=MOE_TRACE_REGION_BYTES)
def test_fused_ksum_moe_in_trace(mesh_device):
    """The serving decode MoE with the fused k-sum vs without (4 tokens per row), and captured in a trace: replay ==
    eager."""
    tokens = 4
    _cfg, hf_moe, default, x, x_tt = _setup(
        mesh_device, 512, tokens, multicore_router=True, fused_shared_expert=True, decode_l1=True, decode_glue=True
    )
    fused = Qwen38MoE(mesh_device, dataclasses.replace(default.cfg, fused_ksum=True), ref.state_dict(hf_moe))
    baseline = per_device(mesh_device, default.forward(x_tt))
    eager = per_device(mesh_device, fused.forward(x_tt))
    rows, cols = mesh_device.shape
    worst = min(pcc(eager[r, c], baseline[r, c]) for r in range(rows) for c in range(cols))
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = fused.forward(x_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        assert torch.equal(per_device(mesh_device, traced), eager), "trace replay differs from the eager call"
    ttnn.release_trace(mesh_device, trace_id)
    ttnn.deallocate(traced)
    print(f"TEN102_KSUM MoE: vs the glue path worst PCC {worst:.6f}; trace replay == eager")
    assert worst >= 0.9999, f"MoE with the fused k-sum vs without: PCC {worst:.6f}"
