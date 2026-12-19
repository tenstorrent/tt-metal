# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
``unified_routed_expert_moe`` with weights in transposed tiles (``ttnn.Tile((32, 32), transpose_tile=True)``): every
weight tile is stored transposed within itself (same tile grid) and the op's matmuls transpose it back as they unpack
it, as ``ttnn.matmul`` does. The op reads the setting from the weight tensors' tile.

Why: a bfloat4_b tile shares one exponent per 16 values along a tile row. In the normal (in, out) weight layout those
16 values are 16 output columns of one input row. gpt-oss's GPTQ expert weights are rounded on the grid whose groups
are 16 consecutive input rows of one output column (inside one MXFP4 block), so the normal layout re-rounds them.
Transposing each tile puts the input dimension along the tile rows, where those values are stored exactly.

The host test checks that packing claim with ttnn's own transposed-tile packing (no device). The device tests run the
real op on one chip with gpt-oss-20b expert shapes: with transposed tiles it must compute the K-grouped weights' FFN (vs
an fp32 reference on exactly those weights), and more accurately than the normal tiles fed the same weights. They cover
x in bfloat8_b tiles and x in bf16 rows (the kernel then tilizes x and re-runs the gate matmul init after every tilize,
with the transpose flag), one and four experts with ragged token counts, the SwiGLU-OAI and SiLU activations, and
bfloat4_b and bfloat8_b weights.
"""

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import comp_pcc


def tile_transpose(w):
    """w [R, C] (R, C multiples of 32) with every 32x32 tile transposed in place: the bytes a transposed-tile tensor
    holds, built on the host (independent of ttnn's packing)."""
    R, C = w.shape[-2], w.shape[-1]
    assert R % 32 == 0 and C % 32 == 0, f"tile_transpose needs tile-aligned dims, got {tuple(w.shape)}"
    return w.reshape(R // 32, 32, C // 32, 32).transpose(1, 3).reshape(R, C).contiguous()


# gpt-oss-20b: hidden_size = intermediate_size = 2880
EMB_DIM = 2880
HIDDEN_DIM = 2880
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0

SINGLE_CHIP_MESH_PARAMS = [
    pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip"),
]


TRANSPOSED_TILE = ttnn.Tile((ttnn.TILE_SIZE, ttnn.TILE_SIZE), transpose_tile=True)


def _round_trip(t, tile=None, dtype=ttnn.bfloat4_b):
    """t through a host block-float TILE pack and unpack in `tile` (the device stores exactly these values)."""
    return ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, tile=tile)).float()


def _bf4_round_trip(t, tile=None):
    return _round_trip(t, tile, ttnn.bfloat4_b)


def k_grouped(w_hf, dtype=ttnn.bfloat4_b):
    """w_hf (out, in) moved onto the block-float grid whose 16-value groups run along `in` (as the GPTQ experts are)."""
    stored = _round_trip(tile_transpose(w_hf.T.contiguous()), dtype=dtype)  # (in, out), each tile transposed
    return tile_transpose(stored).T.contiguous()


def _swigluoai_ffn(x, w):
    """Clamped SwiGLU-OAI expert FFN (gpt-oss), fp32. Weights in HF (out, in)."""
    gate = F.linear(x, w["gate_proj"]).clamp(max=SWIGLU_LIMIT)
    up = F.linear(x, w["up_proj"]).clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return F.linear((up + 1.0) * gate * torch.sigmoid(SWIGLU_ALPHA * gate), w["down_proj"])


def _silu_ffn(x, w):
    """DeepSeek SwiGLU expert FFN (ttnn.RoutedExpertActivation.Silu), fp32: silu(gate) * up, then down."""
    return F.linear(F.silu(F.linear(x, w["gate_proj"])) * F.linear(x, w["up_proj"]), w["down_proj"])


REFERENCE_FFN = {
    ttnn.RoutedExpertActivation.SwiGluOai: _swigluoai_ffn,
    ttnn.RoutedExpertActivation.Silu: _silu_ffn,
}


def _k_grouped_weights(seed=7, dtype=ttnn.bfloat4_b):
    torch.manual_seed(seed)
    return {
        "gate_proj": k_grouped(torch.randn(HIDDEN_DIM, EMB_DIM) * 0.08, dtype),
        "up_proj": k_grouped(torch.randn(HIDDEN_DIM, EMB_DIM) * 0.08, dtype),
        "down_proj": k_grouped(torch.randn(EMB_DIM, HIDDEN_DIM) * 0.05, dtype),
    }


def test_tile_transpose_round_trip():
    """Host only: tile_transpose is its own inverse and commutes with a full transpose."""
    w = torch.randn(96, 160)
    assert torch.equal(tile_transpose(tile_transpose(w)), w)
    assert torch.equal(tile_transpose(w.T.contiguous()), tile_transpose(w).T)
    assert torch.equal(tile_transpose(w)[:32, 32:64], w[:32, 32:64].T)


def test_k_grouped_weights_pack_exactly_tile_transposed():
    """Host only: K-grouped bfloat4_b values survive ttnn's transposed-tile pack bit-exactly (the same values as the
    host-built transposed tiles); the normal tile re-rounds them."""
    w = _k_grouped_weights()["gate_proj"]  # (out, in) on the K-grouped grid
    logical = w.T.contiguous()  # (in, out), as the op reads it
    stored_t = tile_transpose(logical)
    assert torch.equal(_bf4_round_trip(stored_t), stored_t), "host-transposed tiles changed K-grouped values"
    assert torch.equal(_bf4_round_trip(logical, TRANSPOSED_TILE), logical), "transposed-tile pack changed the values"
    changed = (_bf4_round_trip(logical) != logical).float().mean().item()
    logger.info(f"normal-layout pack re-rounds {changed:.1%} of the K-grouped values")
    assert changed > 0.01, "expected the normal layout to re-round K-grouped values"


def _run_op(
    mesh_device,
    xs,
    experts,
    tile_transposed,
    flipped_role=None,
    x_row_major=False,
    activation=ttnn.RoutedExpertActivation.SwiGluOai,
    weights_dtype=ttnn.bfloat4_b,
):
    """Run the op with expert e's weights `experts[e]` (HF (out, in)) on its tokens `xs[e]`; returns each expert's
    output rows. Expert e's region starts at e * capacity (capacity: the largest count in whole tiles).

    x_row_major: x is a bf16 ROW_MAJOR buffer (the kernel tilizes it) instead of bfloat8_b tiles.
    flipped_role: the one weight ("gate_proj", "up_proj" or "down_proj") stored the other way.
    """

    def idx(values):
        return ttnn.from_torch(
            torch.tensor(values, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, dtype=ttnn.uint32
        )

    counts = [x.shape[0] for x in xs]
    capacity = -(-max(counts) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    offsets = [e * capacity for e in range(len(xs))]
    buffer = torch.zeros(len(xs) * capacity, EMB_DIM)
    for e, x in enumerate(xs):
        buffer[offsets[e] : offsets[e] + counts[e]] = x

    def weight(w, role):
        """HF (out, in) -> the op's (in, out) block-float weight, DRAM interleaved, in transposed tiles or not."""
        transposed = tile_transposed != (role == flipped_role)
        return ttnn.from_torch(
            w[role].T.contiguous(),
            dtype=weights_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            tile=TRANSPOSED_TILE if transposed else None,
        )

    gates = [weight(w, "gate_proj") for w in experts]
    ups = [weight(w, "up_proj") for w in experts]
    downs = [weight(w, "down_proj") for w in experts]
    inp = ttnn.from_torch(
        buffer,
        layout=ttnn.ROW_MAJOR_LAYOUT if x_row_major else ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16 if x_row_major else ttnn.bfloat8_b,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        inp,
        idx(offsets),
        idx(counts),
        idx(list(range(len(xs)))),
        gates,
        ups,
        downs,
        max_dispatched_tokens_per_expert=capacity,
        activation=activation,
    )
    out = ttnn.to_torch(out).float().reshape(-1, EMB_DIM)
    return [out[offsets[e] : offsets[e] + counts[e]] for e in range(len(xs))]


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("x_row_major", [False, True], ids=["x_tile", "x_rm"])
@pytest.mark.parametrize("num_tokens", [128, 1024], ids=["t128", "t1k"])
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_routed_expert_tile_transposed_weights(mesh_device, device_params, num_tokens, x_row_major):
    """x_rm: x in bf16 rows, so the kernel tilizes x and re-runs the gate matmul init (with the transpose flag) after
    each tilize (fused_swiglu.cpp, matmul_phase_fused_gu's tilize_owned_block)."""
    weights = _k_grouped_weights()
    torch.manual_seed(11)
    x = torch.randn(num_tokens, EMB_DIM)
    with torch.no_grad():
        ref = _swigluoai_ffn(x, weights)

    (out_t,) = _run_op(mesh_device, [x], [weights], tile_transposed=True, x_row_major=x_row_major)
    (out_n,) = _run_op(mesh_device, [x], [weights], tile_transposed=False, x_row_major=x_row_major)
    assert torch.isfinite(out_t).all(), "tile-transposed output has NaN / Inf"

    _, pcc_t = comp_pcc(ref, out_t, 0.99)
    _, pcc_n = comp_pcc(ref, out_n, 0.0)
    err_t = ((out_t - ref).norm() / ref.norm()).item()
    err_n = ((out_n - ref).norm() / ref.norm()).item()
    logger.info(
        f"t={num_tokens} x_row_major={x_row_major}: tile-transposed PCC {pcc_t:.6f} rel.err {err_t:.4f}; normal PCC {pcc_n:.6f} rel.err {err_n:.4f}"
    )
    assert pcc_t >= 0.99, f"tile-transposed PCC {pcc_t}"
    assert err_t < err_n, f"tile-transposed ({err_t:.4f}) should beat the re-rounded normal layout ({err_n:.4f})"


# (token counts per expert, activation, weight dtype, x in bf16 rows)
VARIANTS = {
    "e4_ragged_swiglu_bf4_x_rm": ([96, 32, 257, 160], ttnn.RoutedExpertActivation.SwiGluOai, ttnn.bfloat4_b, True),
    "e1_silu_bf4_x_tile": ([256], ttnn.RoutedExpertActivation.Silu, ttnn.bfloat4_b, False),
    "e1_swiglu_bf8_x_tile": ([256], ttnn.RoutedExpertActivation.SwiGluOai, ttnn.bfloat8_b, False),
    "e4_ragged_silu_bf8_x_rm": ([64, 200, 32, 128], ttnn.RoutedExpertActivation.Silu, ttnn.bfloat8_b, True),
}


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_routed_expert_tile_transposed_variants(mesh_device, device_params, variant):
    """Transposed-tile weights across expert counts, activations and weight dtypes: every expert's rows must match an
    fp32 reference on exactly the stored weights. A missing or wrong transpose gives an unrelated result (PCC near 0).
    """
    counts, activation, weights_dtype, x_row_major = VARIANTS[variant]
    experts = [_k_grouped_weights(seed=7 + e, dtype=weights_dtype) for e in range(len(counts))]
    torch.manual_seed(13)
    xs = [torch.randn(count, EMB_DIM) for count in counts]
    outs = _run_op(
        mesh_device,
        xs,
        experts,
        tile_transposed=True,
        x_row_major=x_row_major,
        activation=activation,
        weights_dtype=weights_dtype,
    )
    for e, (x, w, out) in enumerate(zip(xs, experts, outs)):
        with torch.no_grad():
            ref = REFERENCE_FFN[activation](x, w)
        assert torch.isfinite(out).all(), f"expert {e}: NaN / Inf"
        _, pcc = comp_pcc(ref, out, 0.99)
        logger.info(f"{variant} expert {e} ({x.shape[0]} tokens): PCC {pcc:.6f}")
        assert pcc >= 0.99, f"{variant} expert {e}: PCC {pcc}"


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("flipped_role", ["up_proj", "down_proj"])
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_routed_expert_mixed_weight_tiles_rejected_on_cache_hit(mesh_device, device_params, flipped_role, expect_error):
    """The program hash holds only gate_proj[0]'s tile setting, so a weight stored the other way must be rejected even
    when the call hits the program cache warmed by an all-transposed call (it would otherwise run, transposed wrongly).
    """
    num_tokens = 128
    weights = _k_grouped_weights()
    x = torch.randn(num_tokens, EMB_DIM)
    _run_op(mesh_device, [x], [weights], tile_transposed=True)  # warms the program cache
    with expect_error(RuntimeError, "must be transposed like gate_proj"):
        _run_op(mesh_device, [x], [weights], tile_transposed=True, flipped_role=flipped_role)


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_routed_expert_rejects_non_32x32_weight_tiles(mesh_device, device_params, expect_error):
    """The op sizes weight pages as 32x32 tiles, so a weight in another tile shape must be rejected."""
    num_tokens = 32
    weights = _k_grouped_weights()
    x = torch.randn(num_tokens, EMB_DIM)
    half_tile = ttnn.Tile((16, ttnn.TILE_SIZE))

    def weight(role, tile=None):
        # bfloat16 for the 16x32 tile (no shared-exponent packing to constrain the tile); the tile check runs first.
        return ttnn.from_torch(
            weights[role].T.contiguous(),
            dtype=ttnn.bfloat8_b if tile is None else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            tile=tile,
        )

    def idx(values):
        return ttnn.from_torch(
            torch.tensor(values, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, dtype=ttnn.uint32
        )

    inp = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=mesh_device, dtype=ttnn.bfloat8_b)
    with expect_error(RuntimeError, "must be 32x32 with 16x16 faces"):
        ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            inp,
            idx([0]),
            idx([num_tokens]),
            idx([0]),
            [weight("gate_proj")],
            [weight("up_proj", half_tile)],
            [weight("down_proj")],
            max_dispatched_tokens_per_expert=num_tokens,
            activation=ttnn.RoutedExpertActivation.SwiGluOai,
        )
