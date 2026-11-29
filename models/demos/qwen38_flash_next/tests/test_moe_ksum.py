# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/fused/moe_ksum.py without a device: the selector's index scheme, the row tiles, the support check and the
switch. The device checks are in test_galaxy_moe.py (test_fused_ksum_*)."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt import moe as moe_module
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.fused import moe_ksum
from models.demos.qwen38_flash_next.tt.moe import MoEConfig, Qwen38MoE


@pytest.mark.parametrize("n", [1, 4, 32])
def test_the_selector_matmul_is_the_weighted_sum_over_k(n):
    k, hidden = 10, 64
    g = torch.Generator().manual_seed(0)
    combined = torch.randn(k, 1, n, hidden, generator=g)
    weights = torch.rand(n, k, generator=g)
    flat = torch.zeros(moe_ksum.row_tiles(k, n) * 32, hidden)
    for j in range(k):  # slot j in tile row j: row j * 32 + t is page j * N + t of the combine output
        flat[j * 32 : j * 32 + n] = combined[j, 0]
    expected = torch.einsum("tj,jth->th", weights, combined[:, 0])
    torch.testing.assert_close(moe_ksum.selector_reference(weights) @ flat, expected)


@pytest.mark.parametrize("k, n", [(10, 1), (10, 4), (10, 16), (10, 32), (8, 4)])
def test_one_tile_row_per_slot_for_any_token_count(k, n):
    assert moe_ksum.row_tiles(k, n) == k
    # a token's k terms sit one per K tile, at its own row: the same positions whatever N is
    s = moe_ksum.selector_reference(torch.ones(n, k))
    for t in range(n):
        assert s[t].nonzero().flatten().tolist() == [j * 32 + t for j in range(k)]


@pytest.mark.parametrize(
    "columns, wanted, cores, block",
    [
        (80, 1, 130, 1),
        (80, 4, 130, 4),
        (80, 8, 130, 8),
        (80, 3, 130, 2),
        (80, 7, 130, 5),
        (80, 1, 64, 2),
        (80, 0, 130, 1),
    ],
)
def test_columns_per_core_splits_the_columns_evenly(columns, wanted, cores, block):
    got = moe_ksum.columns_per_core(columns, wanted, cores)
    assert got == block and columns % got == 0 and columns // got <= cores


def _t(shape, layout, dtype=ttnn.bfloat16):
    return SimpleNamespace(shape=shape, layout=layout, dtype=dtype)


RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT


@pytest.mark.parametrize(
    "combined, weights, ok",
    [
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 10), TILE), True),
        (_t((10, 1, 32, 2560), RM), _t((1, 1, 32, 10), TILE), True),
        (_t((10, 1, 33, 2560), RM), _t((1, 1, 33, 10), TILE), False),  # more than one tile row of tokens
        (_t((10, 1, 4, 2560), TILE), _t((1, 1, 4, 10), TILE), False),  # the combine output is row-major
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 10), RM), True),  # ROW_MAJOR weights (the router tail's)
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 10), RM, ttnn.float32), False),
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 8), RM), False),  # ROW_MAJOR weights for another k
        (_t((10, 1, 4, 2560), RM, ttnn.float32), _t((1, 1, 4, 10), TILE), False),
        (_t((10, 1, 4, 2550), RM), _t((1, 1, 4, 10), TILE), False),  # not whole tile columns
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 8), TILE), False),  # weights for another k
    ],
)
def test_the_fused_ksum_takes_only_its_operands(combined, weights, ok):
    assert moe_ksum.supports(combined, weights) is ok


def test_the_kernels_exist():
    for source in moe_ksum.KERNELS.values():
        assert (moe_ksum.fp.REPO_ROOT / source).is_file()


def test_the_switch_is_on_by_default_and_reaches_the_moe_args():
    assert rc.MOE_FUSED_KSUM_ENV in rc.SWITCH_ENVS
    assert rc.RunConfig.from_env({}).moe_fused_ksum is True
    args = SimpleNamespace()
    rc.RunConfig.from_env({rc.MOE_FUSED_KSUM_ENV: "0"}).apply_to_args(args)
    assert args.moe_fused_ksum is False


# ROW_MAJOR routing weights (QWEN38_MOE_KSUM_RM_WEIGHTS): the reader copies the same bf16 words to the selector.

TILE_WORDS = 32 * 32
CB_W_BYTES = TILE_WORDS * moe_ksum.BF16_BYTES  # cb_w: one bf16 tile


def _cb_w_tile(weights, fill):
    """cb_w after the TILE read: the tilized [N, k] weights tile (padding words: fill)."""
    cb = fill.clone()
    n, k = weights.shape
    for t in range(n):
        for j in range(k):
            cb[moe_ksum.tile_word(t, j)] = weights[t, j]
    return cb


def _cb_w_row_major(weights, fill):
    """cb_w after the ROW_MAJOR reads: one w_row_bytes read of page t (token t's k weights) to byte t * W_RM_STRIDE,
    the rest of cb_w untouched (fill)."""
    cb = fill.clone()
    n, k = weights.shape
    row_bytes = moe_ksum.weights_args(ttnn.ROW_MAJOR_LAYOUT, k)["w_row_bytes"]
    assert row_bytes == k * moe_ksum.BF16_BYTES <= moe_ksum.W_RM_STRIDE
    for t in range(n):
        start = t * moe_ksum.W_RM_STRIDE // moe_ksum.BF16_BYTES
        cb[start : start + row_bytes // moe_ksum.BF16_BYTES] = weights[t]
    return cb


@pytest.mark.parametrize("n", [1, 4, 8, 16, 32])
@pytest.mark.parametrize("k", [10, 8, 32])
def test_row_major_weights_give_the_tile_paths_selector_bitwise(n, k):
    g = torch.Generator().manual_seed(n * 100 + k)
    weights = torch.randn(n, k, generator=g).to(torch.bfloat16)
    fill = torch.full((TILE_WORDS,), float("nan"), dtype=torch.bfloat16)  # words the reader must not take
    from_tile = moe_ksum.selector_from_cb_w(_cb_w_tile(weights, fill), n, k, weights_rm=False)
    from_rows = moe_ksum.selector_from_cb_w(_cb_w_row_major(weights, fill), n, k, weights_rm=True)
    assert torch.equal(from_tile.view(torch.int16), weights.view(torch.int16))
    assert torch.equal(from_rows.view(torch.int16), from_tile.view(torch.int16))


def test_row_major_weights_fit_cb_w():
    assert 32 * moe_ksum.W_RM_STRIDE == CB_W_BYTES  # 32 tokens' rows fill the one-tile cb_w
    assert moe_ksum.W_RM_STRIDE % 64 == 0  # every row's destination aligned for the NoC read
    assert moe_ksum.weights_args(ttnn.TILE_LAYOUT, 10) == {"weights_rm": 0, "w_row_bytes": 20}
    assert moe_ksum.weights_args(ttnn.ROW_MAJOR_LAYOUT, 10) == {"weights_rm": 1, "w_row_bytes": 20}


def test_the_reader_uses_the_same_row_stride_and_args():
    source = (moe_ksum.fp.REPO_ROOT / moe_ksum.KERNELS["reader"]).read_text()
    assert f"constexpr uint32_t W_RM_STRIDE = {moe_ksum.W_RM_STRIDE};" in source
    for name in moe_ksum.weights_args(ttnn.ROW_MAJOR_LAYOUT, 10):
        assert f'get_named_compile_time_arg_val("{name}")' in source


def _cfg(**kw):
    base = dict(hidden=2560, n_experts=512, top_k=10, inter=512, shared_inter=512, norm_topk_prob=True)
    return MoEConfig(**base, **kw)


@pytest.mark.parametrize(
    "rm, ksum, glue, kept",
    [(True, True, True, True), (False, True, True, False), (True, False, True, False), (True, True, False, False)],
)
def test_route_keeps_row_major_weights_only_for_the_fused_ksum(rm, ksum, glue, kept):
    moe = SimpleNamespace(cfg=_cfg(ksum_rm_weights=rm, fused_ksum=ksum, decode_glue=glue))
    assert Qwen38MoE.keeps_row_major_weights.fget(moe) is kept


def test_the_other_ksums_get_tile_weights(monkeypatch):
    calls = []

    def to_layout(t, layout):
        calls.append(layout)
        return SimpleNamespace(layout=layout)

    monkeypatch.setattr(ttnn, "to_layout", to_layout)
    tile = SimpleNamespace(layout=TILE)
    assert moe_module.tile_weights(tile) is tile and not calls
    got = moe_module.tile_weights(SimpleNamespace(layout=RM))
    assert got.layout == TILE and calls == [TILE]


def test_the_rm_weights_switch_is_on_by_default_and_reaches_the_moe_config():
    assert rc.MOE_KSUM_RM_WEIGHTS_ENV in rc.SWITCH_ENVS
    assert rc.RunConfig.from_env({}).moe_ksum_rm_weights is True
    args = SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=512,
        moe_shared_intermediate_size=512,
        moe_norm_topk_prob=True,
    )
    assert MoEConfig.from_args(args).ksum_rm_weights is False  # no RunConfig applied
    rc.RunConfig.from_env({}).apply_to_args(args)
    assert MoEConfig.from_args(args).ksum_rm_weights is True
    rc.RunConfig.from_env({rc.MOE_KSUM_RM_WEIGHTS_ENV: "0"}).apply_to_args(args)
    assert MoEConfig.from_args(args).ksum_rm_weights is False
