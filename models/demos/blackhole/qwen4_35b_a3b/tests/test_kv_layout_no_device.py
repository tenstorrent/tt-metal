# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: ``kv_layout`` (the one source of the KV pool row geometry, P2 "F1"; b5-model ``p2/P2_F1_CPU_SPEC_v3.md`` s3).  Pure python, no device.

* every width / offset of the four row layouts (bf16 / e4m3 x plain / K-split) agrees with ``ksplit.py`` (the bf16 K-split row the chain builds today) and ``kv_quant_ref`` (the e4m3 byte-contract oracle);
* the K column is ``k_col`` in every layout (NOT ``row_cols - head_dim``: 320 for the e4m3 K-split row would read K[32:256] + the pad);
* the byte model equals ``kv_quant_ref`` and the capacity numbers of the format decision (640 / 576 B per user-token-layer, 2.49M / 2.76M tokens per pair at 17.5 GB x 11 layers);
* the pool placement arithmetic (one tensor per layer, no chunking: D-486): per-bank bytes with the 64 B stride, the SUM rule and the largest-block rule (W0 / D-484), the catalog's 137-211 MB per bank;
* every layout / plan MUTANT must be caught.
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``).
"""

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout as kl
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE

ALL = [(f, k) for f in kl.FMTS for k in (False, True)]


def test_the_four_row_layouts():
    got = {
        (f, k): (
            kl.KvLayout(f, k).row_cols,
            kl.KvLayout(f, k).row_bytes,
            kl.KvLayout(f, k).k_col,
            kl.KvLayout(f, k).v_dim,
            kl.KvLayout(f, k).q_cols,
            kl.KvLayout(f, k).pad_cols,
        )
        for f, k in ALL
    }
    assert got == {
        ("bf16", False): (512, 1024, 256, 256, 512, 0),
        ("bf16", True): (544, 1088, 288, 288, 544, 0),
        ("e4m3", False): (512, 512, 256, 256, 512, 0),
        ("e4m3", True): (576, 576, 288, 288, 576, 32),
    }


def test_the_k_column_is_k_col_in_every_layout_not_row_cols_minus_head_dim():
    for f, k in ALL:
        L = kl.KvLayout(f, k)
        assert L.k_col == (288 if k else 256) and L.pool_k_byte == L.k_col * L.elem_bytes and L.q_k_byte == L.k_col * 2
    e = kl.KvLayout("e4m3", True)
    assert e.row_cols - e.head_dim == 320 != e.k_col  # the trap: a K at row_cols - head_dim reads K[32:256] + the pad
    assert e.ones_byte_col == 256 and kl.KvLayout("bf16", True).ones_byte_col == 512


def test_the_bf16_ksplit_row_equals_what_the_chain_builds_today():
    L = kl.KvLayout("bf16", True)
    assert L.row_cols == ksp.KV_WIDTH == 544 and L.k_col == ksp.K_COL == 288 and L.v_dim == ksp.V_DIM == 288
    assert L.row_bytes == ksp.ROW_BYTES == 1088 and L.pool_k_byte == L.q_k_byte == ksp.K_BYTES == 576
    assert kl.KvLayout("bf16", False).row_cols == 2 * kl.HD  # today's plain row: 2 x head_dim


def test_the_e4m3_row_agrees_with_the_byte_contract_oracle():
    assert kl.KvLayout("e4m3", False).row_bytes == kq.row_cols(False) == kq.PLAIN_COLS
    assert kl.KvLayout("e4m3", True).row_bytes == kq.row_cols(True) == kq.KSPLIT_COLS
    assert (
        kl.ONES_BYTE == kq.ONES_CODE == 0x38
        and kl.HD == kq.V_COLS == kq.K_COLS
        and kl.ONES == kq.ONES_COLS
        and kl.IDX_BYTES == kq.IDX_BYTES
        and kl.LAYERS == kq.LAYERS
    )
    for ks in (False, True):
        assert kl.KvLayout("e4m3", ks).bytes_per_token_layer == kq.bytes_per_user_token_layer(ks)
        assert kl.KvLayout("e4m3", ks).bytes_per_user_token() == kq.bytes_per_user_token(ks)


def test_bytes_per_user_token_layer_and_the_capacity_of_the_format_decision():
    want = {("bf16", True): 1152, ("bf16", False): 1088, ("e4m3", True): 640, ("e4m3", False): 576}
    for (f, k), b in want.items():
        assert kl.KvLayout(f, k).bytes_per_token_layer == b
    tok = lambda f, k: 17.5e9 / kl.KvLayout(f, k).bytes_per_user_token()  # noqa: E731
    assert round(tok("e4m3", True) / 1e6, 2) == 2.49 and round(tok("e4m3", False) / 1e6, 2) == 2.76
    assert round(tok("bf16", True) / 1e6, 2) == 1.38


def test_the_sparse_query_is_bf16_and_as_wide_as_the_pool_row_in_elements():
    for f, k in ALL:
        L = kl.KvLayout(f, k)
        assert L.q_cols == L.row_cols and L.q_row_bytes == 2 * L.row_cols
    assert kl.KvLayout("e4m3", True).q_row_bytes == 1152 and kl.KvLayout("e4m3", True).q_k_byte == 576


def test_every_row_is_a_multiple_of_64_bytes_and_the_unpadded_e4m3_ksplit_row_is_not():
    for f, k in ALL:
        assert kl.KvLayout(f, k).row_bytes % kl.ALIGN == 0, (f, k)  # bf16 K-split: 544 x 2 = 1088 = 17 x 64
    assert (
        256 + 32 + 256
    ) * 1 % kl.ALIGN == 32  # the e4m3 544-wide row: why it is padded to 576 (sparse_sdpa refuses it)


def test_check_width_refuses_every_other_width(expect_error):
    for f, k in ALL:
        L = kl.KvLayout(f, k)
        assert L.check_width(L.row_cols) == L.row_cols
        for w in (L.row_cols - 32, L.row_cols + 32, 0):
            with expect_error(ValueError):
                L.check_width(w)


def test_unknown_format_and_the_dtype_names(expect_error):
    with expect_error(ValueError):
        kl.KvLayout("fp8")
    assert kl.KvLayout("bf16").dtype_name == "bfloat16" and kl.KvLayout("e4m3").dtype_name == "FP8_E4M3"
    assert kl.PAGE == PAGE and kl.KvLayout().fmt == "bf16" and not kl.KvLayout().ksplit  # the default is today's pool


def test_static_slab_bytes_equal_the_former_formula_for_bf16():
    for users, ctx in ((16, 16384), (32, 2048)):
        assert (
            kl.kv_bytes(kl.KvLayout("bf16"), users, ctx) == users * ctx * 2 * kl.HD * 2
        )  # QsaChipStock.kv_bytes before P2


# ----------------------------------------------------------------------------------------------------------------------- pool placement
def test_per_bank_bytes_round_robin_with_the_64_byte_stride():
    assert (
        kl.per_bank_bytes(8, 576) == 576 and kl.per_bank_bytes(9, 576) == 2 * 576 and kl.per_bank_bytes(1, 576) == 576
    )
    assert kl.per_bank_bytes(16, 512 + 1) == 2 * 576  # a row is padded to the 64 B DRAM stride


def test_pool_plan_is_one_tensor_per_layer_with_the_row_shape(expect_error):
    p = kl.PoolPlan(kl.KvLayout("e4m3", True), 1000)
    assert p.n_rows == 1000 * PAGE and p.tensor_shape() == (1, 1, 1000 * PAGE, 576)
    assert not hasattr(p, "chunk_pages") and not hasattr(
        kl, "chunk_plan_for"
    )  # D-486: no chunking (sparse_sdpa takes ONE kv tensor)
    with expect_error(ValueError):
        kl.PoolPlan(kl.KvLayout("e4m3"), 0)


def test_bank_bytes_and_the_total_include_the_index_tensor_of_every_layer():
    L = kl.KvLayout("e4m3", True)
    p = kl.PoolPlan(L, 1024)
    rows = 1024 * PAGE
    assert p.bank_bytes() == rows // 8 * 576 and p.idx_bank_bytes() == rows // 8 * 64
    assert (
        p.total_bank_bytes() == kl.LAYERS * (rows // 8 * 576 + rows // 8 * 64) == rows // 8 * L.bytes_per_user_token()
    )
    assert p.total_bank_bytes(10) == 10 * (p.bank_bytes() + p.idx_bank_bytes())


def test_the_per_layer_tensor_of_the_d486_catalog_is_in_the_quoted_range():
    # T2_T8_POOL_ARITHMETIC.md 6.4: per-layer pool tensors at the catalog values are 137-211 MB per bank (F1 K-split row 9 KiB per page per bank)
    for pages in (15120, 16000, 20992, 25040):
        mb = kl.PoolPlan(kl.KvLayout("e4m3", True), pages).bank_bytes() / 1e6
        assert 130 <= mb <= 240 and abs(mb - pages * 9 * 1024 / 1e6) < 0.01


def test_fits_needs_the_total_and_the_largest_block():
    L = kl.PoolPlan(kl.KvLayout("e4m3", True), 1024)
    need = L.total_bank_bytes()
    assert L.fits(need) and not L.fits(need - 1)
    assert not L.fits(need, reserve_bank_bytes=1) and L.fits(need + 5, reserve_bank_bytes=5)
    big = L.bank_bytes()
    assert L.fits(need, largest_free_block=big) and not L.fits(
        need, largest_free_block=big - 1
    )  # fragmentation: enough bytes, no block
    assert not L.fits(
        need + 10, reserve_bank_bytes=10, largest_free_block=big + 9
    )  # the reserve comes off the block too


def test_the_bf16_pool_needs_about_twice_the_bytes_of_the_e4m3_pool():
    free = kl.free_bank_bytes(24.0)  # about the B = 8 free tail before the pool
    e, b = kl.KvLayout("e4m3", True), kl.KvLayout("bf16", True)
    assert kl.PoolPlan(b, 15000).bank_bytes() > 1.8 * kl.PoolPlan(e, 15000).bank_bytes()
    assert kl.PoolPlan(e, 15000).fits(free) and not kl.PoolPlan(b, 22000).fits(free)


# ----------------------------------------------------------------------------------------------------------------------- mutants
def _load_mutant(name):
    import importlib.util
    import sys

    src = open(kl.__file__).read()
    old, new = MUTANTS[name]
    assert src.count(old) == 1, name
    spec = importlib.util.spec_from_loader(f"kv_layout_mut_{name}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(src.replace(old, new), f"<{name}>", "exec"), mod.__dict__)
    return mod


MUTANTS = {
    "pad_dropped": ("return (-(self.k_col + self.head_dim) * self.elem_bytes % ALIGN) // self.elem_bytes", "return 0"),
    "k_col_without_ones": (
        '"""First key column of the pool row (and of the sparse query row)."""\n        return self.head_dim + self.ones_cols',
        '"""First key column of the pool row (and of the sparse query row)."""\n        return self.head_dim',
    ),
    "v_dim_without_ones": (
        '``sparse_sdpa`` v_dim = the attention row width: V (+ the ones block)."""\n        return self.head_dim + self.ones_cols',
        '``sparse_sdpa`` v_dim = the attention row width: V (+ the ones block)."""\n        return self.head_dim',
    ),
    "q_k_byte_uses_pool_elem": ("return self.k_col * 2\n", "return self.k_col * self.elem_bytes\n"),
    "q_narrower_than_the_row": (
        "        return self.row_cols\n\n    # ---- bytes",
        "        return self.k_col + self.head_dim\n\n    # ---- bytes",
    ),
    "token_layer_without_the_index": (
        "return -(-self.row_bytes // ALIGN) * ALIGN + IDX_BYTES",
        "return -(-self.row_bytes // ALIGN) * ALIGN",
    ),
    "bank_bytes_without_the_stride": (
        "return -(-rows // banks) * (-(-row_bytes // ALIGN) * ALIGN)",
        "return -(-rows // banks) * row_bytes",
    ),
    "bank_bytes_floor_division": (
        "return -(-rows // banks) * (-(-row_bytes // ALIGN) * ALIGN)",
        "return (rows // banks) * (-(-row_bytes // ALIGN) * ALIGN)",
    ),
    "free_bank_bytes_not_per_bank": (
        "return int(free_gib_per_chip * (1 << 30)) // BANKS",
        "return int(free_gib_per_chip * (1 << 30))",
    ),
    "fits_ignores_the_block": ("and self.bank_bytes() <= block", "and True"),
    "fits_reserve_not_on_the_block": (
        "min(room, largest_free_block - reserve_bank_bytes)",
        "min(room, largest_free_block)",
    ),
    "total_without_layers": ("return layers * (self.bank_bytes()", "return 1 * (self.bank_bytes()"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_layout_and_plan_mutant_is_caught(name):
    """the module under test (the global ``kl``) is swapped for the mutated copy while every OTHER test of this file runs; one failing test = killed"""
    global kl
    real, mut = kl, _load_mutant(name)
    tests = [
        fn
        for k, fn in globals().items()
        if k.startswith("test_")
        and k != "test_every_layout_and_plan_mutant_is_caught"
        and not hasattr(fn, "pytestmark")
    ]
    killed = False
    try:
        kl = mut
        for fn in tests:
            try:
                fn()
            except (Exception, pytest.fail.Exception):  # noqa: BLE001
                killed = True
                break
    finally:
        kl = real
    assert killed, f"mutant {name} survived"
