# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: byte contract and host models of the raw fp8_e4m3 KV pool (``kv_quant_ref``, P2 "F1" of LONG_CONTEXT_PLAN.md; spec b5-model ``p2/P2_F1_CPU_SPEC.md`` s5 layer L1).  No device, numpy (+ torch, ml_dtypes).

* the contract table over ALL 65,536 bf16 patterns (sha256 pinned), equal to b9's ``fp8_e4m3_codes`` (the numerics KV-E1 measured) and to nothing the stock packer would write;
* torch / ml_dtypes ``float8_e4m3fn`` are oracles only inside [2^-6, 464) (counts pinned);
* row layouts (plain 512 B, K-split 576 B: 544 is not 64 B aligned), the byte model (576 / 640 B per user-token-layer, 2.76M / 2.49M tokens per pair);
* the pool-op models with P1's page tables: owner ids == ``PagedRows.rows``, non-owner ids only in page 0, nothing outside the written rows changes;
* every quantizer / layout / op-level MUTANT must be caught.
Run from the repo root as every host test: ``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_P150.yaml> pytest --confcutdir=tests`` (never ``--noconftest``).
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import (
    PAGE,
    SCRATCH,
    ZERO,
    PairPool,
    draft_page,
    reserved_pages,
)

TABLE_SHA256 = "257d2dcf8ae14f0d906f9be09f775ec548b662b1f8f45d9981276e2842da1acf"
CLASS_COUNTS = {"normal": 3792, "tiny": 30974, "zero": 2, "overflow": 30512, "inf": 2, "nan": 254}
HOST_LIB_DISAGREE = {
    "normal": 0,
    "zero": 0,
    "tiny": 1022,
    "overflow": 30510,
    "inf": 2,
    "nan": 127,
}  # torch vs contract, by class
PACKER_MODEL_DIFFS = 2008  # b9's truncating-packer model vs the contract inside [2^-6, 464)
KSPLIT_ROW_SHA256 = "5f61ab85e4e0f61b136a64c849f3fc7ba61af9af7b921fd63afae5ba8ed3924b"
PLAIN_ROW_SHA256 = "ce0bafb3137c0803420eff1bbe70710221aa7cedad580677a36165810c1acd3e"
B9_FILE = Path(
    "/home/ttuser/ssinghal/wt/qwen4_va3/models/demos/blackhole/qwen38_flash_next/tools/qwen38_kv_cache_emulation.py"
)
# b9's functions, copied VERBATIM (torch, fp32 input); the sha256 pins the text, the file check below pins that b9 did not change it
B9_SRC = '''def fp8_e4m3_codes(values: torch.Tensor) -> torch.Tensor:
    """``float8.cpp`` fp32 -> E4M3FN bits: NaN -> 0x7F; +-inf and every |x| >= 464 -> +-0x7E (448); |x| < 2^-6 (an fp8
    exponent field <= 0, decided before rounding) -> the signed zero; otherwise round to nearest even on three
    mantissa bits, a carry landing on E=15/M=7 saturates to 448."""
    x = values.detach().to(torch.float32)
    pattern = _bits_from_float32(x)
    sign = (pattern >> 31) << 7
    exponent = (pattern >> 23) & 0xFF
    mantissa = pattern & 0x7FFFFF
    fp8_exponent = exponent - 127 + 7
    top = mantissa >> 20
    round_bit = (mantissa >> 19) & 1
    sticky = mantissa & 0x7FFFF
    round_up = (round_bit == 1) & ((sticky != 0) | (top & 1 == 1))
    top = top + round_up.to(torch.int64)
    carry = top == 8
    top = torch.where(carry, torch.zeros_like(top), top)
    rounded_exponent = fp8_exponent + carry.to(torch.int64)
    saturate = (rounded_exponent > 15) | ((rounded_exponent == 15) & (top == 7))
    code = torch.where(saturate, torch.full_like(top, E4M3_MAX_CODE), (rounded_exponent << 3) | top)
    code = torch.where(fp8_exponent <= 0, torch.zeros_like(code), code)
    code = torch.where(torch.isnan(x), torch.full_like(code, E4M3_NAN_CODE), sign | code)
    return code.to(torch.uint8)
'''
B9_SRC_SHA256 = "c608a218b6b8ed7ecca44b1ffc33759f5f93b66ee661c29ba504bc8bd380231f"
B9_DEV_SRC = '''def fp8_e4m3_codes_device(scaled: torch.Tensor) -> torch.Tensor:
    """The e4m3 byte the Blackhole packer writes for the fp32 product ``x * recip(scale)``: the mantissa TRUNCATED
    toward zero to three bits, a value exactly on a code one code toward zero (the SFPU reciprocal of the scale is a
    little below 1 / scale), a magnitude in [2^-7, 2^-6) a subnormal code ``m * 2^-9``, below 2^-7 a signed zero,
    above 448 saturated to 448."""
    value = scaled.detach().to(torch.float32)
    sign = torch.signbit(value).to(torch.uint8) << 7
    magnitude = value.abs()
    saturated = magnitude > E4M3_MAX
    mantissa, exponent = torch.frexp(torch.clamp(magnitude, max=E4M3_MAX))
    power = exponent - 1  # magnitude = (2 * mantissa) * 2**power, 2 * mantissa in [1, 2)
    eighths = (2.0 * mantissa - 1.0) * 8.0
    code_mantissa = torch.floor(eighths)
    exact = (eighths == code_mantissa) & (magnitude > 0)
    code_mantissa = torch.where(exact, code_mantissa - 1, code_mantissa)
    borrow = code_mantissa < 0
    code_mantissa = torch.where(borrow, torch.full_like(code_mantissa, 7.0), code_mantissa)
    power = torch.where(borrow, power - 1, power)
    codes = sign | ((power + 7).clamp(min=0).to(torch.uint8) << 3) | code_mantissa.to(torch.uint8)
    codes = torch.where((magnitude == 0) | (power < -7), sign, codes)
    return torch.where(saturated, sign | 0x7E, codes)
'''
B9_DEV_SRC_SHA256 = "6c9bcaed8f1c58d0f5b0541014c9d62b1b9156360fed6c2b1552c01b8139fa69"


def _classes():
    a = np.abs(kq.F32)
    cls = np.full(1 << 16, "normal", dtype=object)
    cls[a < kq.NORMAL_LO] = "tiny"
    cls[kq.F32 == 0] = "zero"
    cls[(a >= kq.NORMAL_HI) & np.isfinite(kq.F32)] = "overflow"
    cls[np.isinf(kq.F32)] = "inf"
    cls[np.isnan(kq.F32)] = "nan"
    return cls


def _inrange():
    a = np.abs(kq.F32)
    return (a >= kq.NORMAL_LO) & (a < kq.NORMAL_HI)


def _b9():
    torch = pytest.importorskip("torch")

    def _bits_from_float32(x):
        return x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    ns = {
        "torch": torch,
        "_bits_from_float32": _bits_from_float32,
        "E4M3_MAX_CODE": kq.MAX_CODE,
        "E4M3_NAN_CODE": kq.NAN_CODE,
        "E4M3_MAX": 448.0,
    }
    exec(B9_SRC, ns)
    exec(B9_DEV_SRC, ns)
    return torch, ns


def _row_inputs():
    """Deterministic bf16 bits of one token: V and K, a mix of flushed / normal / overflow values of both signs (no rng)."""
    i = np.arange(512, dtype=np.int64)
    bits = (0x3B80 + (i * 193) % 0x0900) | ((i % 3 == 0) << 15)
    return bits[:256].astype(np.uint16), bits[256:].astype(np.uint16)


TABLE = kq.quant_codes(kq.BITS)


# ----------------------------------------------------------------------------------------------------------------------- the contract
def test_table_is_pinned_and_classes_are_what_the_spec_says():
    assert hashlib.sha256(TABLE.tobytes()).hexdigest() == TABLE_SHA256
    cls = _classes()
    assert {k: int((cls == k).sum()) for k in CLASS_COUNTS} == CLASS_COUNTS


def test_emitted_codes_are_the_240_valid_values_plus_the_nan_byte():
    emitted = set(np.unique(TABLE).tolist())
    valid = {
        c for c in range(256) if not (((c >> 3) & 15) == 0 and (c & 7) != 0) and (c & 0x7F) != 0x7F
    }  # no subnormal codes, no 0x7F / 0xFF
    assert len(valid) == 240
    assert emitted == valid | {kq.NAN_CODE}  # 0x7F only from an input NaN, 0xFF never
    assert (TABLE[np.isnan(kq.F32)] == kq.NAN_CODE).all()
    assert (TABLE[np.isinf(kq.F32)] & 0x7F == kq.MAX_CODE).all()
    assert TABLE[0x8000] == 0x80 and TABLE[0x0000] == 0x00  # signed zeros survive


def test_equals_b9_fp8_e4m3_codes_on_all_patterns():
    assert hashlib.sha256(B9_SRC.encode()).hexdigest() == B9_SRC_SHA256
    torch, ns = _b9()
    b9 = ns["fp8_e4m3_codes"](torch.from_numpy(kq.F32.copy())).numpy()
    assert int((b9 != TABLE).sum()) == 0


def test_b9_file_still_carries_the_copied_functions():
    if not B9_FILE.exists():
        pytest.skip("b9 emulation file is not in this checkout")
    src = B9_FILE.read_text()
    for name, text in (("fp8_e4m3_codes", B9_SRC), ("fp8_e4m3_codes_device", B9_DEV_SRC)):
        i = src.index(f"def {name}(")
        j = src.index("\n\n\ndef ", i)
        assert src[i:j] + "\n" == text, name


def test_host_libraries_are_oracles_only_inside_the_normal_range():
    torch = pytest.importorskip("torch")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    t8 = (
        torch.from_numpy(kq.BITS.astype(np.int16))
        .view(torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .numpy()
    )
    with np.errstate(invalid="ignore"):
        m8 = kq.F32.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    assert (t8 == m8).all()  # the two libraries agree with each other everywhere
    inr = _inrange()
    assert int(inr.sum()) == CLASS_COUNTS["normal"]
    assert (t8[inr] == TABLE[inr]).all()  # ... and with the contract exactly on [2^-6, 464)
    cls, off = _classes(), t8 != TABLE
    assert {k: int((off & (cls == k)).sum()) for k in HOST_LIB_DISAGREE} == HOST_LIB_DISAGREE


def test_a_stock_typecast_through_the_truncating_packer_is_not_byte_identical():
    torch, ns = _b9()
    assert hashlib.sha256(B9_DEV_SRC.encode()).hexdigest() == B9_DEV_SRC_SHA256
    dev = ns["fp8_e4m3_codes_device"](torch.from_numpy(kq.F32.copy())).numpy()
    inr = _inrange()
    # if this ever reads 0, b9's packer model changed and the typecast-shortcut question must be re-opened
    assert int((dev[inr] != TABLE[inr]).sum()) == PACKER_MODEL_DIFFS


# S4S6 silicon facts (window 2026-12-09, chip 2, tree ff8b9ca8ff9; p2/s4s6/out_1209_1030Z): the stock ``typecast(bf16 -> FP8)`` is a TRUNCATING quantizer on the normal range (0 of 3,792 patterns differ from rnd="trunc",
# 1,770 differ from the contract), keeps e4m3 subnormals for [2^-9, 2^-6) (415 tiny patterns differ), writes 0x7F / 0xFF for overflow, and the device decodes 0x7F as +512.0 / 0xFF as -512.0.
def test_the_stock_cast_measured_on_silicon_is_the_truncating_quantizer_not_the_contract():
    inr = _inrange()
    trunc = kq.quant_codes(kq.BITS, rnd="trunc")
    assert (
        int((trunc[inr] != TABLE[inr]).sum()) == 1770
    )  # the silicon count of normal-range patterns the stock cast gets wrong
    tiny = (np.abs(kq.F32) > 0) & (np.abs(kq.F32) < 2.0**-6)
    assert (
        int(tiny.sum()) == 30974 and (TABLE[tiny] & 0x7F == 0).all()
    )  # the contract flushes the whole tiny class to the signed zero (the silicon cast keeps subnormal codes 1..7 for 415 of these patterns)


def test_device_view_of_the_nan_class_bytes_is_plus_minus_512_every_valid_code_as_the_contract():
    c = np.arange(256, dtype=np.uint8)
    dv, cv = kq.dequant_device_view(c), kq.dequant_codes(c)
    assert dv[0x7F] == 512.0 and dv[0xFF] == -512.0 and np.isnan(cv[0x7F]) and np.isnan(cv[0xFF])
    same = np.ones(256, bool)
    same[[0x7F, 0xFF]] = False
    assert np.array_equal(
        dv[same], cv[same]
    )  # 254 codes (the 240 valid + the signed zero / subnormal-class bytes) decode identically
    # the writer never emits them for a finite input: the contract table has 0x7F only for NaN inputs
    fin = np.isfinite(kq.F32)
    assert not np.isin(TABLE[fin], [0x7F, 0xFF]).any()
    assert set(np.unique(TABLE[~fin & (kq.F32 != kq.F32)])) == {0x7F}


def test_dequant_then_quant_is_the_identity_on_the_valid_codes():
    c = np.arange(256, dtype=np.uint8)
    valid = ~((((c >> 3) & 15) == 0) & ((c & 7) != 0)) & ((c & 0x7F) != 0x7F)
    back = kq.quant_codes(kq.f32_to_bf16_bits(kq.dequant_codes(c[valid])))
    assert int(valid.sum()) == 240 and (back == c[valid]).all()


def test_rounding_corners_of_the_contract():
    one = 0x3F80  # 1.0
    f = lambda x: int(kq.quant_codes(kq.f32_to_bf16_bits([x]))[0])  # noqa: E731
    assert f(1.0) == 0x38 and f(-1.0) == 0xB8
    assert f(1.0625) == 0x38  # tie between 1.0 and 1.125: even mantissa (0) wins
    assert f(1.1875) == 0x3A  # tie between 1.125 and 1.25: even (2) wins
    assert f(1.0625 + 2.0**-7) == 0x39  # past the tie: up
    assert (
        f(2.0**-6) == 0x08 and f(2.0**-6 * 0.99) == 0x00 and f(-(2.0**-6) * 0.5) == 0x80
    )  # flush below 2^-6, signed
    assert (
        f(2.0**-7 * 1.9375) == 0x00
    )  # would round up to 2^-6 (0x08) but is flushed first: what the flush-after-rounding mutant gets wrong
    assert f(448.0) == 0x7E and f(460.0) == 0x7E and f(464.0) == 0x7E and f(1e30) == 0x7E and f(-1e30) == 0xFE
    assert f(float("inf")) == 0x7E and f(float("-inf")) == 0xFE and f(float("nan")) == 0x7F
    assert int(kq.quant_codes([one])[0]) == 0x38  # a bf16 bit pattern in, the same byte as the float path


def test_f32_to_bf16_bits_rounds_to_nearest_even():
    cvt = lambda x: int(kq.f32_to_bf16_bits([x])[0])  # noqa: E731
    assert cvt(1.0) == 0x3F80 and cvt(-2.0) == 0xC000
    assert cvt(1.0 + 2.0**-8) == 0x3F80  # tie between 0x3F80 and 0x3F81: even
    assert cvt(1.0 + 3 * 2.0**-8) == 0x3F82  # tie between 0x3F81 and 0x3F82: even
    assert cvt(1.0 + 2.0**-8 + 2.0**-12) == 0x3F81  # past the tie: up


@pytest.mark.parametrize("name", sorted(kq.QUANT_MUTANTS))
def test_every_quantizer_mutant_changes_the_table(name):
    assert int((kq.quant_codes(kq.BITS, **kq.QUANT_MUTANTS[name]) != TABLE).sum()) > 0


def test_unknown_mutant_keyword_values_are_refused():
    for kw in (dict(rnd="x"), dict(carry="x")):
        try:
            kq.quant_codes(kq.BITS, **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} accepted")


# ----------------------------------------------------------------------------------------------------------------------- layouts and bytes
def test_row_layouts_are_pinned():
    v, k = _row_inputs()
    cv, ck = kq.quant_codes(v), kq.quant_codes(k)
    plain, ks = kq.quant_row(v, k, False), kq.quant_row(v, k, True)
    assert plain.shape == (512,) and ks.shape == (576,) and plain.dtype == ks.dtype == np.uint8
    assert ks.size % kq.ALIGN == 0 and plain.size % kq.ALIGN == 0
    assert (kq.V_COLS + kq.ONES_COLS + kq.K_COLS) % kq.ALIGN != 0  # the 544-wide row really is unaligned
    assert (plain[:256] == cv).all() and (plain[256:] == ck).all()
    assert (
        (ks[:256] == cv).all()
        and (ks[256:288] == kq.ONES_CODE).all()
        and (ks[288:544] == ck).all()
        and (ks[544:] == 0).all()
    )
    assert kq.dequant_codes(ks[256:288]).tolist() == [1.0] * 32  # the ones block really decodes to 1.0
    assert hashlib.sha256(plain.tobytes()).hexdigest() == PLAIN_ROW_SHA256
    assert hashlib.sha256(ks.tobytes()).hexdigest() == KSPLIT_ROW_SHA256
    # the same values through b9's independent converter give the same bytes
    torch, ns = _b9()
    b9 = ns["fp8_e4m3_codes"](torch.from_numpy(kq.F32[np.concatenate([v, k])].copy())).numpy()
    assert (np.concatenate([b9[:256], b9[256:]]) == np.concatenate([cv, ck])).all()


def test_layout_matches_the_bf16_row_constants_of_ksplit():
    assert ksp.HD == kq.V_COLS == kq.K_COLS and ksp.ONES == kq.ONES_COLS
    assert ksp.KV_WIDTH == kq.V_COLS + kq.ONES_COLS + kq.K_COLS == 544  # the bf16 row; the e4m3 row adds the pad
    assert kq.KSPLIT_COLS == ksp.KV_WIDTH + kq.PAD_COLS == 576 and kq.KSPLIT_COLS % 64 == 0  # 1 byte per e4m3 element
    assert ksp.ROW_BYTES % 64 == 0  # the bf16 row (1088 B) is aligned, which is why only the e4m3 row needs the pad
    assert ksp.K_COL == 288  # K starts at element 288 of the e4m3 row too (V + ones precede it)


def _layout_mutants(v, k):
    cv, ck = kq.quant_codes(v), kq.quant_codes(k)
    ones, z = np.full(32, kq.ONES_CODE, np.uint8), np.zeros(32, np.uint8)
    return {
        "ones_byte_bf16_high_0x3F": np.concatenate([cv, np.full(32, 0x3F, np.uint8), ck, z]),
        "ones_byte_zero": np.concatenate([cv, z, ck, z]),
        "pad_not_zero": np.concatenate([cv, ones, ck, ones]),
        "k_before_ones": np.concatenate([cv, ck, ones, z]),
        "pad_missing_544": np.concatenate([cv, ones, ck]),
        "v_k_swapped": np.concatenate([ck, ones, cv, z]),
    }


@pytest.mark.parametrize("name", sorted(_layout_mutants(*_row_inputs())))
def test_every_layout_mutant_changes_the_row(name):
    v, k = _row_inputs()
    m = _layout_mutants(v, k)[name]
    good = kq.quant_row(v, k, True)
    assert m.shape != good.shape or not (m == good).all()


def test_byte_model_of_the_spec():
    assert (kq.bytes_per_user_token_layer(False), kq.bytes_per_user_token_layer(True)) == (576, 640)
    assert (kq.bytes_per_user_token(False), kq.bytes_per_user_token(True)) == (6336, 7040)
    assert round(kq.tokens_per_pair(False) / 1e6, 2) == 2.76 and round(kq.tokens_per_pair(True) / 1e6, 2) == 2.49
    assert (
        kq.tokens_per_pair(False) > 2.5e6
    )  # B=8 clears the AgentX knee (~2.5M) with room; F3's 640 B row (2.49M) would not
    one_m = 1048704  # one 1M request = 1,048,576 + one 128-row page
    assert (
        round(kq.request_bytes(one_m, False) / 1e9, 2) == 6.64 and round(kq.request_bytes(one_m, True) / 1e9, 2) == 7.38
    )
    assert round(100 * kq.request_bytes(one_m, False) / kq.POOL_BYTES, 1) == 38.0
    assert round(100 * kq.request_bytes(one_m, True) / kq.POOL_BYTES, 1) == 42.2
    two = 2 * kq.request_bytes(one_m, True)  # B=4: two 1M requests per pair
    assert round(two / 1e9, 2) == 14.77 and round(100 * (kq.POOL_BYTES - two) / kq.POOL_BYTES, 1) == 15.6
    assert kq.page_bytes(False) == (64 * 1024, 8 * 1024) and kq.page_bytes(True) == (72 * 1024, 8 * 1024)
    # bf16 today (2 B per element, no pad): the figures the plan compares against
    assert 2 * kq.PLAIN_COLS + kq.IDX_BYTES == 1088 and 2 * (kq.KSPLIT_COLS - kq.PAD_COLS) + kq.IDX_BYTES == 1152


# ----------------------------------------------------------------------------------------------------------------------- pool op models
LANES, CTX = 4, 4224


def _pair(pages, tokens=(0, 0, 0, 0)):
    """A paged pair pool (P1 layout: scratch, zero, one draft page per lane, then data pages) with the lanes' pages reserved."""
    pool = PairPool(pages, LANES, CTX // PAGE, reserved=reserved_pages(LANES))
    for lane, n in enumerate(tokens):
        if n:
            pool.reserve(lane, n)
    return pool, PagedRows(pool, CTX)


def _bytes_pool(pool, fill=0xA5, cols=kq.KSPLIT_COLS):
    p = np.full((pool.n_pages * PAGE, cols), fill, np.uint8)
    p[ZERO * PAGE : (ZERO + 1) * PAGE] = 0  # the zero page is all zero
    return p


def _chunk_rows(t, tag):
    """t distinct pool rows (first byte = tag + position, so a misplaced row is visible)."""
    rows = np.zeros((t, kq.KSPLIT_COLS), np.uint8)
    rows[:, 0] = (tag + np.arange(t)) % 251
    rows[:, 1] = tag
    return rows


def changed_rows(before, after):
    return np.flatnonzero((before != after).any(axis=1))


def test_owner_ids_are_the_page_table_rows_and_distinct_per_user():
    lens = (300, 4096, 129, 1000)
    pool, rm = _pair(64, tokens=lens)
    seen = {}
    for user, n in enumerate(lens):
        for p0 in range(0, n, 128):  # chunks start on page boundaries; only the last one of a prompt is partial
            t = min(1024, n - p0)
            ids = kq.chunk_row_ids(rm, user, p0, t, owner=True)
            assert (ids == np.asarray([rm.rows(user, p) for p in range(p0, p0 + t)])).all()
            assert len(set(ids.tolist())) == t and (ids // PAGE >= reserved_pages(LANES)).all()  # data pages only
            for r in ids.tolist():
                assert seen.setdefault(r, user) == user  # no row is a destination of two users
    assert kq.chunk_row_ids(rm, 0, 0, 100, owner=False).tolist() == list(range(100))
    ids = kq.chunk_row_ids(rm, 0, 0, 1024, owner=False)
    assert (ids // PAGE == SCRATCH).all() and ids.max() == PAGE - 1  # 1024 rows wrap inside page 0
    kq.chunk_row_ids(rm, 0, 383, 1, owner=True)  # lane 0 holds 300 tokens = 3 pages = rows [0, 384)
    try:
        kq.chunk_row_ids(rm, 0, 384, 1, owner=True)
    except ValueError:
        return
    raise AssertionError("an unmapped position must be an error for the owner")


def test_scatter_on_the_owner_changes_exactly_its_rows_and_the_non_owner_changes_only_page_0():
    # two pairs holding DIFFERENT requests whose page ids overlap numerically: the SPMD hazard of P1
    pool0, rm0 = _pair(40, tokens=(520, 0, 0, 0))
    pool1, rm1 = _pair(40, tokens=(520, 0, 0, 0))  # same free list: the same page ids on both pairs
    assert rm0.rows(0, np.arange(520)).tolist() == rm1.rows(0, np.arange(520)).tolist()
    p0_bytes, p1_bytes = _bytes_pool(pool0), _bytes_pool(pool1)
    t = 300
    rows = _chunk_rows(t, 7)
    own = kq.scatter_rows(p0_bytes, kq.chunk_row_ids(rm0, 0, 128, t, owner=True), rows)
    non = kq.scatter_rows(p1_bytes, kq.chunk_row_ids(rm1, 0, 128, t, owner=False), rows)
    expect = rm0.rows(0, 128 + np.arange(t))
    assert changed_rows(p0_bytes, own).tolist() == sorted(expect.tolist())
    assert (own[expect] == rows).all()
    assert (changed_rows(p1_bytes, non) < PAGE).all()  # only rows of page 0
    assert (
        non[PAGE:] == p1_bytes[PAGE:]
    ).all()  # the zero page, the draft pages and the request's data pages are intact
    assert (non[ZERO * PAGE : (ZERO + 1) * PAGE] == 0).all()
    for lane in range(LANES):
        d = draft_page(lane) * PAGE
        assert (non[d : d + PAGE] == p1_bytes[d : d + PAGE]).all()


def test_history_gather_returns_the_written_rows_and_the_zero_row_past_the_mapping():
    pool, rm = _pair(40, tokens=(300, 0, 0, 0))
    base = _bytes_pool(pool)
    rows = _chunk_rows(300, 3)
    pool_b = kq.scatter_rows(base, kq.chunk_row_ids(rm, 0, 0, 300, owner=True), rows)
    ids = kq.history_row_ids(rm, 0, 384, owner=True)  # 300 tokens map 3 pages = 384 rows
    got = kq.gather_rows(pool_b, ids)
    assert (got[:300] == rows).all()  # mapped rows come back byte for byte
    ids2 = kq.history_row_ids(rm, 0, 512, owner=True)  # lk rounded up to the SDPA chunk runs past the mapping
    assert (ids2[384:] == rm.zero).all() and (
        kq.gather_rows(pool_b, ids2)[384:] == 0
    ).all()  # past the mapping: the zero row
    non = kq.history_row_ids(rm, 0, 512, owner=False)
    assert (
        non // PAGE == ZERO
    ).all()  # P2 M3 (spec v2 s1): a non-owner device READS the zero page (finite, all zero), it does not write or read scratch rows
    assert (kq.gather_rows(pool_b, non) == 0).all()
    assert (kq.history_row_ids(rm, 0, 512, owner=True)[:300] != non[:300]).all()  # and never the owner's rows


def test_a_non_owner_gather_returns_the_bytes_of_the_zero_page_and_they_are_finite_on_a_ksplit_pool():
    """Audit F-4: page 1 is NOT all zero in a fresh K-split pool (``kv_pool.create`` writes the ones 0x38 on every row except ``zero_rows`` = ``[rm.zero]``); the non-owner rule stands because the bytes are FINITE and deterministic."""
    pool, rm = _pair(40, tokens=(300, 0, 0, 0))
    base = np.zeros((pool.n_pages * PAGE, kq.KSPLIT_COLS), np.uint8)
    base[:, kq.V_COLS : kq.V_COLS + kq.ONES_COLS] = kq.ONES_CODE
    base[rm.zero] = 0
    non = kq.history_row_ids(rm, 0, 512, owner=False)
    got = kq.gather_rows(base, non)
    assert (got == base[non]).all() and (non // PAGE == ZERO).all()
    k0 = kq.V_COLS + kq.ONES_COLS
    assert (
        (got[:, : kq.V_COLS] == 0).all()
        and (got[:, k0 : k0 + kq.K_COLS] == 0).all()
        and (got[:, k0 + kq.K_COLS :] == 0).all()
    )
    ones = got[:, kq.V_COLS : k0]
    assert set(np.unique(ones).tolist()) == {0, kq.ONES_CODE}  # 0x38 on a fresh pool's page 1, 0 only on the dummy row
    assert not (got == 0).all(), "the K-split page-1 rows are not all zero bytes"
    assert np.isfinite(kq.dequant_codes(got)).all()


def test_scatter_refuses_a_duplicate_destination_outside_the_scratch_page():
    pool, rm = _pair(40, tokens=(300, 0, 0, 0))
    base = _bytes_pool(pool)
    ids = kq.chunk_row_ids(rm, 0, 0, 10, owner=True)
    ids[3] = ids[2]
    try:
        kq.scatter_rows(base, ids, _chunk_rows(10, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate data row accepted")
    kq.scatter_rows(base, np.zeros(10, np.int64), _chunk_rows(10, 1))  # repeats inside page 0 are fine


# ----------------------------------------------------------------------------------------------------------------------- op-level mutants
def _violations(owner_ids_fn, nonowner_ids_fn):
    """The two-pair scenario (both pairs hand out the same page ids) with the given id functions; returns what a checker sees."""
    pool0, rm0 = _pair(40, tokens=(520, 0, 0, 0))
    pool1, rm1 = _pair(40, tokens=(520, 0, 0, 0))
    b0, b1 = _bytes_pool(pool0), _bytes_pool(pool1)
    t, rows = 300, _chunk_rows(300, 7)
    expect = rm0.rows(0, 128 + np.arange(t))
    bad = []
    try:
        own = kq.scatter_rows(b0, owner_ids_fn(rm0, 0, 128, t), rows)
        non = kq.scatter_rows(b1, nonowner_ids_fn(rm1, 0, 128, t), rows)
    except ValueError as e:  # the op model refuses a duplicate destination row outside page 0
        return [f"refused: {e}"]
    if set(changed_rows(b0, own).tolist()) != set(expect.tolist()):
        bad.append("owner: wrong set of rows changed")
    elif not (own[expect] == rows).all():
        bad.append("owner: rows misplaced")
    if (changed_rows(b1, non) >= PAGE).any():
        bad.append("non-owner: a row outside page 0 changed")
    return bad


def _good_owner(rm, u, p0, t):
    return kq.chunk_row_ids(rm, u, p0, t, owner=True)


def _good_non(rm, u, p0, t):
    return kq.chunk_row_ids(rm, u, p0, t, owner=False)


OP_MUTANTS = {
    "non_owner_uses_owner_ids": (_good_owner, _good_owner),
    "ids_shifted_by_one_row": (lambda rm, u, p0, t: _good_owner(rm, u, p0, t) + 1, _good_non),
    "owner_uses_the_static_slab_formula": (lambda rm, u, p0, t: u * CTX + p0 + np.arange(t), _good_non),
    "non_owner_writes_the_zero_page": (_good_owner, lambda rm, u, p0, t: ZERO * PAGE + np.arange(t) % PAGE),
    "non_owner_writes_a_draft_page": (_good_owner, lambda rm, u, p0, t: draft_page(0) * PAGE + np.arange(t) % PAGE),
    "ids_in_reverse_order": (lambda rm, u, p0, t: _good_owner(rm, u, p0, t)[::-1], _good_non),
}


def test_the_contract_scenario_has_no_violation():
    assert _violations(_good_owner, _good_non) == []


@pytest.mark.parametrize("name", sorted(OP_MUTANTS))
def test_every_op_level_mutant_is_caught(name):
    assert _violations(*OP_MUTANTS[name]) != []


def test_gather_mutants_are_caught():
    pool, rm = _pair(40, tokens=(300, 0, 0, 0))
    rows = _chunk_rows(300, 3)
    pool_b = kq.scatter_rows(_bytes_pool(pool), kq.chunk_row_ids(rm, 0, 0, 300, owner=True), rows)
    ids = kq.history_row_ids(rm, 0, 300, owner=True)
    assert (kq.gather_rows(pool_b, ids) == rows).all()
    assert not (kq.gather_rows(pool_b, ids[::-1]) == rows).all()  # reversed ids
    assert not (kq.gather_rows(pool_b, ids + 1) == rows).all()  # off by one row
    assert not (kq.gather_rows(pool_b, np.arange(300)) == rows).all()  # logical row numbers instead of physical ones
