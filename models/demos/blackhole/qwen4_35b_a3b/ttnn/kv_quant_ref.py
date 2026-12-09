# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Byte contract and host models of the raw fp8_e4m3 KV pool (P2 "F1" of LONG_CONTEXT_PLAN.md; spec: b5-model ``p2/P2_F1_CPU_SPEC.md``).  numpy only, no ttnn, no device.

This is the ORACLE a future device writer (``kv_quant.h``) and the two new row ops (``kv_quant_rows``, ``kv_gather_rows``) must reproduce byte for byte; nothing here runs in the decode / prefill path.

* ``quant_codes``      bf16 bit pattern -> e4m3 byte, integer ops only (what a RISC-V writer computes): round to nearest EVEN on 3 mantissa bits, no scale; |x| < 2^-6 (fp8 exponent field <= 0, decided BEFORE
                       rounding) -> the signed zero; |x| >= 464 and +-inf -> +-0x7E (448); NaN -> 0x7F.  Equals tt-metal's host ``float32 -> FP8_E4M3`` converter and b9's ``fp8_e4m3_codes`` (the numerics KV-E1 measured)
                       on all 65,536 bf16 patterns.  ``torch`` / ``ml_dtypes`` ``float8_e4m3fn`` agree only on [2^-6, 464): never use them as a device oracle.  Keyword values other than the defaults are
                       MUTANTS (``QUANT_MUTANTS``) for the tests; production callers pass none.
* row layouts          plain row ``[V 256 | K 256]`` = 512 B; K-split row ``[V 256 | ones 32 (0x38) | K 256 | pad 32 (0x00)]`` = 576 B (the 544 B row is not 64 B aligned: sparse_sdpa refuses it).
* byte model           bytes per user-token-layer (row at its 64 B stride + ``IDX_BYTES``), pool capacity per DP pair, page and request bytes.
* pool op models       ``scatter_rows`` / ``gather_rows`` (the semantics of the two new ops) and the row ids they take: ``chunk_row_ids`` / ``history_row_ids``.  Per-DEVICE ids: the SPMD program runs the owner
                       pair's chunk on all four chips, so a non-owner device WRITES rows of the scratch page (page 0, "rows are never read as KV") and READS rows of the zero page (page 1, all zero bytes) instead of the owner's rows.
"""

from __future__ import annotations

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH, ZERO

NAN_CODE, MAX_CODE, ONES_CODE = 0x7F, 0x7E, 0x38  # 0x38 = e4m3 1.0 (E = 7, M = 0)
V_COLS, K_COLS, ONES_COLS, PAD_COLS = 256, 256, 32, 32
PLAIN_COLS = V_COLS + K_COLS  # 512
KSPLIT_COLS = V_COLS + ONES_COLS + K_COLS + PAD_COLS  # 576
ALIGN = 64  # DRAM read alignment: sparse_sdpa validates (row elements * element size) % 64 == 0
IDX_BYTES = 64  # the index tensor's bytes per token slot (a separate bf16 TILE tensor; spec s1 counts 64 B)
LAYERS = 11  # 10 QSA layers + the MTP draft layer
POOL_BYTES = 17.5e9  # per chip, the planned KV pool (LONG_CONTEXT_PLAN s2)
NORMAL_LO, NORMAL_HI = 2.0**-6, 464.0  # the range where host float8 libraries agree with the contract

BITS = np.arange(1 << 16, dtype=np.uint16)  # every bf16 bit pattern
F32 = (BITS.astype(np.uint32) << 16).view(np.float32)  # ... and its exact float32 value (bf16 -> f32 is exact)

QUANT_MUTANTS = {
    "truncate_instead_of_rne": dict(rnd="trunc"),
    "ties_away": dict(rnd="half_up"),
    "ties_toward_zero": dict(rnd="half_down"),
    "even_rule_without_sticky": dict(rnd="no_sticky"),
    "carry_with_or": dict(carry="or"),
    "carry_without_exponent": dict(carry="no_exp"),
    "no_saturation": dict(saturate=False),
    "saturate_to_nan_code": dict(saturate="nan"),
    "flush_threshold_2^-7": dict(flush_fe=-1),
    "flush_threshold_2^-5": dict(flush_fe=1),
    "flush_after_rounding": dict(flush_after=True),
    "nan_keeps_sign": dict(nan="keep_sign"),
    "nan_as_max": dict(nan="max"),
    "inf_as_nan_code": dict(inf="nan"),
    "zero_loses_sign": dict(zero_sign=False),
}


def quant_codes(
    b, rnd="rne", saturate=True, flush_fe=0, flush_after=False, carry="add", nan="pos", inf="sat", zero_sign=True
):
    """bf16 bit patterns (uint16 array) -> e4m3 bytes (uint8).  Defaults = the contract; any other keyword value is a mutant."""
    b = np.asarray(b).astype(np.int64)
    s = (b >> 8) & 0x80
    e = (b >> 7) & 255
    m = b & 127
    fe = e - 120  # bf16 exponent (bias 127) -> e4m3 exponent field (bias 7)
    t, half, low = m >> 4, (m >> 3) & 1, m & 7
    if rnd == "rne":
        up = half & ((low != 0) | (t & 1))
    elif rnd == "trunc":
        up = np.zeros_like(t)
    elif rnd == "half_up":  # ties away from zero
        up = half
    elif rnd == "half_down":  # ties toward zero
        up = half & (low != 0)
    elif rnd == "no_sticky":  # even rule applied without looking at the low bits
        up = half & (t & 1)
    else:
        raise ValueError(rnd)
    t2 = t + up
    carried = t2 == 8
    if carry == "add":
        fe2 = fe + carried
        t2 = np.where(carried, 0, t2)
    elif carry == "or":  # the classic bug: (fe << 3) | 8 does not add when bit 3 of the field is set
        fe2 = fe
    elif carry == "no_exp":  # mantissa wraps, exponent not incremented
        fe2 = fe
        t2 = np.where(carried, 0, t2)
    else:
        raise ValueError(carry)
    code = (fe2 << 3) | t2
    over = (fe2 > 15) | ((fe2 == 15) & (t2 == 7))
    if saturate is True:
        code = np.where(over, MAX_CODE, code)
    elif saturate == "nan":
        code = np.where(over, NAN_CODE, code)
    # saturate False: the over-range code is left to spill into the sign bit
    code = np.where((fe2 <= flush_fe) if flush_after else (fe <= flush_fe), 0, code)
    nanp, infp = (e == 255) & (m != 0), (e == 255) & (m == 0)
    if inf == "sat":
        code = np.where(infp, MAX_CODE, code)
    elif inf == "nan":
        code = np.where(infp, NAN_CODE, code)
    code = s | code if zero_sign else np.where(code == 0, 0, s | code)
    nan_byte = {"pos": NAN_CODE, "keep_sign": None, "max": MAX_CODE}[nan]
    code = np.where(nanp, (s | NAN_CODE) if nan_byte is None else nan_byte, code)
    return (code & 0xFF).astype(np.uint8)


def dequant_codes(c):
    """e4m3 bytes -> float32 (the reader's view: E = 0 is the signed zero, 0x7F / 0xFF are NaN; the writer never emits E = 0 with M != 0)."""
    c = np.asarray(c).astype(np.int64)
    sgn = np.where(c & 0x80, -1.0, 1.0)
    e, m = (c >> 3) & 15, c & 7
    v = np.where(e == 0, sgn * 0.0, sgn * (1.0 + m / 8.0) * np.exp2(e - 7.0))
    return np.where((e == 15) & (m == 7), np.nan, v).astype(np.float32)


def dequant_device_view(c):
    """e4m3 bytes -> float32 as the DEVICE reads them (S4S6 silicon, 2026-12-09: ``typecast(FP8 -> bf16)`` of 0x7F is +512.0 and of 0xFF is -512.0, not NaN; every one of the 240 valid codes decodes as ``dequant_codes``).
    The L4 op reference decodes with this view: a stray 0x7F (a quantizer that does not saturate, or a NaN input: the contract maps NaN to 0x7F) is a silent +512 in the attention on the device, never a NaN.
    """
    c = np.asarray(c).astype(np.int64)
    v = dequant_codes(c)
    return np.where(c == 0x7F, 512.0, np.where(c == 0xFF, -512.0, v)).astype(np.float32)


def f32_to_bf16_bits(x):
    """float32 -> bf16 bit pattern, round to nearest even (the identity on values that are exactly bf16)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


# ----------------------------------------------------------------------------------------------------------------------- layouts and bytes
def row_plain(v_codes, k_codes):
    """[V 256 | K 256] e4m3 = 512 B."""
    return np.concatenate([v_codes, k_codes]).astype(np.uint8)


def row_ksplit(v_codes, k_codes):
    """[V 256 | ones 32 (0x38) | K 256 | pad 32 (0x00)] = 576 B (the bf16 row is 544 wide; 544 e4m3 bytes are not 64 B aligned)."""
    ones, pad = np.full(ONES_COLS, ONES_CODE, np.uint8), np.zeros(PAD_COLS, np.uint8)
    return np.concatenate([v_codes, ones, k_codes, pad]).astype(np.uint8)


def quant_row(v_bits, k_bits, ksplit):
    """bf16 bits of one token's V (256) and K (256) -> its pool row (what the decode writer and the prefill quantizer both store)."""
    v, k = quant_codes(v_bits), quant_codes(k_bits)
    return (row_ksplit if ksplit else row_plain)(v, k)


def row_cols(ksplit):
    return KSPLIT_COLS if ksplit else PLAIN_COLS


def bytes_per_user_token_layer(ksplit):
    """Row at its 64 B DRAM stride + the index key bytes."""
    return -(-row_cols(ksplit) // ALIGN) * ALIGN + IDX_BYTES


def bytes_per_user_token(ksplit, layers=LAYERS):
    return bytes_per_user_token_layer(ksplit) * layers


def tokens_per_pair(ksplit, layers=LAYERS, pool=POOL_BYTES):
    return pool / bytes_per_user_token(ksplit, layers)


def request_bytes(n_tokens, ksplit, layers=LAYERS):
    return n_tokens * bytes_per_user_token(ksplit, layers)


def page_bytes(ksplit):
    """(row bytes, index bytes) of one 128-row page of one layer."""
    return PAGE * (row_cols(ksplit)), PAGE * IDX_BYTES


# ----------------------------------------------------------------------------------------------------------------------- pool op models
def chunk_row_ids(rm, user, p0, t, owner):
    """Row ids of ``kv_quant_rows`` for chunk rows [p0, p0 + t) of pair-local ``user`` on ONE device.  Owner pair: the physical rows of the page table (``rm`` = ``kv_rows.PagedRows``, strict); non-owner
    pair: rows of the scratch page (repeats allowed; the page is never read as KV), so the one SPMD program writes nothing a request owns on those chips.
    """
    if owner:
        return np.asarray(rm.rows(user, p0 + np.arange(t)), dtype=np.int64)
    return SCRATCH * PAGE + np.arange(t, dtype=np.int64) % PAGE


def history_row_ids(rm, user, lk, owner):
    """Row ids of ``kv_gather_rows`` for the first ``lk`` rows of ``user`` on one device (owner: ``read_rows``, unmapped positions read the zero row; non-owner: rows of the ZERO page, page 1).
    P2 M3 (spec v2 s1) supersedes the M1 rule "non-owner reads scratch rows, the result is dropped": the non-owner attention output is neutralised by a multiply, NaN x 0 = NaN, and the scratch page is written by parked
    lanes, so a non-owner device must read FINITE, all-zero rows; the zero page is never written by anything."""
    if owner:
        return np.asarray(rm.read_rows(user, np.arange(lk)), dtype=np.int64)
    return ZERO * PAGE + np.arange(lk, dtype=np.int64) % PAGE


def scatter_rows(pool, ids, rows):
    """``kv_quant_rows`` (model; rows are already bytes here): ``pool[ids[i]] = rows[i]``.  Returns a copy.  A duplicate id that is NOT a scratch-page row is a host bug."""
    ids = np.asarray(ids, dtype=np.int64)
    uniq, count = np.unique(ids, return_counts=True)
    if (uniq[count > 1] // PAGE != SCRATCH).any():
        raise ValueError("duplicate destination row outside the scratch page")
    out = pool.copy()
    out[ids] = rows
    return out


def gather_rows(pool, ids):
    """``kv_gather_rows`` (model): out[i] = pool[ids[i]], a byte copy (fp8 -> fp8)."""
    return pool[np.asarray(ids, dtype=np.int64)]
