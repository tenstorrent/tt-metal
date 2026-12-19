# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Ports of decode's P/D layout helpers (agentic-models #514 @ 312fa9ba, mistral_5_flash_preview/reload/model/
migration.py and ops/gdp_mixer/state_layout.py), so the contract tests check our records against decode's own
geometry and not against a layout this package invented. Pure numpy, no ttnn, no torch.

Facts (migration.py's docstring):
  K / V    a 1088 B page is one bfloat8_b (32, 32) tile of FOUR token rows, one 16x16 face per token (face f = token f,
           its 256 values row-major as 16x16): 64 exponent bytes (face f's 16 exponents at byte 16 f, one per 16
           values) then 1024 mantissa bytes (face f's 256 at 64 + 256 f). Config k_b<j> / v_b<j>'s record at position
           32 c is the page of tokens 32 c + 4 j .. 32 c + 4 j + 3.
  gdp_s    record g (version 0) / 40 + g (version 1) at position g * 352 (+ 14080): S[g] [64 value, 128 key] bf16 as 8
           (32, 32) tiles row-major (value tile, key tile), each tile in face order (state_layout.tilize_head).
  gdp_conv record c = g * 11 + x (version 0) / 440 + c (version 1) at position c * 32 (+ 14080): the conv state's 64
           channels conv_record_channels(position), [3, 64] bf16 row-major, oldest first.
Both versions hold the same bytes.
"""

from __future__ import annotations

import math

import numpy as np

RECORD_TOKENS = 32
KV_DIM = 256
KV_PAGE_BYTES = 1088
TOKENS_PER_PAGE = 4
KV_PHASES = RECORD_TOKENS // TOKENS_PER_PAGE  # 8

GDP_HEADS = 40
GDP_KEY_DIM, GDP_VALUE_DIM = 128, 64
S_RECORD_BYTES = 8 * 32 * 32 * 2  # 16384
CONV_CHANNELS = 28160
CONV_CORE_COLS = 11
CONV_ROW_ELEMS = 64
CONV_POSITIONS = 3
CONV_RECORD_BYTES = CONV_POSITIONS * CONV_ROW_ELEMS * 2  # 384
VERSIONS = 2
POSITION_QUANTUM = 32
S_RECORDS = GDP_HEADS
CONV_RECORDS = GDP_HEADS * CONV_CORE_COLS  # 440
GDP_WINDOW = math.lcm(S_RECORDS, CONV_RECORDS) * POSITION_QUANTUM  # 14080
S_STRIDE = GDP_WINDOW // S_RECORDS  # 352
CONV_STRIDE = GDP_WINDOW // CONV_RECORDS  # 32
GDP_EXTENT = VERSIONS * GDP_WINDOW  # 28160


# ---------------------------------------------------------------- bf16 helpers
def bf16_bits(x) -> np.ndarray:
    """float array -> uint16 bf16 bits, round to nearest even."""
    u = np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    r = np.where(nan, (u >> 16) | 0x40, r)
    return r.astype(np.uint16)


def bf16_values(bits) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_round(x) -> np.ndarray:
    return bf16_values(bf16_bits(x))


# ---------------------------------------------------------------- K / V pages
def kv_record_tokens(position: int, phase: int) -> tuple:
    """The 4 positions config k_b<phase> / v_b<phase>'s record at ``position`` holds, in face order."""
    assert position % RECORD_TOKENS == 0 and 0 <= phase < KV_PHASES
    first = int(position) + TOKENS_PER_PAGE * int(phase)
    return tuple(range(first, first + TOKENS_PER_PAGE))


def kv_page_from_tokens(rows) -> bytes:
    """[4, 256] values -> one 1088 B bfloat8_b page: token f is face f; per face row of 16 values one shared exponent
    (the largest bf16 exponent), mantissa = sign | 7-bit magnitude with value = +-(mag / 64) * 2^(exp - 127)
    (the decode math of kv_dump_compare.decode_chunk), rounded to nearest."""
    x = bf16_values(bf16_bits(np.asarray(rows, dtype=np.float32).reshape(TOKENS_PER_PAGE, KV_DIM)))
    x = x.reshape(TOKENS_PER_PAGE, 16, 16)  # token, face row, column
    mant, expo = np.frexp(np.abs(x))  # |x| = mant * 2^expo, mant in [0.5, 1)
    biased = np.where(x == 0, 0, expo + 126)  # IEEE biased exponent
    shared = biased.max(axis=2)  # [4, 16]
    scale = np.ldexp(1.0, (shared[..., None] - 127).astype(np.int32))
    mag = np.floor(np.abs(x) / scale * 64.0 + 0.5)
    mag = np.clip(mag, 0, 127).astype(np.uint8)
    sign = ((x < 0) & (mag != 0)).astype(np.uint8) << 7
    page = np.concatenate([shared.astype(np.uint8).reshape(-1), (mag | sign).reshape(-1)])
    assert page.size == KV_PAGE_BYTES
    return page.tobytes()


def kv_page_tokens(page: bytes) -> np.ndarray:
    """One 1088 B page -> [4, 256] float32 (token f = face f, row-major)."""
    if len(page) != KV_PAGE_BYTES:
        raise ValueError(f"a K/V page is {KV_PAGE_BYTES} bytes, got {len(page)}")
    b = np.frombuffer(bytes(page), dtype=np.uint8)
    exps = b[:64].astype(np.int32).reshape(4, 16, 1)
    man = b[64:].reshape(4, 16, 16)
    val = np.ldexp((man & 127).astype(np.float32), exps - 133)
    val = np.where(man & 128, -val, val)
    return val.reshape(TOKENS_PER_PAGE, KV_DIM).astype(np.float32)


def kv_records_from_rows(rows, phase: int) -> list:
    """[n, 256] K (or V) rows (n a multiple of 32) -> the pages of config ``phase``, record c = tokens 32 c + 4 phase .."""
    rows = np.asarray(rows, dtype=np.float32)
    assert rows.shape[0] % RECORD_TOKENS == 0
    return [
        kv_page_from_tokens(rows[32 * c + 4 * phase : 32 * c + 4 * phase + 4]) for c in range(rows.shape[0] // 32)
    ]


def rows_from_kv_records(read, n_records: int, phases=range(KV_PHASES)) -> np.ndarray:
    """read(phase, record c) -> page bytes; -> [32 n_records, 256] float32 with token 32 c + 4 j + t from phase j."""
    out = np.zeros((RECORD_TOKENS * n_records, KV_DIM), dtype=np.float32)
    for c in range(n_records):
        for j in phases:
            first = 32 * c + 4 * j
            out[first : first + 4] = kv_page_tokens(read(j, c))
    return out


def kv_device_view(rows32) -> np.ndarray:
    """The logical [32, 256] tensor X' of the device recipe for one 32-token block ``rows32`` [32, 256]:
    X'[r, 32 j + 16 cb + c] = K[4 j + 2 (r // 16) + cb][(r % 16) * 16 + c]. Stored TILE / bfloat8_b, tile column j of
    X' is page j (tokens 4 j .. 4 j + 3)."""
    k = np.asarray(rows32).reshape(32, 256)
    out = np.empty((32, 256), dtype=k.dtype)
    for r in range(32):
        for j in range(8):
            for cb in range(2):
                out[r, 32 * j + 16 * cb : 32 * j + 16 * cb + 16] = k[4 * j + 2 * (r // 16) + cb][
                    (r % 16) * 16 : (r % 16) * 16 + 16
                ]
    return out


# ---------------------------------------------------------------- GDP S
def tilize_head(s) -> bytes:
    """S [64 value, 128 key] -> 16384 B: 8 (32, 32) tiles row-major (value tile i, key tile jk), each tile in face
    order (f0 rows 0-15 / cols 0-15, f1 rows 0-15 / cols 16-31, f2, f3), bf16."""
    a = bf16_bits(np.asarray(s, dtype=np.float32).reshape(GDP_VALUE_DIM, GDP_KEY_DIM))
    t = a.reshape(2, 32, 4, 32).transpose(0, 2, 1, 3)  # [i, jk, 32, 32]
    t = t.reshape(2, 4, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5)  # [i, jk, fr, fc, 16, 16]
    return np.ascontiguousarray(t).astype("<u2").tobytes()


def untilize_head(raw: bytes) -> np.ndarray:
    """Inverse of tilize_head: 16384 B -> [64, 128] float32 (bf16 values)."""
    if len(raw) != S_RECORD_BYTES:
        raise ValueError(f"an S record is {S_RECORD_BYTES} bytes, got {len(raw)}")
    a = np.frombuffer(bytes(raw), dtype="<u2").reshape(2, 4, 2, 2, 16, 16)
    a = a.transpose(0, 1, 2, 4, 3, 5).reshape(2, 4, 32, 32).transpose(0, 2, 1, 3).reshape(64, 128)
    return bf16_values(a)


def gdp_s_position(*, version: int, global_head: int) -> int:
    if not 0 <= int(version) < VERSIONS or not 0 <= int(global_head) < GDP_HEADS:
        raise ValueError(f"version {version} / head {global_head} outside {VERSIONS} / {GDP_HEADS}")
    return int(version) * GDP_WINDOW + int(global_head) * S_STRIDE


def gdp_s_record_bytes(s) -> bytes:
    return tilize_head(s)


def gdp_s_records(s_all) -> dict:
    """S [40, 64, 128] -> {(version, head): 16384 B}; both versions identical."""
    return {(v, g): tilize_head(s_all[g]) for v in range(VERSIONS) for g in range(GDP_HEADS)}


# ---------------------------------------------------------------- GDP conv
def gdp_conv_record(position: int) -> tuple:
    """(version, global head, conv core column x) of the gdp_conv record at ``position``."""
    if int(position) % CONV_STRIDE or not 0 <= int(position) < GDP_EXTENT:
        raise ValueError(f"gdp_conv position {position}")
    version, rest = divmod(int(position), GDP_WINDOW)
    head, x = divmod(rest // CONV_STRIDE, CONV_CORE_COLS)
    return version, head, x


def gdp_conv_position(*, version: int, global_head: int, x: int) -> int:
    if not 0 <= int(version) < VERSIONS or not 0 <= int(global_head) < GDP_HEADS or not 0 <= int(x) < CONV_CORE_COLS:
        raise ValueError(f"version {version} / head {global_head} / x {x}")
    return int(version) * GDP_WINDOW + (int(global_head) * CONV_CORE_COLS + int(x)) * CONV_STRIDE


def conv_record_channels(position: int) -> list:
    """The 64 channels (indices into the conv state's 28160 = q 5120 | k 15360 | v 7680) of the gdp_conv record at
    ``position`` in its column order (x 0-1 q halves, 2-7 the 3 Householder k's halves, 8-10 the 3 v's)."""
    _, head, x = gdp_conv_record(position)
    q, k = 5120, 15360
    if x < 2:
        base = head * GDP_KEY_DIM + CONV_ROW_ELEMS * x
    elif x < 8:
        j, half = divmod(x - 2, 2)
        base = q + head * 3 * GDP_KEY_DIM + j * GDP_KEY_DIM + CONV_ROW_ELEMS * half
    else:
        base = q + k + head * 3 * GDP_VALUE_DIM + (x - 8) * GDP_VALUE_DIM
    return list(range(base, base + CONV_ROW_ELEMS))


def conv_record_bytes(conv_state, record: int) -> bytes:
    """conv_state [28160, 3] (channel, time oldest first) -> record ``record`` (= g * 11 + x): [3, 64] bf16 row-major."""
    ch = conv_record_channels(record * CONV_STRIDE)
    v = np.asarray(conv_state, dtype=np.float32)[ch].T  # [3, 64]
    return np.ascontiguousarray(bf16_bits(v)).astype("<u2").tobytes()


def conv_records(conv_state) -> dict:
    """conv_state [28160, 3] -> {(version, record): 384 B}; both versions identical."""
    return {(v, c): conv_record_bytes(conv_state, c) for v in range(VERSIONS) for c in range(CONV_RECORDS)}


def conv_state_from_records(read) -> np.ndarray:
    """read(record c) -> 384 B; -> conv_state [28160, 3] float32 (bf16 values), every channel from its one record."""
    out = np.full((CONV_CHANNELS, CONV_POSITIONS), np.nan, dtype=np.float32)
    for c in range(CONV_RECORDS):
        raw = read(c)
        if len(raw) != CONV_RECORD_BYTES:
            raise ValueError(f"a conv record is {CONV_RECORD_BYTES} bytes, got {len(raw)}")
        v = bf16_values(np.frombuffer(bytes(raw), dtype="<u2")).reshape(CONV_POSITIONS, CONV_ROW_ELEMS)
        out[conv_record_channels(c * CONV_STRIDE)] = v.T
    assert not np.isnan(out).any()
    return out


def state_from_records(read_s, read_conv) -> tuple:
    """read_s(head) -> 16384 B, read_conv(record) -> 384 B (version 0 records) -> (S [40, 64, 128], conv [28160, 3])."""
    s = np.stack([untilize_head(read_s(g)) for g in range(GDP_HEADS)])
    return s, conv_state_from_records(read_conv)
