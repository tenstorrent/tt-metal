# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""What the LLK 2.0 topk vec_ tests share (CONTRACT.md OP-SFPU-TOPK-*): stimuli, kernel runners and goldens.

Bitonic family (llk2_sfpu_topk_test.cpp; Qwen sampling.cpp): one Dest group [values 0, values 1, indices 0,
indices 1] of Float16_b values and UInt16 indices in a 16-bit Dest. Goldens are in Dest coordinates: tile t holds
datum (r, c); the topk network runs down each Dest column over the 64-long sequence j = t*32 + r (tile 0 rows, then
tile 1 rows). With TRANSPOSE (sampling's transpose_tile load) Dest column c is row c of the [32, 64] L1 input.

Order (TopkOrder::Descending, the tie order Qwen binds): a datum ranks above another if its value is larger in the
SFPU's sign-magnitude order (+-0 one class: the 16-bit copy canonicalises -0.0; NaN above +inf), and on equal
values if its index is lower (stable). "Best first" = descending rank; a bitonic run in the other direction is the
reverse ("worst first").

TopK-XL family (llk2_sfpu_topk_xl_test.cpp; Qwen topk_large_indices compute.cpp): raw 32-bit words (UInt32 in L1,
unpacked straight to a 32-bit Dest, packed raw), so every golden is bitwise.
"""

from __future__ import annotations

import enum

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from llk2_common import CPP_CONSTS, LLK2_TEST_IMPL, TILE_DIM, tilize, untilize
from llk2_paths import cpp_source, include_dirs

F = DataFormat
D = DestAccumulation
HEADERS = (
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
    "compute_api/vec.h",
)


class Stage(enum.Enum):
    LocalSort = 0
    Merge = 1
    Rebuild = 2
    Pipeline = 3
    Canonicalize = 4


# --------------------------------------------------------------------------------------------------------------
# bf16 bit helpers
# --------------------------------------------------------------------------------------------------------------


def bf16_bits(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF


def bits_to_bf16(b: torch.Tensor) -> torch.Tensor:
    return (
        (b.to(torch.int64) & 0xFFFF)
        .to(torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )


def sm_key(bits16: torch.Tensor) -> torch.Tensor:
    """Sign-magnitude order key of bf16 bit patterns; -0.0 and +0.0 are one class."""
    mag = bits16 & 0x7FFF
    neg = (bits16 & 0x8000) != 0
    return torch.where(neg, -mag, mag)


# --------------------------------------------------------------------------------------------------------------
# Bitonic stimuli: values [32 cols of Dest = rows, 64 sequence] and index = sequence position
# --------------------------------------------------------------------------------------------------------------

TOPK_EDGES = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    float("inf"),
    float("-inf"),
    3.3895313892515355e38,
    -3.3895313892515355e38,
    1.1754943508222875e-38,
    -1.1754943508222875e-38,
    1e-30,
    -1e-30,
    0.5,
    0.5,
    0.5,
    -0.0,
]


def topk_values(
    seed: int, ties: bool = True, edges: bool = True, nan: bool = False
) -> torch.Tensor:
    """[32, 64] bf16 values (row c = Dest column c, column j = sequence position j). ties: drawn from a small set
    so equal values are common (the stable tie order is checked); edges: boundary samples at the start of each row
    (rotated per row so they land in both tiles)."""
    gen = torch.Generator().manual_seed(seed)
    if ties:
        v = torch.randint(-6, 7, (32, 64), generator=gen).double() / 2
    else:  # distinct per row: a permutation of 64 distinct bf16-exact values
        v = (
            torch.stack([torch.randperm(64, generator=gen) for _ in range(32)]).double()
            * 1.5
            - 48
        )
    if edges:
        e = torch.tensor(
            TOPK_EDGES + ([float("nan")] if nan else []), dtype=torch.float64
        )
        for c in range(32):
            pos = (c * 5 + torch.arange(len(e))) % 64
            v[c, pos] = e
    return v.to(torch.bfloat16)


def rank_order(vals_bf16: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Permutation of a 1-D (values, indices) sequence, best first (value desc in sign-magnitude, index asc)."""
    key = sm_key(bf16_bits(vals_bf16)).tolist()
    ii = idx.tolist()
    return torch.tensor(
        sorted(range(len(ii)), key=lambda j: (-key[j], ii[j])), dtype=torch.int64
    )


def dest_to_l1(
    t0: torch.Tensor, t1: torch.Tensor, transposed_load: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two L1 tiles (row-major 32x32 each) that put Dest tiles t0, t1 (Dest-coordinate [r, c]) in Dest."""
    if transposed_load:
        return t0.t().contiguous(), t1.t().contiguous()
    return t0, t1


def seq_to_dest(seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[32 cols, 64 seq] -> Dest tiles (r, c): tile t holds seq[c, t*32 + r]."""
    return seq[:, :32].t().contiguous(), seq[:, 32:].t().contiguous()


def dest_to_seq(t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
    return torch.cat([t0.t(), t1.t()], dim=1).contiguous()


def run_topk_kernel(
    impl,
    stage: Stage,
    vals_l1: tuple,
    idx_l1: tuple,
    consts: dict,
    fmt=F.Float16_b,
    dest_acc=D.No,
):
    """vals_l1 / idx_l1: two row-major 32x32 tiles each (values as fmt; indices as uint16 integers, or as fmt when
    the stage runs one format). Returns (values Dest tiles t0, t1 as torch fmt, index tiles t2, t3 as int64), in
    Dest coordinates [r, c] (the pack writes Dest tiles in tile order)."""
    idx_uint16 = stage is not Stage.Canonicalize
    tdt = torch.bfloat16 if fmt == F.Float16_b else torch.float32

    parts = [tilize(t.to(torch.float64), TILE_DIM, TILE_DIM).to(tdt) for t in vals_l1]
    if idx_uint16:
        parts += [
            tilize(t.to(torch.float64), TILE_DIM, TILE_DIM)
            .to(torch.int64)
            .to(torch.int32)
            .to(torch.int16)
            .view(tdt)
            for t in idx_l1
        ]
    else:
        parts += [
            tilize(t.to(torch.float64), TILE_DIM, TILE_DIM).to(tdt) for t in idx_l1
        ]
    buf = torch.cat(parts)
    cfg = TestConfig(
        cpp_source("llk2_sfpu_topk_test.cpp"),
        InputOutputFormat(fmt, fmt),
        templates=[
            LLK2_TEST_IMPL(impl),
            CPP_CONSTS({"STAGE": stage.value, "IDX_UINT16": idx_uint16, **consts}),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            buf, fmt, buf, fmt, fmt, tile_count_A=4, tile_count_B=4, tile_count_res=4
        ),
        dest_acc=dest_acc,
        unpack_to_dest=(fmt == F.Float32 and dest_acc == D.Yes),
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = torch.tensor(cfg.run().result, dtype=tdt)
    tiles = [
        untilize(res[i * 1024 : (i + 1) * 1024].double(), TILE_DIM, TILE_DIM)
        for i in range(4)
    ]
    raw = [res[i * 1024 : (i + 1) * 1024] for i in range(4)]
    if idx_uint16:
        idx = [
            untilize(
                r.view(torch.int16).to(torch.int64).double(), TILE_DIM, TILE_DIM
            ).to(torch.int64)
            & 0xFFFF
            for r in raw[2:]
        ]
    else:
        idx = tiles[2:]
    vals = [untilize(r.to(torch.float64), TILE_DIM, TILE_DIM).to(tdt) for r in raw[:2]]
    return vals[0], vals[1], idx[0], idx[1]


def seq_index() -> torch.Tensor:
    return torch.arange(64, dtype=torch.int64).unsqueeze(0).expand(32, 64).contiguous()


# --------------------------------------------------------------------------------------------------------------
# Bitonic goldens (per Dest column, over the 64-long sequence)
# --------------------------------------------------------------------------------------------------------------


def golden_local_sort(seq_v: torch.Tensor, seq_i: torch.Tensor, k: int):
    """Runs of k: run m best first if m is even, worst first if odd (bitonic alternation, idir = Descending)."""
    out_v, out_i = seq_v.clone(), seq_i.clone()
    for c in range(32):
        for m in range(64 // k):
            sl = slice(m * k, (m + 1) * k)
            p = rank_order(seq_v[c, sl], seq_i[c, sl])
            if m % 2:
                p = p.flip(0)
            out_v[c, sl] = seq_v[c, sl][p]
            out_i[c, sl] = seq_i[c, sl][p]
    return out_v, out_i


def golden_merge(seq_v, seq_i):
    """Run A = sequence 0..31 (best first), run B = 32..63 (worst first): position r keeps the better of A[r], B[r]
    in run A and the other in run B (the bitonic half-cleaner over k = 32)."""
    out_v, out_i = seq_v.clone(), seq_i.clone()
    for c in range(32):
        for r in range(32):
            a, b = r, r + 32
            p = rank_order(seq_v[c, [a, b]], seq_i[c, [a, b]])
            if p[0] == 1:
                out_v[c, a], out_v[c, b] = seq_v[c, b], seq_v[c, a]
                out_i[c, a], out_i[c, b] = seq_i[c, b], seq_i[c, a]
    return out_v, out_i


def golden_rebuild(seq_v, seq_i, skip_second: bool):
    """Run A (0..31) sorted best first; without skip_second run B (32..63) sorted worst first too."""
    out_v, out_i = seq_v.clone(), seq_i.clone()
    for c in range(32):
        runs = [(slice(0, 32), False)] + (
            [] if skip_second else [(slice(32, 64), True)]
        )
        for sl, flip in runs:
            p = rank_order(seq_v[c, sl], seq_i[c, sl])
            if flip:
                p = p.flip(0)
            out_v[c, sl] = seq_v[c, sl][p]
            out_i[c, sl] = seq_i[c, sl][p]
    return out_v, out_i


def golden_topk32(seq_v, seq_i):
    """The Qwen iteration: sequence 0..31 holds the 32 best of the 64, best first."""
    out_v, out_i = seq_v.clone(), seq_i.clone()
    for c in range(32):
        p = rank_order(seq_v[c], seq_i[c])[:32]
        out_v[c, :32] = seq_v[c][p]
        out_i[c, :32] = seq_i[c][p]
    return out_v, out_i


def value_codes(v_bf16: torch.Tensor) -> torch.Tensor:
    """Values as exact integers for the exact rule: the sign-magnitude key (+-0 equal; NaN a distinct code)."""
    return sm_key(bf16_bits(v_bf16)).double()


# --------------------------------------------------------------------------------------------------------------
# TopK-XL (raw 32-bit words)
# --------------------------------------------------------------------------------------------------------------

XL_TILES = {512: 1, 1024: 1, 2048: 2}


def xl_rows(k: int) -> int:
    """Rows of each Dest tile the K-sequence covers: K = 512 is the top half (faces 0, 1)."""
    return 16 if k == 512 else 32


def run_xl_kernel(
    impl, words_tiles: list[torch.Tensor], consts: dict, blocks: int = 1
) -> list[torch.Tensor]:
    """words_tiles: 4 * blocks row-major [32, 32] int64 tiles (UInt32 words); block b is Dest tiles 0..3 of its
    acquire. Returns the packed tiles (row-major int64), same count."""
    from helpers.llk_params import format_dict
    from llk2_common import result_tensor

    assert len(words_tiles) == 4 * blocks
    flat = torch.cat([tilize(t.double(), TILE_DIM, TILE_DIM) for t in words_tiles]).to(
        torch.int64
    )
    dev = flat.to(format_dict[F.UInt32])
    n = len(words_tiles)
    cfg = TestConfig(
        cpp_source("llk2_sfpu_topk_xl_test.cpp"),
        InputOutputFormat(F.UInt32, F.UInt32),
        templates=[LLK2_TEST_IMPL(impl), CPP_CONSTS({**consts, "BLOCKS": blocks})],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            dev,
            F.UInt32,
            dev,
            F.UInt32,
            F.UInt32,
            tile_count_A=n,
            tile_count_B=n,
            tile_count_res=n,
        ),
        dest_acc=D.Yes,
        unpack_to_dest=True,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = result_tensor(cfg.run().result, F.UInt32).to(torch.int64)
    return [
        untilize(res[i * 1024 : (i + 1) * 1024].double(), TILE_DIM, TILE_DIM).to(
            torch.int64
        )
        for i in range(n)
    ]


def xl_words(tiles: list[torch.Tensor]) -> torch.Tensor:
    """Tiles of words as one exact float64 vector (UInt32 exact rule)."""
    return torch.cat([t.flatten() for t in tiles]).double()


def xl_seq_tiles(k: int) -> int:
    return XL_TILES[k]


def xl_garbage(seed: int) -> torch.Tensor:
    """A [32, 32] tile of arbitrary 32-bit words (what a region the op must not touch, or must overwrite, holds)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 1 << 32, (32, 32), generator=gen, dtype=torch.int64)


def xl_covered(k: int) -> torch.Tensor:
    """[32, 32] bool: the rows of a sequence tile the K-sequence covers."""
    return (torch.arange(32).unsqueeze(1) < xl_rows(k)).expand(32, 32)


def xl_random_keys(seed: int, neginf_frac: float = 0.0) -> torch.Tensor:
    """[32, 32] fused-key words: a bf16 value in bits 31:16 (edge samples included), low half 0 (as topk_xl_copy
    leaves them)."""
    gen = torch.Generator().manual_seed(seed)
    v = (torch.rand((32, 32), generator=gen, dtype=torch.float64) * 200 - 100).to(
        torch.bfloat16
    )
    e = torch.tensor(
        [
            0.0,
            -0.0,
            float("inf"),
            float("-inf"),
            1.0,
            -1.0,
            3.3895313892515355e38,
            1e-30,
        ],
        dtype=torch.bfloat16,
    )
    v.view(-1)[: len(e)] = e
    if neginf_frac:
        m = torch.rand((32, 32), generator=gen) < neginf_frac
        v[m] = float("-inf")
    return bf16_bits(v) << 16


def xl_stamp(k: int, tile: int, core_id: int) -> torch.Tensor:
    """Column-major index stamp topk_xl_add_lsb_indices ORs into the low half (ckernel_sfpu_topk_xl.h:3020-3027):
    (core_id << 11) | (col * 64 + tile * 32 + row), rows the K-sequence covers only (else 0).
    """
    r = torch.arange(32).unsqueeze(1)
    c = torch.arange(32).unsqueeze(0)
    s = (core_id << 11) | (c * 64 + tile * 32 + r)
    return torch.where(r < xl_rows(k), s, torch.zeros_like(s))


def xl_decode(raw16: torch.Tensor, k: int) -> torch.Tensor:
    """The stamp's tile coordinate -> the datum's position in the L1 tile (ckernel_sfpu_topk_xl.h:3373-3420):
    col_low4 | row_low4 << 4 | col_hi << 8 | row_hi << 9 | (K = 2048: tile << 10)."""
    col_lo = (raw16 >> 6) & 0xF
    row_lo = raw16 & 0xF
    col_hi = (raw16 >> 10) & 1
    row_hi = (raw16 >> 4) & 1
    out = col_lo | (row_lo << 4) | (col_hi << 8) | (row_hi << 9)
    if k == 2048:
        out = out | (((raw16 >> 5) & 1) << 10)
    return out


NEG_INF_WORD = 0xFF800000
INVALID_INDEX = 0xFFFFFFFF
