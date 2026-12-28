# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import blackhole_only
from helpers.compressed_utils import (
    DEEPSEEK_T420,
    FMT_CODE,
    assign_clustered,
    assign_interleaved,
    assign_random,
    encode_tile_meta,
    generate_exact_assignment,
    run_compressed,
)
from helpers.llk_params import CustomMmDestLayout, DestAccumulation, DestSync
from helpers.param_config import max_dest_tiles, parametrize
from helpers.test_variant_parameters import CUSTOM_MM_CALLS
from helpers.tile_constants import DEFAULT_TILE_C_DIM, DEFAULT_TILE_R_DIM


def promote_assignment(assignment, ct):
    # Promote one tile to bfp2 if all tiles are bfp0
    if sum(assignment) == 0:
        assignment[0] = FMT_CODE["bfp2"]
    return assignment


def pack_b(tiles):
    # Just pack contiguously independent of the format, no aux data
    return b"".join(full for _, full in tiles), None


def encode_meta(assignment, ct, kt, aux):
    # run_compressed's make_meta hook; the packing itself is shared with the compressed_custom_mm
    # advance test. kt and aux are unused here -- the tile kernel's meta is a flat per-tile stream.
    return encode_tile_meta(assignment, ct)


COMPRESSION_GRANULARITY = DEFAULT_TILE_C_DIM
# Rows of one in0 tile: the short tiles, and a full [32, 32] one.
SUPPORTED_M = {1, 2, 4, 8, 32}
# Most k-tiles of [32, 32] in0 tiles, COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM of the unpack LLK
FULL_IN0_MAX_KT_DIM = 128
# The tile kernel handles all four BFP precisions.
SUPPORTED_FORMATS = {FMT_CODE[f] for f in ("bfp0", "bfp2", "bfp4", "bfp8")}


def run_tile_compressed(
    M,
    K,
    N,
    assignment,
    pcc_threshold=None,
    dest_layout=CustomMmDestLayout.Dense,
    dest_sync=DestSync.Half,
    compression_case=None,
    rt_dim=1,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    # The kernel has a [32, 32] in0 tile in the Default layout only; in another layout the test kernel would run the
    # short-tile path on it.
    assert M != DEFAULT_TILE_R_DIM or (
        dest_layout == CustomMmDestLayout.Default
        and K // DEFAULT_TILE_R_DIM <= FULL_IN0_MAX_KT_DIM
    ), "a [32, 32] in0 tile needs the Default layout and at most FULL_IN0_MAX_KT_DIM k-tiles"
    run_compressed(
        M,
        K,
        N,
        assignment,
        "sources/matmul_custom_compressed_test.cpp",
        COMPRESSION_GRANULARITY,
        SUPPORTED_M,
        SUPPORTED_FORMATS,
        promote_assignment,
        pack_b,
        encode_meta,
        pcc_threshold=pcc_threshold,
        dest_layout=dest_layout,
        dest_sync=dest_sync,
        compression_case=compression_case,
        rt_dim=rt_dim,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


BASE_SHAPES = [
    (1, 64, 32),  #   2x1
    (1, 64, 64),  #   2x2
    (1, 256, 32),  #   8x1
    (1, 256, 128),  #   8x4
    (1, 512, 256),  #  16x8
    (1, 7168, 32),  # 224x1
    (1, 7168, 64),  # 224x2
    # (1, 7168, 256), # 224x8 OOM
]

DEEPSEEK_SHAPES = [
    (1, 256, 64),  #  8x2
    (1, 896, 32),  # 28x1
    (1, 256, 224),  #  8x7
    (1, 1792, 32),  # 56x1
]

EXT_SHAPES = [
    # (1,  128, 512), #   4x16
    (1, 512, 128),  #  16x 4
    (1, 1536, 128),  #  48x 4
    (1, 2048, 32),  #  64x 1
    (1, 3584, 32),  # 112x 1
    # (1, 7168, 160), # 224x 5
    # (1, 8192, 64),  # 256x 2: kt_dim 256 exceeds the unpacker's kt_dim <= 254 cap (tt-metal#66522)
    # (8,  256, 512), #   8x16
    # (8,  512, 512), #  16x16
    (8, 576, 256),  #  18x 8
    # (8,  576, 512), #  18x16
]

# The format lists below are kept identical to test_matmul_face_compressed's, so the two kernels can be
# compared on the same compression. That makes them the intersection of what both support, which excludes
# bfp8 even though this kernel handles it (SUPPORTED_FORMATS above) -- so bfp8 goes unexercised by this
# suite. Adding tile-only bfp8 coverage is left out of this change rather than dropped.
SINGLE_FORMATS = [
    # ("bfp8",), excluded for the parity reason above, not because this kernel lacks it
    ("bfp4",),
    ("bfp2",),
]

BASE_MULTI_FORMATS = [
    ("bfp4", "bfp2"),
    ("bfp4", "bfp0"),
    ("bfp2", "bfp0"),
    ("bfp4", "bfp2", "bfp0"),
]

EXT_MULTI_FORMATS = [
    ("bfp8", "bfp4"),
    ("bfp8", "bfp2"),
    ("bfp8", "bfp0"),
    ("bfp8", "bfp4", "bfp2"),
    ("bfp8", "bfp4", "bfp0"),
    ("bfp8", "bfp2", "bfp0"),
    ("bfp8", "bfp4", "bfp2", "bfp0"),
]

SHAPES = BASE_SHAPES + DEEPSEEK_SHAPES + EXT_SHAPES
MULTI_FORMATS = BASE_MULTI_FORMATS  # EXT_MULTI_FORMATS is not supported in face version


@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=SINGLE_FORMATS,
)
def test_matmul_custom_compressed_single(shape, formats):
    M, K, N = shape
    assignment = assign_clustered(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(M, K, N, assignment)


@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=MULTI_FORMATS,
)
def test_matmul_custom_compressed_random(shape, formats):
    M, K, N = shape
    assignment = assign_random(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(M, K, N, assignment)


@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=MULTI_FORMATS,
)
def test_matmul_custom_compressed_clustered(shape, formats):
    M, K, N = shape
    assignment = assign_clustered(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(M, K, N, assignment)


@blackhole_only
@pytest.mark.nightly
@parametrize(
    shape=SHAPES,
    formats=MULTI_FORMATS,
    interleave_n=[1, 2, 4, 8, 16, 32],
)
def test_matmul_custom_compressed_interleaved(shape, formats, interleave_n):
    M, K, N = shape
    assignment = assign_interleaved(
        K, N, formats, COMPRESSION_GRANULARITY, interleave_n
    )
    run_tile_compressed(M, K, N, assignment)


# ---------------------------------------------------------------------------
# Realistic DeepSeek-R1 tile assignment on the native 32x32-tile kernel. Same
# exact-count generator + seed as test_matmul_face_compressed's switch_mult=1.0 row,
# so tile-kernel vs face-kernel on identical compression is a controlled comparison.
# Exact-count (not sampled) so the small shapes below still hit the target shares.

# The seed of that weight assignment, for every test of the DeepSeek grids in this file
DEEPSEEK_SEED = 0


@blackhole_only
@parametrize(
    shape=DEEPSEEK_SHAPES,
    seed=[DEEPSEEK_SEED],
)
def test_matmul_custom_compressed_deepseek(shape, seed):
    M, K, N = shape
    assignment = generate_exact_assignment(K, N, DEEPSEEK_T420, seed=seed)
    run_tile_compressed(M, K, N, assignment)


# ---------------------------------------------------------------------------
# DEST layouts besides the Dense default the other tests run: Default puts tiles 64 rows apart, Compact puts
# output face 1 at row 8 and tiles 16 rows apart. The widths fit the Default layout's 8 tiles. The SplitAcc
# layouts are not supported: finalizing a skipped (bfp0) weight tile hangs math.

LAYOUTS = [CustomMmDestLayout.Default, CustomMmDestLayout.Compact]
LAYOUT_SHAPES = [
    (1, 64, 32),  #  2x1
    (8, 256, 128),  #  8x4
    (8, 512, 224),  # 16x7
]


@blackhole_only
@parametrize(
    shape=LAYOUT_SHAPES,
    formats=[("bfp4", "bfp2", "bfp0")],
    dest_layout=LAYOUTS,
)
def test_matmul_custom_compressed_layouts(shape, formats, dest_layout):
    M, K, N = shape
    assignment = assign_random(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(M, K, N, assignment, dest_layout=dest_layout)


# Only DEST capacity bounds ct_dim: the unpacker walks the weight tiles one by one from the metadata and math loops
# over them, so neither has a width limit of its own. The widest outputs: Compact fits 32 tiles in a 16-bit SyncHalf
# DEST and 64 in a SyncFull one, Dense 32 in SyncFull.
WIDE_CASES = [
    # (id, M, K, N, layout, dest sync)
    ("compact-ct32-half", 8, 64, 1024, CustomMmDestLayout.Compact, DestSync.Half),
    ("compact-ct64-full", 1, 64, 2048, CustomMmDestLayout.Compact, DestSync.Full),
    ("compact-ct64-full-m8", 8, 128, 2048, CustomMmDestLayout.Compact, DestSync.Full),
    ("dense-ct32-full", 8, 128, 1024, CustomMmDestLayout.Dense, DestSync.Full),
]


@blackhole_only
@pytest.mark.parametrize(
    "M,K,N,dest_layout,dest_sync",
    [pytest.param(*case[1:], id=case[0]) for case in WIDE_CASES],
)
def test_matmul_custom_compressed_wide(M, K, N, dest_layout, dest_sync):
    assignment = assign_random(K, N, ("bfp4", "bfp2", "bfp0"), COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M, K, N, assignment, dest_layout=dest_layout, dest_sync=dest_sync
    )


# ---------------------------------------------------------------------------
# in0 blocks: an in0 of [32, 32] tiles, which gives [32, 32] output tiles in the Default layout, and an in0 of more
# than one tile-row, each row a pass over the whole weight stream into its own output tiles. M is the row count of
# one in0 tile, so in0 is [rt_dim * M, K].

# All four weight formats, so that the unpack sequence of each of them and the changes between them run with the
# SrcB transfer of a [32, 32] in0 tile.
IN0_BLOCK_FORMATS = ("bfp8", "bfp4", "bfp2", "bfp0")
IN0_BLOCK_CASES = [
    # (id, M, rt_dim, K, N, layout, dest sync)
    ("full-2x1", 32, 1, 64, 32, CustomMmDestLayout.Default, DestSync.Half),
    ("full-8x4", 32, 1, 256, 128, CustomMmDestLayout.Default, DestSync.Half),
    ("full-16x7", 32, 1, 512, 224, CustomMmDestLayout.Default, DestSync.Half),
    # the most k-tiles one walk of [32, 32] in0 tiles covers
    (
        "full-128x1",
        32,
        1,
        FULL_IN0_MAX_KT_DIM * DEFAULT_TILE_R_DIM,
        32,
        CustomMmDestLayout.Default,
        DestSync.Half,
    ),
    ("full-rt2-8x2", 32, 2, 256, 64, CustomMmDestLayout.Default, DestSync.Half),
    # eight output tiles, the whole SyncHalf DEST
    ("full-rt8-4x1", 32, 8, 128, 32, CustomMmDestLayout.Default, DestSync.Half),
    ("full-rt2-8x7", 32, 2, 256, 224, CustomMmDestLayout.Default, DestSync.Full),
    # sixteen output tiles, the whole SyncFull DEST
    ("full-rt4-8x4", 32, 4, 256, 128, CustomMmDestLayout.Default, DestSync.Full),
    ("short-rt4-m8-8x2", 8, 4, 256, 64, CustomMmDestLayout.Dense, DestSync.Half),
    ("short-rt3-m1-2x5", 1, 3, 64, 160, CustomMmDestLayout.Compact, DestSync.Half),
]


@blackhole_only
@pytest.mark.parametrize(
    "M,rt_dim,K,N,dest_layout,dest_sync",
    [pytest.param(*case[1:], id=case[0]) for case in IN0_BLOCK_CASES],
)
def test_matmul_custom_compressed_in0_block(M, rt_dim, K, N, dest_layout, dest_sync):
    assignment = assign_random(K, N, IN0_BLOCK_FORMATS, COMPRESSION_GRANULARITY)
    run_tile_compressed(
        M,
        K,
        N,
        assignment,
        dest_layout=dest_layout,
        dest_sync=dest_sync,
        rt_dim=rt_dim,
    )


# The DeepSeek weight grids under an in0 of one and of two tile-rows of [32, 32] tiles.
DEEPSEEK_IN0_TILE_ROWS = [1, 2]


def run_deepseek_in0_block(shape, rt_dim, seed, **perf_kwargs):
    # The DEST sync follows the output: 8x7 under two tile-rows is 14 [32, 32] output tiles, more than the SyncHalf
    # section of a 16-bit DEST holds, so it needs the SyncFull DEST.
    _, K, N = shape
    assignment = generate_exact_assignment(K, N, DEEPSEEK_T420, seed=seed)
    output_tiles = rt_dim * (N // DEFAULT_TILE_C_DIM)
    run_tile_compressed(
        DEFAULT_TILE_R_DIM,
        K,
        N,
        assignment,
        dest_layout=CustomMmDestLayout.Default,
        dest_sync=(
            DestSync.Half
            if output_tiles <= max_dest_tiles(DestAccumulation.No, DestSync.Half)
            else DestSync.Full
        ),
        rt_dim=rt_dim,
        **perf_kwargs,
    )


@blackhole_only
@parametrize(
    shape=DEEPSEEK_SHAPES,
    rt_dim=DEEPSEEK_IN0_TILE_ROWS,
)
def test_matmul_custom_compressed_deepseek_in0_block(shape, rt_dim):
    run_deepseek_in0_block(shape, rt_dim, DEEPSEEK_SEED)


# ---------------------------------------------------------------------------
# Metadata-word boundary.
#
# The unpacker walks the format metadata 10 tile indices per u32
# (llk_unpack_AB_compressed_custom_mm.h): full_iters = kt*ct / 10 whole words, then a
# remainder word for the leftover kt*ct % 10 tiles. encode_meta above sizes the buffer
# at ceil(kt*ct / 10) words to match, so when kt*ct is an exact multiple of 10 there is
# no remainder word at all -- the buffer ends after full_iters.
#
# That is the case the kernel used to read one word past (fixed on this branch: the
# remainder load is now guarded on rem_iters != 0). Nothing else reaches it: every shape
# in SHAPES has kt*ct in {2,4,8,16,28,32,56,64,112,128,192,224,448,512}, none divisible
# by 10. Hence this test.


METADATA_WORD_BOUNDARY_SHAPES = [
    (1, 320, 32),  # kt=10, ct=1 -> 10 tiles, exactly 1 metadata word
    (1, 64, 160),  # kt= 2, ct=5 -> 10 tiles, and ct>1 so the use_b bit cycles
    (1, 320, 64),  # kt=10, ct=2 -> 20 tiles, exactly 2 metadata words
]


@blackhole_only
@parametrize(
    shape=METADATA_WORD_BOUNDARY_SHAPES,
    formats=SINGLE_FORMATS,
)
def test_matmul_custom_compressed_metadata_word_boundary(shape, formats):
    """kt*ct an exact multiple of 10 -> no remainder metadata word.

    Be clear about what this does and does not catch. It does **not** detect the
    out-of-bounds read itself, and cannot: at rem_iters == 0 the remainder loop never
    runs, so the word loaded from past the buffer is never used, and the result is
    unaffected by construction. Verified rather than assumed -- these six variants pass
    against the unguarded kernel too. Catching that read needs a memory-safety check on
    L1, not a golden comparison.

    What it does buy is coverage of the exact-multiple shape class, which nothing else
    reached, so a future change to the metadata walk that mishandles it -- consuming a
    stale word, or dropping the final group of 10 tiles -- fails here on the golden.
    """
    M, K, N = shape
    assignment = assign_clustered(K, N, formats, COMPRESSION_GRANULARITY)
    run_tile_compressed(M, K, N, assignment)


# Multi-call: K splits over back-to-back calls that accumulate into one DEST, every call repeating one
# tile pattern with its metadata restarting on the previous-format sentinel, as the blaze host builds
# it. The kernel holds math back before each call, so the unpacker reaches the next call while math
# still holds the previous one's banks (see CUSTOM_MM_CALLS).
#   race      bfp8/bfp4 only, so nothing inside a call clears SrcA: a both-bank SrcB clear issued while
#             math still holds the banks drops the SrcA writes it overlaps
#   rearm     the same with a -inf SrcA clear after every call, which the end-of-call stall's clear to 0
#             would otherwise mask
#   boundary  each call ends on bfp2: only the end-of-call stall separates that unpack from the next
#             call's bfp4/bfp8 format change
#   rows      in0 of two tile-rows: every call takes its k-tiles of both rows, so the rows of a call are a
#             whole in0 row apart in L1 and not the k-tiles of the call
#   full      the race pattern on one row of [32, 32] in0 tiles: the one-row execute the callers of the op
#             use, with every call starting 128 words per k-tile further into in0
MULTI_CALL_CASES = [
    # (id, M, rt_dim, K, N, per-call tiles (row-major kt_per_call x ct), rearm)
    ("race", 1, 1, 1024, 32, ["bfp8", "bfp4"], False),
    ("race-m8", 8, 1, 1024, 32, ["bfp8", "bfp4"], False),
    ("rearm", 1, 1, 1024, 32, ["bfp8", "bfp4"], True),
    ("rearm-m8", 8, 1, 1024, 32, ["bfp8", "bfp4"], True),
    ("boundary-bfp4", 1, 1, 2048, 32, ["bfp4", "bfp4", "bfp4", "bfp2"], False),
    ("boundary-bfp8-m8", 8, 1, 2048, 32, ["bfp8", "bfp8", "bfp8", "bfp2"], False),
    ("boundary-ct2", 1, 1, 1024, 64, ["bfp4", "bfp8", "bfp4", "bfp2"], False),
    ("rows-m8", 8, 2, 512, 32, ["bfp8", "bfp4"], False),
    ("rows-full-ct2", 32, 2, 256, 64, ["bfp4", "bfp8", "bfp4", "bfp2"], False),
    ("full", 32, 1, 1024, 32, ["bfp8", "bfp4"], False),
]
# Per-call weight slots are sized for the largest compressed tile (bfp8, 32x32).
BFP8_TILE_BYTES = 1088
# A missing stall corrupts part of one tile per boundary, which the default tolerance misses on
# some shapes; on Blackhole these land at PCC >= 0.9998 with the stall and <= 0.998 without it.
# The race cases fall far below that.
MULTI_CALL_PCC = 0.9995


@blackhole_only
@pytest.mark.parametrize(
    "M,rt_dim,K,N,pattern,rearm",
    [pytest.param(*case[1:], id=case[0]) for case in MULTI_CALL_CASES],
)
def test_matmul_custom_compressed_multi_call(
    M,
    rt_dim,
    K,
    N,
    pattern,
    rearm,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    compression_case=None,
):
    """Back-to-back calls into one DEST, checked against the full-K golden."""
    kt, ct = K // DEFAULT_TILE_R_DIM, N // DEFAULT_TILE_C_DIM
    tiles_per_call = len(pattern)
    num_calls = kt * ct // tiles_per_call

    def pack_b_per_call(tiles):
        # Contiguous within a call, one bfp8-sized slot per call.
        calls = [
            tiles[c * tiles_per_call : (c + 1) * tiles_per_call]
            for c in range(num_calls)
        ]
        return (
            b"".join(
                b"".join(full for _, full in call).ljust(
                    tiles_per_call * BFP8_TILE_BYTES, b"\0"
                )
                for call in calls
            ),
            None,
        )

    def encode_meta_per_call(assignment, ct, kt, aux):
        # One metadata stream per call, each restarting on the previous-format sentinel.
        return b"".join(
            encode_tile_meta(
                assignment[c * tiles_per_call : (c + 1) * tiles_per_call], ct
            )
            for c in range(num_calls)
        )

    run_compressed(
        M,
        K,
        N,
        [FMT_CODE[f] for f in pattern] * num_calls,
        "sources/matmul_custom_compressed_test.cpp",
        COMPRESSION_GRANULARITY,
        SUPPORTED_M,
        SUPPORTED_FORMATS,
        promote_assignment,
        pack_b_per_call,
        encode_meta_per_call,
        pcc_threshold=MULTI_CALL_PCC,
        calls=CUSTOM_MM_CALLS(num_calls=num_calls, rearm=rearm),
        # The kernel has a [32, 32] in0 tile in the Default layout only.
        dest_layout=(
            CustomMmDestLayout.Default
            if M == DEFAULT_TILE_R_DIM
            else CustomMmDestLayout.Dense
        ),
        compression_case=compression_case,
        rt_dim=rt_dim,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
