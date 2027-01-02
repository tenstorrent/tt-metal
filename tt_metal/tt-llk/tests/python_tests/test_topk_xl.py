# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
SFPU topk_xl test (Blackhole and Wormhole; the copy tests are Blackhole-only).

Input:  flat bf16 elements (elt a is at L1[2*a]).
Output: per row, slot0's value tiles, then slot0's index tiles, as uint32.
- value word: bf16 in the high 16 bits, low 16 zero
- index word: the flat uint32 index
- padding lane: high 16 bits of value are 0xFF80 (bf16 -inf)
"""

# For the sake of exactness, SrcA stimuli are built by hand.
# helpers.stimuli_generator is very awkward for these tests.
import os

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TopKXLGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    TopKSortDirection,
    TopKXLChunkBaseMode,
    TopKXLIndexOp,
    TopKXLSortMode,
    format_dict,
)
from helpers.param_config import parametrize
from helpers.perf.blaze import execute_llk, with_functional_defaults
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    TILE_COUNT,
    TOPK_XL,
    TOPK_XL_CHECK_COPY_HANDOFF,
    TOPK_XL_COPY,
)
from helpers.utils import passed_test

pytestmark = skip_for_quasar

ELEMENTS_PER_TILE = 1024
FACE_DIM = 16  # a tile is a 2x2 grid of 16x16 faces
ELEMENTS_PER_FACE = FACE_DIM * FACE_DIM
BF16_NEG_INF_HI16 = 0xFF80  # high 16 bits of bf16 -inf, padding
FORMATS = InputOutputFormat(DataFormat.Float16_b, DataFormat.UInt32)
# Wormhole has no topk_xl copy LLKs. The kernel fills Dest with a stock 32-bit unpack to
# Dest instead, so every variant there takes Float32 input with the -inf padding already in L1.
STOCK_DEST_FILL = get_chip_architecture() == ChipArchitecture.WORMHOLE

# Generic separate_indices params. 0x2A9 is hard to alias with itself, so a
# wrong shift or mask width alters it.
GROUP_ID = 0x2A9
GROUP_SHIFT = 16
# add_lsb_indices writes core_id into bits [15:11].
CORE_ID_SHIFT = 11
CORE_ID_MASK = 0x1F


def _tiles_per_sequence(K: int) -> int:
    return (K + ELEMENTS_PER_TILE - 1) // ELEMENTS_PER_TILE


def _decode_row_major(raw: int, K: int) -> int:
    """
    Translate an add_lsb tile coordinate into the element's offset in the chunk.
    Mirrors ckernel::sfpu::_topk_xl_decode_row_major_index_.

    add_lsb_indices stamps each lane with its own (row, column) in the 32x32 tile,
    plus, for K=2048, which of the sequence's two tiles it sits in:

        bits [4:0] row, bit [5] tile in sequence, bits [10:6] column

    The chunk is laid out as tiles, and a tile is four 16x16 faces in raster order,
    each face row-major. So the offset is: pick the tile, pick the face the (row,
    column) falls in, then index row-major inside that face.
    """
    raw &= 0xFFFF
    row = raw & 0x1F
    tile = ((raw >> 5) & 0x1) if K == 2048 else 0
    column = (raw >> 6) & 0x1F

    face = (row // FACE_DIM) * 2 + (column // FACE_DIM)
    offset_in_face = (row % FACE_DIM) * FACE_DIM + (column % FACE_DIM)
    return tile * ELEMENTS_PER_TILE + face * ELEMENTS_PER_FACE + offset_in_face


def _index_to_chunk_offset(raw: int, K: int, row_major: bool = False) -> int:
    """
    Turn an add_lsb index field into the element's offset in its chunk. The default
    numbering is the tile coordinate `_decode_row_major` translates; the row_major
    numbering is already the offset, in bits [10:0].
    """
    return (raw & 0x7FF) if row_major else _decode_row_major(raw, K)


def _sort_position(dest_offset: int, K: int) -> int:
    """
    Position of a Dest word in the sequence the bitonic network sorts, 0 .. K-1.

    `dest_offset` indexes a slot's Dest region in packed order, which is also the L1
    order the copy reads, so an element's starting offset is its chunk offset. The
    sort's order is a bit permutation of that (tile, row, column): from the most
    significant field down, column bits [3:0], tile, row bit [4], column bit [4], row
    bits [3:0]. K=512 uses one tile and rows 0 .. 15, dropping the two middle fields.
    """
    tile, within_tile = divmod(dest_offset, ELEMENTS_PER_TILE)
    face, within_face = divmod(within_tile, ELEMENTS_PER_FACE)
    row = (face // 2) * FACE_DIM + within_face // FACE_DIM
    column = (face % 2) * FACE_DIM + within_face % FACE_DIM
    return (
        (K // FACE_DIM) * (column % FACE_DIM)
        + 64 * tile
        + 32 * (row // FACE_DIM)
        + FACE_DIM * (column // FACE_DIM)
        + row % FACE_DIM
    )


def _bitcast_float32(words: torch.Tensor) -> torch.Tensor:
    """Reinterpret integer bit patterns as float32."""
    return words.to(torch.int32).view(torch.float32)


def _distinct_bf16_from_hi16(hi16: torch.Tensor) -> torch.Tensor:
    """Turn uint16 into exactly-representable bf16 values as float32."""
    return _bitcast_float32(hi16.to(torch.int64) << 16)


def _make_row(search_len: int, seed: int, mode: str) -> torch.Tensor:
    """
    One row of `search_len` values as float32.
    Seeded by row index so that rows within a variant differ.

    mode="positive": distinct, exactly-representable, all >= 1.0 (unambiguous top-k).
    mode="signed":   distinct, exactly-representable, spanning negatives and
                     positives (bf16 sign handling in the sort).
    mode="random":   random bf16 (ties likely; not distinct).
    """
    gen = torch.Generator().manual_seed(seed)
    if mode == "positive":
        # hi16 from 0x3F80 up: consecutive exactly-representable bf16 >= 1.0.
        hi16 = 0x3F80 + torch.randperm(search_len, generator=gen)
        return _distinct_bf16_from_hi16(hi16)
    if mode == "signed":
        n_neg = search_len // 2
        pos = 0x3F80 + torch.arange(search_len - n_neg)  # >= +1.0
        neg = 0xBF80 + torch.arange(n_neg)  # <= -1.0 (sign bit set)
        hi16 = torch.cat([pos, neg])[torch.randperm(search_len, generator=gen)]
        return _distinct_bf16_from_hi16(hi16)
    if mode == "random":
        return torch.randn(search_len, generator=gen).to(torch.bfloat16).float()
    if mode.startswith("planted:"):
        # K distinct high values planted at seeded positions over a constant
        # low filler. The only stimulus that supports search_len > 16384 with
        # an exact index golden: bf16 has no 2^16 distinct finite positive
        # values (0x3F80 + 16384 is already +inf), so "positive" cannot scale
        # -- and the planted positions land in every chunk, exercising the
        # full runtime chunk-id range.
        k = int(mode.split(":", 1)[1])
        row = torch.full((search_len,), 1.0, dtype=torch.float32)  # 0x3F80 filler
        positions = torch.randperm(search_len, generator=gen)[:k]
        row[positions] = _distinct_bf16_from_hi16(
            0x4080 + torch.randperm(k, generator=gen)
        )
        return row
    if mode == "all_equal":
        # Degenerate input: all identical.
        return torch.full((search_len,), 3.0, dtype=torch.float32)
    if mode == "zeros_win":
        # Everything else is negative, so the +0 lanes are the largest values in the
        # row and win the top-K. That is the only arrangement in which a zero's
        # index reaches the output at all.
        #
        # Zeros go in chunk 0 only, so their coordinates form an exact set the
        # checker can compare against. Position 0 is excluded: it encodes to
        # coordinate 0, so its fused word would be 0x00000000, which is
        # indistinguishable from a flushed one.
        assert search_len % 2 == 0, "zeros_win expects num_chunks=2 with a full tail"
        chunk_len = search_len // 2
        vals = _distinct_bf16_from_hi16(
            0xBF80 + torch.randperm(search_len, generator=gen)
        )
        zero_pos = 1 + torch.randperm(chunk_len - 1, generator=gen)[: chunk_len // 2]
        vals[zero_pos] = 0.0
        return vals
    raise ValueError(f"unknown mode {mode}")


def _build_input(K, num_chunks, tail_elements, num_rows, mode, as_float32):
    """
    Build the flat input buffer and the per-row value tensor for the golden.
    Returns (src_A, rows_fp32).

    `as_float32` keeps the buffer in float32 for the 32-bit unpack_to_dest path.
    Every mode generates exactly-representable bf16 values, so the float32 and
    bf16 buffers hold the same numbers and share one golden.
    """
    tiles_per_seq = _tiles_per_sequence(K)
    search_len = (num_chunks - 1) * K + tail_elements
    total_input_tiles = num_rows * num_chunks * tiles_per_seq

    padding = float("-inf") if STOCK_DEST_FILL else 0.0
    src = torch.full((total_input_tiles * ELEMENTS_PER_TILE,), padding)
    rows = torch.empty((num_rows, search_len), dtype=torch.float32)

    for r in range(num_rows):
        rows[r] = _make_row(search_len, r, mode)
        for c in range(num_chunks):
            active = K if c < num_chunks - 1 else tail_elements
            unit_start = ((r * num_chunks + c) * tiles_per_seq) * ELEMENTS_PER_TILE
            src[unit_start : unit_start + active] = rows[r, c * K : c * K + active]
            # The topk_xl copy writes -inf to inactive lanes without reading them;
            # only the stock fill copies the padding from L1.

    return (src if as_float32 else src.to(torch.bfloat16)), rows


def _variant_kwargs(
    K,
    num_chunks=1,
    tail_elements=None,
    num_rows=1,
    mode="positive",
    index_op=TopKXLIndexOp.RowMajor,
    group_id=0,
    group_shift=GROUP_SHIFT,
    core_id=0,
    sort_direction=TopKSortDirection.Descending,
    fused_reduce=False,
    chunk_base_mode=TopKXLChunkBaseMode.Static,
    chunk_base=0,
    fused_e2e=False,
    seg_base=0,
    sort_mode=TopKXLSortMode.Dispatch,
    lsb_row_major=False,
    reinit_after_copy=False,
    blaze_compat=False,
    copy_only=False,
    dest_acc=DestAccumulation.Yes,
    dest_sync=DestSync.Full,
    formats=FORMATS,
    extra_templates=(),
):
    """
    Build the stimulus and TestConfig kwargs for one variant. Returns (kwargs, rows).

    `tail_elements` defaults to K, i.e. full chunks with no -inf padding.
    RemoveMsb packs one region in place, every other index op packs two.
    The fused path splits indices at the end, so it packs two regions as well.
    `copy_only` packs every copied chunk, one region per chunk.
    """
    tail_elements = K if tail_elements is None else tail_elements
    tiles_per_seq = _tiles_per_sequence(K)
    if STOCK_DEST_FILL:
        assert not copy_only, "the copy-only mode measures the topk_xl copy LLKs"
        formats = InputOutputFormat(DataFormat.Float32, formats.output_format)
    fused_region_only = (
        index_op == TopKXLIndexOp.RemoveMsb or sort_mode == TopKXLSortMode.Columns
    )
    if copy_only:
        result_tiles = num_chunks * tiles_per_seq
    else:
        result_tiles = (1 if fused_region_only else 2) * tiles_per_seq
    # 32-bit input does unpack_to_dest (is_32bit_input), while bf16 goes
    # through SrcA then the MATH A2D datacopy.
    is_32bit = formats.input_format.is_32_bit()
    # Sort, merge and index work on 32-bit fused words, and a 32-bit input unpacks
    # straight to Dest, so only the bf16 copy-only mode fits a 16-bit Dest.
    assert dest_acc == DestAccumulation.Yes or (
        copy_only and not is_32bit
    ), "only the bf16 copy-only mode runs on a 16-bit Dest"
    # Unused dummy tile, but it is declared with the input format, so its dtype has
    # to follow it or the stimuli packer is handed a mislabeled tensor.
    src_B = torch.zeros(ELEMENTS_PER_TILE, dtype=format_dict[formats.input_format])

    src_A, rows = _build_input(K, num_chunks, tail_elements, num_rows, mode, is_32bit)

    config_kwargs = dict(
        test_name="sources/topk_xl_test.cpp",
        formats=formats,
        templates=[
            LOOP_FACTOR(1),
            DEST_SYNC(dest_sync),  # K=2048 uses Dest tiles 0-7 (fp32 with SyncFull).
            TOPK_XL(
                k=K,
                num_chunks=num_chunks,
                tail_elements=tail_elements,
                num_rows=num_rows,
                index_op=index_op,
                group_id=group_id,
                group_shift=group_shift,
                core_id=core_id,
                sort_direction=sort_direction,
                fused_reduce=fused_reduce,
                chunk_base_mode=chunk_base_mode,
                chunk_base=chunk_base,
                fused_e2e=fused_e2e,
                seg_base=seg_base,
                sort_mode=sort_mode,
                lsb_row_major=lsb_row_major,
                reinit_after_copy=reinit_after_copy,
                blaze_compat=blaze_compat,
            ),
            TOPK_XL_COPY(copy_only=copy_only),
            *extra_templates,
        ],
        runtimes=[
            TILE_COUNT(tile_cnt=num_rows * num_chunks * tiles_per_seq),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=num_rows * num_chunks * tiles_per_seq,
            tile_count_B=1,
            tile_count_res=num_rows * result_tiles,
        ),
        # 32-bit fused value|index words in Dest; only the copy-only mode runs a 16-bit Dest.
        dest_acc=dest_acc,
        unpack_to_dest=is_32bit,
    )
    return config_kwargs, rows


def _variant(*args, **kwargs):
    """Build the stimulus and TestConfig for one variant. Returns (config, rows)."""
    config_kwargs, rows = _variant_kwargs(*args, **kwargs)
    return TestConfig(**with_functional_defaults(config_kwargs)), rows


def _run(
    K,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    **kwargs,
):
    """Build and run one variant. Returns (result, rows)."""
    config_kwargs, rows = _variant_kwargs(K, **kwargs)
    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=config_kwargs,
    )
    if is_perf:
        return None, rows
    return outcome.result, rows


def _run_test_topk(
    K,
    compare_index_set=True,
    index_offset=0,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    **kwargs,
):
    """
    The whole flow for the variants that report a flat index: build the stimulus,
    run it, and check the result against the golden. `kwargs` go to `_variant`.
    """
    result, rows = _run(
        K,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        **kwargs,
    )
    if is_perf:
        return
    _check(
        result,
        K,
        rows,
        compare_index_set,
        index_offset=index_offset,
        value_format=kwargs.get("formats", FORMATS).input_format,
    )


def _regions(result, K):
    """
    Row 0's value and index regions as raw uint32 words, still in packed Dest order.
    `_extract_hw_topk` drops that order; the sort-order tests need it.
    """
    res = torch.tensor(result, dtype=format_dict[FORMATS.output_format])
    region = _tiles_per_sequence(K) * ELEMENTS_PER_TILE
    return res[:region], res[region : 2 * region]


def _sorted_sequence(K, **kwargs):
    """
    Run a single-chunk Separate variant and return the K-element sequence local_sort
    left in Dest, indexed by sort position: sequence[p] = (bf16 high 16, chunk offset).
    The pairing is asserted here, so callers only have to look at the order.

    The default `positive` stimulus is distinct and all positive, so the high 16 bits
    compare as integers in value order.
    """
    result, rows = _run(
        K,
        index_op=TopKXLIndexOp.Separate,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
        **kwargs,
    )
    value_words, index_words = _regions(result, K)
    sequence = {}
    for offset in range(value_words.numel()):
        value = int(value_words[offset])
        if (value >> 16) == BF16_NEG_INF_HI16:  # only K=512 pads its Dest tile
            continue
        raw = int(index_words[offset]) & ((1 << GROUP_SHIFT) - 1)
        sequence[_sort_position(offset, K)] = (
            value >> 16,
            _index_to_chunk_offset(raw, K),
        )
    assert sorted(sequence) == list(
        range(K)
    ), f"Dest holds {len(sequence)} finite lanes, not the sequence 0..K-1"

    row = rows[0]
    for position, (hi16, offset) in sequence.items():
        assert (int(row[offset].view(torch.int32)) >> 16) & 0xFFFF == hi16, (
            f"sort position {position} reports offset {offset}, which does not hold "
            f"the value alongside it"
        )
    return [sequence[p] for p in range(K)]


def _extract_hw_topk(result, K, num_rows, num_regions=2):
    """
    Per row, pair value[j] with index[j] and drop bf16 -inf padding lanes.
    Returns a list of (index_words, values_float32): the surviving top-K.

    `num_regions` is 1 for the index ops that pack the fused word in place; the
    fused word doubles as the index word there.
    """
    res = torch.tensor(result, dtype=format_dict[FORMATS.output_format])
    region = _tiles_per_sequence(K) * ELEMENTS_PER_TILE
    per_row = num_regions * region
    assert (
        res.numel() == num_rows * per_row
    ), f"result size {res.numel()} != expected {num_rows * per_row}"

    out = []
    for r in range(num_rows):
        block = res[r * per_row : (r + 1) * per_row]
        value_words = block[:region]
        index_words = block[region:] if num_regions == 2 else value_words
        # Lane mask that drops the bf16 -inf padding the copy path writes.
        finite = ((value_words >> 16) & 0xFFFF) != BF16_NEG_INF_HI16
        out.append((index_words[finite], _bitcast_float32(value_words[finite])))
    return out


def _check_values(r, hw_val, gold_val, value_format=FORMATS.input_format):
    """The returned values are the top-K, as a multiset: Dest lane order is internal."""
    assert passed_test(
        torch.sort(gold_val).values, torch.sort(hw_val).values, value_format
    ), f"row {r}: top-K value mismatch"


def _check(
    result,
    K,
    rows,
    compare_index_set,
    index_offset=0,
    value_format=FORMATS.input_format,
):
    """
    Validate the packed result against the golden.

    Always: exactly K finite lanes per row, K distinct indices, the top-K value
    multiset matches, and each returned index points at the value returned
    alongside it. `compare_index_set` additionally requires the exact top-K index
    set; it is off for tie-prone inputs, where the tie-break makes the chosen
    indices ambiguous.

    `index_offset` is the starting chunk_base, which the LLK ORs into every
    reported index, so the golden positions shift by it.
    """
    num_rows = rows.shape[0]
    gold_indices = get_golden_generator(TopKXLGolden)(rows, K)
    gold_values = rows.gather(1, gold_indices)  # [num_rows, K] top-K values per row

    for r, (hw_idx, hw_val) in enumerate(_extract_hw_topk(result, K, num_rows)):
        assert (
            hw_idx.numel() == K
        ), f"row {r}: expected {K} finite top-K lanes, got {hw_idx.numel()}"

        hw_idx_list = [int(x) - index_offset for x in hw_idx.tolist()]
        assert len(set(hw_idx_list)) == K, f"row {r}: returned indices are not distinct"
        assert all(0 <= i < rows.shape[1] for i in hw_idx_list), (
            f"row {r}: indices outside the row after subtracting chunk_base "
            f"{index_offset}; got {sorted(hw_idx_list)[:4]} .. {sorted(hw_idx_list)[-4:]}"
        )

        if compare_index_set:
            hw_set = set(hw_idx_list)
            gold_set = set(int(x) for x in gold_indices[r].tolist())
            assert hw_set == gold_set, (
                f"row {r}: top-K index set mismatch\n"
                f"  missing (in golden, not hw): {sorted(gold_set - hw_set)[:16]}\n"
                f"  extra   (in hw, not golden): {sorted(hw_set - gold_set)[:16]}"
            )

        _check_values(r, hw_val, gold_values[r], value_format)

        # Index <-> value pairing. Exact, because every stimulus here is exactly
        # representable in bf16 and the value word is [bf16 << 16 | 0].
        row = rows[r]
        for idx, val in zip(hw_idx_list, hw_val.tolist()):
            assert float(row[idx]) == float(
                val
            ), f"row {r}: index {idx} value {val} != input {float(row[idx])}"


def _check_coordinates(
    result,
    K,
    rows,
    num_chunks=1,
    group_id=0,
    group_shift=GROUP_SHIFT,
    core_id=None,
    row_major=False,
):
    """
    Validate the index ops that report a per-chunk coordinate instead of a flat index:
    index word is [group_id<<shift | core_id<<11 | coordinate].

    Checks the group_id and core_id fields, that every coordinate identifies its
    element's position, and that the values are the top-K. With num_chunks == 1
    the coordinates must additionally be the full 0..K-1 set, since the top-K is
    then the whole row.

    `core_id=None` skips the core_id check: a group_shift of 11 or less puts the
    group id over bits [15:11], leaving no separable core bits to read back.
    `row_major` selects the add_lsb numbering the coordinate is in.
    """
    num_rows = rows.shape[0]
    for r, (hw_iw, hw_val) in enumerate(_extract_hw_topk(result, K, num_rows)):
        assert hw_iw.numel() == K, f"row {r}: expected {K} lanes, got {hw_iw.numel()}"

        group = hw_iw >> group_shift
        raw = hw_iw & ((1 << group_shift) - 1)
        assert (group == group_id).all(), (
            f"row {r}: group_id bits wrong at shift {group_shift}; got "
            f"{sorted(set(int(g) for g in group.tolist()))[:4]}, want {group_id}"
        )

        if core_id is not None:
            hw_core = (raw >> CORE_ID_SHIFT) & CORE_ID_MASK
            assert (hw_core == core_id).all(), (
                f"row {r}: core_id bits [15:11] wrong; got "
                f"{sorted(set(int(c) for c in hw_core.tolist()))[:4]}, want {core_id}"
            )

        pos = [_index_to_chunk_offset(int(x), K, row_major) for x in raw.tolist()]
        if num_chunks == 1:
            assert set(pos) == set(range(K)), f"row {r}: decoded positions != 0..K-1"
        else:
            assert all(0 <= p < K for p in pos), f"row {r}: coordinate outside 0..K-1"

        # A coordinate is per-chunk, so it must match its value in one of the
        # chunks. Exact, since `positive` is consecutive bf16 patterns, so any
        # tolerance would admit a coordinate several positions off.
        row = rows[r]
        for p, v in zip(pos, hw_val.tolist()):
            candidates = [float(row[c * K + p]) for c in range(num_chunks)]
            assert (
                float(v) in candidates
            ), f"row {r}: coordinate {p} value {v} matches no chunk ({candidates})"

        _check_values(r, hw_val, torch.topk(row, K).values)


# num_chunks == 1 is the single-chunk path (copy -> local_sort -> separate ->
# rebuild), where search_len == K so the top-K is the whole row. num_chunks >= 2
# adds the merge tree, where the top-K is a strict subset. partial_tail pads the
# last chunk to exercise the -inf padding, and is a function of num_chunks so that
# num_chunks == 1 never asks for search_len < K. num_rows=2 covers the row loop and
# the chunk_base reset between rows.
@parametrize(
    K=[512, 1024, 2048],
    num_chunks=[1, 2, 4],
    partial_tail=lambda num_chunks: [False] if num_chunks == 1 else [False, True],
)
def test_topk_xl(K, num_chunks, partial_tail):
    _run_test_topk(
        K,
        num_chunks=num_chunks,
        tail_elements=(K // 2) if partial_tail else K,
        num_rows=2,
    )


# "signed": distinct values spanning negatives and positives, so the top-K are the
# largest (positive) ones and negatives must sort below them. Exercises bf16 sign
# handling under the INT32 SFPSWAP compare; the index set is unambiguous.
# "random": raw bf16, so ties are likely and the tie-break makes the chosen indices
# ambiguous. Validate K distinct indices + the top-K value multiset only.
@parametrize(K=[512, 1024, 2048], mode=["signed", "random"])
def test_topk_xl_input_modes(K, mode):
    _run_test_topk(K, num_chunks=2, mode=mode, compare_index_set=(mode == "signed"))


@parametrize(K=[512, 1024, 2048])
def test_topk_xl_all_equal(K):
    """
    Every key is identical, so every compare-exchange in local_sort
    and rebuild takes the tie branch and resolves on the index bits.
    """
    (K,) = K

    result, rows = _run(K, mode="all_equal")  # single chunk
    hw_idx, hw_val = _extract_hw_topk(result, K, 1)[0]

    idx = sorted(int(i) for i in hw_idx.tolist())
    assert idx == list(range(K)), "all-equal row did not return 0..K-1"
    assert (hw_val == rows[0][0].item()).all(), "all-equal row returned a changed value"


# separate_indices splits the fused word into a value region and an index region.
# core_id lands in index bits [15:11] (5 bits, up to 32 cores) and the positions must
# come out unchanged. group_id_bit_shift is a runtime value saved in LREG12, so the
# group id can sit anywhere above the coordinate: 11 puts it immediately above the
# widest coordinate (and over the core_id field, so core_id must be 0), and 20 clears
# that field entirely.
@parametrize(
    K=[512, 1024, 2048],
    core_id=[0, 1, 31],
    group_shift=lambda core_id: [16, 11, 20] if core_id == 0 else [16],
)
def test_topk_xl_separate_indices(K, core_id, group_shift):
    result, rows = _run(
        K,
        index_op=TopKXLIndexOp.Separate,
        group_id=GROUP_ID,
        group_shift=group_shift,
        core_id=core_id,
    )
    _check_coordinates(
        result,
        K,
        rows,
        group_id=GROUP_ID,
        group_shift=group_shift,
        # Below bit 11 the group id covers the core_id field: nothing to read back.
        core_id=core_id if group_shift > CORE_ID_SHIFT else None,
    )


def _check_remove_msb(result, K, rows, core_id=0, row_major=False):
    """
    remove_msb_values packs the fused region in place as one region of
    [0 | core_id<<11 | coordinate]. Check the value half is zeroed, the core_id field
    survives, and the coordinates form the full 0..K-1 set. `row_major` selects the
    add_lsb numbering the coordinate is in.
    """
    for r, (fused, _) in enumerate(_extract_hw_topk(result, K, rows.shape[0], 1)):
        assert fused.numel() == K, f"row {r}: expected {K} lanes, got {fused.numel()}"
        untouched = int(torch.count_nonzero(fused >> 16))
        assert untouched == 0, f"row {r}: value half not zeroed in {untouched} lanes"

        hw_core = (fused >> CORE_ID_SHIFT) & CORE_ID_MASK
        assert torch.all(hw_core == core_id), (
            f"row {r}: core_id field is "
            f"{sorted(set(int(c) for c in hw_core.tolist()))[:4]}, want {core_id}"
        )

        pos = [_index_to_chunk_offset(int(x), K, row_major) for x in fused.tolist()]
        assert set(pos) == set(
            range(K)
        ), f"row {r}: coordinates are not the full 0..K-1 set"


@parametrize(K=[512, 1024, 2048])
def test_topk_xl_remove_msb(K):
    (K,) = K

    result, rows = _run(K, index_op=TopKXLIndexOp.RemoveMsb)
    _check_remove_msb(result, K, rows)


# chunk_base is saved by one of three inits, based on a template argument:
# - init_static<hi, lo> takes both
# - init_upper<hi>(lo) only the high half
# - init(base) takes neither
# All three send an (upper16, lower16) pair to _sfpu_load_config32_, but the split varies.
# 0x1F800 is nonzero in both halves, and it's a multiple of every valid K.
@parametrize(K=[512, 1024, 2048], chunk_base_mode=list(TopKXLChunkBaseMode))
def test_topk_xl_chunk_base(K, chunk_base_mode):
    """Assert that the reported index is chunk_base + position."""
    chunk_base = 0x1F800

    _run_test_topk(
        K,
        num_chunks=2,
        num_rows=2,
        chunk_base_mode=chunk_base_mode,
        chunk_base=chunk_base,
        index_offset=chunk_base,
    )


def _positional_rank(values, descending):
    """
    rank[lane] = position of that lane's value in the sorted order.
    Requires distinct values.
    """
    order = torch.argsort(-values if descending else values, stable=True)
    rank = torch.empty(order.numel(), dtype=torch.int64)
    rank[order] = torch.arange(order.numel())
    return rank


@parametrize(K=[512, 1024, 2048])
def test_topk_xl_rebuild_ascending(K):
    """
    rebuild(..., ascending=true). `_topk_xl_merge_` has no direction argument and
    always keeps the max half, so the direction changes the order the survivors are
    rebuilt into, not which of them survive. Both runs must return the same top-K,
    and each lane must hold the same rank counted from the opposite end.

    The two directions are compared against each other rather than each checked
    alone, because rebuild does not leave Dest sorted in lane order.
    """
    (K,) = K
    num_rows = 1

    desc_cfg, rows = _variant(
        K, num_chunks=2, sort_direction=TopKSortDirection.Descending
    )
    asc_cfg, _ = _variant(K, num_chunks=2, sort_direction=TopKSortDirection.Ascending)
    # Build both before running either: `prepare()` is the build half of `run()`,
    # and under --compile-producer `run()` skips as soon as the first variant is
    # built, so the second would otherwise never emit its ELF.
    desc_cfg.prepare()
    asc_cfg.prepare()
    desc, asc = desc_cfg.run().result, asc_cfg.run().result

    _check(desc, K, rows, compare_index_set=True)
    _check(asc, K, rows, compare_index_set=True)

    for r, ((_, desc_val), (_, asc_val)) in enumerate(
        zip(
            _extract_hw_topk(desc, K, num_rows),
            _extract_hw_topk(asc, K, num_rows),
        )
    ):
        rank_desc = _positional_rank(desc_val, descending=True)
        rank_asc = _positional_rank(asc_val, descending=False)
        differs = rank_desc != rank_asc
        mismatch = int(torch.count_nonzero(differs))
        assert mismatch == 0, (
            f"row {r}: ascending rebuild is not the mirror of the descending one: "
            f"{mismatch}/{K} lanes hold a different rank; first at lane "
            f"{int(differs.nonzero()[0])}"
        )


@parametrize(K=[512, 1024, 2048])
def test_topk_xl_denormal_fused_word(K):
    """
    Assert a legal input containing +0 returns the correct set and indices.

    The +0 lanes must come back with their own coordinates intact. A +0 value
    zeroes bits 30:23 of the fused word, so the 32-bit word is an fp32 denormal
    and an FP32-mode move would flush it, taking the index with it.

    Runs fused, because that is where the value and the index share one word. On
    the unfused path they sit in separate regions, so a value word is plain
    0x00000000 and flushing it is a no-op.
    """
    (K,) = K

    result, rows = _run(
        K,
        num_chunks=2,
        mode="zeros_win",
        fused_reduce=True,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
    )
    hw_iw, hw_val = _extract_hw_topk(result, K, 1)[0]
    assert hw_iw.numel() == K, f"expected {K} lanes, got {hw_iw.numel()}"

    row = rows[0]
    expected = {p for p in range(K) if float(row[p]) == 0.0}  # zeros live in chunk 0
    assert expected, "stimulus produced no zeros"

    zero_lane = hw_val == 0.0
    n_zero = int(torch.count_nonzero(zero_lane))
    assert n_zero == len(expected), (
        f"expected {len(expected)} zero-valued lanes in the top-K, got "
        f"{n_zero}; zeros should outrank every negative"
    )

    raw = hw_iw[zero_lane] & ((1 << GROUP_SHIFT) - 1)
    got = {_decode_row_major(int(x), K) for x in raw.tolist()}
    assert got == expected, (
        "index bits of the denormal-shaped fused words did not survive: "
        f"{len(got)} distinct coordinates for {len(expected)} zero lanes; "
        f"missing {sorted(expected - got)[:8]}, unexpected {sorted(got - expected)[:8]}"
        + ("  (all zero: the index was flushed)" if got == {0} else "")
    )


@parametrize(K=[512, 1024, 2048], num_chunks=[2, 4])
def test_topk_xl_fused_reduce(K, num_chunks):
    """
    merge/rebuild with fused=true: half the operand distance (there's no index
    region between the slots), 16 instead of 18 instructions in the MOP, and
    half the iteration count.
    """
    result, rows = _run(
        K,
        num_chunks=num_chunks,
        fused_reduce=True,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
    )
    _check_coordinates(
        result, K, rows, num_chunks=num_chunks, group_id=GROUP_ID, core_id=None
    )


@parametrize(K=[512, 1024, 2048], num_chunks=[2, 4, 32])
def test_topk_xl_fused_e2e(K, num_chunks):
    """
    Fused END-TO-END (the topk_large_indices wide-row path): the chunk id is
    stamped at RUNTIME into index bits [15:11] (_topk_xl_add_lsb_indices_rt_),
    every merge/rebuild stays in the fused word, and ONE row-major global
    split per row (_topk_xl_separate_indices_row_major_global_) recovers
    chunk_id * K + within-chunk. num_chunks=32 exercises the full 5-bit stamp
    range (ids 0..31), the information-theoretic limit of the fused word.
    """
    mode = f"planted:{K}" if num_chunks * K > 16384 else "positive"
    _run_test_topk(K, num_chunks=num_chunks, fused_e2e=True, mode=mode)


@parametrize(K=[512, 1024, 2048], seg_base_chunks=[32, 96, 160])
def test_topk_xl_fused_e2e_segment_base(K, seg_base_chunks):
    """
    Segment-base split (_topk_xl_separate_indices_row_major_global_base_,
    segmented fusion): a runtime seg_base is OR'd into every decoded index.
    seg_base = seg_chunks * K is 2^(5 + log2 K)-aligned while the decoded
    local index occupies exactly those low bits, so OR == ADD with zero bit
    overlap -- the golden simply shifts by seg_base (index_offset).

    The lattice pins each LREG5 load path: K=1024 combines the base with the
    chunk-field rescale (chunk_field_shift = -1) and its 32-chunk base
    (0x8000) probes lower-half sign handling; K=512 x 160 (0x14000) and
    K=1024 x 96 (0x18000) load BOTH halves nonzero; K=2048 bases are pure
    upper-half (n * 65536).
    """
    seg_base = seg_base_chunks * K
    _run_test_topk(
        K, num_chunks=4, fused_e2e=True, seg_base=seg_base, index_offset=seg_base
    )


@parametrize(K=[512, 1024, 2048], with_seg_base=[False, True])
def test_topk_xl_fused_e2e_partial_tail(K, with_seg_base):
    """-inf padded tail lanes must sort last and never win index lanes --
    with and without a segment base on the split."""
    seg_base = (32 * K) if with_seg_base else 0
    _run_test_topk(
        K,
        num_chunks=3,
        tail_elements=K // 2 + 17,
        fused_e2e=True,
        seg_base=seg_base,
        index_offset=seg_base,
    )


def test_topk_xl_fused_e2e_denormal_word():
    """
    +0-valued winners produce denormal-shaped fused words (0x0000xxxx): the
    runtime stamp and the GLOBAL split must move them with raw integer
    load/stores -- an FP32 flush would annihilate the index (making it 0,
    tripping the distinct-index assert). Mirrors
    test_topk_xl_denormal_fused_word through the fused-e2e pipeline.
    """
    _run_test_topk(512, num_chunks=2, mode="zeros_win", fused_e2e=True)


def test_topk_xl_fused_e2e_signed():
    """Negative fused words carrying runtime stamps order correctly."""
    _run_test_topk(2048, num_chunks=2, mode="signed", fused_e2e=True)


def test_topk_xl_fused_e2e_two_rows():
    """Row-loop re-entry after a global split: ADDR_MOD/LREG12 residue from
    row r must not leak into row r+1's stamp or split."""
    _run_test_topk(1024, num_chunks=4, num_rows=2, fused_e2e=True)


@parametrize(K=[512, 2048])
def test_topk_xl_fused_e2e_single_chunk(K):
    """num_chunks=1: the global split runs on a raw descending local sort
    with no merge/rebuild in between (the op's single-segment tail case).
    The harness golden requires >= K valid elements, so the tail is full;
    -inf pad-lane handling through a split is covered at the op level."""
    (K,) = K
    _run_test_topk(K, num_chunks=1, fused_e2e=True)


# Wormhole takes Float32 input everywhere, so the other tests already cover it there.
@skip_for_wormhole
@parametrize(K=[512, 1024, 2048], partial_tail=[False, True])
def test_topk_xl_input_float32(K, partial_tail):
    """
    fp32 input does unpack_to_dest instead of A2D datacopy.

    `partial_tail` makes it so UNPACK and MATH have to agree on how to do the copy:
      - K=1024: the copy clears SrcA with -inf instead of doing ZEROACC
      - K=2048: the tail's second tile is empty, so both threads return early
    """
    _run_test_topk(
        K,
        num_chunks=2,
        tail_elements=(K // 2) if partial_tail else K,
        formats=InputOutputFormat(DataFormat.Float32, DataFormat.UInt32),
    )


# DestSync.Half halves the Dest budget (4 fp32 tiles), which the unfused merge tree
# fits only for K <= 1024: K=2048 needs two 2-tile value regions plus their index
# regions, so 8 tiles under fp32 SyncFull.
@parametrize(K=[512, 1024])
def test_topk_xl_dest_sync_half(K):
    (K,) = K

    _run_test_topk(K, num_chunks=2, num_rows=2, dest_sync=DestSync.Half)


@parametrize(K=[512, 1024, 2048], sort_direction=list(TopKSortDirection))
def test_topk_xl_local_sort_order(K, sort_direction):
    """local_sort leaves the whole K-element sequence sorted in Dest."""
    values = [hi16 for hi16, _ in _sorted_sequence(K, sort_direction=sort_direction)]

    ascending = sort_direction == TopKSortDirection.Ascending
    inversions = [p for p in range(K - 1) if (values[p] < values[p + 1]) != ascending]
    assert not inversions, (
        f"Dest is not {'ascending' if ascending else 'descending'} in sort-position "
        f"order: {len(inversions)} inversions, first between positions "
        f"{inversions[0]} and {inversions[0] + 1}"
    )


# Smoke test on the entry point only. `_topk_xl_local_sort_` is a pure forward to
# `_topk_xl_local_sort_generic_` for K != 2048, so calling the generic body directly
# builds the same SFPU code the default path already covers; both legal K are kept
# because the network itself differs between them, but nothing past that would.
@parametrize(K=[512, 1024])
def test_topk_xl_local_sort_generic(K):
    (K,) = K

    _run_test_topk(K, num_rows=2, sort_mode=TopKXLSortMode.Generic)


# early_exit_K64 stops the generic body after the per-column len-64 builds, so each
# 64-element column is sorted on its own and nothing crosses a column boundary. The
# tt-blaze sparse-K reader wants that: it can stop scanning a column at the first
# all-zero packed mask word.
#
# The len-64 build flips direction between pairs of columns and early exit keeps that
# flip whenever there is more than one pair, so K=2048 alternates column directions
# while K=1024, a single pair, does not.
@parametrize(K=[1024, 2048], sort_direction=list(TopKSortDirection))
def test_topk_xl_local_sort_early_exit(K, sort_direction):
    sequence = _sorted_sequence(
        K, sort_mode=TopKXLSortMode.EarlyExitK64, sort_direction=sort_direction
    )

    # An element's starting Dest offset is its chunk offset, so this is the set each
    # column has to still hold afterwards.
    members = {}
    for offset in range(K):
        members.setdefault(_sort_position(offset, K) // 64, set()).add(offset)

    ascending = sort_direction == TopKSortDirection.Ascending
    for column, expected in sorted(members.items()):
        entries = sequence[64 * column : 64 * (column + 1)]
        values = [hi16 for hi16, _ in entries]
        column_ascending = ascending != (K == 2048 and column % 2 == 1)
        assert values == sorted(values, reverse=not column_ascending), (
            f"column {column} is not sorted "
            f"{'ascending' if column_ascending else 'descending'}"
        )
        assert {offset for _, offset in entries} == expected, (
            f"column {column} does not hold the elements it started with: "
            f"missing {sorted(expected - {o for _, o in entries})[:8]}, "
            f"unexpected {sorted({o for _, o in entries} - expected)[:8]}"
        )


# The topk_large_indices column body (k <= 64): each column keeps the top 64 of its members over all chunks.
@parametrize(
    num_chunks=[2, 4],
    sort_direction=list(TopKSortDirection),
    blaze_compat=[False, True],
)
def test_topk_xl_rebuild_columns(num_chunks, sort_direction, blaze_compat):
    K = 1024
    result, rows = _run(
        K,
        num_chunks=num_chunks,
        sort_mode=TopKXLSortMode.Columns,
        sort_direction=sort_direction,
        blaze_compat=blaze_compat,
    )
    words = torch.tensor(result, dtype=format_dict[FORMATS.output_format])
    assert (
        words.numel() == ELEMENTS_PER_TILE
    ), f"expected one fused tile, got {words.numel()} words"
    row = rows[0]
    hi16 = lambda w: (int(w) >> 16) & 0xFFFF
    row_hi16 = [(int(v) >> 16) & 0xFFFF for v in row.view(torch.int32).tolist()]

    columns = {}
    for offset in range(K):
        position = _sort_position(offset, K)
        columns.setdefault(position // 64, []).append((position, offset))

    ascending = sort_direction == TopKSortDirection.Ascending
    for column, members in sorted(columns.items()):
        sequence = [int(words[offset]) for _, offset in sorted(members)]
        values = [hi16(w) for w in sequence]
        assert values == sorted(
            values, reverse=not ascending
        ), f"column {column} is not sorted {'ascending' if ascending else 'descending'}"
        candidates = [
            row_hi16[c * K + offset] for _, offset in members for c in range(num_chunks)
        ]
        assert (
            sorted(values, reverse=True) == sorted(candidates, reverse=True)[:64]
        ), f"column {column} does not hold the top 64 of its members"
        for w in sequence:
            offset = _index_to_chunk_offset(w & 0xFFFF, K)
            assert (
                _sort_position(offset, K) // 64 == column
            ), f"column {column} holds offset {offset} from another column"
            assert hi16(w) in {
                row_hi16[c * K + offset] for c in range(num_chunks)
            }, f"column {column}: index of offset {offset} is not paired with its value"


# row_major=true stamps each element's chunk offset instead of the tile coordinate the
# default numbering needs decoding from. The offset fits in bits [10:0] for every K, so
# core_id keeps bits [15:11] either way.
@parametrize(K=[512, 1024, 2048], core_id=[0, 31], blaze_compat=[False, True])
def test_topk_xl_add_lsb_indices_row_major(K, core_id, blaze_compat):
    result, rows = _run(
        K,
        index_op=TopKXLIndexOp.Separate,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
        core_id=core_id,
        lsb_row_major=True,
        blaze_compat=blaze_compat,
    )
    _check_coordinates(
        result,
        K,
        rows,
        group_id=GROUP_ID,
        core_id=core_id,
        row_major=True,
    )


# The other index op that reports a raw coordinate. remove_msb_values packs in place,
# so the row_major numbering has to survive as [0 | core_id<<11 | chunk offset] with
# nothing left to decode.
@parametrize(K=[512, 1024, 2048], core_id=[0, 31])
def test_topk_xl_remove_msb_row_major(K, core_id):
    result, rows = _run(
        K, index_op=TopKXLIndexOp.RemoveMsb, core_id=core_id, lsb_row_major=True
    )
    _check_remove_msb(result, K, rows, core_id=core_id, row_major=True)


# Check reinits that run after copy init.
@parametrize(K=[512, 1024, 2048], num_chunks=[2, 4], fused=[False, True])
def test_topk_xl_reinit_after_copy(K, num_chunks, fused):
    if not fused:
        _run_test_topk(K, num_chunks=num_chunks, num_rows=2, reinit_after_copy=True)
        return

    result, rows = _run(
        K,
        num_chunks=num_chunks,
        fused_reduce=True,
        reinit_after_copy=True,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
    )
    _check_coordinates(
        result, K, rows, num_chunks=num_chunks, group_id=GROUP_ID, core_id=None
    )


@parametrize(
    K=[512, 1024, 2048],
    fused_e2e=[False, True],
    # A bf16 input becomes Float32 under the stock fill, the same variant as True.
    input_fp32=[True] if STOCK_DEST_FILL else [False, True],
)
def test_topk_xl_blaze_compat(K, fused_e2e, input_fp32):
    """Chained merges, copy reinit, and a partial/empty tail on two independent rows."""
    _run_test_topk(
        K,
        num_chunks=4,
        tail_elements=K // 2,
        num_rows=2,
        mode="signed",
        reinit_after_copy=True,
        fused_e2e=fused_e2e,
        blaze_compat=True,
        formats=InputOutputFormat(
            DataFormat.Float32 if input_fp32 else DataFormat.Float16_b,
            DataFormat.UInt32,
        ),
    )


@parametrize(K=[512, 1024, 2048], core_id=[0, 31])
def test_topk_xl_blaze_compat_pack_remove_msb(K, core_id):
    """PACK owns replay only after MATH has handed over the full DEST section."""
    result, rows = _run(
        K,
        num_rows=2,
        index_op=TopKXLIndexOp.RemoveMsb,
        core_id=core_id,
        blaze_compat=True,
    )
    _check_remove_msb(result, K, rows, core_id=core_id)


def test_topk_xl_pack_state_repeats():
    _run_test_topk(
        512,
        num_chunks=2,
        num_rows=1,
        loop_factor=2,
    )


# Copy-only: the topk_xl copy pair (unpack + math datacopy) alone, packed back per
# chunk, so the copy that feeds every sort above has its own perf number. Two chunks
# put a full chunk next to the tail. K // 2 + 7 takes the partial-tile path of the
# tail's first tile (K = 512, 1024) or of its second (K = 2048); K // 4 + 7 leaves
# K = 2048's second tile empty, the zero-element path. dest_acc No is the 16-bit Dest
# copy; it packs Float16_b, since a 16-bit Dest holds no 32-bit word to pack as UInt32.
TOPK_XL_COPY_SWEEP = dict(
    K=[512, 1024, 2048],
    tail_elements=lambda K: [K, K // 2 + 7] + ([K // 4 + 7] if K == 2048 else []),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
TOPK_XL_COPY_NUM_CHUNKS = 2


def _copy_formats(dest_acc):
    if dest_acc == DestAccumulation.Yes:
        return FORMATS
    return InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)


def _copy_golden(rows, K, num_chunks, tail_elements, output_format):
    """
    The copy result in packed order: each chunk's region holds its active elements,
    and every lane past them is -inf, which the copy writes instead of reading L1.
    A UInt32 pack reads the 32-bit Dest word, i.e. the bf16 bits in the high half.
    A Float32 copy keeps every bit.
    """
    region = _tiles_per_sequence(K) * ELEMENTS_PER_TILE
    golden = torch.full((rows.shape[0], num_chunks, region), float("-inf"))
    for c in range(num_chunks):
        active = K if c < num_chunks - 1 else tail_elements
        golden[:, c, :active] = rows[:, c * K : c * K + active]
    if output_format == DataFormat.Float32:
        return golden.flatten()
    golden = golden.flatten().to(torch.bfloat16)
    if output_format == DataFormat.UInt32:
        return (golden.view(torch.int16).to(torch.int64) & 0xFFFF) << 16
    return golden


def _run_test_topk_copy(
    K,
    tail_elements,
    dest_acc,
    *,
    formats=None,
    extra_templates=(),
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    formats = formats or _copy_formats(dest_acc)
    result, rows = _run(
        K,
        num_chunks=TOPK_XL_COPY_NUM_CHUNKS,
        tail_elements=tail_elements,
        mode="signed",
        copy_only=True,
        extra_templates=extra_templates,
        dest_acc=dest_acc,
        formats=formats,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
    if is_perf:
        return
    golden = _copy_golden(
        rows, K, TOPK_XL_COPY_NUM_CHUNKS, tail_elements, formats.output_format
    )
    res = torch.tensor(result, dtype=format_dict[formats.output_format])
    assert (
        res.numel() == golden.numel()
    ), f"result size {res.numel()} != expected {golden.numel()}"
    mismatch = (res != golden).nonzero().flatten()
    assert mismatch.numel() == 0, (
        f"{mismatch.numel()} copied lanes differ, first at {mismatch[:8].tolist()}: "
        f"got {res[mismatch[:8]].tolist()}, want {golden[mismatch[:8]].tolist()}"
    )


@skip_for_wormhole
@parametrize(**TOPK_XL_COPY_SWEEP)
def test_topk_xl_copy(K, tail_elements, dest_acc):
    _run_test_topk_copy(K, tail_elements, dest_acc)


@skip_for_wormhole
@parametrize(
    K=[512, 1024, 2048],
    tail_elements=lambda K: [K // 2 + 7] + ([K // 4 + 7] if K == 2048 else []),
)
def test_topk_xl_copy_float32_handoff(K, tail_elements):
    """
    A 32-bit tile unpacks straight to Dest. For a partial one, math first writes -inf
    padding to the same Dest tile, so it must send the tile's address only after that.
    The kernel asserts this order; the result alone does not show it.
    """
    if os.environ.get("TT_LLK_DISABLE_ASSERTS") == "1":
        pytest.skip("the hand-off order is only checked by an LLK_ASSERT")
    _run_test_topk_copy(
        K,
        tail_elements,
        DestAccumulation.Yes,
        formats=InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        extra_templates=[TOPK_XL_CHECK_COPY_HANDOFF()],
    )
