# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
SFPU topk_xl test (Quasar).

Input:  flat bf16 elements (elt a is at L1[2*a]); lanes outside a chunk's active elements hold bf16 -inf, which the
        A2D datacopy carries into 32-bit Dest as 0xFF800000 (Quasar has no topk_xl copy that pads them).
Output: per row, the result region as raw 32-bit words (packed Int32, read back as uint32):
- value word: bf16 in the high 16 bits, low 16 zero
- index word: the flat index (or the coordinate the index op reports)
- padding lane: high 16 bits of the value are 0xFF80 (bf16 -inf)

The fused words between a stamp and a split are key-encoded on Quasar (two's complement of the sign-magnitude
[bf16 | u16] word), so the flows that pack fused words (column rebuild) are decoded here before checking.
"""

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    TOPK_XL_INDEX_FORMAT,
    FoldLayout,
    SfpuModel,
    TopKStage,
    TopKXLSpec,
    get_golden,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    PerfRunType,
    TopKSortDirection,
    TopKXLChunkBaseMode,
    TopKXLIndexOp,
    TopKXLSortMode,
)
from helpers.param_config import parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    TILE_COUNT,
    TOPK_XL,
    TOPK_XL_QUASAR,
)
from helpers.utils import passed_test

ELEMENTS_PER_TILE = 1024
FACE_DIM = 16  # a tile is a 2x2 grid of 16x16 faces
ELEMENTS_PER_FACE = FACE_DIM * FACE_DIM
BF16_NEG_INF_HI16 = 0xFF80  # high 16 bits of bf16 -inf, padding
FP32_NEG_INF_WORD = 0xFF800000
INVALID_INDEX = 0xFFFFFFFF  # mark_neginf_indices marker
SEGMENT_CHUNKS = 32
COLUMN_ROWS = 64  # elements in one 64-row Dest column of a sequence
K_VALUES = [512, 1024, 2048]
# presorted=True feeds each chunk already sorted and skips the local sort, so the other phases are checked on their own.
PRESORTED = [False, True]
# Quasar has no UInt32 format: the result leaves Dest as Int32 and is reinterpreted as uint32 here.
FORMATS = InputOutputFormat(DataFormat.Float16_b, DataFormat.Int32)
VALUE_FORMAT = DataFormat.Float16_b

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
    Translate an add_lsb tile coordinate into the element's offset in the chunk:

        bits [4:0] row, bit [5] tile in sequence, bits [10:6] column
    """
    raw &= 0xFFFF
    row = raw & 0x1F
    tile = ((raw >> 5) & 0x1) if K == 2048 else 0
    column = (raw >> 6) & 0x1F

    face = (row // FACE_DIM) * 2 + (column // FACE_DIM)
    offset_in_face = (row % FACE_DIM) * FACE_DIM + (column % FACE_DIM)
    return tile * ELEMENTS_PER_TILE + face * ELEMENTS_PER_FACE + offset_in_face


def _index_to_chunk_offset(raw: int, K: int, row_major: bool = False) -> int:
    """add_lsb index field -> the element's offset in its chunk (row_major: already the offset, bits [10:0])."""
    return (raw & 0x7FF) if row_major else _decode_row_major(raw, K)


def _sort_position(dest_offset: int, K: int) -> int:
    """
    Position of a Dest word in the sequence the bitonic network sorts, 0 .. K-1. From the most significant field
    down: column bits [3:0], tile, row bit [4], column bit [4], row bits [3:0].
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


def _key_decode(word: int) -> int:
    """Quasar fused sort key (two's complement) -> sign-magnitude [bf16 | u16] word."""
    word &= 0xFFFFFFFF
    if word & 0x80000000:
        return 0x80000000 | ((-word) & 0x7FFFFFFF)
    return word


def _bitcast_float32(words: torch.Tensor) -> torch.Tensor:
    """Reinterpret integer bit patterns as float32."""
    return words.to(torch.int64).to(torch.int32).view(torch.float32)


def _distinct_bf16_from_hi16(hi16: torch.Tensor) -> torch.Tensor:
    """Turn uint16 into exactly-representable bf16 values as float32."""
    return _bitcast_float32(hi16.to(torch.int64) << 16)


def _words(result) -> torch.Tensor:
    """Packed Int32 result as uint32 words held in int64."""
    return torch.tensor(result, dtype=torch.int64) & 0xFFFFFFFF


def _make_row(search_len: int, seed: int, mode: str) -> torch.Tensor:
    """
    One row of `search_len` values as float32, seeded by row index.

    positive:    distinct, exactly-representable, all >= 1.0 (unambiguous top-k).
    signed:      distinct, spanning negatives and positives.
    random:      random bf16 (ties likely).
    planted:K    K distinct high values over a constant filler (any search_len).
    all_equal:   every key identical.
    zeros_win:   +0 lanes in chunk 0 win over an all-negative row (denormal-shaped fused words).
    subnormal:   positive bf16 subnormals among the winners, negatives below them (R11).
    """
    gen = torch.Generator().manual_seed(seed)
    if mode == "positive":
        hi16 = 0x3F80 + torch.randperm(search_len, generator=gen)
        return _distinct_bf16_from_hi16(hi16)
    if mode == "signed":
        n_neg = search_len // 2
        pos = 0x3F80 + torch.arange(search_len - n_neg)  # >= +1.0
        neg = 0xBF80 + torch.arange(n_neg)  # <= -1.0
        hi16 = torch.cat([pos, neg])[torch.randperm(search_len, generator=gen)]
        return _distinct_bf16_from_hi16(hi16)
    if mode == "random":
        return torch.randn(search_len, generator=gen).to(torch.bfloat16).float()
    if mode.startswith("planted:"):
        k = int(mode.split(":", 1)[1])
        row = torch.full((search_len,), 1.0, dtype=torch.float32)
        positions = torch.randperm(search_len, generator=gen)[:k]
        row[positions] = _distinct_bf16_from_hi16(
            0x4080 + torch.randperm(k, generator=gen)
        )
        return row
    if mode == "all_equal":
        return torch.full((search_len,), 3.0, dtype=torch.float32)
    if mode == "zeros_win":
        # Position 0 is excluded: its coordinate is 0, so its word would be indistinguishable from a flushed one.
        assert search_len % 2 == 0, f"{mode} expects num_chunks=2 with a full tail"
        chunk_len = search_len // 2
        vals = _distinct_bf16_from_hi16(
            0xBF80 + torch.randperm(search_len, generator=gen)
        )
        zero_pos = 1 + torch.randperm(chunk_len - 1, generator=gen)[: chunk_len // 2]
        vals[zero_pos] = 0.0
        return vals
    if mode == "subnormal":
        # Top half: 127 distinct positive subnormals plus distinct normals >= 1.0; bottom half: negatives. The top-K
        # set is exact whatever a subnormal compare does, since every subnormal (or a flushed +0) beats a negative.
        assert search_len % 2 == 0
        half = search_len // 2
        n_sub = min(127, half)
        sub = 0x0001 + torch.arange(n_sub)
        pos = 0x3F80 + torch.arange(half - n_sub)
        neg = 0xBF80 + torch.arange(search_len - half)
        hi16 = torch.cat([sub, pos, neg])[torch.randperm(search_len, generator=gen)]
        return _distinct_bf16_from_hi16(hi16)
    raise ValueError(f"unknown mode {mode}")


def _bf16_sm_key(value: float) -> int:
    """Sign-magnitude order of a bf16 value's bits (-0 sorts just below +0), the order the fused keys compare in."""
    hi16 = (
        int(torch.tensor(value, dtype=torch.float32).view(torch.int32)) >> 16
    ) & 0xFFFF
    return -(hi16 & 0x7FFF) - 1 if hi16 & 0x8000 else hi16


def _chunk_ascending(c, num_chunks, fused_e2e, terminal, sort_direction):
    """Direction the harness sorts chunk `c` in (mirrors topk_xl_quasar_test.cpp)."""
    if terminal:
        return sort_direction == TopKSortDirection.Ascending
    if fused_e2e:
        first = (c // SEGMENT_CHUNKS) * SEGMENT_CHUNKS
        last = min(first + SEGMENT_CHUNKS, num_chunks) - 1
        return (first == last and first > 0) if c == first else True
    return c > 0


def _presort(chunk: torch.Tensor, K: int, ascending: bool) -> torch.Tensor:
    """
    Place a chunk's K values so that sort position p holds the p-th value in the given direction: the run a local
    sort would leave. Ties are ordered by value only; the merge network keeps value order exact either way.
    """
    order = sorted(
        range(K), key=lambda i: _bf16_sm_key(float(chunk[i])), reverse=not ascending
    )
    pos_to_offset = sorted(range(K), key=lambda o: _sort_position(o, K))
    out = torch.empty_like(chunk)
    for p, i in enumerate(order):
        out[pos_to_offset[p]] = chunk[i]
    return out


def _build_input(K, num_chunks, tail_elements, num_rows, mode, chunk_ascending=None):
    """
    Flat bf16 input buffer and the per-row value tensor. Returns (src_A, rows_fp32).

    rows[r, c * K + o] is the value at offset o of chunk c, -inf for the tail's padding lanes, so an index
    chunk * K + offset reads its value directly. With `chunk_ascending` (presorted stimulus) each chunk is placed
    already sorted in that chunk's direction.
    """
    search_len = (num_chunks - 1) * K + tail_elements
    rows = torch.full((num_rows, num_chunks * K), float("-inf"), dtype=torch.float32)

    for r in range(num_rows):
        rows[r, :search_len] = _make_row(search_len, r, mode)
        if chunk_ascending is not None:
            for c in range(num_chunks):
                chunk = rows[r, c * K : (c + 1) * K]
                rows[r, c * K : (c + 1) * K] = _presort(chunk, K, chunk_ascending(c))

    return _l1_image(rows, K), rows


def _l1_image(rows, K):
    """The flat bf16 buffer the kernel reads: each chunk of each row in its own run of tiles, -inf past K."""
    num_rows, row_len = rows.shape
    chunks = rows.reshape(num_rows * (row_len // K), K)
    padding = _tiles_per_sequence(K) * ELEMENTS_PER_TILE - K
    padded = torch.nn.functional.pad(chunks, (0, padding), value=float("-inf"))
    return padded.flatten().to(torch.bfloat16)


def topk_xl_golden(rows, K):
    """
    The heavyweight golden's top-K of every row, run on the L1 buffer the kernel reads. Returns
    (indices, values), each [num_rows, K], best first.
    """
    num_rows, row_len = rows.shape
    region = _tiles_per_sequence(K) * ELEMENTS_PER_TILE
    regions = {}
    for stage, out_format in (
        (TopKStage.VALUES, DataFormat.Float32),
        (TopKStage.INDICES, TOPK_XL_INDEX_FORMAT),
    ):
        regions[stage] = (
            get_golden(TopKXLSpec(K, stage), QUASAR)
            .run(
                [_l1_image(rows, K)],
                VALUE_FORMAT,
                out_format,
                layout=FoldLayout(row_len // K),
                dest_acc=DestAccumulation.Yes,
                sfpu_model=SfpuModel.Simplified,
            )
            .reshape(num_rows, region)[:, :K]
        )
    return regions[TopKStage.INDICES].to(torch.int64), regions[TopKStage.VALUES]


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
    move_segment=False,
    presorted=False,
    loop_factor=1,
):
    """Stimulus and TestConfig kwargs for one variant. Returns (kwargs, rows)."""
    tail_elements = K if tail_elements is None else tail_elements
    tiles_per_seq = _tiles_per_sequence(K)
    fused_region_only = (
        index_op == TopKXLIndexOp.RemoveMsb and not fused_e2e and not fused_reduce
    ) or sort_mode == TopKXLSortMode.Columns
    result_tiles = (1 if fused_region_only else 2) * tiles_per_seq
    src_B = torch.zeros(ELEMENTS_PER_TILE, dtype=torch.bfloat16)

    terminal = index_op != TopKXLIndexOp.RowMajor and not fused_e2e and not fused_reduce
    chunk_ascending = (
        (lambda c: _chunk_ascending(c, num_chunks, fused_e2e, terminal, sort_direction))
        if presorted
        else None
    )
    src_A, rows = _build_input(
        K, num_chunks, tail_elements, num_rows, mode, chunk_ascending
    )

    config_kwargs = dict(
        test_name="sources/quasar/topk_xl_quasar_test.cpp",
        formats=FORMATS,
        templates=[
            # K=2048 unfused uses Dest tiles 0-7 (32-bit SyncFull). The kernel reads no sync state, and the harness
            # keeps the SFPU off the Dest dvalid chain, so Half sync (which flips only the FPU's section) is not swept.
            DEST_SYNC(DestSync.Full),
            LOOP_FACTOR(loop_factor),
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
            ),
            TOPK_XL_QUASAR(
                topk_xl_move_segment=move_segment, topk_xl_presorted=presorted
            ),
        ],
        runtimes=[
            TILE_COUNT(tile_cnt=num_rows * num_chunks * tiles_per_seq),
        ],
        variant_stimuli=StimuliConfig(
            src_A,
            FORMATS.input_format,
            src_B,
            FORMATS.input_format,
            FORMATS.output_format,
            tile_count_A=num_rows * num_chunks * tiles_per_seq,
            tile_count_B=1,
            tile_count_res=num_rows * result_tiles,
            # Read the packed words back verbatim; the default Int32 decode treats them as sign-magnitude.
            twos_complement=True,
        ),
        dest_acc=DestAccumulation.Yes,  # 32-bit fused value|index words in Dest.
        unpack_to_dest=False,
    )
    return config_kwargs, rows


def _variant(K, **kwargs):
    config_kwargs, rows = _variant_kwargs(K, **kwargs)
    # Through create_test_or_perf_config, not TestConfig directly: the kernel branches on PERF_RUN_TYPE
    # in every build, and this is what adds PERF_RUN_TYPE(L1_TO_L1) to the functional templates.
    config = create_test_or_perf_config(
        is_perf=False,
        run_types=[PerfRunType.L1_TO_L1],
        test_config_kwargs=config_kwargs,
    )
    return config, rows


def _run(K, **kwargs):
    """Build and run one variant. Returns (words, rows)."""
    config, rows = _variant(K, **kwargs)
    return _words(config.run().result), rows


def _run_perf(K, perf_report, run_types, loop_factor, **kwargs):
    """Time one variant. The config comes from _variant_kwargs, so perf measures what functional checks."""
    if perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    config_kwargs, _ = _variant_kwargs(K, loop_factor=loop_factor, **kwargs)
    create_test_or_perf_config(
        is_perf=True, run_types=list(run_types), test_config_kwargs=config_kwargs
    ).run(perf_report)


def _run_test_topk(
    K, compare_index_set=True, index_offset=0, flushes_subnormals=False, **kwargs
):
    """Build, run and check a variant that reports a flat index."""
    skip_if_direct_golden_unsupported("the heavyweight topk_xl golden")
    words, rows = _run(K, **kwargs)
    _check(
        words,
        K,
        rows,
        compare_index_set,
        index_offset=index_offset,
        flushes_subnormals=flushes_subnormals,
    )
    return words, rows


def _regions(words, K, row=0, num_regions=2):
    """One row's value and index regions as raw words, still in packed Dest order."""
    region = _tiles_per_sequence(K) * ELEMENTS_PER_TILE
    block = words[row * num_regions * region : (row + 1) * num_regions * region]
    return block[:region], block[region : 2 * region]


def _extract_hw_topk(words, K, num_rows, num_regions=2):
    """
    Per row, pair value[j] with index[j] and drop bf16 -inf padding lanes.
    Returns a list of (index_words, values_float32).
    """
    region = _tiles_per_sequence(K) * ELEMENTS_PER_TILE
    per_row = num_regions * region
    assert (
        words.numel() == num_rows * per_row
    ), f"result size {words.numel()} != expected {num_rows * per_row}"

    out = []
    for r in range(num_rows):
        block = words[r * per_row : (r + 1) * per_row]
        value_words = block[:region]
        index_words = block[region:] if num_regions == 2 else value_words
        finite = ((value_words >> 16) & 0xFFFF) != BF16_NEG_INF_HI16
        out.append((index_words[finite], _bitcast_float32(value_words[finite])))
    return out


def _check_values(r, hw_val, gold_val):
    """The returned values are the top-K, as a multiset: Dest lane order is internal."""
    assert passed_test(
        torch.sort(gold_val).values, torch.sort(hw_val).values, VALUE_FORMAT
    ), f"row {r}: top-K value mismatch"


def _check(words, K, rows, compare_index_set, index_offset=0, flushes_subnormals=False):
    """
    Exactly K finite lanes per row, K distinct indices, the top-K value multiset, and each index pointing at the
    value returned alongside it; `compare_index_set` also requires the exact top-K index set.

    `flushes_subnormals`: the unfused value region is moved with FP32-mode SFPLOAD/SFPSTORE, which flush a bf16
    subnormal to zero (as on Blackhole), so a subnormal input may come back as 0.0 alongside its exact index.
    """
    num_rows = rows.shape[0]
    gold_indices, gold_values = topk_xl_golden(rows, K)

    for r, (hw_idx, hw_val) in enumerate(_extract_hw_topk(words, K, num_rows)):
        assert (
            hw_idx.numel() == K
        ), f"row {r}: expected {K} finite top-K lanes, got {hw_idx.numel()}"

        hw_idx_list = [int(x) - index_offset for x in hw_idx.tolist()]
        assert len(set(hw_idx_list)) == K, f"row {r}: returned indices are not distinct"
        assert all(0 <= i < rows.shape[1] for i in hw_idx_list), (
            f"row {r}: indices outside the row after subtracting {index_offset}; "
            f"got {sorted(hw_idx_list)[:4]} .. {sorted(hw_idx_list)[-4:]}"
        )

        if compare_index_set:
            hw_set = set(hw_idx_list)
            gold_set = set(int(x) for x in gold_indices[r].tolist())
            assert hw_set == gold_set, (
                f"row {r}: top-K index set mismatch\n"
                f"  missing (in golden, not hw): {sorted(gold_set - hw_set)[:16]}\n"
                f"  extra   (in hw, not golden): {sorted(hw_set - gold_set)[:16]}"
            )

        _check_values(r, hw_val, gold_values[r])

        row = rows[r]
        for idx, val in zip(hw_idx_list, hw_val.tolist()):
            expected = float(row[idx])
            if flushes_subnormals and val == 0.0 and abs(expected) < 2.0**-126:
                continue
            assert expected == float(
                val
            ), f"row {r}: index {idx} value {val} != input {expected}"


def _check_coordinates(
    words,
    K,
    rows,
    num_chunks=1,
    group_id=0,
    group_shift=GROUP_SHIFT,
    core_id=None,
    row_major=False,
):
    """
    Index ops that report a per-chunk coordinate: index word is [group_id<<shift | core_id<<11 | coordinate].
    `core_id=None` skips the core_id check (a shift of 11 or less puts the group id over bits [15:11]).
    """
    num_rows = rows.shape[0]
    for r, (hw_iw, hw_val) in enumerate(_extract_hw_topk(words, K, num_rows)):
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

        row = rows[r]
        for p, v in zip(pos, hw_val.tolist()):
            candidates = [float(row[c * K + p]) for c in range(num_chunks)]
            assert (
                float(v) in candidates
            ), f"row {r}: coordinate {p} value {v} matches no chunk ({candidates})"

        _check_values(r, hw_val, torch.topk(row, K).values)


def _check_remove_msb(words, K, rows, core_id=0, row_major=False):
    """remove_msb_values: one region of [0 | core_id<<11 | coordinate] (decoded), coordinates the full 0..K-1 set."""
    for r, (fused, _) in enumerate(_extract_hw_topk(words, K, rows.shape[0], 1)):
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


def _check_mark_neginf(words, K, rows, tail_elements):
    """
    Classic single chunk with a partial tail: the K - tail -inf lanes of the sequence keep their -inf value and get
    the invalid index; every finite lane keeps a valid index (exact set and pairing checked by _check_partial).
    """
    for r in range(rows.shape[0]):
        value_words, index_words = _regions(words, K, row=r)
        seq_values = value_words[:K]
        seq_indices = index_words[:K]
        neg_inf = seq_values == FP32_NEG_INF_WORD
        n_neg_inf = int(torch.count_nonzero(neg_inf))
        assert (
            n_neg_inf == K - tail_elements
        ), f"row {r}: expected {K - tail_elements} -inf lanes in the survivor, got {n_neg_inf}"
        bad = seq_indices[neg_inf] != INVALID_INDEX
        assert not bool(bad.any()), (
            f"row {r}: {int(torch.count_nonzero(bad))} -inf lanes kept a valid index, e.g. "
            f"{[hex(int(x)) for x in seq_indices[neg_inf][bad][:4].tolist()]}"
        )
        finite_idx = seq_indices[~neg_inf]
        assert not bool(
            (finite_idx == INVALID_INDEX).any()
        ), f"row {r}: a finite lane was marked invalid"
        idx = sorted(int(x) for x in finite_idx.tolist())
        expected = [o for o in range(K) if float(rows[r, o]) != float("-inf")]
        assert (
            idx == expected
        ), f"row {r}: finite indices are not the offsets holding finite values"
        row = rows[r]
        for i, v in zip(
            finite_idx.tolist(), _bitcast_float32(seq_values[~neg_inf]).tolist()
        ):
            assert float(row[int(i)]) == float(
                v
            ), f"row {r}: index {i} not paired with its value {v}"


# ---------------------------------------------------------------------------------------------------------------------
# Classic (topk_large_indices op path): column-major stamp -> local sort -> row-major split per chunk -> unfused
# merge/rebuild -> mark -inf indices. num_rows=2 covers the row loop and the chunk_base reset between rows.
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.quasar
@parametrize(
    K=K_VALUES,
    num_chunks=[1, 2, 4],
    partial_tail=[False, True],
    presorted=PRESORTED,
)
def test_topk_xl_classic(
    K,
    num_chunks,
    partial_tail,
    presorted,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    tail = (K // 2) if partial_tail else K
    variant = dict(
        num_chunks=num_chunks, tail_elements=tail, num_rows=2, presorted=presorted
    )
    if is_perf:
        _run_perf(K, perf_report, run_types, loop_factor, **variant)
        return
    if num_chunks == 1 and partial_tail:
        # Fewer than K valid elements: the survivor keeps -inf lanes, which mark_neginf_indices must invalidate.
        words, rows = _run(K, **variant)
        _check_mark_neginf(words, K, rows, tail)
        return
    _run_test_topk(K, **variant)


# signed: distinct values spanning both signs (negative fused keys and fp32 values); random: ties, so only K
# distinct indices and the value multiset are checked; subnormal: bf16 subnormal winners through the unfused fp32
# compare (R11).
@pytest.mark.quasar
@parametrize(K=K_VALUES, mode=["signed", "random", "subnormal"], presorted=PRESORTED)
def test_topk_xl_input_modes(K, mode, presorted):
    _run_test_topk(
        K,
        num_chunks=2,
        mode=mode,
        compare_index_set=(mode != "random"),
        flushes_subnormals=(mode == "subnormal"),
        presorted=presorted,
    )


@pytest.mark.quasar
@parametrize(K=K_VALUES, presorted=PRESORTED)
def test_topk_xl_all_equal(K, presorted):
    """Every key identical: every compare-exchange resolves on the index bits."""
    words, rows = _run(K, mode="all_equal", presorted=presorted)
    hw_idx, hw_val = _extract_hw_topk(words, K, 1)[0]

    idx = sorted(int(i) for i in hw_idx.tolist())
    assert idx == list(range(K)), "all-equal row did not return 0..K-1"
    assert (hw_val == rows[0][0].item()).all(), "all-equal row returned a changed value"


@pytest.mark.quasar
@parametrize(
    K=K_VALUES,
    core_id=[0, 31],
    # 11 puts the group id over the core_id field; 20 places it above bit 16 (the shift may be 0..31).
    group_shift=lambda core_id: [16, 11, 20] if core_id == 0 else [16],
)
def test_topk_xl_separate_indices(K, core_id, group_shift):
    words, rows = _run(
        K,
        index_op=TopKXLIndexOp.Separate,
        group_id=GROUP_ID,
        group_shift=group_shift,
        core_id=core_id,
        presorted=True,
    )
    _check_coordinates(
        words,
        K,
        rows,
        group_id=GROUP_ID,
        group_shift=group_shift,
        core_id=core_id if group_shift > CORE_ID_SHIFT else None,
    )


@pytest.mark.quasar
@parametrize(K=K_VALUES, lsb_row_major=[False, True])
def test_topk_xl_remove_msb(K, lsb_row_major):
    core_id = 31 if lsb_row_major else 0
    words, rows = _run(
        K,
        index_op=TopKXLIndexOp.RemoveMsb,
        core_id=core_id,
        lsb_row_major=lsb_row_major,
        presorted=True,
    )
    _check_remove_msb(words, K, rows, core_id=core_id, row_major=lsb_row_major)


# 0x1F800 is nonzero in both halves and a multiple of every K; each init flavour composes it differently.
@pytest.mark.quasar
@parametrize(K=K_VALUES, chunk_base_mode=list(TopKXLChunkBaseMode))
def test_topk_xl_chunk_base(K, chunk_base_mode):
    chunk_base = 0x1F800
    _run_test_topk(
        K,
        num_chunks=2,
        num_rows=2,
        chunk_base_mode=chunk_base_mode,
        chunk_base=chunk_base,
        index_offset=chunk_base,
        presorted=True,
    )


def _positional_rank(values, descending):
    order = torch.argsort(-values if descending else values, stable=True)
    rank = torch.empty(order.numel(), dtype=torch.int64)
    rank[order] = torch.arange(order.numel())
    return rank


@pytest.mark.quasar
@parametrize(K=K_VALUES, fused=[False, True], presorted=PRESORTED)
def test_topk_xl_rebuild_ascending(K, fused, presorted):
    """
    rebuild(ascending=true) against the descending run: the same top-K, each lane holding the same rank counted from
    the opposite end. fused=False is the unfused (classic) rebuild, fused=True the fused rebuild (fused_e2e).
    """
    skip_if_direct_golden_unsupported("the heavyweight topk_xl golden")
    kwargs = dict(num_chunks=2, fused_e2e=fused, presorted=presorted)
    desc_cfg, rows = _variant(K, sort_direction=TopKSortDirection.Descending, **kwargs)
    asc_cfg, _ = _variant(K, sort_direction=TopKSortDirection.Ascending, **kwargs)
    # Build both before running either: under --compile-producer run() skips after the first build.
    desc_cfg.prepare()
    asc_cfg.prepare()
    desc, asc = _words(desc_cfg.run().result), _words(asc_cfg.run().result)

    _check(desc, K, rows, compare_index_set=True)
    _check(asc, K, rows, compare_index_set=True)

    (_, desc_val), (_, asc_val) = (
        _extract_hw_topk(desc, K, 1)[0],
        _extract_hw_topk(asc, K, 1)[0],
    )
    differs = _positional_rank(desc_val, descending=True) != _positional_rank(
        asc_val, descending=False
    )
    mismatch = int(torch.count_nonzero(differs))
    assert mismatch == 0, (
        f"ascending rebuild is not the mirror of the descending one: {mismatch}/{K} lanes differ, first at lane "
        f"{int(differs.nonzero()[0])}"
    )


def _check_zero_winners(words, K, rows, decode_index):
    """zeros_win: every zero lane comes back with its own coordinate."""
    hw_iw, hw_val = _extract_hw_topk(words, K, 1)[0]
    assert hw_iw.numel() == K, f"expected {K} lanes, got {hw_iw.numel()}"
    row = rows[0]
    expected = {p for p in range(K) if float(row[p]) == 0.0}
    assert expected, "stimulus produced no zeros"
    zero_lane = hw_val == 0.0
    n_zero = int(torch.count_nonzero(zero_lane))
    assert n_zero == len(
        expected
    ), f"expected {len(expected)} zero-valued lanes in the top-K, got {n_zero}"
    got = {decode_index(int(x)) for x in hw_iw[zero_lane].tolist()}
    assert got == expected, (
        f"zero-valued winners lost their indices: missing {sorted(expected - got)[:8]}, "
        f"unexpected {sorted(got - expected)[:8]}"
    )


# +0 winners make the fused word's value half 0x0000: denormal-shaped keys, which the key encoding and the transposes
# must carry bit-exactly (R1 keys_denormal_word, R2). There is no -0.0 counterpart: the 32-bit-Dest A2D datacopy is an
# ELWADD, which turns -0.0 into +0.0 before the stamp, so a -0.0 stimulus would run this same Dest content.
@pytest.mark.quasar
@parametrize(K=K_VALUES, presorted=PRESORTED)
def test_topk_xl_zero_fused_word(K, presorted):
    words, rows = _run(
        K,
        num_chunks=2,
        mode="zeros_win",
        presorted=presorted,
        fused_reduce=True,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
    )
    _check_zero_winners(
        words, K, rows, lambda w: _decode_row_major(w & ((1 << GROUP_SHIFT) - 1), K)
    )


@pytest.mark.quasar
@parametrize(K=K_VALUES, num_chunks=[2, 4], presorted=PRESORTED)
def test_topk_xl_fused_reduce(K, num_chunks, presorted):
    """Fused merge/rebuild (operand one sequence away), then the generic split."""
    words, rows = _run(
        K,
        num_chunks=num_chunks,
        presorted=presorted,
        fused_reduce=True,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
    )
    _check_coordinates(
        words, K, rows, num_chunks=num_chunks, group_id=GROUP_ID, core_id=None
    )


@pytest.mark.quasar
@parametrize(K=K_VALUES, num_chunks=[2, 4, 32], presorted=PRESORTED)
def test_topk_xl_fused_e2e(
    K,
    num_chunks,
    presorted,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """
    Fused end to end: runtime chunk-id stamp (ids 0 .. num_chunks-1 into bits [15:11]), fused merge/rebuild, one
    row-major global split. num_chunks=32 covers the full 5-bit id range.
    """
    mode = f"planted:{K}" if num_chunks * K > 16384 else "positive"
    variant = dict(
        num_chunks=num_chunks, fused_e2e=True, mode=mode, presorted=presorted
    )
    if is_perf:
        _run_perf(K, perf_report, run_types, loop_factor, **variant)
        return
    _run_test_topk(K, **variant)


@pytest.mark.quasar
@parametrize(K=K_VALUES, seg_base_chunks=[32, 96, 160])
def test_topk_xl_fused_e2e_segment_base(K, seg_base_chunks):
    """A runtime seg_base (a multiple of 32 * K) is OR'd into every decoded index."""
    seg_base = seg_base_chunks * K
    _run_test_topk(
        K,
        num_chunks=4,
        fused_e2e=True,
        seg_base=seg_base,
        index_offset=seg_base,
        presorted=True,
    )


@pytest.mark.quasar
@parametrize(K=K_VALUES, with_seg_base=[False, True], presorted=PRESORTED)
def test_topk_xl_fused_e2e_partial_tail(K, with_seg_base, presorted):
    """-inf padded tail lanes (negative keys) sort last and never win, with and without a segment base."""
    seg_base = (32 * K) if with_seg_base else 0
    _run_test_topk(
        K,
        num_chunks=3,
        tail_elements=K // 2 + 17,
        fused_e2e=True,
        seg_base=seg_base,
        index_offset=seg_base,
        presorted=presorted,
    )


@pytest.mark.quasar
@parametrize(K=[512, 2048])
def test_topk_xl_fused_e2e_zero_word(K):
    """Zero-valued winners through the runtime stamp and the global split."""
    (K,) = K
    _run_test_topk(K, num_chunks=2, mode="zeros_win", fused_e2e=True, presorted=True)


@pytest.mark.quasar
@parametrize(K=[512, 2048], mode=["signed", "random"])
def test_topk_xl_fused_e2e_signed(K, mode):
    """Negative fused keys carrying runtime stamps order correctly."""
    _run_test_topk(
        K,
        num_chunks=2,
        mode=mode,
        fused_e2e=True,
        compare_index_set=(mode == "signed"),
        presorted=True,
    )


@pytest.mark.quasar
def test_topk_xl_fused_e2e_two_rows():
    """Row-loop re-entry after a global split: no LREG12 residue leaks into the next row."""
    _run_test_topk(1024, num_chunks=4, num_rows=2, fused_e2e=True, presorted=True)


@pytest.mark.quasar
@parametrize(K=[512, 2048], presorted=PRESORTED)
def test_topk_xl_fused_e2e_single_chunk(K, presorted):
    """The global split straight after a descending local sort (or a presorted chunk), no merge in between."""
    _run_test_topk(K, num_chunks=1, fused_e2e=True, presorted=presorted)


# More than 32 chunks: two fused segments, the second built at Dest tile 2 * tps (K = 2048: tiles 4-7), split with
# seg_base = 32 * K and merged unfused into the first (incoming operand at rows 256-511 for K = 2048).
@pytest.mark.quasar
@parametrize(
    K=[512, 2048],
    num_chunks=lambda K: [40, 64] if K == 512 else [33],
    presorted=PRESORTED,
)
def test_topk_xl_fused_segmented(K, num_chunks, presorted):
    _run_test_topk(
        K,
        num_chunks=num_chunks,
        fused_e2e=True,
        mode=f"planted:{K}",
        presorted=presorted,
    )


@pytest.mark.quasar
@parametrize(K=[512, 1024])
def test_topk_xl_local_sort_generic(K):
    """The local_sort_generic wrapper entry (no early exit)."""
    (K,) = K
    _run_test_topk(K, num_rows=2, sort_mode=TopKXLSortMode.Generic)


@pytest.mark.quasar
@parametrize(K=K_VALUES, fused=[False, True])
def test_topk_xl_reinit_after_copy(K, fused):
    """Merge stages entered through the post-copy reinit entry points instead of a full init."""
    if not fused:
        _run_test_topk(
            K, num_chunks=2, num_rows=2, reinit_after_copy=True, presorted=True
        )
        return
    words, rows = _run(
        K,
        num_chunks=2,
        fused_reduce=True,
        reinit_after_copy=True,
        presorted=True,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
    )
    _check_coordinates(words, K, rows, num_chunks=2, group_id=GROUP_ID, core_id=None)


def _sorted_sequence(K, **kwargs):
    """
    Single-chunk Separate run: the K-element sequence the local sort left in Dest, by sort position:
    sequence[p] = (bf16 high 16, chunk offset). Asserts the value/offset pairing.
    """
    words, rows = _run(
        K,
        index_op=TopKXLIndexOp.Separate,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
        **kwargs,
    )
    value_words, index_words = _regions(words, K)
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
        assert (
            int(row[offset].view(torch.int32)) >> 16
        ) & 0xFFFF == hi16, f"sort position {position} reports offset {offset}, which does not hold the value alongside it"
    return [sequence[p] for p in range(K)]


@pytest.mark.quasar
@parametrize(
    K=K_VALUES,
    sort_direction=list(TopKSortDirection),
    move_segment=lambda K: [False, True] if K == 2048 else [False],
    presorted=PRESORTED,
)
def test_topk_xl_local_sort_order(
    K,
    sort_direction,
    move_segment,
    presorted,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """
    local_sort leaves the whole sequence sorted in Dest (presorted: the stamp and split keep a sorted run intact).
    move_segment (K = 2048) moves the sorted tiles 0-3 to 4-7 (MoveSegmentResult, rows 256-511) before the split.
    """
    if is_perf:
        # The same single-chunk Separate variant _sorted_sequence builds.
        _run_perf(
            K,
            perf_report,
            run_types,
            loop_factor,
            index_op=TopKXLIndexOp.Separate,
            group_id=GROUP_ID,
            group_shift=GROUP_SHIFT,
            sort_direction=sort_direction,
            move_segment=move_segment,
            presorted=presorted,
        )
        return
    values = [
        hi16
        for hi16, _ in _sorted_sequence(
            K,
            sort_direction=sort_direction,
            move_segment=move_segment,
            presorted=presorted,
        )
    ]
    ascending = sort_direction == TopKSortDirection.Ascending
    inversions = [p for p in range(K - 1) if (values[p] < values[p + 1]) != ascending]
    assert not inversions, (
        f"Dest is not {'ascending' if ascending else 'descending'} in sort-position order: {len(inversions)} "
        f"inversions, first between positions {inversions[0]} and {inversions[0] + 1}"
    )


# early exit stops after the per-column len-64 builds: each 64-element column is sorted on its own. K=2048 alternates
# column directions; K=1024, a single column pair, does not.
@pytest.mark.quasar
@parametrize(K=[1024, 2048], sort_direction=list(TopKSortDirection))
def test_topk_xl_local_sort_early_exit(K, sort_direction):
    sequence = _sorted_sequence(
        K, sort_mode=TopKXLSortMode.EarlyExitK64, sort_direction=sort_direction
    )

    members = {}
    for offset in range(K):
        members.setdefault(_sort_position(offset, K) // COLUMN_ROWS, set()).add(offset)

    ascending = sort_direction == TopKSortDirection.Ascending
    for column, expected in sorted(members.items()):
        entries = sequence[COLUMN_ROWS * column : COLUMN_ROWS * (column + 1)]
        values = [hi16 for hi16, _ in entries]
        column_ascending = ascending != (K == 2048 and column % 2 == 1)
        assert values == sorted(
            values, reverse=not column_ascending
        ), f"column {column} is not sorted {'ascending' if column_ascending else 'descending'}"
        assert {
            offset for _, offset in entries
        } == expected, f"column {column} does not hold the elements it started with"


# The topk_large_indices column body: each 64-element column keeps the top 64 of its members over all chunks. The
# packed tile holds key-encoded fused words, decoded here.
@pytest.mark.quasar
@parametrize(num_chunks=[2, 4], sort_direction=list(TopKSortDirection))
def test_topk_xl_rebuild_columns(num_chunks, sort_direction):
    K = 1024
    words, rows = _run(
        K,
        num_chunks=num_chunks,
        sort_mode=TopKXLSortMode.Columns,
        sort_direction=sort_direction,
    )
    assert (
        words.numel() == ELEMENTS_PER_TILE
    ), f"expected one fused tile, got {words.numel()} words"
    decoded = [_key_decode(int(w)) for w in words.tolist()]
    row = rows[0]
    hi16 = lambda w: (w >> 16) & 0xFFFF
    row_hi16 = [(int(v) >> 16) & 0xFFFF for v in row.view(torch.int32).tolist()]

    columns = {}
    for offset in range(K):
        position = _sort_position(offset, K)
        columns.setdefault(position // COLUMN_ROWS, []).append((position, offset))

    ascending = sort_direction == TopKSortDirection.Ascending
    for column, members in sorted(columns.items()):
        sequence = [decoded[offset] for _, offset in sorted(members)]
        values = [hi16(w) for w in sequence]
        assert values == sorted(
            values, reverse=not ascending
        ), f"column {column} is not sorted {'ascending' if ascending else 'descending'}"
        candidates = [
            row_hi16[c * K + offset] for _, offset in members for c in range(num_chunks)
        ]
        assert (
            sorted(values, reverse=True)
            == sorted(candidates, reverse=True)[:COLUMN_ROWS]
        ), f"column {column} does not hold the top 64 of its members"
        for w in sequence:
            offset = _index_to_chunk_offset(w & 0xFFFF, K)
            assert (
                _sort_position(offset, K) // COLUMN_ROWS == column
            ), f"column {column} holds offset {offset} from another column"
            assert hi16(w) in {
                row_hi16[c * K + offset] for c in range(num_chunks)
            }, f"column {column}: index of offset {offset} is not paired with its value"


# row_major stamps each element's chunk offset instead of the tile coordinate; core_id keeps bits [15:11].
@pytest.mark.quasar
@parametrize(K=K_VALUES, core_id=[0, 31])
def test_topk_xl_add_lsb_indices_row_major(K, core_id):
    words, rows = _run(
        K,
        index_op=TopKXLIndexOp.Separate,
        group_id=GROUP_ID,
        group_shift=GROUP_SHIFT,
        core_id=core_id,
        lsb_row_major=True,
        presorted=True,
    )
    _check_coordinates(
        words, K, rows, group_id=GROUP_ID, core_id=core_id, row_major=True
    )
