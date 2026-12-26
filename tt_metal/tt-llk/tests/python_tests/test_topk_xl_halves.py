# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
topk_xl halves / quarters test (Blackhole): ckernel_sfpu_topk_xl_halves.h and
ckernel_sfpu_topk_xl_quarters.h.

These build one sorted 2048-element list out of parts sorted separately:

- halves:   two 1024-element chunks, each stamped with its index base, sorted by
            `_topk_xl_local_sort_ool_<1024>` in opposite directions and run through
            `_topk_xl_half_prep_`, then `_topk_xl_combine_halves_` sorts all 2048.
- quarters: four 512-element chunks sorted by `_topk_xl_local_sort_ool_<512>` in
            alternating directions; `_topk_xl_combine_quarters_` turns each pair into
            a prepared half (the two halves in opposite directions), then
            `_topk_xl_combine_halves_` sorts all 2048.
- local_sort: `_topk_xl_local_sort_ool_<K>` alone, each chunk in its own tile.

Golden
------
Every Dest word is the fused [bf16 value | u16 index], the index being the stamp
`(core_id << 11) | (chunk * K + offset in chunk)`. The kernels sort these words as
numbers: the expected list is all words of the list, ordered by their value as fp32
(the bf16 value, ties broken by the index bits), ascending or descending. The list is
then laid out in Dest in the stock topk_xl order: sort position p of the word at
packed offset (tile, row, column) is the bit permutation below (`_sort_position`).
The result is compared word for word, so the values, the indices and the order are
all checked.
"""

import struct

import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, DestSync
from helpers.param_config import parametrize
from helpers.perf.blaze import execute_llk
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import DEST_SYNC, TILE_COUNT, TOPK_XL_HALVES

pytestmark = [skip_for_wormhole, skip_for_quasar]

ELEMENTS_PER_TILE = 1024
FACE_DIM = 16
ELEMENTS_PER_FACE = FACE_DIM * FACE_DIM
# Faces 2 and 3 of a K = 512 tile: the copy fills them with bf16 -inf and nothing stamps them.
NEG_INF_WORD = 0xFF800000
FORMATS = InputOutputFormat(DataFormat.Float16_b, DataFormat.UInt32)
CORE_ID_SHIFT = 11
NEG_ZERO_BF16 = 0x8000


def _chunking(mode, k, num_chunks):
    """(chunk length, chunk count) of a mode."""
    if mode == "halves":
        return 1024, 2
    if mode == "quarters":
        return 512, 4
    return k, num_chunks


def _sort_position(offset, K):
    """
    Sort position, 0 .. K-1, of the Dest word at packed `offset` of a K-element list.

    From the most significant bit down the position is: column bits [3:0], tile,
    row bit 4, column bit 4, row bits [3:0]. K = 1024 has no tile bit and K = 512 no
    row bit 4 either (it keeps its list in faces 0 and 1).
    """
    tile, within_tile = divmod(offset, ELEMENTS_PER_TILE)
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


def _as_fp32(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def _values_hi16(n, seed, stimulus):
    """
    n bf16 bit patterns, as ints. None is NaN or Inf; only "zeros" has +-0.

    "signed":     distinct, half of them negative, so the sort order is the value order.
    "duplicates": eight distinct values of both signs, repeated, so almost every
                  compare is decided by the index half of the word.
    "zeros":      "signed" with half of the values replaced by +0 or -0. A zero value
                  makes the fused word an fp32 denormal (0x0000xxxx), so these words
                  are ordered by their index bits alone, which must survive.
    """
    gen = torch.Generator().manual_seed(seed)
    if stimulus == "signed":
        n_neg = n // 2
        pos = 0x3F80 + torch.arange(n - n_neg)
        neg = 0xBF80 + torch.arange(n_neg)
        return torch.cat([pos, neg])[torch.randperm(n, generator=gen)].tolist()
    if stimulus == "duplicates":
        palette = torch.tensor(
            [0x3F80, 0x4000, 0x4040, 0x4120, 0xBF80, 0xC000, 0xC040, 0xC120]
        )
        return palette[torch.randint(0, len(palette), (n,), generator=gen)].tolist()
    if stimulus == "zeros":
        values = torch.tensor(_values_hi16(n, seed, "signed"))
        zero_at = torch.randperm(n, generator=gen)[: n // 2]
        values[zero_at] = torch.tensor([0x0000, NEG_ZERO_BF16])[
            torch.randint(0, 2, (len(zero_at),), generator=gen)
        ]
        return values.tolist()
    raise ValueError(f"unknown stimulus {stimulus}")


def _variant_kwargs(
    mode,
    *,
    k=1024,
    num_chunks=1,
    first_ascending=True,
    half_first_ascending=True,
    ascending=True,
    core_id=0,
    stimulus="signed",
    seed=0,
):
    chunk_k, chunks = _chunking(mode, k, num_chunks)
    hi16 = _values_hi16(chunk_k * chunks, seed, stimulus)

    # Chunk c occupies the first chunk_k elements of input tile c.
    src = torch.zeros(chunks * ELEMENTS_PER_TILE, dtype=torch.int32)
    for c in range(chunks):
        start = c * ELEMENTS_PER_TILE
        src[start : start + chunk_k] = torch.tensor(
            hi16[c * chunk_k : (c + 1) * chunk_k], dtype=torch.int32
        )
    src_A = (src << 16).view(torch.float32).to(torch.bfloat16)
    src_B = torch.zeros(ELEMENTS_PER_TILE, dtype=torch.bfloat16)

    result_tiles = chunks if mode == "local_sort" else 2
    config_kwargs = dict(
        test_name="sources/topk_xl_halves_test.cpp",
        formats=FORMATS,
        templates=[
            DEST_SYNC(DestSync.Full),  # fp32 Dest tiles 0-7
            TOPK_XL_HALVES(
                halves_mode=mode,
                halves_k=chunk_k,
                halves_num_chunks=chunks,
                halves_first_ascending=first_ascending,
                halves_half_first_ascending=half_first_ascending,
                halves_ascending=ascending,
                halves_core_id=core_id,
            ),
        ],
        runtimes=[TILE_COUNT(tile_cnt=chunks)],
        variant_stimuli=StimuliConfig(
            src_A,
            FORMATS.input_format,
            src_B,
            FORMATS.input_format,
            FORMATS.output_format,
            tile_count_A=chunks,
            tile_count_B=1,
            tile_count_res=result_tiles,
        ),
        dest_acc=DestAccumulation.Yes,  # 32-bit fused value|index words in Dest.
        unpack_to_dest=False,
    )
    # The bf16 copy into Dest turns -0 into +0 before anything is stamped or sorted,
    # so a -0 input becomes the positive denormal word 0x0000xxxx.
    words = [
        ((0 if h == NEG_ZERO_BF16 else h) << 16) | (core_id << CORE_ID_SHIFT) | position
        for position, h in enumerate(hi16)
    ]
    return config_kwargs, words, chunk_k


def _golden(words, K, ascending):
    """The K words sorted as fp32 numbers, placed at their Dest offsets (len K)."""
    ordered = sorted(words, key=_as_fp32, reverse=not ascending)
    return [ordered[_sort_position(offset, K)] for offset in range(len(words))]


def _compare(got, expected, what):
    mismatches = [i for i, (g, e) in enumerate(zip(got, expected)) if g != e]
    if not mismatches:
        return
    same_words = sorted(got) == sorted(expected)
    first = mismatches[0]
    raise AssertionError(
        f"{what}: {len(mismatches)}/{len(expected)} words differ; first at packed offset "
        f"{first}: got {got[first]:#010x}, expected {expected[first]:#010x}. "
        + (
            "The output holds the right words in the wrong order."
            if same_words
            else "The output does not hold the input words."
        )
    )


def _run(
    mode,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    **kwargs,
):
    config_kwargs, words, chunk_k = _variant_kwargs(mode, **kwargs)
    outcome = execute_llk(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        test_config_kwargs=config_kwargs,
    )
    if is_perf:
        return
    result = [int(w) & 0xFFFFFFFF for w in outcome.result]

    if mode == "local_sort":
        first_ascending = kwargs.get("first_ascending", True)
        for c in range(len(words) // chunk_k):
            chunk_words = words[c * chunk_k : (c + 1) * chunk_k]
            expected = _golden(chunk_words, chunk_k, first_ascending != (c % 2 == 1))
            expected += [NEG_INF_WORD] * (ELEMENTS_PER_TILE - chunk_k)
            tile = result[c * ELEMENTS_PER_TILE : (c + 1) * ELEMENTS_PER_TILE]
            _compare(tile, expected, f"local_sort<{chunk_k}> chunk {c}")
    else:
        expected = _golden(words, 2048, kwargs.get("ascending", True))
        _compare(result[:2048], expected, f"{mode} -> 2048")


@parametrize(
    K=[512, 1024],
    first_ascending=[True, False],
    stimulus=["signed", "duplicates", "zeros"],
)
def test_topk_xl_halves_local_sort(K, first_ascending, stimulus):
    """`_topk_xl_local_sort_ool_<K>` on two tiles, one per direction."""
    _run(
        "local_sort",
        k=K,
        num_chunks=2,
        first_ascending=first_ascending,
        stimulus=stimulus,
        core_id=3,
    )


@parametrize(
    first_ascending=[True, False],
    ascending=[True, False],
    stimulus=["signed", "duplicates", "zeros"],
    core_id=lambda stimulus: [0, 31] if stimulus == "signed" else [7],
)
def test_topk_xl_combine_halves(first_ascending, ascending, stimulus, core_id):
    """Two 1024 halves sorted in opposite directions -> one sorted 2048 list."""
    _run(
        "halves",
        first_ascending=first_ascending,
        ascending=ascending,
        stimulus=stimulus,
        core_id=core_id,
    )


@parametrize(
    first_ascending=[True, False],
    half_first_ascending=[True, False],
    ascending=[True, False],
    stimulus=lambda first_ascending, half_first_ascending, ascending: (
        ["signed", "duplicates", "zeros"]
        if first_ascending and half_first_ascending and ascending
        else ["signed"]
    ),
)
def test_topk_xl_combine_quarters(
    first_ascending, half_first_ascending, ascending, stimulus
):
    """Four 512 quarters -> two prepared halves -> one sorted 2048 list."""
    _run(
        "quarters",
        first_ascending=first_ascending,
        half_first_ascending=half_first_ascending,
        ascending=ascending,
        stimulus=stimulus,
        core_id=1,
    )
