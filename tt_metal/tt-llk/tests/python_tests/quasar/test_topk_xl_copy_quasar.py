# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""
Quasar LLK tests for the TopK-XL partial-tile copy pair:
  _llk_unpack_topk_xl_copy_init_ / _llk_unpack_topk_xl_copy_
  _llk_math_topk_xl_copy_init_   / _llk_math_topk_xl_copy_

Covers both:
  * 16-bit SrcA path (Float16_b) into 16-bit and 32-bit Dest
  * 32-bit unpack-to-dest paths (Float32, Int32) into 32-bit Dest across SyncFull and SyncHalf

All zero-element L1 tiles are poisoned with finite positive sentinels so tests verify that
elements_this_tile == 0 fills Dest directly with -inf without reading L1, while active partial
tiles (1..1023) model the producer-side L1 -inf tail fill used with Quasar's full-tile copy MOP.
"""

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, DestSync, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import DEST_SYNC, TILE_COUNT, TOPK_XL

ELEMENTS_PER_TILE = 1024
FP32_NEGINF_BITS = 0xFF800000


def _tiles_per_sequence(K: int) -> int:
    return (K + ELEMENTS_PER_TILE - 1) // ELEMENTS_PER_TILE


def _chunk_active(chunk: int, K: int, num_chunks: int, tail_elements: int) -> int:
    if num_chunks == 3:
        if chunk == 0:
            return tail_elements
        if chunk == 1:
            return K
        return 0
    return tail_elements if chunk + 1 == num_chunks else K


def _is_32bit_format(fmt: DataFormat) -> bool:
    return fmt in (DataFormat.Float32, DataFormat.Int32)


def _make_poisoned_input(
    K: int, num_chunks: int, tail_elements: int, input_format: DataFormat
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build flat input buffer matching Quasar's L1-padded partial-tile contract:
      - active lanes hold distinct values in input_format (with full 23-bit mantissa for Float32)
      - for active partial tiles (1..1023 elements in the tile), the producer pads the contiguous
        tail [tile_active .. 1023] in L1 with -inf so unpack runs the full-tile copy MOP
      - for zero-element tiles (0 elements in the tile), all 1024 L1 lanes remain poisoned with
        a finite positive sentinel so tests verify elements_this_tile == 0 never reads L1.
    Returns (src_A_typed, golden_typed_flat).
    """
    tiles_per_seq = _tiles_per_sequence(K)
    region = tiles_per_seq * ELEMENTS_PER_TILE
    torch_dtype = format_dict[input_format]
    gen = torch.Generator().manual_seed(42)

    if input_format == DataFormat.Int32:
        # Distinct 32-bit bit patterns (e.g. fused [bf16 | u16] words); inactive lanes get 0xFF800000.
        poison_i32 = 0x44424000  # +777.0f bits
        neginf_i32 = -0x00800000  # 0xFF800000 as signed int32
        src_chunks = torch.full((num_chunks, region), poison_i32, dtype=torch.int32)
        golden_chunks = torch.full((num_chunks, region), neginf_i32, dtype=torch.int32)
        for c in range(num_chunks):
            active = _chunk_active(c, K, num_chunks, tail_elements)
            if active > 0:
                perm = torch.randperm(active, generator=gen, dtype=torch.int32)
                vals = (0x3F000000 + ((perm & 0x7FF) << 12) + perm).to(torch.int32)
                src_chunks[c, :active] = vals
                golden_chunks[c, :active] = vals
                # Producer pads the partial tile's inactive tail [active .. tile_end) in L1;
                # any trailing empty tile (e.g. tile 1 of K=2048 when active <= 1024) stays poisoned.
                pad_end = (
                    (active + ELEMENTS_PER_TILE - 1) // ELEMENTS_PER_TILE
                ) * ELEMENTS_PER_TILE
                if active < pad_end:
                    src_chunks[c, active:pad_end] = neginf_i32
        return src_chunks.flatten(), golden_chunks.flatten()

    src_chunks = torch.full((num_chunks, region), 777.0, dtype=torch.float32)
    golden_chunks = torch.full((num_chunks, region), float("-inf"), dtype=torch.float32)

    scale = 0.1234567 if input_format == DataFormat.Float32 else 0.25
    for c in range(num_chunks):
        active = _chunk_active(c, K, num_chunks, tail_elements)
        if active > 0:
            vals = (
                (torch.randperm(active, generator=gen).float() - active / 2.0) * scale
            ).to(torch_dtype)
            src_chunks[c, :active] = vals.float()
            golden_chunks[c, :active] = vals.float()
            pad_end = (
                (active + ELEMENTS_PER_TILE - 1) // ELEMENTS_PER_TILE
            ) * ELEMENTS_PER_TILE
            if active < pad_end:
                src_chunks[c, active:pad_end] = float("-inf")

    return src_chunks.flatten().to(torch_dtype), golden_chunks.flatten()


def _run_copy_test(
    K: int,
    tail_elements: int,
    dest_acc: DestAccumulation,
    input_format: DataFormat = DataFormat.Float16_b,
    num_chunks: int = 2,
    reinit_after_copy: bool = False,
    dest_sync: DestSync = DestSync.Full,
):
    tiles_per_seq = _tiles_per_sequence(K)
    total_tiles = num_chunks * tiles_per_seq
    is_32bit = _is_32bit_format(input_format)

    # In 32-bit Dest mode, pack raw Int32 words for Float16_b so we verify exact FP32 Dest bits
    # (0xFF800000 for -inf, bf16 in high 16 bits and 0x0000 in low 16 bits). For Float32,
    # Int32, or 16-bit Dest mode, pack in input_format directly.
    pack_raw_fp32_words = (
        dest_acc == DestAccumulation.Yes and input_format == DataFormat.Float16_b
    )
    output_format = DataFormat.Int32 if pack_raw_fp32_words else input_format
    formats = InputOutputFormat(input_format, output_format)

    src_A, golden_flat = _make_poisoned_input(
        K, num_chunks, tail_elements, input_format
    )
    src_B = torch.zeros(ELEMENTS_PER_TILE, dtype=format_dict[input_format])

    cfg = TestConfig(
        test_name="sources/quasar/topk_xl_copy_quasar_test.cpp",
        formats=formats,
        templates=[
            DEST_SYNC(dest_sync),
            TOPK_XL(
                k=K,
                num_chunks=num_chunks,
                tail_elements=tail_elements,
                num_rows=1,
                reinit_after_copy=reinit_after_copy,
            ),
        ],
        runtimes=[TILE_COUNT(tile_cnt=total_tiles)],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=total_tiles,
            tile_count_B=1,
            tile_count_res=total_tiles,
            twos_complement=(pack_raw_fp32_words or input_format == DataFormat.Int32),
        ),
        dest_acc=dest_acc,
        unpack_to_dest=is_32bit,
    )
    result = cfg.run().result

    if pack_raw_fp32_words:
        res_words = torch.tensor(result, dtype=torch.int64) & 0xFFFFFFFF
        golden_bf16 = golden_flat.to(torch.bfloat16)
        golden_words = (golden_bf16.view(torch.int16).to(torch.int64) & 0xFFFF) << 16
        assert (
            res_words.numel() == golden_words.numel()
        ), f"result size {res_words.numel()} != expected {golden_words.numel()}"
        mismatch = (res_words != golden_words).nonzero().flatten()
        assert mismatch.numel() == 0, (
            f"{mismatch.numel()} copied lanes differ (K={K}, tail={tail_elements}, dest_acc={dest_acc}), "
            f"first at {mismatch[:8].tolist()}: "
            f"got {[hex(int(x)) for x in res_words[mismatch[:8]]]}, "
            f"want {[hex(int(x)) for x in golden_words[mismatch[:8]]]}"
        )
    elif is_32bit:
        torch_dtype = format_dict[output_format]
        res = torch.tensor(result, dtype=torch_dtype)
        golden = golden_flat.to(torch_dtype)
        assert (
            res.numel() == golden.numel()
        ), f"result size {res.numel()} != expected {golden.numel()}"
        res_bits = res.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        golden_bits = golden.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        mismatch = (res_bits != golden_bits).nonzero().flatten()
        assert mismatch.numel() == 0, (
            f"{mismatch.numel()} copied 32-bit lanes differ (K={K}, tail={tail_elements}, "
            f"fmt={input_format}, sync={dest_sync}), first at {mismatch[:8].tolist()}: "
            f"got {[hex(int(x)) for x in res_bits[mismatch[:8]]]}, "
            f"want {[hex(int(x)) for x in golden_bits[mismatch[:8]]]}"
        )
    else:
        torch_dtype = format_dict[output_format]
        res = torch.tensor(result, dtype=torch_dtype)
        golden = golden_flat.to(torch_dtype)
        assert (
            res.numel() == golden.numel()
        ), f"result size {res.numel()} != expected {golden.numel()}"
        # Exact bit-level match (including -inf and -0/+0).
        res_bits = res.view(torch.int16)
        golden_bits = golden.view(torch.int16)
        mismatch = (res_bits != golden_bits).nonzero().flatten()
        assert mismatch.numel() == 0, (
            f"{mismatch.numel()} copied lanes differ (K={K}, tail={tail_elements}, fmt={input_format}, dest_acc={dest_acc}), "
            f"first at {mismatch[:8].tolist()}: "
            f"got {res[mismatch[:8]].tolist()} ({[hex(int(x) & 0xFFFF) for x in res_bits[mismatch[:8]]]}), "
            f"want {golden[mismatch[:8]].tolist()} ({[hex(int(x) & 0xFFFF) for x in golden_bits[mismatch[:8]]]})"
        )


# Mirrors Blackhole's TOPK_XL_COPY_SWEEP: K = 512, 1024, 2048 with full, sub-row partial,
# and (for K=2048) empty-second-tile tails across both 16-bit and 32-bit Dest modes.
@pytest.mark.quasar
@parametrize(
    K=[512, 1024, 2048],
    tail_elements=lambda K: [K, K // 2 + 7] + ([K // 4 + 7] if K == 2048 else []),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
def test_topk_xl_copy_quasar(K, tail_elements, dest_acc):
    _run_copy_test(K, tail_elements, dest_acc)


# Exhaustive sub-row, face-boundary, row_in_face < 7 vs >= 7, and zero-element edge cases
# across all 4 faces of a 32x32 tile.
@pytest.mark.quasar
@parametrize(
    tail_elements=[
        0,
        1,
        7,
        15,
        16,
        17,
        111,
        112,
        113,
        255,
        256,
        257,
        263,
        367,
        369,
        519,
        775,
        1023,
    ],
    dest_acc=[DestAccumulation.Yes],
)
def test_topk_xl_copy_edge_cases_quasar(tail_elements, dest_acc):
    _run_copy_test(K=1024, tail_elements=tail_elements, dest_acc=dest_acc)


# Multi-chunk state hygiene: partial -> full -> zero sequence with intervening
# MOV_OPS_EXPLICIT_FORMAT ALU reconfiguration (as TopK-XL SFPU phases perform between chunks)
# verifies zero stale stride mask or ALU format leaks.
@pytest.mark.quasar
@parametrize(
    tail_elements=[7, 519],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
)
def test_topk_xl_copy_hygiene_quasar(tail_elements, dest_acc):
    _run_copy_test(
        K=1024,
        tail_elements=tail_elements,
        dest_acc=dest_acc,
        num_chunks=3,
        reinit_after_copy=True,
    )


# 32-bit Float32 unpack-to-dest sweep: K = 512, 1024, 2048 across SyncFull and SyncHalf
# (SyncHalf with multi-chunk exercises both Dest bank 0 and bank 1 tile addressing).
@pytest.mark.quasar
@parametrize(
    K=[512, 1024, 2048],
    tail_elements=lambda K: [K, K // 2 + 7] + ([K // 4 + 7] if K == 2048 else []),
    dest_sync=[DestSync.Full, DestSync.Half],
)
def test_topk_xl_copy_fp32_to_dest_quasar(K, tail_elements, dest_sync):
    _run_copy_test(
        K=K,
        tail_elements=tail_elements,
        dest_acc=DestAccumulation.Yes,
        input_format=DataFormat.Float32,
        dest_sync=dest_sync,
    )


# Exhaustive Float32 unpack-to-dest face/row/sub-row boundary coverage across all 4 faces,
# exercising every rem_cols == 0 and rem_cols != 0 branch (row_in_face in 0, 1, 6, 7, 8, 9, 14, 15).
@pytest.mark.quasar
@parametrize(
    tail_elements=[
        0,
        1,
        16,
        111,
        112,
        113,
        127,
        128,
        129,
        144,
        240,
        241,
        255,
        256,
        257,
        384,
        391,
        512,
        519,
        775,
        1008,
        1015,
        1023,
    ],
    dest_sync=[DestSync.Half],
)
def test_topk_xl_copy_fp32_edge_cases_quasar(tail_elements, dest_sync):
    _run_copy_test(
        K=1024,
        tail_elements=tail_elements,
        dest_acc=DestAccumulation.Yes,
        input_format=DataFormat.Float32,
        dest_sync=dest_sync,
    )


# 32-bit multi-chunk hygiene (partial -> full -> zero) on SyncHalf for Float32 and Int32.
@pytest.mark.quasar
@parametrize(
    input_format=[DataFormat.Float32, DataFormat.Int32],
    tail_elements=[7, 144, 519, 1024],
)
def test_topk_xl_copy_32bit_hygiene_quasar(input_format, tail_elements):
    _run_copy_test(
        K=1024,
        tail_elements=tail_elements,
        dest_acc=DestAccumulation.Yes,
        input_format=input_format,
        num_chunks=3,
        dest_sync=DestSync.Half,
    )
