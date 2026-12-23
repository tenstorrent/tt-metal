# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Direct SFPU and FPU (GMPOOL) coverage with every DST slot occupied, in half-sync (alternating halves) and full-sync DST."""

import pytest
import torch
from helpers.llk_params import PerfRunType
from helpers.perf.core import create_test_or_perf_config
from tt_llk_harness import (
    DataFormat,
    DestAccumulation,
    DestSync,
    StimuliConfig,
    blackhole_only,
    input_output_formats,
    params,
    skip_for_quasar,
    tilize_block,
)

DST_INDICES = [0, 3, 7]
# The out-of-place variant writes slot s + 1, so the source slot stops at 6.
OUT_OF_PLACE_DST_INDICES = [0, 3, 6]
# Full sync has 16 slots. Slots 8 and up exist only there; with CALL_STRIDE 3, calls from 15 wrap to slots 2 and 5.
FULL_SYNC_DST_INDICES = [8, 15]
# Out of place from 8 and 14: sources 8, 11, 14 and 14, 1, 4 each write the next slot, which stays below 16.
FULL_SYNC_OUT_OF_PLACE_DST_INDICES = [8, 14]
DST_CASES = [(DestSync.Half, i) for i in DST_INDICES] + [
    (DestSync.Full, i) for i in FULL_SYNC_DST_INDICES
]
OUT_OF_PLACE_DST_CASES = [(DestSync.Half, i) for i in OUT_OF_PLACE_DST_INDICES] + [
    (DestSync.Full, i) for i in FULL_SYNC_OUT_OF_PLACE_DST_INDICES
]
VALID_COUNTS = [0, 1, 7, 8, 9, 15, 16, 17, 511, 512, 513, 1023, 1024]
# Empty, full, and representative partial-mask paths; functional keeps every boundary.
PERF_VALID_COUNTS = [0, 8, 513, 1024]
PATTERNS = ["random", "winners", "fractional", "negative_zero"]
PERF_SFPU_PATTERNS = ["random", "negative_zero"]
PERF_FPU_PATTERNS = PERF_SFPU_PATTERNS + ["denormal"]
# Host markers that block_max8_fpu_test.cpp replaces in DST with BF16 denormals.
DENORMAL_MARKERS = {0.375: 0x007F, -0.375: -0x7FFF}


# Packed offset of block c of logical row r for the out-of-place FPU variant: face g, physical row i, half h
# lands at 256g + 64h + i.
_ROW = torch.arange(32)[:, None]
_COL = torch.arange(4)[None, :]
OUT_OF_PLACE_OFFSETS = 256 * (_ROW // 16 * 2 + _COL // 2) + 64 * (_COL % 2) + _ROW % 16


# Call k of an acquire pools slot (dst_index + CALL_STRIDE * k) % slots, as in block_max8_fpu_test.cpp.
CALL_STRIDE = 3


def _run_block_max8(
    source,
    dst_index,
    valid,
    pattern,
    negative_zero_result,
    fpu_calls=None,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    out_of_place=False,
    dest_sync=DestSync.Half,
):
    """Check every pooled block and that all other tiles in the acquired DST are unchanged.

    negative_zero_result is the expected output for a -0.0 block maximum (-1.0 keeps the sign, 0.0 flushes it).
    With out_of_place, slot s is pooled into slot s + 1 in physical face order, and slot s must not change.
    """
    slots = 8 if dest_sync == DestSync.Half else 16
    tiles = 3 * slots
    pooled = (
        [dst_index]
        if fpu_calls is None
        else [(dst_index + CALL_STRIDE * k) % slots for k in range(fpu_calls)]
    )
    generator = torch.Generator().manual_seed(4869)
    logical = torch.randint(-256, 0, (tiles, 32, 32), generator=generator).bfloat16()
    expected = {}
    for slot in pooled:
        targets = logical[slot::slots].reshape(3, 128, 8).clone()
        if pattern == "winners":
            targets.fill_(-256)
            blocks = torch.arange(128)
            # Offset by slot so that results swapped between slots differ.
            targets[:, blocks, blocks % 8] = (blocks - 128 - slot).bfloat16()
        elif pattern == "fractional":
            targets *= 0.125
            targets[:, 0, :] = torch.tensor(
                [0.0, -0.0, 768.0, -768.0, 1.5, -1.5, 0.125, -0.125],
                dtype=torch.bfloat16,
            )
            targets[:, 1, :] = float("-inf")
            targets[:, 2, 0] = float("inf")
        elif pattern == "negative_zero":
            targets.fill_(-0.0)
        elif pattern == "denormal":
            blocks = torch.arange(128)
            targets[:, blocks[0::3], 0] = 0.375
            targets[:, blocks[1::3], 7] = -0.375
        targets.reshape(3, 1024)[:, valid:] = 2048
        logical[slot::slots] = targets.reshape(3, 32, 32)
        masked = targets.reshape(3, 1024).clone()
        if pattern == "denormal":
            for marker, bits in DENORMAL_MARKERS.items():
                masked[masked == marker] = (
                    torch.tensor(bits, dtype=torch.int16).view(torch.bfloat16).item()
                )
        masked[:, valid:] = float("-inf")
        expected[slot] = masked.reshape(3, 128, 8).amax(-1)
        if pattern == "negative_zero":
            expected[slot][
                expected[slot].view(torch.int16) == -32768
            ] = negative_zero_result
        if pattern == "denormal":
            expected[slot][(expected[slot].view(torch.int16) & 0x7F80) == 0] = 0.0
    src = tilize_block(
        logical.reshape(-1), [tiles * 32, 32], DataFormat.Float16_b
    ).flatten()
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    formats = input_output_formats([DataFormat.Float16_b])[0]
    runtimes = [
        params.TILE_COUNT(tiles),
        params.DEST_INDEX(dst_index),
        params.BLOCK_MAX8_PARAMS(valid, int(pattern == "negative_zero")),
        params.BLOCK_MAX8_FPU_PARAMS(
            0 if fpu_calls is None else fpu_calls,
            int(pattern == "denormal"),
            int(out_of_place),
        ),
    ]
    config = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=dict(
            test_name=source,
            formats=formats,
            templates=[params.DEST_SYNC(dest_sync), params.LOOP_FACTOR(loop_factor)],
            runtimes=runtimes,
            variant_stimuli=StimuliConfig(
                src,
                formats.input_format,
                torch.zeros_like(src),
                formats.input_format,
                formats.output_format,
                tile_count_A=tiles,
                tile_count_B=tiles,
                tile_count_res=tiles,
            ),
            dest_acc=DestAccumulation.No,
        ),
    )
    if is_perf:
        config.run(perf_report)
        return

    for _ in range(2):
        actual = torch.as_tensor(config.run().result, dtype=torch.bfloat16).reshape(
            3, slots, 1024
        )
        for slot in pooled:
            if out_of_place:
                assert torch.equal(
                    actual[:, slot + 1, OUT_OF_PLACE_OFFSETS].view(torch.int16),
                    expected[slot].reshape(3, 32, 4).view(torch.int16),
                ), f"Pooled values or order differ in slot {slot + 1}"
            else:
                assert torch.equal(
                    actual[:, slot, :128].view(torch.int16),
                    expected[slot].view(torch.int16),
                ), f"Pooled values or compacted order differ in slot {slot}"
        written = [s + 1 for s in pooled] if out_of_place else pooled
        untouched = [i for i in range(slots) if i not in written]
        assert torch.equal(
            actual[:, untouched], src.reshape(3, slots, 1024)[:, untouched]
        ), "Another DST tile changed"


@skip_for_quasar
@pytest.mark.parametrize("dest_sync, dst_index", DST_CASES)
@pytest.mark.parametrize("valid", VALID_COUNTS)
@pytest.mark.parametrize("pattern", PATTERNS)
def test_block_max8(dest_sync, dst_index, valid, pattern):
    """SFPU variant: a negative-zero block maximum keeps its sign (-1 probe; +0 cannot pass)."""
    _run_block_max8(
        "sources/block_max8_test.cpp",
        dst_index,
        valid,
        pattern,
        negative_zero_result=-1.0,
        dest_sync=dest_sync,
    )


@blackhole_only
@pytest.mark.parametrize("dest_sync, dst_index", DST_CASES)
@pytest.mark.parametrize("valid", VALID_COUNTS)
@pytest.mark.parametrize("pattern", PATTERNS + ["denormal"])
@pytest.mark.parametrize("fpu_calls", [1, 3])
def test_block_max8_fpu(dest_sync, dst_index, valid, pattern, fpu_calls):
    """FPU (GMPOOL) variant: GMPOOL flushes exponent-zero inputs, so a negative-zero or denormal maximum returns +0.

    Three calls per DST acquire chain FPU calls on different slots in one acquire.
    """
    _run_block_max8(
        "sources/block_max8_fpu_test.cpp",
        dst_index,
        valid,
        pattern,
        negative_zero_result=0.0,
        fpu_calls=fpu_calls,
        dest_sync=dest_sync,
    )


@blackhole_only
@pytest.mark.parametrize("dest_sync, dst_index", OUT_OF_PLACE_DST_CASES)
@pytest.mark.parametrize("pattern", ["random", "winners", "fractional"])
@pytest.mark.parametrize("fpu_calls", [1, 3])
def test_block_max8_fpu_out_of_place(dest_sync, dst_index, pattern, fpu_calls):
    """Out-of-place FPU variant: slot s pools into slot s + 1 without masking, and slot s keeps its scores.

    With CALL_STRIDE 3, the sources and outputs of the three calls for these slots do not overlap.
    """
    _run_block_max8(
        "sources/block_max8_fpu_test.cpp",
        dst_index,
        1024,
        pattern,
        negative_zero_result=0.0,
        fpu_calls=fpu_calls,
        out_of_place=True,
        dest_sync=dest_sync,
    )
