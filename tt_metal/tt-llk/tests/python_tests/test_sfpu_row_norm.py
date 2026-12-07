# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""L1 LLK tests for hw/ckernels/blackhole/metal/llk_api/experimental/llk_sfpu/ckernel_sfpu_row_norm.h."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from helpers.param_config import input_output_formats
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import TemplateParameter
from helpers.tilize_untilize import tilize_block, untilize_block

pytestmark = [skip_for_wormhole, skip_for_quasar]

EPSILON = 1e-5


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


@dataclass
class RowNormParams(TemplateParameter):
    row_norm_op_mode: int
    row_norm_num_rows: int
    row_norm_tile_h: int
    row_norm_num_tiles: int
    row_norm_scale_sum: bool
    row_norm_stats_is_fp32: bool
    row_norm_inv_width_bits: int
    row_norm_epsilon_bits: int
    row_norm_tile_w: int = 32

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t ROW_NORM_OP_MODE = {self.row_norm_op_mode};\n"
            f"constexpr std::uint32_t ROW_NORM_NUM_ROWS = {self.row_norm_num_rows};\n"
            f"constexpr std::uint32_t ROW_NORM_TILE_H = {self.row_norm_tile_h};\n"
            f"constexpr std::uint32_t ROW_NORM_TILE_W = {self.row_norm_tile_w};\n"
            f"constexpr std::uint32_t ROW_NORM_NUM_TILES = {self.row_norm_num_tiles};\n"
            f"constexpr bool ROW_NORM_SCALE_SUM = {'true' if self.row_norm_scale_sum else 'false'};\n"
            f"constexpr bool ROW_NORM_STATS_IS_FP32 = {'true' if self.row_norm_stats_is_fp32 else 'false'};\n"
            f"constexpr std::uint32_t ROW_NORM_INV_WIDTH_BITS = 0x{self.row_norm_inv_width_bits:08x}u;\n"
            f"constexpr std::uint32_t ROW_NORM_EPSILON_BITS = 0x{self.row_norm_epsilon_bits:08x}u;\n"
        )


def _logical_rows(tiles: torch.Tensor, num_rows: int, tile_h: int) -> torch.Tensor:
    """Extract logical (num_rows, width) view from [num_tiles, 32, 32] tiles."""
    active = tiles[:, :tile_h, :]  # [num_tiles, tile_h, 32]
    num_tiles = active.shape[0]
    if tile_h == num_rows:
        return active.permute(1, 0, 2).reshape(num_rows, num_tiles * 32)
    # Stacked: each tile packs tile_h // num_rows consecutive 32-element slices per row.
    slices_per_tile = tile_h // num_rows
    # Row r occupies tile rows [r, r + num_rows, r + 2*num_rows, ...].
    stacked = active.reshape(num_tiles, slices_per_tile, num_rows, 32)
    return stacked.permute(2, 0, 1, 3).reshape(
        num_rows, num_tiles * slices_per_tile * 32
    )


def _run_row_norm(
    op_mode: int,
    num_rows: int,
    tile_h: int,
    num_tiles: int,
    dest_acc: DestAccumulation,
    tiles_f32: torch.Tensor,
    scale_sum: bool = True,
    stats_is_fp32: bool | None = None,
    tile_w: int = 32,
) -> torch.Tensor:
    if stats_is_fp32 is None:
        stats_is_fp32 = dest_acc == DestAccumulation.Yes
    width = num_tiles * (tile_h // num_rows) * tile_w
    inv_width = 1.0 / float(width)
    data_format = (
        DataFormat.Float32 if dest_acc == DestAccumulation.Yes else DataFormat.Float16_b
    )
    torch_dtype = torch.float32 if data_format == DataFormat.Float32 else torch.bfloat16
    tiles_in = tiles_f32.to(torch_dtype)
    src_a = torch.cat(
        [
            tilize_block(
                tiles_in[t].flatten(), [32, 32], stimuli_format=data_format
            ).flatten()
            for t in range(num_tiles)
        ]
    )
    out_tiles = 1 if op_mode in (1, 6) else num_tiles
    config = TestConfig(
        "sources/sfpu_row_norm_test.cpp",
        input_output_formats([data_format], same=True)[0],
        templates=[
            RowNormParams(
                row_norm_op_mode=op_mode,
                row_norm_num_rows=num_rows,
                row_norm_tile_h=tile_h,
                row_norm_num_tiles=num_tiles,
                row_norm_scale_sum=scale_sum,
                row_norm_stats_is_fp32=stats_is_fp32,
                row_norm_inv_width_bits=_f32_bits(inv_width),
                row_norm_epsilon_bits=_f32_bits(EPSILON),
                row_norm_tile_w=tile_w,
            )
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            src_a,
            data_format,
            torch.zeros(1024, dtype=torch_dtype),
            data_format,
            data_format,
            tile_count_A=num_tiles,
            tile_count_B=1,
            tile_count_res=out_tiles,
        ),
        dest_acc=dest_acc,
        unpack_to_dest=(data_format == DataFormat.Float32),
    )
    raw = torch.tensor(config.run().result, dtype=torch_dtype)
    return torch.stack(
        [
            untilize_block(raw[t * 1024 : (t + 1) * 1024], data_format, [32, 32])
            .reshape(32, 32)
            .float()
            for t in range(out_tiles)
        ]
    )


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
@pytest.mark.parametrize("tile_h_kind", ["native", "16", "32"])
@pytest.mark.parametrize("op_mode", [0, 1, 2, 3])
@pytest.mark.parametrize("dest_acc", [DestAccumulation.No, DestAccumulation.Yes])
def test_sfpu_row_norm(
    num_rows: int, tile_h_kind: str, op_mode: int, dest_acc: DestAccumulation
) -> None:
    tile_h = num_rows if tile_h_kind == "native" else int(tile_h_kind)
    num_tiles = 2
    torch.manual_seed(42 + num_rows * 17 + tile_h + op_mode)
    # Build input tiles; for op_mode == 1 (reduce_scale_add_rsqrt), inputs represent pre-squared values.
    tiles = torch.randn(num_tiles, 32, 32)
    if op_mode == 1:
        tiles = tiles.square()
    if dest_acc == DestAccumulation.No:
        tiles = tiles.to(torch.bfloat16).float()

    out = _run_row_norm(op_mode, num_rows, tile_h, num_tiles, dest_acc, tiles)
    x = _logical_rows(tiles, num_rows, tile_h)

    atol = 2e-2 if dest_acc == DestAccumulation.No else 1e-4
    rtol = 2e-2 if dest_acc == DestAccumulation.No else 1e-4

    if op_mode == 0:
        got = _logical_rows(out, num_rows, tile_h)
        want = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPSILON)
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
    elif op_mode == 1:
        want = torch.rsqrt(x.mean(dim=-1) + EPSILON)
        for r in range(num_rows):
            # Replicated across row stride in Face 0 col 0 (and replicated across faces for FACE0_ONLY=false).
            stride = num_rows if tile_h >= 16 else tile_h
            for row_idx in range(r, tile_h, stride):
                assert abs(out[0, row_idx, 0].item() - want[r].item()) <= (
                    atol + rtol * abs(want[r].item())
                )
    else:
        got = _logical_rows(out, num_rows, tile_h)
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).square().mean(dim=-1, keepdim=True)
        want = (x - mean) * torch.rsqrt(var + EPSILON)
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
@pytest.mark.parametrize("tile_h_kind", ["native", "16", "32"])
@pytest.mark.parametrize(
    ("dest_acc", "stats_is_fp32"),
    [
        (DestAccumulation.No, False),
        (DestAccumulation.Yes, True),
        (DestAccumulation.Yes, False),
    ],
)
def test_sfpu_row_norm_wide_row_multichunk(
    num_rows: int,
    tile_h_kind: str,
    dest_acc: DestAccumulation,
    stats_is_fp32: bool,
) -> None:
    """Two-chunk wide-row LayerNorm exercising ACCUMULATE=true and mixed FP32 DEST / double-BF16 stats."""
    tile_h = num_rows if tile_h_kind == "native" else int(tile_h_kind)
    num_tiles = 2
    torch.manual_seed(99 + num_rows * 13 + tile_h)
    # Use distinct distributions for chunk 0 and chunk 1 so dropping chunk 1 fails noticeably.
    chunk0 = torch.randn(1, 32, 32) + 1.5
    chunk1 = torch.randn(1, 32, 32) * 2.5 - 2.0
    tiles = torch.cat([chunk0, chunk1], dim=0)
    if dest_acc == DestAccumulation.No:
        tiles = tiles.to(torch.bfloat16).float()

    out = _run_row_norm(
        4,
        num_rows,
        tile_h,
        num_tiles,
        dest_acc,
        tiles,
        stats_is_fp32=stats_is_fp32,
    )
    x = _logical_rows(tiles, num_rows, tile_h)
    got = _logical_rows(out, num_rows, tile_h)
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).square().mean(dim=-1, keepdim=True)
    want = (x - mean) * torch.rsqrt(var + EPSILON)

    if dest_acc == DestAccumulation.No:
        atol, rtol = 2e-2, 2e-2
    elif stats_is_fp32:
        atol, rtol = 1e-4, 1e-4
    else:
        # Double-BF16 stats preserve ~15-bit mantissa (~1e-4) in FP32 DEST.
        atol, rtol = 1e-3, 1e-3
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("num_tiles", [1, 2])
@pytest.mark.parametrize("dest_acc", [DestAccumulation.No, DestAccumulation.Yes])
def test_sfpu_row_norm_reduce_one_face_ignores_face1(
    num_tiles: int, dest_acc: DestAccumulation
) -> None:
    """TILE_W=16 (16x16 one-face tile) reduces Face 0 only and ignores stale data in Faces 1-3."""
    torch.manual_seed(99 + num_tiles)
    tiles = torch.full((num_tiles, 32, 32), 500.0)
    tiles[:, :16, :16] = torch.randn(num_tiles, 16, 16).square()
    if dest_acc == DestAccumulation.No:
        tiles = tiles.to(torch.bfloat16).float()

    out = _run_row_norm(
        op_mode=1,
        num_rows=1,
        tile_h=16,
        num_tiles=num_tiles,
        dest_acc=dest_acc,
        tiles_f32=tiles,
        tile_w=16,
    )
    want = torch.rsqrt(tiles[:, :16, :16].mean() + EPSILON).item()
    atol = 2e-2 if dest_acc == DestAccumulation.No else 1e-4
    rtol = 2e-2 if dest_acc == DestAccumulation.No else 1e-4
    for row_idx in range(16):
        assert abs(out[0, row_idx, 0].item() - want) <= atol + rtol * abs(want)


@pytest.mark.parametrize("tile_h_kind", ["native", "16", "32"])
@pytest.mark.parametrize("dest_acc", [DestAccumulation.No, DestAccumulation.Yes])
def test_sfpu_row_norm_halves(tile_h_kind: str, dest_acc: DestAccumulation) -> None:
    """M == 8 RMSNorm via _calculate_row_rmsnorm_halves_ (bit-for-bit M == 1 parity on native tiles)."""
    num_rows = 8
    tile_h = num_rows if tile_h_kind == "native" else int(tile_h_kind)
    num_tiles = 2
    torch.manual_seed(42 + num_rows * 17 + tile_h + 5)
    tiles = torch.randn(num_tiles, 32, 32)
    if dest_acc == DestAccumulation.No:
        tiles = tiles.to(torch.bfloat16).float()

    out = _run_row_norm(5, num_rows, tile_h, num_tiles, dest_acc, tiles)
    x = _logical_rows(tiles, num_rows, tile_h)
    atol = 2e-2 if dest_acc == DestAccumulation.No else 1e-4
    rtol = 2e-2 if dest_acc == DestAccumulation.No else 1e-4
    got = _logical_rows(out, num_rows, tile_h)
    want = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPSILON)
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    # On native tiles each row equals the row normalized alone (M == 1) bit for bit.
    if tile_h != num_rows:
        return
    for r in range(num_rows):
        alone = torch.zeros(num_tiles, 32, 32)
        alone[:, 0, :] = tiles[:, r, :]
        ref = _run_row_norm(0, 1, 1, num_tiles, dest_acc, alone)
        n_bad = (
            out[:, r, :].contiguous().view(torch.int32)
            != ref[:, 0, :].contiguous().view(torch.int32)
        ).sum()
        assert (
            n_bad == 0
        ), f"row {r}: {n_bad.item()} of {num_tiles * 32} words differ from the row normalized alone"


@pytest.mark.parametrize("num_rows", [1, 2, 4, 8])
@pytest.mark.parametrize("tile_h_kind", ["native", "16", "32"])
@pytest.mark.parametrize(
    ("dest_acc", "stats_is_fp32"),
    [
        (DestAccumulation.No, False),
        (DestAccumulation.Yes, True),
        (DestAccumulation.Yes, False),
    ],
)
def test_sfpu_row_norm_k_chunk_stats(
    num_rows: int,
    tile_h_kind: str,
    dest_acc: DestAccumulation,
    stats_is_fp32: bool,
) -> None:
    """K-chunk RMSNorm stats pipeline: sum_to_stat -> sum_stats (accumulate=false/true) -> stat_to_rsqrt_row."""
    tile_h = num_rows if tile_h_kind == "native" else int(tile_h_kind)
    num_tiles = 3
    torch.manual_seed(131 + num_rows * 19 + tile_h)
    tiles = torch.randn(num_tiles, 32, 32).square()
    if dest_acc == DestAccumulation.No:
        tiles = tiles.to(torch.bfloat16).float()

    out = _run_row_norm(
        6,
        num_rows,
        tile_h,
        num_tiles,
        dest_acc,
        tiles,
        stats_is_fp32=stats_is_fp32,
    )
    x = _logical_rows(tiles, num_rows, tile_h)
    want = torch.rsqrt(x.mean(dim=-1) + EPSILON)

    if dest_acc == DestAccumulation.No:
        atol, rtol = 2e-2, 2e-2
    elif stats_is_fp32:
        atol, rtol = 1e-4, 1e-4
    else:
        atol, rtol = 1e-3, 1e-3

    stride = num_rows if tile_h >= 16 else tile_h
    for r in range(num_rows):
        for row_idx in range(r, tile_h, stride):
            assert abs(out[0, row_idx, 0].item() - want[r].item()) <= (
                atol + rtol * abs(want[r].item())
            )
