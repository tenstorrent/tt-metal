// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "llk_matmul_forms.h"

// Harness-only form decisions: the tests cross-check the python mirror against them; production kernels do not read them.
namespace ckernel
{
// Half sync cells with packer L1 accumulate where the fused section post (the post and the DEST flip in one stall) holds the packer longer than main's separate
// post, and the HiFi2 Bfp4_b x Bfp8_b to Float32 1x1x1 cell without it. No section end reads this table and it does not set MATMUL_UNFUSED_POST: that define comes
// from the rules in MATMUL_FORM_KEYS.for_block (test_variant_parameters.py), and matmul_test.cpp turns it into main's separate post (main_section_end true).
inline constexpr matmul_grid_main_cell matmul_unfused_post_cells[] = {
    {MathFidelity::LoFi, true, true, DataFormat::Bfp4_b, DataFormat::Bfp8_b, DataFormat::Float32, 2, 1, 1, 0, true, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Bfp4_b, DataFormat::Float32, DataFormat::Float32, 2, 1, 8, 0, true, 1},
    {MathFidelity::LoFi, true, false, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Float16_b, 1, 6, 8, 0, true, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Float16_b, 1, 2, 8, 0, true, 1},
    {MathFidelity::HiFi2, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Float32, 3, 1, 1, 0, true, 1},
    {MathFidelity::HiFi2, true, false, DataFormat::Float32, DataFormat::Bfp8_b, DataFormat::Float32, 1, 4, 3, 0, true, 1},
    {MathFidelity::LoFi, true, true, DataFormat::Bfp4_b, DataFormat::Float32, DataFormat::Float32, 3, 1, 8, 0, true, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Float32, 1, 3, 8, 0, true, 4},
    {MathFidelity::LoFi, true, true, DataFormat::Bfp4_b, DataFormat::Float32, DataFormat::Bfp4_b, 3, 1, 1, 0, true, 2},
    {MathFidelity::HiFi2, true, true, DataFormat::Bfp4_b, DataFormat::Bfp8_b, DataFormat::Float32, 1, 1, 1, 0, false, 1},
};

// The 1x2 block of one K tile at LoFi from a Float32 in1 (the A key) and a Bfp8_b in0 (the B key) to Float16_b of full tiles: the per-tile pack reads 0.7 cycles ahead of the block run.
constexpr bool matmul_pack_per_tile_cell(const MathFidelity fidelity, const bool half_sync, const std::uint32_t throttle, const DataFormat in1, const DataFormat in0, const DataFormat out,
                                         const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t r0 = 32, const std::uint32_t c1 = 32)
{
    return fidelity == MathFidelity::LoFi && half_sync && throttle == 0 && in1 == DataFormat::Float32 && in0 == DataFormat::Bfp8_b && out == DataFormat::Float16_b && rt == 1 && ct == 2 &&
           kt == 1 && r0 == 32 && c1 == 32;
}

// Blocks where the table's pack reads behind main's per-tile pack at one exact k (the cells of matmul_grid_main_cells that keep main's form): the per-tile pack
struct matmul_pack_exact_cell
{
    MathFidelity fidelity;
    std::uint8_t throttle;
    DataFormat in_a;
    DataFormat in_b;
    DataFormat out;
    std::uint8_t rt, ct, kt;
};
inline constexpr matmul_pack_exact_cell matmul_pack_exact_per_tile_cells[] = {
    {MathFidelity::LoFi, 0, DataFormat::Float16, DataFormat::Bfp8, DataFormat::Bfp8, 1, 4, 3},
    {MathFidelity::LoFi, 2, DataFormat::Float16_b, DataFormat::Bfp4_b, DataFormat::Bfp8_b, 2, 4, 8},
};

constexpr bool matmul_pack_exact_per_tile(const MathFidelity fidelity, const std::uint32_t throttle, const DataFormat in_a, const DataFormat in_b, const DataFormat out, const std::uint32_t rt,
                                          const std::uint32_t ct, const std::uint32_t kt)
{
    for (const matmul_pack_exact_cell& c : matmul_pack_exact_per_tile_cells)
    {
        if (c.fidelity == fidelity && c.throttle == throttle && c.in_a == in_a && c.in_b == in_b && c.out == out && c.rt == rt && c.ct == ct && c.kt == kt)
        {
            return true;
        }
    }
    return false;
}

// Full sync blocks of 12 Float32 tiles with the packer L1 accumulate where the plain block through llk_pack_block reads behind main's per-tile pack (a 2x6 block of one K tile at
// HiFi2 from Float32 and Bfp8_b: +148 cycles; a 6x2 block of 8 K tiles at LoFi from Float32: +62); the other 12 tile blocks of the family read 33 to 219 cycles ahead.
constexpr bool matmul_pack_full_l1_per_tile(const MathFidelity fidelity, const DataFormat in_a, const DataFormat in_b, const DataFormat out, const std::uint32_t rt, const std::uint32_t ct,
                                            const std::uint32_t kt)
{
    return out == DataFormat::Float32 && ((fidelity == MathFidelity::HiFi2 && in_a == DataFormat::Float32 && in_b == DataFormat::Bfp8_b && rt == 6 && ct == 2 && kt == 1) ||
                                          (fidelity == MathFidelity::LoFi && in_a == DataFormat::Float32 && in_b == DataFormat::Float32 && rt == 2 && ct == 6 && kt == 8));
}

constexpr bool matmul_format_block_float(const DataFormat f)
{
    return f == DataFormat::Bfp8 || f == DataFormat::Bfp8_b || f == DataFormat::Bfp4 || f == DataFormat::Bfp4_b || f == DataFormat::Bfp2 || f == DataFormat::Bfp2_b;
}

// Two and three tile blocks of one K tile at LoFi and HiFi2 (cells below): the closed block through llk_pack_block (first block closed, then the W form) reads 4 to 10 cycles behind
// main's per-tile pack on the sweep's production sequence; HiFi3 and HiFi4 keep it.
constexpr bool matmul_pack_two_tile_per_tile(const MathFidelity fidelity, const DataFormat out, const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt)
{
    return kt == 1 &&
           // the block float outputs measured: not Bfp4 or Bfp2 (5 bit exponent)
           ((rt * ct == 2 && (out == DataFormat::Bfp8 || out == DataFormat::Bfp8_b || out == DataFormat::Bfp4_b || out == DataFormat::Bfp2_b) &&
             (fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2)) ||
            // LoFi blocks of two tiles to Float16 or Float16_b read 5 cycles behind main with the plain block (48 of 52 rows), to Float32 6 ahead; a three tile Bfp8_b block 12 behind
            (rt * ct == 2 && fidelity == MathFidelity::LoFi && (out == DataFormat::Float16 || out == DataFormat::Float16_b)) ||
            (rt * ct == 3 && fidelity == MathFidelity::LoFi && out == DataFormat::Bfp8_b));
}

// Blocks of three or more K tiles at LoFi and HiFi2 where the closed block pack read slower than the per-tile pack in the tt-llk sweep (any K, accumulate and
// packer L1 accumulate).
// clang-format off
// fidelity | out | in_a | in_b | rt, ct
inline constexpr std::uint64_t matmul_pack_per_tile_cells[] = {
    0x0'07'05'06'17,
    0x2'07'07'00'13,
    0x2'07'07'00'21,
    0x2'07'07'00'31,
    0x2'07'07'00'51,
    0x2'07'07'00'81,
    0x2'07'06'00'13,
    0x2'07'06'00'21,
    0x2'07'06'00'41,
    0x2'07'06'00'42,
    0x2'07'06'00'51,
    0x2'07'06'00'71,
    0x2'07'05'00'71,
    0x2'07'00'07'31,
    0x2'07'00'06'12,
    0x2'07'00'06'21,
    0x2'07'00'06'31,
    0x2'07'00'05'17,
    0x2'07'00'05'18,
    0x2'07'00'05'23,
    0x2'07'00'05'24,
    0x2'07'00'05'31,
    0x2'07'00'00'17,
    0x2'07'00'00'18,
    0x2'07'00'00'23,
    0x2'07'00'00'71,
    0x2'06'07'07'13,
    0x2'06'07'07'31,
    0x2'06'07'07'41,
    0x2'06'07'06'13,
    0x2'06'07'06'21,
    0x2'06'07'05'13,
    0x2'06'07'00'13,
    0x2'06'07'00'21,
    0x2'06'06'07'21,
    0x2'06'06'06'21,
    0x2'06'06'05'41,
    0x2'06'06'00'21,
    0x2'06'06'00'31,
    0x2'06'05'06'21,
    0x2'06'05'06'31,
    0x2'06'00'07'12,
    0x2'06'00'06'21,
    0x2'06'00'06'22,
    0x2'06'00'06'31,
    0x2'06'00'00'22,
    0x2'06'00'00'41,
    0x2'05'07'06'21,
    0x2'05'07'05'13,
    0x2'05'07'05'21,
    0x2'05'07'00'21,
    0x2'05'07'00'32,
    0x2'05'07'00'41,
    0x2'05'06'07'12,
    0x2'05'06'07'21,
    0x2'05'06'07'31,
    0x2'05'06'06'12,
    0x2'05'06'06'21,
    0x2'05'06'05'21,
    0x2'05'06'05'31,
    0x2'05'06'00'12,
    0x2'05'06'00'21,
    0x2'05'05'07'12,
    0x2'05'05'06'12,
    0x2'05'05'06'21,
    0x2'05'05'05'12,
    0x2'05'05'05'21,
    0x2'05'05'00'12,
    0x2'05'05'00'21,
    0x2'05'00'07'12,
    0x2'05'00'07'14,
    0x2'05'00'07'22,
    0x2'05'00'07'23,
    0x2'05'00'06'12,
    0x2'05'00'06'21,
    0x2'05'00'05'12,
    0x2'05'00'05'13,
    0x2'05'00'05'21,
    0x2'05'00'00'12,
    0x2'05'00'00'18,
    0x2'05'00'00'21,
    0x2'00'07'07'14,
    0x2'00'07'07'31,
    0x2'00'07'07'41,
    0x2'00'07'00'32,
    0x2'00'00'06'13,
    0x0'07'07'07'13,
    0x0'07'07'06'13,
    0x0'07'07'06'31,
    0x0'07'07'06'32,
    0x0'07'07'06'41,
    0x0'07'07'06'71,
    0x0'07'07'05'13,
    0x0'07'07'05'31,
    0x0'07'07'05'41,
    0x0'07'07'05'51,
    0x0'07'07'00'13,
    0x0'07'07'00'21,
    0x0'07'07'00'31,
    0x0'07'07'00'41,
    0x0'07'07'00'81,
    0x0'07'06'07'13,
    0x0'07'06'07'21,
    0x0'07'06'07'31,
    0x0'07'06'07'32,
    0x0'07'06'07'41,
    0x0'07'06'06'13,
    0x0'07'06'06'21,
    0x0'07'06'06'31,
    0x0'07'06'06'32,
    0x0'07'06'06'41,
    0x0'07'06'05'13,
    0x0'07'06'05'21,
    0x0'07'06'05'32,
    0x0'07'06'05'41,
    0x0'07'06'05'42,
    0x0'07'06'05'61,
    0x0'07'06'00'23,
    0x0'07'06'00'31,
    0x0'07'06'00'41,
    0x0'07'06'00'42,
    0x0'07'05'07'15,
    0x0'07'05'07'16,
    0x0'07'05'07'21,
    0x0'07'05'07'22,
    0x0'07'05'06'18,
    0x0'07'05'06'23,
    0x0'07'05'06'32,
    0x0'07'05'06'42,
    0x0'07'05'06'71,
    0x0'07'05'06'81,
    0x0'07'05'05'15,
    0x0'07'05'05'16,
    0x0'07'05'05'71,
    0x0'07'05'00'15,
    0x0'07'05'00'16,
    0x0'07'05'00'21,
    0x0'07'05'00'42,
    0x0'07'05'00'71,
    0x0'07'05'00'81,
    0x0'07'00'07'12,
    0x0'07'00'07'14,
    0x0'07'00'07'16,
    0x0'07'00'07'17,
    0x0'07'00'07'18,
    0x0'07'00'07'21,
    0x0'07'00'07'22,
    0x0'07'00'07'23,
    0x0'07'00'07'31,
    0x0'07'00'06'13,
    0x0'07'00'06'16,
    0x0'07'00'06'17,
    0x0'07'00'06'18,
    0x0'07'00'06'24,
    0x0'07'00'06'71,
    0x0'07'00'05'18,
    0x0'07'00'05'21,
    0x0'07'00'05'24,
    0x0'07'00'05'31,
    0x0'07'00'05'42,
    0x0'07'00'00'14,
    0x0'07'00'00'18,
    0x0'07'00'00'21,
    0x0'07'00'00'22,
    0x0'07'00'00'41,
    0x0'07'00'00'71,
    0x0'07'00'00'81,
    0x0'06'07'07'42,
    0x0'06'07'06'32,
    0x0'06'07'06'41,
    0x0'06'07'05'22,
    0x0'06'07'00'12,
    0x0'06'07'00'22,
    0x0'06'06'07'32,
    0x0'06'06'07'41,
    0x0'06'06'06'32,
    0x0'06'06'06'41,
    0x0'06'06'05'13,
    0x0'06'06'05'21,
    0x0'06'06'05'22,
    0x0'06'06'05'31,
    0x0'06'06'00'21,
    0x0'06'06'00'23,
    0x0'06'05'06'12,
    0x0'06'05'06'14,
    0x0'06'05'06'17,
    0x0'06'05'06'22,
    0x0'06'05'06'32,
    0x0'06'05'06'41,
    0x0'06'05'06'42,
    0x0'06'05'06'71,
    0x0'06'05'06'81,
    0x0'06'05'00'13,
    0x0'06'05'00'14,
    0x0'06'05'00'15,
    0x0'06'05'00'21,
    0x0'06'05'00'24,
    0x0'06'05'00'41,
    0x0'06'05'00'42,
    0x0'06'00'07'21,
    0x0'06'00'07'32,
    0x0'06'00'07'42,
    0x0'06'00'05'14,
    0x0'06'00'05'18,
    0x0'06'00'05'22,
    0x0'06'00'05'23,
    0x0'06'00'05'24,
    0x0'06'00'05'31,
    0x0'06'00'05'41,
    0x0'06'00'05'42,
    0x0'06'00'00'12,
    0x0'06'00'00'21,
    0x0'06'00'00'22,
    0x0'06'00'00'31,
    0x0'06'00'00'81,
    0x0'05'07'07'13,
    0x0'05'07'07'41,
    0x0'05'07'06'31,
    0x0'05'07'06'32,
    0x0'05'07'05'13,
    0x0'05'07'05'14,
    0x0'05'07'05'21,
    0x0'05'07'05'22,
    0x0'05'07'05'31,
    0x0'05'07'05'41,
    0x0'05'07'05'42,
    0x0'05'07'00'21,
    0x0'05'07'00'22,
    0x0'05'07'00'41,
    0x0'05'06'07'13,
    0x0'05'06'07'21,
    0x0'05'06'07'31,
    0x0'05'06'07'41,
    0x0'05'06'06'31,
    0x0'05'06'06'32,
    0x0'05'06'05'21,
    0x0'05'06'05'23,
    0x0'05'06'05'32,
    0x0'05'06'05'41,
    0x0'05'06'05'42,
    0x0'05'06'00'23,
    0x0'05'06'00'32,
    0x0'05'05'07'12,
    0x0'05'05'07'41,
    0x0'05'05'06'15,
    0x0'05'05'06'17,
    0x0'05'05'06'18,
    0x0'05'05'06'23,
    0x0'05'05'06'32,
    0x0'05'05'06'42,
    0x0'05'05'06'81,
    0x0'05'05'05'12,
    0x0'05'05'05'22,
    0x0'05'05'05'23,
    0x0'05'05'05'31,
    0x0'05'05'05'71,
    0x0'05'05'00'14,
    0x0'05'05'00'16,
    0x0'05'05'00'18,
    0x0'05'05'00'42,
    0x0'05'00'07'12,
    0x0'05'00'07'14,
    0x0'05'00'07'16,
    0x0'05'00'07'21,
    0x0'05'00'07'22,
    0x0'05'00'07'41,
    0x0'05'00'06'32,
    0x0'05'00'06'71,
    0x0'05'00'06'81,
    0x0'05'00'05'24,
    0x0'05'00'05'51,
    0x0'05'00'00'22,
    0x0'05'00'00'41,
    0x0'00'07'07'21,
    0x0'00'07'07'41,
    0x0'00'07'06'14,
    0x0'00'07'06'22,
    0x0'00'07'06'31,
    0x0'00'07'06'32,
    0x0'00'07'06'41,
    0x0'00'07'05'31,
    0x0'00'07'05'61,
    0x0'00'07'00'21,
    0x0'00'07'00'22,
    0x0'00'07'00'31,
    0x0'00'06'07'13,
    0x0'00'06'07'31,
    0x0'00'06'06'31,
    0x0'00'06'06'32,
    0x0'00'06'06'81,
    0x0'00'06'05'12,
    0x0'00'06'00'81,
    0x0'00'05'07'41,
    0x0'00'05'06'13,
    0x0'00'05'06'17,
    0x0'00'05'06'71,
    0x0'00'05'06'81,
    0x0'00'05'05'31,
    0x0'00'05'00'31,
    0x0'00'05'00'41,
    0x0'00'00'07'12,
    0x0'00'00'07'13,
    0x0'00'00'07'14,
    0x0'00'00'07'22,
    0x0'00'00'07'23,
    0x0'00'00'07'24,
    0x0'00'00'07'31,
    0x0'00'00'07'42,
    0x0'00'00'06'21,
    0x0'00'00'06'31,
    0x0'00'00'06'41,
    0x0'00'00'05'12,
    0x0'00'00'05'13,
    0x0'00'00'05'14,
    0x0'00'00'05'31,
    0x0'00'00'00'12,
    0x0'00'00'00'13,
    0x0'00'00'00'14,
    0x0'00'00'00'31,
    0x0'00'00'00'81,
};
// clang-format on

constexpr bool matmul_pack_grid_format(const DataFormat f)
{
    return f == DataFormat::Float16_b || f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b || f == DataFormat::Float32;
}

constexpr bool matmul_pack_per_tile_block(const MathFidelity fidelity, const DataFormat out, const DataFormat in_a, const DataFormat in_b, const std::uint32_t rt, const std::uint32_t ct)
{
    if (!matmul_cell_digits(static_cast<std::uint32_t>(fidelity), 1) || !matmul_cell_digits(rt, 1) || !matmul_cell_digits(ct, 1))
    {
        return false;
    }
    const std::uint64_t key = std::uint64_t(fidelity) << 32 | std::uint64_t(out) << 24 | std::uint64_t(in_a) << 16 | std::uint64_t(in_b) << 8 | rt << 4 | ct;
    for (const std::uint64_t c : matmul_pack_per_tile_cells)
    {
        if (c == key)
        {
            return true;
        }
    }
    return false;
}

// Cells of the LLK-only space (Float16, Bfp8 and Bfp2_b operands, throttle 2 and 3) where the block pack read slower than the per-tile pack
// (any K and accumulate): the other blocks of the sweep take the block pack, which read faster on 3400 of 4100 of them.
// clang-format off
// fidelity | out | in_a | in_b | rt, ct, throttle
inline constexpr std::uint64_t matmul_pack_llkx_per_tile_cells[] = {
    0x2'0f'0f'0f'130,
    0x2'0f'0f'07'130,
    0x2'0f'0f'06'130,
    0x2'0f'07'0f'310,
    0x2'0f'07'05'130,
    0x2'0f'06'05'130,
    0x2'0f'05'0f'310,
    0x2'0f'05'07'130,
    0x2'0f'05'06'130,
    0x2'0f'00'0f'180,
    0x2'0f'00'06'120,
    0x2'0f'00'05'310,
    0x2'07'06'00'142,
    0x2'07'00'07'222,
    0x2'07'00'05'152,
    0x2'07'00'00'222,
    0x2'02'01'01'130,
    0x2'02'01'01'310,
    0x2'06'07'0f'130,
    0x2'06'07'07'182,
    0x2'06'07'06'212,
    0x2'06'07'05'242,
    0x2'06'06'0f'210,
    0x2'06'06'06'222,
    0x2'06'06'00'222,
    0x2'06'05'05'222,
    0x2'06'00'05'152,
    0x2'01'02'02'210,
    0x2'01'02'01'210,
    0x2'01'06'06'210,
    0x2'01'01'02'210,
    0x2'01'01'01'210,
    0x2'01'05'05'210,
    0x2'01'00'00'210,
    0x2'05'0f'06'210,
    0x2'05'07'07'232,
    0x2'05'07'06'213,
    0x2'05'07'00'213,
    0x2'05'02'02'130,
    0x2'05'02'02'210,
    0x2'05'02'01'210,
    0x2'05'01'02'210,
    0x2'05'01'01'210,
    0x2'05'00'06'213,
    0x2'05'00'05'123,
    0x2'00'07'06'162,
    0x2'00'07'05'142,
    0x2'00'06'05'322,
    0x2'00'06'00'182,
    0x2'00'00'0f'160,
    0x2'00'00'00'512,
    0x2'00'00'00'513,
    0x3'0f'07'07'130,
    0x3'07'07'00'222,
    0x3'07'06'00'122,
    0x3'07'05'00'222,
    0x3'07'00'06'242,
    0x3'06'07'06'172,
    0x3'06'07'05'122,
    0x3'06'07'05'172,
    0x3'06'07'00'182,
    0x3'06'06'07'412,
    0x3'06'06'05'212,
    0x3'06'06'00'122,
    0x3'06'05'07'212,
    0x3'06'05'06'212,
    0x3'06'05'05'122,
    0x3'06'05'05'712,
    0x3'06'05'00'142,
    0x3'06'00'07'222,
    0x3'06'00'05'212,
    0x3'06'00'00'122,
    0x3'05'06'07'152,
    0x3'05'06'06'122,
    0x3'05'05'06'412,
    0x3'05'00'00'122,
    0x3'00'07'0f'120,
    0x3'00'07'00'213,
    0x3'00'02'02'210,
    0x3'00'02'01'210,
    0x3'00'06'07'222,
    0x3'00'06'00'232,
    0x3'00'01'02'210,
    0x3'00'01'01'210,
    0x3'00'05'0f'120,
    0x3'00'05'05'123,
    0x3'00'00'06'232,
    0x4'07'06'00'122,
    0x4'07'06'00'222,
    0x4'07'05'00'222,
    0x4'07'00'05'712,
    0x4'07'00'00'312,
    0x4'06'07'07'142,
    0x4'06'07'06'212,
    0x4'06'07'00'412,
    0x4'06'06'05'232,
    0x4'06'05'07'122,
    0x4'06'05'07'152,
    0x4'06'05'06'122,
    0x4'06'05'06'152,
    0x4'06'05'00'142,
    0x4'06'00'07'142,
    0x4'06'00'06'142,
    0x4'06'00'00'212,
    0x4'05'07'07'152,
    0x4'05'06'06'152,
    0x4'05'05'06'212,
    0x4'05'05'00'232,
    0x4'05'00'06'212,
    0x4'00'07'05'122,
    0x4'00'06'06'162,
    0x4'00'06'00'122,
    0x4'00'06'00'212,
    0x4'00'05'07'142,
    0x4'00'05'07'612,
    0x4'00'05'06'142,
    0x4'00'05'05'122,
    0x4'00'05'00'222,
    0x4'00'00'06'212,
    0x4'00'00'00'232,
    0x0'0f'0f'07'180,
    0x0'0f'0f'07'240,
    0x0'0f'0f'06'160,
    0x0'0f'0f'05'240,
    0x0'0f'0f'00'240,
    0x0'0f'05'0f'160,
    0x0'0f'05'07'130,
    0x0'0f'05'07'160,
    0x0'0f'05'00'160,
    0x0'0f'00'07'140,
    0x0'0f'00'05'210,
    0x0'0f'00'00'120,
    0x0'0f'00'00'220,
    0x0'07'0f'00'230,
    0x0'07'07'0f'420,
    0x0'07'07'07'212,
    0x0'07'06'0f'130,
    0x0'07'06'07'122,
    0x0'07'06'05'313,
    0x0'07'06'00'122,
    0x0'07'05'00'212,
    0x0'07'00'06'182,
    0x0'02'02'01'410,
    0x0'02'01'02'170,
    0x0'02'01'02'410,
    0x0'02'01'02'610,
    0x0'06'06'07'122,
    0x0'06'05'07'132,
    0x0'06'05'06'132,
    0x0'06'05'06'242,
    0x0'06'00'00'222,
    0x0'06'00'00'223,
    0x0'01'02'01'210,
    0x0'01'02'01'310,
    0x0'01'02'01'610,
    0x0'01'01'02'170,
    0x0'01'01'02'180,
    0x0'01'00'00'410,
    0x0'05'06'0f'420,
    0x0'05'06'05'222,
    0x0'05'06'00'122,
    0x0'05'01'02'180,
    0x0'06'07'06'213,
    0x0'05'05'0f'210,
    0x0'05'00'06'122,
    0x0'05'00'06'123,
    0x0'05'00'06'233,
    0x0'05'00'05'212,
    0x0'00'0f'07'230,
    0x0'00'0f'06'140,
    0x0'00'0f'05'160,
    0x0'00'07'06'122,
    0x0'00'02'01'610,
    0x0'00'06'0f'410,
    0x0'00'06'07'182,
    0x0'00'06'05'212,
    0x0'00'01'02'130,
    0x0'00'01'02'180,
    0x0'00'01'01'180,
    0x0'00'05'07'212,
    0x0'00'05'06'212,
    0x0'00'00'00'153,
};
// clang-format on

constexpr bool matmul_pack_llkx_format(const DataFormat f)
{
    return f == DataFormat::Float16 || f == DataFormat::Float16_b || f == DataFormat::Float32 || f == DataFormat::Bfp8 || f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b || f == DataFormat::Bfp2_b;
}

// The LLK-only space: a Float16, Bfp8 or Bfp2_b operand or output, or throttle 2 or 3 (the grid sweep covers the other blocks, which keep matmul_pack_form_base_k).
constexpr bool matmul_pack_llkx_space(const DataFormat in_a, const DataFormat in_b, const DataFormat out, const std::uint32_t throttle)
{
    const auto grid = [](const DataFormat f) { return f == DataFormat::Float16_b || f == DataFormat::Bfp8_b || f == DataFormat::Bfp4_b || f == DataFormat::Float32; };
    return throttle == 2 || throttle == 3 || !grid(in_a) || !grid(in_b) || !grid(out);
}

constexpr bool matmul_pack_llkx_per_tile(const MathFidelity fidelity, const DataFormat out, const DataFormat in_a, const DataFormat in_b, const std::uint32_t rt, const std::uint32_t ct,
                                         const std::uint32_t throttle)
{
    if (!matmul_cell_digits(static_cast<std::uint32_t>(fidelity), 1) || !matmul_cell_digits(rt, 1) || !matmul_cell_digits(ct, 1) ||
        !matmul_cell_digits(throttle, 1))
    {
        return false;
    }
    const std::uint64_t key =
        std::uint64_t(fidelity) << 36 | std::uint64_t(out) << 28 | std::uint64_t(in_a) << 20 | std::uint64_t(in_b) << 12 | rt << 8 | ct << 4 | throttle;
    for (const std::uint64_t c : matmul_pack_llkx_per_tile_cells)
    {
        if (c == key)
        {
            return true;
        }
    }
    return false;
}

// Output pack form of a matmul block: 0 per tile, 1 one block run, 2 the closed block (padded pages and small tiles). in_a and in_b are the A and B operand formats, r0 and c1 the in0 tile height and in1 tile width. The one decision of the
// harness (matmul_pack_form of matmul_sweep.py mirrors it).
constexpr int matmul_pack_form_base_k(const MathFidelity fidelity, const bool half_sync, const std::uint32_t throttle, const std::uint32_t kt, const std::uint32_t rt, const std::uint32_t ct,
                                 const DataFormat in_a, const DataFormat in_b, const DataFormat out, const std::uint32_t r0 = 32, const std::uint32_t c1 = 32, [[maybe_unused]] const bool dense_pages = false,
                                 const bool l1_acc = false)
{
    const bool small = r0 < 32 || c1 < 32;
    const bool block_float_out = matmul_format_block_float(out);
    // the packer's L1 accumulate of a Float32 output reads and writes 64 byte rows: at half sync the block run reads slower than the per-tile pack
    if (l1_acc && half_sync && out == DataFormat::Float32)
    {
        return 0;
    }
    if (rt * ct < 2)
    {
        return 0;
    }
    // small tiles too: the 2 tile closed block of the math only sweep reads 26 cycles behind main's per-tile pack at LoFi and HiFi2
    if (half_sync && matmul_pack_two_tile_per_tile(fidelity, out, rt, ct, kt))
    {
        return 0;
    }
    // LoFi and HiFi2 blocks of three or more K tiles take the closed block, which reads faster than the per-tile pack, except in the cells of matmul_pack_per_tile_cells
    if ((fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2) && half_sync && throttle == 0 && kt >= 3 && !small && matmul_pack_grid_format(in_a) && matmul_pack_grid_format(in_b) &&
        matmul_pack_grid_format(out) && !matmul_pack_per_tile_block(fidelity, out, in_a, in_b, rt, ct))
    {
        return 2;
    }
    if (fidelity == MathFidelity::LoFi && kt > 1 && half_sync)
    {
        return 0;
    }
    if (matmul_pack_per_tile_cell(fidelity, half_sync, throttle, in_a, in_b, out, rt, ct, kt, r0, c1))
    {
        return 0;
    }
    // HiFi2 two-tile blocks of one K tile (not to a block float output), and one-row Bfp8_b blocks of five or more tiles from Float32 operands: the per-tile pack is on the critical path
    if (half_sync && throttle == 0 && !small && out != DataFormat::Float32 && (in_a == DataFormat::Float16_b || in_a == DataFormat::Float32) && fidelity == MathFidelity::HiFi2 &&
        ((kt == 1 && rt * ct == 2 && !block_float_out) || (in_a == DataFormat::Float32 && out == DataFormat::Bfp8_b && rt == 1 && ct >= 5)))
    {
        return block_float_out ? 2 : 1;
    }
    // small tiles packed to Float32 behind Float16_b operands: the closed block beats the per-tile pack at LoFi
    if (half_sync && throttle == 0 && fidelity == MathFidelity::LoFi && kt == 1 && small && out == DataFormat::Float32 && in_a == DataFormat::Float16_b && ct >= 4)
    {
        return 2;
    }
    // small tiles packed to Float32 behind Bfp8_b operands: the closed block beats the per-tile pack at LoFi and HiFi2 half sync
    if (half_sync && throttle == 0 && kt == 1 && (fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2) && small && in_a == DataFormat::Bfp8_b && out == DataFormat::Float32 &&
        rt * ct >= 4)
    {
        return 2;
    }
    // a Bfp4_b output of two or more full tiles takes the closed block pack at half sync too, except against a Float32 operand
    if (out == DataFormat::Bfp4_b && !small && in_a != DataFormat::Float32 && in_b != DataFormat::Float32)
    {
        return 2;
    }
    // half sync at HiFi2: one K tile of small tiles, or with a Float32 output, leaves the per-tile pack on the critical path
    const bool half_block = kt == 1 && fidelity == MathFidelity::HiFi2 && (small || out == DataFormat::Float32);
    if (half_sync && ((fidelity != MathFidelity::LoFi && !half_block) || throttle >= 4 || (small && out == DataFormat::Float32) ||
                      ((in_a == DataFormat::Float32 || (in_b == DataFormat::Float32 && out == DataFormat::Bfp4_b)) && out != DataFormat::Float32 && rt * ct >= 3)))
    {
        return 0;
    }
    return (small || block_float_out) ? 2 : 1;
}

// Blocks of the math only sweep (dense_pages: the perf sweep of math without unpack) where the pack form of the table reads behind main's per-tile pack: the
// form of the cell instead (0 per tile; the block run of a block float output writes wrong data), keyed on the operand and output formats, the block and the k
// steps (any accumulate). Guard: no function of this header returns form 1 (one program run: _llk_pack_block_fast_ and _llk_pack_block_ in
// matmul_dyn_switch_test.cpp) for a block float output. matmul_pack_form_base_k and matmul_pack_form_k return 2 there (the closed block, which writes the
// padded block float pages), and the rows below hold form 0. matmul_dyn_switch_test.cpp static_asserts it, and
// hardware_free/kernels/test_matmul_harness_pack.py compiles this header over the grid and fails on a form 1 for a block float output.
// Production has the same guard: llk_pack_block_is_contiguous is false for a block float output (hw/ckernels/blackhole/metal/llk_api/llk_pack_block.h:15-21), so
// its pack form B never takes the one run (:1049) and takes the closed block (:1065).
struct matmul_pack_dense_cell
{
    MathFidelity fidelity;
    DataFormat out;
    DataFormat in_a;
    DataFormat in_b;
    std::uint8_t rt, ct, kt;
    std::uint8_t form;
};
inline constexpr matmul_pack_dense_cell matmul_pack_dense_cells[] = {
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Bfp8_b, DataFormat::Bfp8_b, 4, 2, 4, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float16_b, DataFormat::Float16_b, 1, 4, 4, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float16_b, DataFormat::Float16_b, 2, 4, 4, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float32, DataFormat::Float32, 1, 3, 1, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float32, DataFormat::Float32, 1, 3, 3, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float32, DataFormat::Float32, 1, 3, 4, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float32, DataFormat::Float32, 1, 4, 1, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float32, DataFormat::Float32, 1, 4, 4, 0},
    {MathFidelity::LoFi, DataFormat::Bfp8_b, DataFormat::Float32, DataFormat::Float32, 4, 1, 4, 0},
};

// -1 where the table's form stays
constexpr int matmul_pack_dense_form(const MathFidelity fidelity, const std::uint32_t kt, const std::uint32_t rt, const std::uint32_t ct, const DataFormat in_a, const DataFormat in_b,
                                     const DataFormat out)
{
    for (const matmul_pack_dense_cell& c : matmul_pack_dense_cells)
    {
        if (c.fidelity == fidelity && c.out == out && c.in_a == in_a && c.in_b == in_b && c.rt == rt && c.ct == ct && c.kt == kt)
        {
            return c.form;
        }
    }
    return -1;
}

// Half sync cells where the closed block reads slower than main: its back to back tile writes win the L1 bank over the unpacker reads, so they take the
// per-tile pack (measured per cell)
// clang-format off
// fidelity, throttle | in_a | in_b | out | rt, ct | kt | l1_acc
inline constexpr std::uint64_t matmul_pack_closed_off_cells[] = {
    0x20'07'07'07'13'01'0,
    0x22'06'07'06'16'01'0,
    0x22'06'06'06'32'03'0,
    0x22'06'05'06'12'08'0,
    0x22'06'00'06'12'03'0,
    0x22'05'07'06'12'08'0,
    0x22'05'06'06'12'08'0,
    0x22'05'00'06'12'03'0,
    0x20'00'0f'06'22'01'0,
    0x20'00'06'06'14'03'0,
    0x20'00'06'06'14'08'0,
    0x20'00'06'06'14'20'0,
    0x30'07'07'07'21'01'0,
    0x30'05'05'07'12'01'0,
    0x30'05'05'07'21'01'0,
    0x00'07'00'07'51'08'0,
    0x00'07'00'07'71'03'0,
    0x00'06'06'07'13'01'1,
    0x00'06'06'06'17'04'0,
    0x00'06'06'06'71'04'0,
    0x00'06'05'00'42'04'0,
    0x00'06'00'05'41'03'1,
    0x00'05'06'06'13'03'0,
    0x02'05'05'06'22'08'0,
    0x00'05'05'06'32'03'0,
    0x00'05'05'06'32'08'0,
    0x00'05'05'06'32'20'0,
    0x00'05'00'07'31'08'1,
    0x00'05'00'06'23'03'0,
    0x00'05'00'06'23'20'0,
    0x00'00'0f'07'15'08'0,
    0x00'00'07'0f'22'03'0,
    0x00'00'07'07'13'08'0,
    0x00'00'07'07'13'20'0,
    0x00'00'07'07'15'08'0,
    0x00'00'07'07'15'20'0,
    0x00'00'06'07'12'03'0,
    0x00'00'06'07'12'08'0,
    0x00'00'06'07'12'20'0,
    0x00'00'06'06'12'03'0,
    0x00'00'06'06'12'08'0,
    0x00'00'06'06'12'20'0,
    0x00'00'06'06'81'03'0,
    0x00'00'06'05'12'03'0,
    0x00'00'06'05'12'08'0,
    0x00'00'06'05'12'08'1,
    0x00'00'06'05'12'20'0,
    0x00'00'06'00'16'20'0,
    0x00'00'06'00'17'03'0,
    0x00'00'06'00'22'04'0,
    0x00'00'06'00'71'03'0,
    0x00'00'05'07'15'08'0,
    0x00'00'05'07'15'20'0,
    0x00'00'05'07'16'03'0,
    0x00'00'05'07'16'08'0,
    0x00'00'05'07'16'20'0,
    0x00'00'05'07'17'03'0,
    0x00'00'05'07'17'08'0,
    0x00'00'05'07'17'20'0,
    0x00'00'05'06'12'08'0,
    0x02'00'05'06'12'08'0,
    0x03'00'05'06'14'03'0,
    0x00'00'05'05'13'03'1,
    0x00'00'00'07'12'03'0,
    0x00'00'00'07'12'04'0,
    0x00'00'00'07'12'08'0,
    0x00'00'00'07'12'20'0,
    0x00'00'00'07'15'08'0,
    0x00'00'00'07'15'20'0,
    0x00'00'00'07'16'03'0,
    0x00'00'00'07'16'08'0,
    0x00'00'00'07'16'20'0,
    0x00'00'00'07'17'03'0,
    0x00'00'00'07'17'08'0,
    0x00'00'00'07'17'20'0,
    0x00'00'00'07'23'03'0,
    0x00'00'00'07'23'08'0,
    0x00'00'00'07'24'03'0,
    0x00'00'00'07'24'08'0,
    0x00'00'00'07'24'20'0,
    0x02'00'00'06'21'08'0,
    0x00'00'00'06'23'04'0,
    0x00'00'00'06'41'03'0,
    0x00'00'00'05'13'03'1,
    0x00'00'00'05'16'08'1,
};
// clang-format on

constexpr bool matmul_pack_closed_off(const MathFidelity fidelity, const std::uint32_t throttle, const DataFormat in_a, const DataFormat in_b, const DataFormat out, const std::uint32_t rt,
                                      const std::uint32_t ct, const std::uint32_t kt, const bool l1_acc)
{
    if (!matmul_cell_digits(static_cast<std::uint32_t>(fidelity), 1) || !matmul_cell_digits(throttle, 1) || !matmul_cell_digits(rt, 1) ||
        !matmul_cell_digits(ct, 1) || !matmul_cell_digits(kt, 2))
    {
        return false;
    }
    const std::uint64_t key = std::uint64_t(fidelity) << 48 | std::uint64_t(throttle) << 44 | std::uint64_t(in_a) << 36 | std::uint64_t(in_b) << 28 |
                              std::uint64_t(out) << 20 | std::uint64_t(rt) << 16 | std::uint64_t(ct) << 12 | std::uint64_t(kt) << 4 | std::uint64_t(l1_acc);
    for (const std::uint64_t c : matmul_pack_closed_off_cells)
    {
        if (c == key)
        {
            return true;
        }
    }
    return false;
}

// The output pack form of a matmul block: matmul_pack_form_base_k, and for the blocks it leaves on the per-tile pack at half sync (two or more full tiles, throttle 0, 2 or 3, no packer L1 accumulate,
// Float and block float formats) the block pack of the LLK-only sweep: the plain block run, the closed block for a block float output, except the cells of matmul_pack_llkx_per_tile_cells.
constexpr int matmul_pack_form_k(const MathFidelity fidelity, const bool half_sync, const std::uint32_t throttle, const std::uint32_t kt, const std::uint32_t rt, const std::uint32_t ct,
                                 const DataFormat in_a, const DataFormat in_b, const DataFormat out, const std::uint32_t r0 = 32, const std::uint32_t c1 = 32, const bool dense_pages = false,
                                 const bool l1_acc = false)
{
    if (!half_sync && l1_acc && r0 == 32 && c1 == 32 && matmul_pack_full_l1_per_tile(fidelity, in_a, in_b, out, rt, ct, kt))
    {
        return 0;
    }
    if (half_sync && r0 == 32 && c1 == 32 && !l1_acc &&
        (matmul_pack_exact_per_tile(fidelity, throttle, in_a, in_b, out, rt, ct, kt) || matmul_pack_two_tile_per_tile(fidelity, out, rt, ct, kt)))
    {
        return 0;
    }
    if (dense_pages && half_sync && r0 == 32 && c1 == 32 && !l1_acc && throttle == 0)
    {
        const int dense = matmul_pack_dense_form(fidelity, kt, rt, ct, in_a, in_b, out);
        if (dense >= 0)
        {
            return dense;
        }
    }
    int form = matmul_pack_form_base_k(fidelity, half_sync, throttle, kt, rt, ct, in_a, in_b, out, r0, c1, dense_pages, l1_acc);
    if (form == 0 && half_sync && rt * ct >= 2 && r0 == 32 && c1 == 32 && !l1_acc && (throttle == 0 || throttle == 2 || throttle == 3) && matmul_pack_llkx_format(in_a) && matmul_pack_llkx_format(in_b) &&
        matmul_pack_llkx_format(out) && matmul_pack_llkx_space(in_a, in_b, out, throttle) && !matmul_pack_llkx_per_tile(fidelity, out, in_a, in_b, rt, ct, throttle))
    {
        form = matmul_format_block_float(out) ? 2 : 1;
    }
    if (form == 2 && half_sync && matmul_pack_closed_off(fidelity, throttle, in_a, in_b, out, rt, ct, kt, l1_acc))
    {
        return 0;
    }
    return form;
}


// Whether a cell table holds the block (the cells of one table are a key, not a list of independent flags)
template <std::size_t N>
constexpr bool matmul_cell_in(const matmul_grid_main_cell (&cells)[N], const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0,
                              const DataFormat out, const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle, const bool l1_acc, const std::uint32_t nb)
{
    for (const matmul_grid_main_cell& c : cells)
    {
        if (c.fidelity == fidelity && c.half_sync == half_sync && c.fp32_acc == fp32_acc && c.in1 == in1 && c.in0 == in0 && c.out == out && c.rt == rt && c.ct == ct && c.kt == kt &&
            c.throttle == throttle && c.l1_acc == l1_acc && c.nb == nb)
        {
            return true;
        }
    }
    return false;
}

// Cells where the half sync DEST flip drops its base write (the next op sets it) instead of keeping it, which the keep rule below applies to every Bfp8_b output at LoFi and HiFi2: the
// 2x4 block of a Float16_b in1 against a Bfp4_b in0 at throttle 2 reads 0.5 cycles faster without the write.
inline constexpr matmul_grid_main_cell matmul_keep_flip_off_cells[] = {
    {MathFidelity::LoFi, true, false, DataFormat::Float16_b, DataFormat::Bfp4_b, DataFormat::Bfp8_b, 2, 4, 8, 2, false, 1},
};

constexpr bool matmul_keep_flip_off(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out, const std::uint32_t rt,
                                    const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle = 0, const bool l1_acc = false, const std::uint32_t nb = 1)
{
    return matmul_cell_in(matmul_keep_flip_off_cells, fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb);
}

// Whether the half sync DEST flip of a block keeps its base write: a Bfp8_b output below HiFi3 reads slower without it, except the cells above.
constexpr bool matmul_keep_flip_write(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out, const std::uint32_t rt,
                                      const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle = 0, const bool l1_acc = false, const std::uint32_t nb = 1)
{
    return out == DataFormat::Bfp8_b && (fidelity == MathFidelity::LoFi || fidelity == MathFidelity::HiFi2) &&
           !matmul_keep_flip_off(fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb);
}

// Half sync cells that keep main's base write of the DEST flip (the skipped base write reads slower). Only the flip is main's here: the harness section end is the single stall end (main_section_end false) for these cells.
inline constexpr matmul_grid_main_cell matmul_main_flip_cells[] = {
    {MathFidelity::LoFi, true, false, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Bfp4_b, 1, 7, 8, 0, false, 1},
    {MathFidelity::LoFi, true, false, DataFormat::Float32, DataFormat::Bfp4_b, DataFormat::Float16_b, 1, 7, 3, 0, false, 1},
};

constexpr bool matmul_main_flip(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out,
                                const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle = 0, const bool l1_acc = false,
                                const std::uint32_t nb = 1)
{
    return matmul_cell_in(matmul_main_flip_cells, fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb);
}

constexpr bool matmul_unfused_post(const MathFidelity fidelity, const bool half_sync, const bool fp32_acc, const DataFormat in1, const DataFormat in0, const DataFormat out,
                                   const std::uint32_t rt, const std::uint32_t ct, const std::uint32_t kt, const std::uint32_t throttle = 0, const bool l1_acc = false,
                                   const std::uint32_t nb = 1)
{
    return matmul_cell_in(matmul_unfused_post_cells, fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb);
}

// Blocks of nb > 1 inner K blocks (the nb digit of the key) where the keyed forms read slower than main's, so they keep main's unpack and math form. Only the
// harness runs such blocks (MATMUL_BLOCK_NB); the kernels pass nb = 1, whose cells are in matmul_grid_main_cells of llk_matmul_forms.h. Same literal layout as
// that table, sorted by value.
// clang-format off
inline constexpr std::uint64_t matmul_harness_grid_main_cells[] = {
    0x01'10'00'00'00'81'03'04,
    0x01'10'00'00'05'12'08'04,
    0x01'10'00'06'07'17'03'02,
    0x01'10'00'07'07'17'08'02,
    0x01'10'05'06'05'31'08'04,
    0x01'10'05'07'00'17'03'04,
    0x01'10'05'07'06'17'03'04,
    0x01'10'06'07'00'23'03'02,
    0x01'10'07'00'07'41'08'02,
    0x01'11'00'00'00'14'08'02,
    0x01'11'00'00'06'31'03'04,
    0x01'11'00'00'06'31'08'02,
    0x01'11'00'05'06'14'08'02,
    0x01'11'00'05'07'12'01'04,
    0x01'11'00'06'05'14'01'04,
    0x01'11'00'06'07'21'08'04,
    0x01'11'00'07'00'13'08'04,
    0x01'11'05'00'00'21'01'04,
    0x01'11'05'00'07'31'08'02,
    0x01'11'05'06'05'12'01'02,
    0x01'11'05'07'00'21'01'04,
    0x01'11'05'07'05'12'01'02,
    0x01'11'06'00'07'31'08'02,
    0x01'11'06'06'00'11'01'04,
    0x01'11'06'07'05'12'01'04,
    0x01'11'07'00'00'31'08'04,
    0x01'11'07'00'05'12'01'02,
    0x01'11'07'00'07'21'01'04,
    0x01'11'07'00'07'31'01'02,
    0x01'11'07'05'00'11'01'02,
    0x01'11'07'06'05'12'01'02,
    0x01'11'07'07'00'13'01'02,
    0x21'10'00'07'05'16'08'02,
    0x21'10'06'06'00'11'01'04,
    0x21'10'06'07'07'21'01'02,
    0x21'11'00'00'07'21'01'02,
    0x21'11'00'05'07'12'01'04,
    0x21'11'05'00'07'21'01'02,
    0x21'11'05'05'00'11'01'04,
    0x21'11'05'07'00'11'01'02,
    0x21'11'07'06'00'11'01'02,
    0x31'11'07'07'00'31'01'04,
};
// clang-format on
constexpr std::uint32_t matmul_harness_grid_main_count = sizeof(matmul_harness_grid_main_cells) / sizeof(matmul_harness_grid_main_cells[0]);

// the table is sorted and free of duplicates, as the bisection needs, and holds only blocks of nb > 1 (the nb digit is the lowest nibble)
constexpr bool matmul_harness_grid_main_valid()
{
    for (std::uint32_t i = 0; i < matmul_harness_grid_main_count; i++)
    {
        if ((i > 0 && matmul_harness_grid_main_cells[i - 1] >= matmul_harness_grid_main_cells[i]) || (matmul_harness_grid_main_cells[i] & 0xF) <= 1)
        {
            return false;
        }
    }
    return true;
}

static_assert(matmul_harness_grid_main_valid(), "matmul_harness_grid_main_cells must be strictly increasing and hold only nb > 1");

constexpr bool matmul_harness_grid_main_has(const std::uint64_t key)
{
    std::uint32_t lo = 0;
    std::uint32_t hi = matmul_harness_grid_main_count;
    while (lo < hi)
    {
        const std::uint32_t mid = (lo + hi) / 2;
        if (matmul_harness_grid_main_cells[mid] < key)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo < matmul_harness_grid_main_count && matmul_harness_grid_main_cells[lo] == key;
}

// matmul_grid_main_form for the harness: the cells of the kernels' table plus the nb > 1 cells above.
constexpr bool matmul_harness_grid_main_form(
    const MathFidelity fidelity,
    const bool half_sync,
    const bool fp32_acc,
    const DataFormat in1,
    const DataFormat in0,
    const DataFormat out,
    const std::uint32_t rt,
    const std::uint32_t ct,
    const std::uint32_t kt,
    const std::uint32_t throttle = 0,
    const bool l1_acc            = false,
    const std::uint32_t nb       = 1)
{
    return matmul_grid_main_form(fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb) ||
           matmul_harness_grid_main_has(matmul_grid_main_key(fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kt, throttle, l1_acc, nb));
}

// matmul_form_k for the harness (the harness passes nb): 0, main's unpack and math form, where the block is a cell of either grid table or a tiny main cell;
// the caller's k steps per section otherwise.
template <
    MathFidelity math_fidelity,
    int sync,
    bool dest_acc,
    std::uint32_t kt_per_section,
    std::uint32_t kt_dim,
    DataFormat in0,
    DataFormat in1,
    DataFormat out_format,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t throttle  = 0,
    bool l1_acc             = false,
    std::uint32_t nb        = 1,
    std::uint32_t in0_r_dim = matmul_tile_dim,
    std::uint32_t in1_c_dim = matmul_tile_dim>
constexpr std::uint32_t matmul_harness_form_k()
{
    return (matmul_harness_grid_main_form(math_fidelity, sync == 0, dest_acc, in1, in0, out_format, rt_dim, ct_dim, kt_dim, throttle, l1_acc, nb) ||
            matmul_tiny_main_form(math_fidelity, sync == 0, dest_acc, in1, in0, out_format, in0_r_dim, in1_c_dim, rt_dim, ct_dim, kt_dim))
               ? 0
               : kt_per_section;
}
} // namespace ckernel
