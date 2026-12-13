// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared steps of the LLK 2.0 data-movement compute kernels (twins of ttnn's tilize / untilize / typecast /
// transpose kernels), each with 1.0's buffer protocol (namespace llk2_datamove):
//   format_of(token)            a Metal 2.0 DFB binding token's data format as an llk::DataFormat
//   tilize_row<Mods>(x, o)      one tile row of row-major L1 data -> its tiles in L1, as 1.0's kernel_lib tilize
//                               splits it: the fast plan (bf16, width >= 2) in 1.0's fast_tilize_block chunks (4s,
//                               then 2 + 3 for 5), else the exact plan in Dest-section-sized chunks
//   tilize_blocks<W>(in, out, n) n tile rows of W tiles: wait W pages, reserve W, tilize_row, push W, pop W
//                               (1.0 compute_kernel_lib::tilize, WaitBlock, InitAndUninit, no reconfig)
//   untilize_blocks<W>(in, out, n) n tile rows of W tiles -> row-major rows, as 1.0's compute_kernel_lib::untilize:
//                               fast_untilize for bf16 in and out at W >= 2, else pack_untilize, in sub-blocks of
//                               the largest divisor of W that fits a Dest section when W does not
// Every spec is built from compile-time formats and sizes (the same on every TRISC).

#include <cstdint>

#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/tilize.h"
#include "compute_api/untilize.h"
#include "tensor/tensor.h"

namespace llk2_datamove
{

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

// Tiles of a Dest section in this kernel's Dest mode (1.0's DEST_AUTO_LIMIT with half sync: 8, or 4 with fp32).
inline constexpr std::uint32_t section_tiles = llk::llk_lib::dest_section_space / 64;

// ---- Tilize ----

// One chunk of N tiles from tile column c0 of the row tensor x into the tile row o.
// PackKept: the pack thread holds this chunk's pack configuration (spec A1 scope form: tilize_blocks prepared it).
template <llk::tilize_modifiers M, std::uint32_t N, bool PackKept = false, class X, class O>
inline void tilize_chunk(const X& x, const O& o, const std::uint32_t c0)
{
    constexpr llk::Spec view              = llk::narrowed(X::spec, llk::Cols, N);
    constexpr llk::DataFormat dest_format = llk::tilize_dest_format(view, M, llk::kernel_settings);
    using Ring                            = llk::DestRing<llk::spec_object<llk::make_spec<32, 32 * N, dest_format, 32, 32>(llk::Storage::Dest)>>;
    auto acc                              = llk::reserve_back<Ring>();
    auto t                                = llk::tilize<M>(llk::cols<N>(x, c0), acc);
    auto z                                = llk::pack<llk::pack_modifiers {.kept = PackKept}>(t, llk::cols<N>(o, c0));
    (void)z;
    llk::release(t);
}

// One tile row of W tiles. The fast plan is 1.0's: bf16 rows at least 2 tiles wide with two Dest sections.
// The fast plan is 1.0's: bf16 rows at least 2 tiles wide with two Dest sections.
template <llk::tilize_modifiers M, std::uint32_t W, llk::DataFormat In>
inline constexpr bool tilize_fast = !M.exact && In == llk::DataFormat::Float16_b && W > 1 && llk::kernel_settings.dest_sections == 2;

// Plain plan: chunks of n tiles (a Dest section), the full ones packed with one pack configuration.
template <std::uint32_t W>
inline constexpr std::uint32_t tilize_chunk_tiles = W < section_tiles ? W : section_tiles;

// PackKept (plain plan): the pack thread holds the full chunks' pack configuration (tilize_blocks prepared it).
template <llk::tilize_modifiers M, std::uint32_t W, bool PackKept = false, class X, class O>
inline void tilize_row(const X& x, const O& o)
{
    constexpr bool fast = tilize_fast<M, W, X::spec.format>;
    if constexpr (fast)
    {
        // 1.0's fast_tilize_block: chunks of 4 while more than 5 remain, then 2 + 3 for 5, else the rest.
        constexpr std::uint32_t fours = W > 5 ? (W - 5 + 3) / 4 : 0;
        constexpr std::uint32_t tail  = W - 4 * fours;
        if constexpr (fours != 0) // (a plain loop would instantiate chunk<4> on a 2- or 3-tile row)
        {
            for (std::uint32_t k = 0; k < fours; k++)
            {
                tilize_chunk<M, 4>(x, o, 4 * k);
            }
        }
        if constexpr (tail == 5)
        {
            tilize_chunk<M, 2>(x, o, 4 * fours);
            tilize_chunk<M, 3>(x, o, 4 * fours + 2);
        }
        else
        {
            tilize_chunk<M, tail>(x, o, 4 * fours);
        }
    }
    else
    {
        constexpr std::uint32_t n    = tilize_chunk_tiles<W>;
        constexpr std::uint32_t full = W / n;
        constexpr std::uint32_t tail = W % n;
        tilize_chunk<M, n>(x, o, 0);
        for (std::uint32_t k = 1; k < full; k++)
        {
            tilize_chunk<M, n, PackKept>(x, o, n * k);
        }
        if constexpr (tail != 0)
        {
            tilize_chunk<M, tail>(x, o, n * full);
        }
    }
}

// Specs inside templates are named as spec_object<...>: the device compilers reject reference variable templates
// (l1_spec, l1_rows_spec) as dependent template arguments (knowledge/compiler.md).
// n tile rows of W tiles from the row-major buffer in to the tiled buffer out, with 1.0's waits (W pages per row).
template <std::uint32_t W, llk::DataFormat In, llk::DataFormat Out, llk::tilize_modifiers M = llk::tilize_modifiers {}, class InBuf, class OutBuf>
inline void tilize_blocks(InBuf& in, OutBuf& out, const std::uint32_t n)
{
    // Spec A1 scope form (plain plan): the full chunks' pack configured up front, before the row's wait (1.0
    // configures the pack once, in its init); a tail chunk packs with its own configuration, so every row prepares.
    constexpr bool fast        = tilize_fast<M, W, In>;
    constexpr llk::Spec row_rm = llk::make_rows_spec<32, 32 * W, In>();
    constexpr llk::Spec row_t  = llk::make_spec<32, 32 * W, Out, 32, 32>(llk::Storage::L1);
    for (std::uint32_t b = 0; b < n; ++b)
    {
        auto x = llk::wait_front<llk::spec_object<row_rm>>(in);
        auto o = llk::reserve_back<llk::spec_object<row_t>>(out);
        tilize_row<M, W, !fast>(x, o);
        llk::release(o);
        llk::release(x);
    }
}

// ---- Untilize ----

// 1.0 kernel_lib's split of a plain (pack_untilize) row wider than a Dest section: the largest width <= the section
// that divides W.
constexpr std::uint32_t untilize_sub_width(const std::uint32_t w, const std::uint32_t limit)
{
    if (w <= limit)
    {
        return w;
    }
    for (std::uint32_t s = limit; s > 0; --s)
    {
        if (w % s == 0)
        {
            return s;
        }
    }
    return 1;
}

template <std::uint32_t W, llk::DataFormat In, llk::DataFormat Out>
struct UntilizeShape
{
    // 1.0's fast_untilize: Float16_b in and out (also Bfp8_b / Bfp4_b in, not ported here), at least 2 tiles wide.
    static constexpr bool fast         = W >= 2 && In == llk::DataFormat::Float16_b && Out == llk::DataFormat::Float16_b;
    static constexpr std::uint32_t sub = fast ? W : untilize_sub_width(W, section_tiles);
};

// n tile rows of W tiles from the tiled buffer in to the row-major buffer out. Straight: a 32-bit input with a
// 32-bit Dest goes straight to Dest (the 1.0 kernel's UnpackToDestFp32), else through SrcA (1.0's Default mode).
template <std::uint32_t W, llk::DataFormat In, llk::DataFormat Out, bool Straight, class InBuf, class OutBuf>
inline void untilize_blocks(InBuf& in, OutBuf& out, const std::uint32_t n)
{
    using S                                = UntilizeShape<W, In, Out>;
    constexpr std::uint32_t sub            = S::sub;
    constexpr llk::untilize_modifiers mods = llk::untilize_modifiers {S::fast, Straight};
    for (std::uint32_t r = 0; r < n; ++r)
    {
        auto o = llk::reserve_back<llk::spec_object<llk::make_rows_spec<32, 32 * W, Out>()>>(out);
        for (std::uint32_t b = 0; b < W / sub; ++b)
        {
            auto x = llk::wait_front<llk::spec_object<llk::make_spec<32, 32 * sub, In, 32, 32>(llk::Storage::L1)>>(in);
            auto z = llk::untilize<mods>(x, llk::cols<sub>(o, b * sub));
            (void)z;
            llk::release(x);
        }
        llk::release(o);
    }
}

} // namespace llk2_datamove
