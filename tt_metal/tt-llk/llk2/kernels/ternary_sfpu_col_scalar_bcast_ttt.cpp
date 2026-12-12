// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/ternary/device/kernels/compute/ternary_sfpu_col_scalar_bcast_ttt.cpp
// for its traced variant (the DiT's lerp with a one-element weight tensor: out = a + w * (b - a), w broadcast by the
// reader), selected by TernaryDeviceOperation's factory (ternary_program_factory.cpp) behind the LLK 2.0 switch. Same
// DFBs (in_a, in_b, in_c, out), named compile-time args (num_tiles_per_cycle, scalar_is_true), runtime args (num_tiles,
// tile_freq, tile_start) and defines as the 1.0 kernel; the factory adds LLK2_DEST_FP32 and LLK2_MATH_FIDELITY.
// Formats come from the DFB binding tokens.
//
// As 1.0: the broadcast operand (in_c, BCAST_C) is waited once per run of tile_freq tiles and popped after it; per
// output tile, wait in_a and in_b, copy a, b, c into three tiles of one Dest section (1.0 copy_tile to Dest 0, 1, 2;
// Float32 with a 32-bit Dest goes straight to Dest, the factory's UnpackToDest), vec_lerp (1.0 lerp_tile<Float32>
// (0, 1, 2, 0)), pack tile 0 into out, pop in_a and in_b.
// Ported: the traced variant only (BCAST_C = 1, BCAST_A = BCAST_B = 0, lerp). The factory keeps 1.0 for every other
// form, which then prints LLK2_SWITCH_MISS. FILL_LLK / FILL_WITH_VALUE_FLOAT and scalar_is_true are not used by this
// kernel (nor by the 1.0 one).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec_ternary.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if BCAST_A || BCAST_B || !BCAST_C
#error "ternary_sfpu_col_scalar_bcast_ttt 2.0: only the broadcast of c is ported (the factory keeps 1.0 for the rest)"
#endif

namespace
{

constexpr std::uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);
static_assert(num_tiles_per_cycle == 1, "ternary_sfpu_col_scalar_bcast_ttt 2.0: one tile per cycle, as the factory sets");

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr const llk::Spec& a_spec   = llk::l1_spec<32, 32, format_of(dfb::in_a)>;
constexpr const llk::Spec& b_spec   = llk::l1_spec<32, 32, format_of(dfb::in_b)>;
constexpr const llk::Spec& c_spec   = llk::l1_spec<32, 32, format_of(dfb::in_c)>;
constexpr const llk::Spec& out_spec = llk::l1_spec<32, 32, format_of(dfb::out)>;

constexpr llk::copy_modifiers plain {};
constexpr llk::DataFormat dest_format = llk::copy_dest_format(a_spec, plain, llk::kernel_settings);
static_assert(
    dest_format == llk::copy_dest_format(b_spec, plain, llk::kernel_settings) && dest_format == llk::copy_dest_format(c_spec, plain, llk::kernel_settings),
    "the three lerp operands land in one Dest format");

constexpr const llk::Spec& acc_spec = llk::dst_spec<32, 32 * 3, dest_format>; // Dest tiles 0, 1, 2
using AccRing                       = llk::DestRing<acc_spec>;

// Tiles [tile_start, freq) of one broadcast run.
inline void process_run(
    DataflowBuffer& in_a, DataflowBuffer& in_b, DataflowBuffer& in_c, DataflowBuffer& out, const std::uint32_t freq, const std::uint32_t tile_start)
{
    const auto xc = llk::peek_front<c_spec>(in_c); // broadcast: waited once per run
    for (std::uint32_t j = tile_start; j < freq; ++j)
    {
        auto xa  = llk::wait_front<a_spec>(in_a);
        auto xb  = llk::wait_front<b_spec>(in_b);
        auto o   = llk::reserve_back<out_spec>(out);
        auto acc = llk::reserve_back<AccRing>();
        auto ya  = llk::copy(xa, llk::tile(acc, 0));
        auto yb  = llk::copy(xb, llk::tile(acc, 1));
        auto yc  = llk::copy(xc, llk::tile(acc, 2));
        auto z   = llk::vec_lerp(ya, yb, yc);
        llk::pack(z, o);
        llk::release(acc);
        llk::release(o);
        llk::release(xa);
        llk::release(xb);
    }
    llk::pop_front<c_spec>(in_c);
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t num_tiles = get_arg(args::num_tiles);
    const std::uint32_t tile_freq = get_arg(args::tile_freq);
    std::uint32_t tile_start      = get_arg(args::tile_start);
    if (num_tiles == 0)
    {
        return;
    }

    DataflowBuffer in_a(dfb::in_a);
    DataflowBuffer in_b(dfb::in_b);
    DataflowBuffer in_c(dfb::in_c);
    DataflowBuffer out(dfb::out);

    const std::uint32_t complete_iterations  = (num_tiles + tile_start) / tile_freq;
    const std::uint32_t remaining_iterations = (num_tiles + tile_start) % tile_freq;
    for (std::uint32_t i = 0; i < complete_iterations; ++i, tile_start = 0)
    {
        process_run(in_a, in_b, in_c, out, tile_freq, tile_start);
    }
    if (remaining_iterations > 0)
    {
        process_run(in_a, in_b, in_c, out, remaining_iterations, tile_start);
    }
}
