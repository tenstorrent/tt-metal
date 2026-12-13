// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/ternary/device/kernels/compute/ternary_addc_ops_fpu_rowbcast.cpp
// (the DiT's row-broadcast addcmul: out = a + value * b * c with c one tile row, broadcast down each tile), selected by
// TernaryDeviceOperation's factory (ternary_program_factory.cpp) behind the LLK 2.0 switch. Same DFBs (in_a, in_b,
// in_c, bcast_c, out), named compile-time args, runtime args and defines as the 1.0 kernel; the factory adds
// LLK2_DEST_FP32 and LLK2_MATH_FIDELITY. Formats come from the DFB binding tokens.
//
// Per output tile (num_tiles_per_cycle = 1), as 1.0:
//   1. c's row broadcast: wait in_c, copy<{.bcast = Row}> into a Dest section (1.0 unary_bcast<ROW>), pack it into
//      bcast_c (the staging DFB the factory gives this kernel), push bcast_c, release the section, pop in_c.
//   2. wait in_a, in_b, bcast_c; copy them into three tiles of one Dest section (1.0 copy_tile to Dest 0, 1, 2);
//      vec_addcmul (1.0 addcmul_tile<Float16_b>(0, 1, 2, 0, scalar_arg)); pack tile 0 into out; release the
//      section; push out; pop in_a, in_b, bcast_c.
// Ported: the traced variant only (BCAST_C = 1, BCAST_A = BCAST_B = 0, addcmul with a Float16_b SFPU op). The
// factory keeps 1.0 for every other form (addcdiv, a or b broadcast), which then prints LLK2_SWITCH_MISS.
// The 1.0 defines FILL_LLK / FILL_WITH_VALUE_FLOAT and the named arg scalar_is_true are not used by this kernel
// (nor by the 1.0 one).

// Configured state, compile-time scope form (spec A1): each step configures its ops up front (llk::prepare_*,
// before it waits for data, as 1.0's *_init calls do) and calls them with .kept = true.

#include <cstdint>
#include <utility>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/configured.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec_ternary.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if BCAST_A || BCAST_B || !BCAST_C
#error "ternary_addc_ops_fpu_rowbcast 2.0: only the row broadcast of c is ported (the factory keeps 1.0 for the rest)"
#endif

namespace
{

constexpr std::uint32_t num_tiles_per_cycle = get_arg(args::num_tiles_per_cycle);
static_assert(num_tiles_per_cycle == 1, "ternary_addc_ops_fpu_rowbcast 2.0: one tile per cycle, as the factory sets");

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr llk::DataFormat a_format     = format_of(dfb::in_a);
constexpr llk::DataFormat b_format     = format_of(dfb::in_b);
constexpr llk::DataFormat c_format     = format_of(dfb::in_c);
constexpr llk::DataFormat bcast_format = format_of(dfb::bcast_c);
constexpr llk::DataFormat out_format   = format_of(dfb::out);

constexpr const llk::Spec& a_spec     = llk::l1_spec<32, 32, a_format>;
constexpr const llk::Spec& b_spec     = llk::l1_spec<32, 32, b_format>;
constexpr const llk::Spec& c_spec     = llk::l1_spec<32, 32, c_format>;
constexpr const llk::Spec& bcast_spec = llk::l1_spec<32, 32, bcast_format>;
constexpr const llk::Spec& out_spec   = llk::l1_spec<32, 32, out_format>;

constexpr llk::copy_modifiers row_bcast {.bcast = llk::Broadcast::Row};
constexpr llk::copy_modifiers plain {};

// Every copy leaves the kernel's Dest format here (bf16 inputs, 16-bit Dest: Float16_b); the three operand tiles of
// step 2 must share it (vec_addcmul).
constexpr llk::DataFormat dest_format = llk::copy_dest_format(c_spec, row_bcast, llk::kernel_settings);
static_assert(
    dest_format == llk::copy_dest_format(a_spec, plain, llk::kernel_settings) && dest_format == llk::copy_dest_format(b_spec, plain, llk::kernel_settings) &&
        dest_format == llk::copy_dest_format(bcast_spec, plain, llk::kernel_settings),
    "the three addcmul operands land in one Dest format");

constexpr const llk::Spec& bcast_dest_spec = llk::dst_spec<32, 32, dest_format>;
constexpr const llk::Spec& acc_spec        = llk::dst_spec<32, 32 * 3, dest_format>; // Dest tiles 0, 1, 2
using BcastRing                            = llk::DestRing<bcast_dest_spec>;
using AccRing                              = llk::DestRing<acc_spec>;

// Kept forms (spec A1 scope form). Step 2's copies share one configuration when their formats match a's.
constexpr llk::copy_modifiers row_bcast_kept {.bcast = llk::Broadcast::Row, .kept = true};
constexpr llk::copy_modifiers plain_kept {.kept = true};
constexpr llk::pack_modifiers pack_kept {.kept = true};
constexpr bool b_kept               = b_format == a_format;
constexpr bool bc_kept              = bcast_format == a_format;
using AccT                          = decltype(llk::reserve_back<AccRing>());
constexpr const llk::Spec& acc_tile = llk::spec_of<decltype(llk::tile(std::declval<const AccT&>(), 0u))>;
// The output pack keeps the staging pack's configuration when it packs the same formats.
constexpr bool out_pack_kept = out_format == bcast_format;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t num_tiles  = get_arg(args::num_tiles);
    const std::uint32_t scalar_arg = get_arg(args::scalar_arg);

    DataflowBuffer in_a(dfb::in_a);
    DataflowBuffer in_b(dfb::in_b);
    DataflowBuffer in_c(dfb::in_c);
    DataflowBuffer bcast_c(dfb::bcast_c);
    DataflowBuffer out(dfb::out);

    for (std::uint32_t t = 0; t < num_tiles; ++t)
    {
        // 1. c's row 0 spread over the tile, staged in bcast_c.
        {
            llk::prepare_copy<row_bcast, c_spec, bcast_dest_spec>();
            llk::prepare_pack<llk::pack_modifiers {}, bcast_dest_spec, bcast_spec>();
            auto xc = llk::wait_front<c_spec>(in_c);
            auto bc = llk::reserve_back<bcast_spec>(bcast_c);
            auto d  = llk::reserve_back<BcastRing>();
            auto yc = llk::copy<row_bcast_kept>(xc, d);
            llk::pack<pack_kept>(yc, bc);
            llk::release(bc);
            llk::release(d);
            llk::release(xc);
        }

        // 2. a + value * b * c on Dest 0, 1, 2; the result in Dest 0.
        llk::prepare_copy<plain, a_spec, acc_tile>();
        if constexpr (!out_pack_kept)
        {
            llk::prepare_pack<llk::pack_modifiers {}, acc_tile, out_spec>();
        }
        auto xa  = llk::wait_front<a_spec>(in_a);
        auto xb  = llk::wait_front<b_spec>(in_b);
        auto xbc = llk::wait_front<bcast_spec>(bcast_c);
        auto acc = llk::reserve_back<AccRing>();
        auto ya  = llk::copy<plain_kept>(xa, llk::tile(acc, 0));
        auto yb  = llk::copy<llk::copy_modifiers {.kept = b_kept}>(xb, llk::tile(acc, 1));
        auto yc  = llk::copy<llk::copy_modifiers {.kept = bc_kept}>(xbc, llk::tile(acc, 2));
        auto z   = llk::vec_addcmul(ya, yb, yc, scalar_arg);
        auto o   = llk::reserve_back<out_spec>(out);
        llk::pack<pack_kept>(z, o);
        llk::release(acc);
        llk::release(o);
        llk::release(xa);
        llk::release(xb);
        llk::release(xbc);
    }
}
