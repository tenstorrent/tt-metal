// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 eltwise binary (Quasar and Blackhole): in0 (A), in1 (B) -> add / sub / mul -> Dest -> pack -> out0, using only
// the id-free 2.0 compute API (explicit Dest sections; the ops take Dest inside them).
//
// Compile-time args: num_tiles, tiles_per_section (every section is one *_block<T, 1>; no tails, so num_tiles must
// divide evenly), op (0 add, 1 sub, 2 mul; broadcast, tiles_per_section 1: 3 sub COL, 4 mul COL, 5 mul ROW,
// 6 unary ROW, 7 unary COL, 8 mul SCALAR; 9, Blackhole, tiles_per_section 1: add with Dest reuse, Dest = copy of A,
// then Dest + B with Dest as SrcA; 10: the same with Dest as SrcB; 11: unary ROW of the second tile of every two A
// tiles, unary_bcast_tile's in_tile_index; 12: unary COL with exact_col_bcast; 13: unary ROW with keep_zero_sign
// false; 14, tiles_per_section 1: mul_tiles twice into the same Dest tile after a default mul_init, so the tile holds
// 2 * A * B (the default accumulates, as legacy)), mode: 0 = one run, 6 = client switch (copy of A for
// 3 sections, binary 5, copy 3), 7 = two DFB sets (A op B -> out0 then B op A -> out1, num_tiles / 2 each), 8,
// Blackhole = one run with reconfig_data_format_srca(A) and _srcb(B) between the init and the tiles, tile: 1 = the tile
// forms (add / sub / mul_tiles, any_tiles_bcast and pack_tile per tile, the multiply after mul_init with acc_to_dest
// false) instead of the block forms. The copies of mode 6 and ops 9 / 10 take the path of A's format
// (compute_api_2_0_copy.h): straight to Dest for Float32.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/eltwise_binary.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#ifndef ARCH_QUASAR
#include "api/compute/experimental/2_0/reconfig_data_format.h"
#endif
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/compute_api_2_0_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/llk_operand_from_tokens.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

constexpr std::uint32_t TPS = get_arg(args::tiles_per_section);
constexpr std::uint32_t OP = get_arg(args::op);
constexpr bool TILE = get_arg(args::tile) != 0;
constexpr std::uint32_t MODE = get_arg(args::mode);
#ifdef ARCH_QUASAR
static_assert(OP != 9 && OP != 10, "ops 9 and 10 (Dest reuse) are Blackhole-only: their body is empty on Quasar");
static_assert(MODE != 8, "mode 8 (format reconfig) is Blackhole-only: its body is empty on Quasar");
#endif
// The unary broadcasts do not read in1, so they do not wait on or pop it: a wait needs an unpack before its pop.
constexpr bool UNARY = OP == 6 || OP == 7 || (OP >= 11 && OP <= 13);
constexpr std::uint32_t SRC_TILE =
    OP == 11 ? 1 : 0;  // unary_bcast_tile's in_tile_index; a section takes SRC_TILE + 1 A tiles
static_assert(OP < 3 || TPS == 1, "broadcast and Dest-reuse ops run one tile per section");
constexpr EltwiseBinaryType BIN =
    OP == 0 ? EltwiseBinaryType::ELWADD : (OP == 1 || OP == 3 ? EltwiseBinaryType::ELWSUB : EltwiseBinaryType::ELWMUL);
constexpr BroadcastType BCAST =
    OP == 8 ? BroadcastType::SCALAR
            : (OP == 5 || OP == 6 || OP == 11 || OP == 13 ? BroadcastType::ROW : BroadcastType::COL);  // OP >= 3

template <typename A, typename B>
void binary_init(A a, [[maybe_unused]] B b) {
    if constexpr (UNARY) {
        ex::unary_bcast_init<BCAST, OP == 12 /*exact_col_bcast*/, OP != 13 /*keep_zero_sign*/>(a);
    } else if constexpr (OP == 14) {
        ex::mul_init(a, b);
    } else if constexpr (OP >= 9) {
        // Dest reuse: inited per tile, after the copy that seeds Dest.
    } else if constexpr (OP == 0) {
        ex::add_init(a, b);
    } else if constexpr (OP == 1) {
        ex::sub_init(a, b);
    } else if constexpr (OP == 2) {
        // The tile-form case overwrites Dest (acc_to_dest false; not used on Blackhole); the block cases keep the
        // default.
        ex::mul_init(a, b, /*acc_to_dest=*/!TILE);
    } else {
        ex::bcast_init<BIN, BCAST>(a, b);
    }
}

// One Dest section: TPS tiles of A op B into Dest[0 .. TPS).
template <typename A, typename B>
void binary_op(A a, [[maybe_unused]] B b) {
    if constexpr (UNARY) {
        ex::unary_bcast_tile<BCAST>(a, SRC_TILE, 0);
    } else if constexpr (OP == 14) {
        ex::mul_tiles(a, b, 0, 0, 0);
        ex::mul_tiles(a, b, 0, 0, 0);
    } else if constexpr (OP >= 9) {
#ifndef ARCH_QUASAR
        constexpr auto REUSE =
            OP == 9 ? EltwiseBinaryReuseDestType::DEST_TO_SRCA : EltwiseBinaryReuseDestType::DEST_TO_SRCB;
        copy_init(a);
        copy_block<1>(a);
        ex::add_reuse_dest_init<REUSE>(b);
        ex::add_reuse_dest_tiles<REUSE>(b, 0, 0);
#endif
    } else if constexpr (TILE) {
        for (std::uint32_t i = 0; i < TPS; ++i) {
            if constexpr (OP == 0) {
                ex::add_tiles(a, b, i, i, i);
            } else if constexpr (OP == 1) {
                ex::sub_tiles(a, b, i, i, i);
            } else if constexpr (OP == 2) {
                ex::mul_tiles(a, b, i, i, i);
            } else {
                ex::any_tiles_bcast<BIN, BCAST>(a, b, i, i, i);
            }
        }
    } else if constexpr (OP == 0) {
        ex::add_block<TPS, 1>(a, b, 0, 0);
    } else if constexpr (OP == 1) {
        ex::sub_block<TPS, 1>(a, b, 0, 0);
    } else if constexpr (OP == 2) {
        ex::mul_block<TPS, 1>(a, b, 0, 0);
    } else if constexpr (OP == 3) {
        ex::sub_tiles_bcast<BCAST>(a, b, 0, 0, 0);
    } else {
        ex::mul_tiles_bcast<BCAST>(a, b, 0, 0, 0);
    }
}

template <std::uint32_t NumTiles, typename A, typename B, typename Out, typename Dfb>
void binary_sections(Dfb& a, Dfb& b, Dfb& out) {
    static_assert(NumTiles % TPS == 0, "no tails: tiles_per_section must divide the tile count");
    binary_init(a.template front<A>(), b.template front<B>());
#ifndef ARCH_QUASAR
    if constexpr (MODE == 8) {  // the op then runs on the formats the reconfig programs
        ex::reconfig_data_format_srca(a.template front<A>());
        ex::reconfig_data_format_srcb(b.template front<B>());
    }
#endif
    ex::pack_init(out.template back<Out>());
    for (std::uint32_t done = 0; done < NumTiles; done += TPS) {
        a.wait_front(TPS + SRC_TILE);
        if constexpr (!UNARY) {
            b.wait_front(TPS);
        }
        out.reserve_back(TPS);
        ckernel::tile_regs_acquire();
        binary_op(a.template front<A>(), b.template front<B>());
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
        if constexpr (TILE) {
            for (std::uint32_t i = 0; i < TPS; ++i) {
                ex::pack_tile(out.template back<Out>(), i, i);
            }
        } else {
            ex::pack_block<TPS, 1>(out.template back<Out>(), 0);
        }
        ckernel::tile_regs_release();
        out.push_back(TPS);
        a.pop_front(TPS + SRC_TILE);
        if constexpr (!UNARY) {
            b.pop_front(TPS);
        }
    }
}

template <std::uint32_t NumTiles, typename In, typename Out, typename Dfb>
void copy_sections(Dfb& in, Dfb& out) {
    static_assert(NumTiles % TPS == 0, "no tails: tiles_per_section must divide the tile count");
    copy_init(in.template front<In>());
    ex::pack_init(out.template back<Out>());
    for (std::uint32_t done = 0; done < NumTiles; done += TPS) {
        in.wait_front(TPS);
        out.reserve_back(TPS);
        ckernel::tile_regs_acquire();
        copy_block<TPS>(in.template front<In>());
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
        ex::pack_block<TPS, 1>(out.template back<Out>(), 0);
        ckernel::tile_regs_release();
        out.push_back(TPS);
        in.pop_front(TPS);
    }
}

void kernel_main() {
    using A = LLKOperandFrom<dfb::in0>;
    using B = LLKOperandFrom<dfb::in1>;
    using Out0 = LLKOperandFrom<dfb::out0>;
    constexpr std::uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer a(dfb::in0);
    DataflowBuffer b(dfb::in1);
    DataflowBuffer out0(dfb::out0);
    ckernel::compute_kernel_hw_startup(a.template front<A>(), b.template front<B>(), out0.template back<Out0>());

    if constexpr (MODE == 6) {
        copy_sections<3 * TPS, A, Out0>(a, out0);
        binary_sections<5 * TPS, A, B, Out0>(a, b, out0);
        copy_sections<3 * TPS, A, Out0>(a, out0);
    } else if constexpr (MODE == 7) {
#if NUM_OUT > 1
        using Out1 = LLKOperandFrom<dfb::out1>;
        DataflowBuffer out1(dfb::out1);
        binary_sections<num_tiles / 2, A, B, Out0>(a, b, out0);
        binary_sections<num_tiles / 2, B, A, Out1>(b, a, out1);
#endif
    } else {
        binary_sections<num_tiles, A, B, Out0>(a, b, out0);
    }
}
