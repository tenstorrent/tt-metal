// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: This is the Metal 2.0 fork of eltwise_sfpu.cpp, which lives beside it. Ops ported to Metal 2.0
// bind this file; the original serves the consumers still on the legacy API. Until the last of them
// migrates and the original is retired, changes here likely belong there too.
//
// The binding names below (dfb::in, dfb::out) and the named argument set (num_tiles) are this fork's
// interface: every later consumer inherits them, so they are taken from the kernel's own vocabulary
// rather than any one op's locals, and are not renamed once a consumer exists. SFPU_OP_CHAIN_0, when
// defined, is expanded once per tile between the copy into Dest and the pack. num_tiles is the core's tile count at
// any thread count: with C compute threads, thread c takes tiles c, c + C, ..., the share a STRIDED binding gives it.
//
// Quasar only: SFPU_OP_CHAIN_0 may name SfpuOps on Dest next to the *_tile calls. With SFPU_ROUTE_SRCS the
// kernel instead runs the op SFPU_OP_TAG_0 on SrcS, from dfb::in to dfb::out, with no chain and no pack_tile;
// SFPU_OP_INIT_VALUES_0 and SFPU_OP_VALUES_0 are the op's init() and tile() values, each empty for an op with none.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/mul_int_sfpu.h"
#include "api/compute/eltwise_unary/rpow.h"
#include "api/compute/eltwise_unary/rdiv.h"
#include "api/compute/eltwise_unary/fill.h"
#ifdef ARCH_QUASAR
#include "api/compute/experimental/sfpu.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "dram_read.hpp"

#ifdef ARCH_QUASAR
// The DFB ids as constants for Dest<>, Unpack<> and Pack<>.
constexpr uint32_t in_id = dfb::in;
constexpr uint32_t out_id = dfb::out;
#endif

void kernel_main() {
    const uint32_t num_threads = get_num_threads();
    const uint32_t total_tiles = get_arg(args::num_tiles);
    const uint32_t num_tiles = total_tiles / num_threads + (get_my_thread_id() < total_tiles % num_threads ? 1u : 0u);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

#ifdef SFPU_ROUTE_SRCS
    using Op = SfpuOp<SFPU_OP_TAG_0, SfpuReg::SrcS, Unpack<in_id>, Pack<out_id>>;
    Op::init(SFPU_OP_INIT_VALUES_0);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        dfb_in.wait_front(1);
        dfb_out.reserve_back(1);

        Op::unpack(dfb_in);
        Op::pack(dfb_out);
        Op::tile(SFPU_OP_VALUES_0);

        dfb_in.pop_front(1);
        dfb_out.push_back(1);
    }
#else
    compute_kernel_hw_startup(dfb::in, dfb::out);
    copy_init(dfb::in);
#ifdef PACK_RELU_CONFIG
    pack_relu_config(PACK_RELU_CONFIG);
#endif
    dram_read::for_each_chunk(num_tiles, [&](uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            tile_regs_acquire();

            dfb_in.wait_front(1);
            dfb_out.reserve_back(1);

            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(dfb::in, 0, 0);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

#ifdef SFPU_OP_CHAIN_0
            SFPU_OP_CHAIN_0
#endif

            tile_regs_commit();
            tile_regs_wait();

            pack_tile(0, dfb::out);

            dfb_in.pop_front(1);
            dfb_out.push_back(1);

            tile_regs_release();
        }
    });
#endif
}
