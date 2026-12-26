// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Column / scalar reduce (SUM, AVG, MAX) on the 2.0 compute API (Quasar): ResNet's global average pool
// (avg_pool2d over the whole input -> pool_sum -> SUM over H, then REDUCE_POST_MUL by 1 / (H * W)).
//
// REDUCE_COL: NC * Wt output tiles in groups of at most GROUP columns (one Dest section). The reader sends a group row
// by row (Ht rows of the group's tiles); tile i of every row accumulates into Dest[i].
// REDUCE_SCALAR: NC output tiles, each from Ht * Wt tiles accumulated into Dest[0].
// Each data tile is reduced with the one scaler row; the outputs are packed one tile per `out` entry.
// With T threads (engines), thread t reduces outputs t, t + T, ...; the reader's thread t sends their tiles. The
// writer takes one output from every thread per block, so a thread without an output in the last block packs one
// padding entry.
// The scaler is a scratchpad only this kernel touches: a [1,32] tile (one row), all the column and scalar reduce read
// of a scaler. The unpack thread writes it before the first reduce.
// Float16_b data and scaler: the Quasar 2.0 reduce takes no other format. MX data (which the legacy helper reduced
// here) and Float32 data stop at kernel build with that message until it does.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/compute/experimental/2_0/reduce.h"
#include "api/compute/experimental/2_0/sfpu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "api/llk_operand_from_tokens.h"
#include "api/scratchpad.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

void kernel_main() {
    using In = LLKOperandFrom<dfb::in>;
    using Sc = LLKOperandFrom<scratch::scaler>;
    using Out = LLKOperandFrom<dfb::out>;
    constexpr std::uint32_t Ht = get_arg(args::Ht);
    constexpr std::uint32_t Wt = get_arg(args::Wt);
    constexpr std::uint32_t NC = get_arg(args::NC);
    constexpr bool is_col = REDUCE_DIM == ckernel::ReduceDim::REDUCE_COL;
    static_assert(
        is_col || REDUCE_DIM == ckernel::ReduceDim::REDUCE_SCALAR, "reduce_metal2: REDUCE_COL or REDUCE_SCALAR");
    constexpr std::uint32_t outs = is_col ? NC * Wt : NC;           // output tiles of the node
    constexpr std::uint32_t tiles_per_out = is_col ? Ht : Ht * Wt;  // data tiles accumulated into one output
    // Outputs that share a Dest section. The reader derives the same group size.
    constexpr std::uint32_t GROUP = is_col ? compute_kernel_lib::DEST_AUTO_LIMIT : 1;

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    Scratchpad<std::uint32_t> scaler_pad(scratch::scaler);
#ifdef UCK_CHLKC_UNPACK
    // 32 bf16 values, two per word store (a store to L1 is slow). Every engine's unpack thread writes the same
    // values, so the order does not matter.
    for (std::uint32_t i = 0; i < 32 / 2; ++i) {
        scaler_pad[i] = (get_arg(args::scaler_bits) >> 16) * 0x10001u;
    }
    asm volatile("fence" ::: "memory");  // the stores land before the unpacker reads them
#endif
    const Sc scaler = scaler_pad.operand<Sc>();
    ckernel::compute_kernel_hw_startup(in.template front<In>(), scaler, out.template back<Out>());

    ex::reduce_init<REDUCE_OP, REDUCE_DIM>(in.template front<In>(), scaler, out.template back<Out>());
#ifdef REDUCE_POST_MUL
    using PostMul = ckernel::op::BinopWithScalar<ckernel::sfpu::MUL>;
    ex::sfpu_dest_init<PostMul, Out::descriptor.shape>();
#endif

    const std::uint32_t T = get_num_threads();
    const std::uint32_t my_outs = outs / T + (get_my_thread_id() < outs % T ? 1u : 0u);
    for (std::uint32_t first = 0; first < my_outs; first += GROUP) {
        const std::uint32_t n = my_outs - first < GROUP ? my_outs - first : GROUP;
        ckernel::tile_regs_acquire();
        for (std::uint32_t t = 0; t < tiles_per_out; ++t) {
            for (std::uint32_t i = 0; i < n; ++i) {
                in.wait_front(1);
                ex::reduce_tile<REDUCE_OP, REDUCE_DIM>(in.template front<In>(), scaler, 0, 0, i);
                in.pop_front(1);
            }
        }
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
#ifdef REDUCE_POST_MUL
        ex::tile_regs_borrow<ckernel::DstClient::PACK, ckernel::DstClient::SFPU>();
        for (std::uint32_t i = 0; i < n; ++i) {
            ex::sfpu_dest_tile<PostMul, Out::descriptor.shape>(i, get_arg(args::post_mul_scaler_bits));
        }
        ex::tile_regs_return<ckernel::DstClient::PACK, ckernel::DstClient::SFPU>();
#endif
        for (std::uint32_t i = 0; i < n; ++i) {
            out.reserve_back(1);
            ex::pack_tile(out.template back<Out>(), 0, i);
            out.push_back(1);
        }
        ckernel::tile_regs_release();
    }
    if (my_outs < (outs + T - 1) / T) {  // padding entry: whatever Dest[0] holds, the writer skips it
        ckernel::tile_regs_acquire();
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
        out.reserve_back(1);
        ex::pack_tile(out.template back<Out>(), 0, 0);
        out.push_back(1);
        ckernel::tile_regs_release();
    }
    ex::reduce_uninit();
}
