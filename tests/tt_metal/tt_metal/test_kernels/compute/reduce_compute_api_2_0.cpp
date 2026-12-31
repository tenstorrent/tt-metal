// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 reduce (Quasar and Blackhole): in0 (data) + in1 (one scaler tile) -> reduce -> Dest -> pack -> out0, using only
// the id-free 2.0 compute API. Compile-time args: pool (0 MAX, 1 SUM, 2 AVG), dim (0 ROW, 1 COL, 2 SCALAR), num_out,
// tiles_per_out, block. block = 0: each output accumulates tiles_per_out data tiles into DST 0 (reduce_tile at a fixed
// idst). block = 1: tiles_per_out data tiles reduce each into its own DST slot (reduce_block), tiles_per_out outputs
// per step.
// block = 2 (dim COL): the column reduce with tilize-on-unpack. Every in0 entry is one row-major block, tiles_per_out
// tiles wide; reduce_tilize_init / reduce_tilize_block reduce it into tiles_per_out DST slots, and the plain pack
// packs the whole DST tiles (row 0 holds the result) as one out0 entry. Quasar only.
// tail = 1: no reduce_uninit; one more data tile is then copied and packed whole with the plain 2.0 copy and pack
// inits, so that pack init is what clears the reduce edge mask. With block = 2 the copy follows the reduce with
// tilize: its own init programs the unpacker.
// relu_before = 1: a pack init with the packer ReLU runs before reduce_init; the reduce must not pack through it.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/hw_startup.h"
#include "api/compute/experimental/2_0/pack.h"
#include "api/compute/experimental/2_0/reduce.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/llk_operand_from_tokens.h"
#include "experimental/kernel_args.h"

namespace ex = ckernel::experimental;

void kernel_main() {
    using Data = LLKOperandFrom<dfb::in0>;
    using Scaler = LLKOperandFrom<dfb::in1>;
    using Out = LLKOperandFrom<dfb::out0>;
    constexpr std::uint32_t pool = get_arg(args::pool);
    constexpr std::uint32_t dim = get_arg(args::dim);
    constexpr PoolType POOLS[] = {PoolType::MAX, PoolType::SUM, PoolType::AVG};
    constexpr ReduceDim DIMS[] = {ReduceDim::REDUCE_ROW, ReduceDim::REDUCE_COL, ReduceDim::REDUCE_SCALAR};
    constexpr PoolType P = POOLS[pool];
    constexpr ReduceDim D = DIMS[dim];
    constexpr std::uint32_t num_out = get_arg(args::num_out);
    constexpr std::uint32_t n = get_arg(args::tiles_per_out);
    constexpr bool tilize = get_arg(args::block) == 2;
    constexpr bool block = get_arg(args::block) != 0;
    constexpr bool tail = get_arg(args::tail) != 0;
    constexpr bool relu_before = get_arg(args::relu_before) != 0;
    // Output tiles of another shape than the data's: the reduce lays its result out as the output tile (dense_tiles).
    constexpr bool dense = !(Out::descriptor.shape == Data::descriptor.shape);
    static_assert(!block || num_out % n == 0, "no tails: the block divides num_out");
    constexpr std::uint32_t steps = block ? num_out / n : num_out;
    constexpr std::uint32_t packed = block ? n : 1;

    DataflowBuffer data(dfb::in0);
    DataflowBuffer scaler(dfb::in1);
    DataflowBuffer out(dfb::out0);
    ckernel::compute_kernel_hw_startup(
        data.template front<Data>(), scaler.template front<Scaler>(), out.template back<Out>());

    scaler.wait_front(1);
    if constexpr (relu_before) {
        ex::pack_init<ex::Relu::Zero>(out.template back<Out>());
    }
    static_assert(!tilize || D == ReduceDim::REDUCE_COL, "block = 2 is the column reduce");
    if constexpr (tilize) {
        for (std::uint32_t s = 0; s < steps; ++s) {
            data.wait_front(1);
            out.reserve_back(1);
            ex::reduce_tilize_init<P, n, dense>(data.template front<Data>(), scaler.template front<Scaler>());
            ckernel::tile_regs_acquire();
            ex::reduce_tilize_block<P, n>(
                data.template front<Data>(), scaler.template front<Scaler>(), 0 /*itile_scaler*/, 0 /*start_idst*/);
            ckernel::tile_regs_commit();
            ckernel::tile_regs_wait();
            ex::pack_init(out.template back<Out>());
            ex::pack_block<n, 1>(out.template back<Out>(), 0 /*ifrom_dst*/);
            ckernel::tile_regs_release();
            out.push_back(1);
            data.pop_front(1);
        }
    } else {
        ex::reduce_init<P, D, dense>(
            data.template front<Data>(), scaler.template front<Scaler>(), out.template back<Out>());
        for (std::uint32_t s = 0; s < steps; ++s) {
            data.wait_front(n);
            out.reserve_back(packed);
            ckernel::tile_regs_acquire();
            if constexpr (block) {
                ex::reduce_block<P, D, n>(
                    data.template front<Data>(),
                    scaler.template front<Scaler>(),
                    0 /*start_itile*/,
                    0 /*itile_scaler*/,
                    0 /*start_idst*/);
            } else {
                for (std::uint32_t i = 0; i < n; ++i) {
                    ex::reduce_tile<P, D>(
                        data.template front<Data>(),
                        scaler.template front<Scaler>(),
                        i,
                        0 /*itile_scaler*/,
                        0 /*idst*/);
                }
            }
            ckernel::tile_regs_commit();
            ckernel::tile_regs_wait();
            ex::pack_block<packed, 1>(out.template back<Out>(), 0 /*ifrom_dst*/);
            ckernel::tile_regs_release();
            out.push_back(packed);
            data.pop_front(n);
        }
    }
    if constexpr (tail) {
        data.wait_front(1);
        out.reserve_back(1);
        ex::copy_src_to_dest_init(data.template front<Data>());
        ex::pack_init(out.template back<Out>());
        ckernel::tile_regs_acquire();
        ex::copy_src_to_dest_block<1, 1>(
            data.template front<Data>(), 0 /*start_in_tile_index*/, 0 /*start_dst_tile_index*/);
        ckernel::tile_regs_commit();
        ckernel::tile_regs_wait();
        ex::pack_block<1, 1>(out.template back<Out>(), 0 /*ifrom_dst*/);
        ckernel::tile_regs_release();
        out.push_back(1);
        data.pop_front(1);
    } else if constexpr (!tilize) {
        ex::reduce_uninit();
    }
    scaler.pop_front(1);
}
