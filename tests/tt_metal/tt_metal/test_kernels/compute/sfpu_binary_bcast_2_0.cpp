// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// sfpu_binary_bcast.cpp over the 2.0 host API (DataflowBuffer bindings, named compile-time args). The parameters
// and the DEST layout are the same as there, one named compile-time arg per define:
//   form, bcast_dim, binop, data_band, bcast_band, scalar_iter, scalar_mode, dst_data, dst_scalar, dst_coldata,
//   scalar_variant, num_out_tiles.
// The inputs reach DEST through copy_tile, which unpacks straight to DEST for a Float32 input, so each group of
// copies borrows DEST from the math thread.

namespace {

constexpr uint32_t kForm = get_arg(args::form);
constexpr uint32_t kNumOutTiles = get_arg(args::num_out_tiles);

constexpr uint32_t kDstData = (kForm == 3) ? get_arg(args::dst_data) : 0;
constexpr uint32_t kDstBcast = (kForm == 3) ? get_arg(args::dst_scalar) : 1;
constexpr uint32_t kDstColData = get_arg(args::dst_coldata);

constexpr ckernel::BroadcastType kBcastDim =
    (get_arg(args::bcast_dim) == 0) ? ckernel::BroadcastType::COL : ckernel::BroadcastType::ROW;

constexpr ckernel::EltwiseBinaryType kBcastOp = (get_arg(args::binop) == 0)   ? ckernel::EltwiseBinaryType::ELWADD
                                                : (get_arg(args::binop) == 1) ? ckernel::EltwiseBinaryType::ELWSUB
                                                                              : ckernel::EltwiseBinaryType::ELWMUL;

constexpr ckernel::VectorMode kScalarMode = (get_arg(args::scalar_mode) == 0)   ? ckernel::VectorMode::RC
                                            : (get_arg(args::scalar_mode) == 1) ? ckernel::VectorMode::R
                                                                                : ckernel::VectorMode::C;
constexpr int kScalarIterations = get_arg(args::scalar_iter);
constexpr uint32_t kScalarVariant = get_arg(args::scalar_variant);
constexpr uint32_t kDataBand = get_arg(args::data_band);
constexpr uint32_t kBcastBand = get_arg(args::bcast_band);

}  // namespace

void kernel_main() {
    constexpr int NUM_IN_TILES = 1;

    DataflowBuffer dfb_a(dfb::in_a);
    DataflowBuffer dfb_b(dfb::in_b);
    DataflowBuffer dfb_out(dfb::out);
    const uint32_t a_id = dfb_a.get_id();
    const uint32_t b_id = dfb_b.get_id();
    const uint32_t out_id = dfb_out.get_id();

    compute_kernel_hw_startup(a_id, out_id);
    copy_init(a_id);
    if constexpr (kForm == 3) {
        sfpu_bcast_scalar_init();
    } else {
        sfpu_bcast_init<kBcastDim>();
    }

    dfb_a.wait_front(NUM_IN_TILES);
    dfb_b.wait_front(NUM_IN_TILES);
    dfb_out.reserve_back(kNumOutTiles);

    if constexpr (kForm == 3 && kScalarVariant == 4) {
        // The parked value against an acquire boundary: the load runs in its own acquire group, which is committed
        // and released, and the multiply in the next one reads it without reloading it. DEST does not survive the
        // boundary, so the data tile is copied again in the second group.
        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_init(b_id);
        copy_tile(b_id, 0, kDstBcast);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        sfpu_bcast_scalar_load(kDstBcast);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();

        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_init(a_id);
        copy_tile(a_id, 0, kDstData);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        sfpu_mul_bcast_scalar<kScalarIterations>(kDstData, kScalarMode);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(kDstData, out_id);
        tile_regs_release();

        dfb_a.pop_front(NUM_IN_TILES);
        dfb_b.pop_front(NUM_IN_TILES);
        dfb_out.push_back(kNumOutTiles);
        return;
    }

    tile_regs_acquire();

    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_init(a_id);
    copy_tile(a_id, 0, kDstData);
    if constexpr (kForm == 3 && kNumOutTiles == 2) {
        copy_tile(a_id, 0, kDstColData);
    }
    copy_init(b_id);
    copy_tile(b_id, 0, kDstBcast);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

    if constexpr (kForm == 0) {
        sfpu_bcast<kBcastDim, kBcastOp>(kDstData, kDstBcast);
    } else if constexpr (kForm == 1) {
        sfpu_bcast<kBcastDim, kBcastOp>(kDstData, kDstBcast, ckernel::VectorMode::R);
    } else if constexpr (kForm == 2) {
        sfpu_bcast_col_band<kBcastOp>(kDstData, kDstBcast, kDataBand, kBcastBand);
    } else if constexpr (kScalarVariant == 0) {
        sfpu_bcast_scalar_load(kDstBcast);
        sfpu_mul_bcast_scalar<kScalarIterations>(kDstData, kScalarMode);
    } else if constexpr (kScalarVariant == 1) {
        sfpu_bcast_scalar_load(kDstBcast);
        sfpu_mul_bcast_scalar<kScalarIterations>(kDstData, kScalarMode);
        // The load runs sfpi code, which may take the column broadcast's mask register: its init again first.
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(kDstColData, kDstBcast);
    } else if constexpr (kScalarVariant == 2) {
        // The column-broadcast init and op between the load and the use: the parked value survives both.
        sfpu_bcast_scalar_load(kDstBcast);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(kDstColData, kDstBcast);
        sfpu_mul_bcast_scalar<kScalarIterations>(kDstData, kScalarMode);
    } else {
        // exp_tile_init programs the constant registers the parked value lives in: init and load again.
        sfpu_bcast_scalar_load(kDstBcast);
        exp_tile_init<false>();
        exp_tile<false>(kDstColData);
        sfpu_bcast_scalar_init();
        sfpu_bcast_scalar_load(kDstBcast);
        sfpu_mul_bcast_scalar<kScalarIterations>(kDstData, kScalarMode);
    }

    tile_regs_commit();
    tile_regs_wait();

    pack_tile(kDstData, out_id);
    if constexpr (kNumOutTiles == 2) {
        pack_tile(kDstColData, out_id);
    }

    tile_regs_release();

    dfb_a.pop_front(NUM_IN_TILES);
    dfb_b.pop_front(NUM_IN_TILES);
    dfb_out.push_back(kNumOutTiles);
}
