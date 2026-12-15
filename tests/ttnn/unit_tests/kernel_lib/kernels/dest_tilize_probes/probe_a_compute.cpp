// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe A: multi-tile to-DEST tilize runs under one loan, at dst_base 0 and at dst_base > 0, in two
// consecutive DEST sections (bank 0, then bank 1).
//
// `in` holds one tile-row (32 rows x W tiles, row-major) per entry and is unpacked straight into DEST (UnpackToDest);
// `out` is tiled. bf16 through a 16-bit DEST, half sync: 8 tiles a section.
//   Section 1: one MOP run of B1 tiles (block_c_index 0) into DEST [0, B1); pack tiles 0..B1-1.
//   Section 2: re-init for B2 tiles, one run of column block C2 into DEST [D2, D2 + B2); pack tiles D2..D2+B2-1.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "probe_tilize.hpp"

void kernel_main() {
    constexpr uint32_t W = get_arg(args::row_width_tiles);
    constexpr uint32_t B1 = get_arg(args::block1);
    constexpr uint32_t B2 = get_arg(args::block2);
    constexpr uint32_t C2 = get_arg(args::block_c_index2);
    constexpr uint32_t D2 = get_arg(args::dst_base2);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::out);
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        dfb::in)));

    // Section 1 (bank 0).
    UNPACK((probe::unpack_tilize_to_dest_init(dfb::in, W, B1)));
    tile_regs_acquire();
    in.wait_front(1);
    out.reserve_back(B1);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    UNPACK((probe::unpack_tilize_block_to_dest(dfb::in, W, B1, 0 /*tile_row*/, 0 /*block_c_index*/, 0 /*dst_base*/)));
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    MATH((llk_math_eltwise_unary_datacopy_block<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        0, B1, dfb::in)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < B1; ++t) {
        pack_tile(t, dfb::out);
    }
    in.pop_front(1);
    out.push_back(B1);
    tile_regs_release();

    // Section 2 (bank 1). The init only reprograms the MOP and the strides; it leaves the bank tracking alone.
    UNPACK((probe::unpack_tilize_to_dest_init(dfb::in, W, B2)));
    tile_regs_acquire();
    in.wait_front(1);
    out.reserve_back(B2);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    UNPACK((probe::unpack_tilize_block_to_dest(dfb::in, W, B2, 0 /*tile_row*/, C2, D2)));
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    MATH((llk_math_eltwise_unary_datacopy_block<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        D2, B2, dfb::in)));
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = D2; t < D2 + B2; ++t) {
        pack_tile(t, dfb::out);
    }
    in.pop_front(1);
    out.push_back(B2);
    tile_regs_release();
}
