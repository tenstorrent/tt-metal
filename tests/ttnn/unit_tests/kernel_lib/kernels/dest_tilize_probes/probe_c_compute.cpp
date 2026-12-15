// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe C: today's tilize_init / tilize_block, unchanged, in a kernel where UnpackToDestEn may be on.
//
// `in` is bf16, row-major, one tile-row per entry, default unpack mode; `out` is tiled. The host builds the kernel
// with a 32-bit DEST. In the mismatch case it also binds `other`, a float32 ring this kernel produces and consumes
// and never touches, with UnpackMode::UnpackToDest: that alone turns UnpackToDestEn on for the whole kernel
// (genfiles.cpp:1261-1266). The control leaves `other` out.
//
// FORCE_MATH_TO_DEST_ROUTE (diagnostic): tilize_block's body (tilize.h:163-190) with the math datacopy forced onto the
// to-DEST route (a no-op), the route the unpacker takes under UnpackToDestEn. It shows what the unpacker alone does
// with a bf16 tile into a 32-bit DEST, with math no longer waiting for a SrcA tile that never comes.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#ifdef FORCE_MATH_TO_DEST_ROUTE
ALWI void tilize_block_math_to_dest(uint32_t icb, uint32_t block, uint32_t ocb) {
    UNPACK((llk_unpack_tilize_block(icb, block, 0)));
    for (uint32_t t = 0; t < block; t++) {
        MATH((llk_math_wait_for_dest_available()));
        PACK((llk_packer_wait_for_math_done()));
        MATH((tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>()));
        MATH((tile_regs_return<DstClient::MATH, DstClient::UNPACK>()));
        MATH((llk_math_eltwise_unary_datacopy_route<
              DataCopyType::A2D,
              DST_ACCUM_MODE,
              BroadcastType::NONE,
              true /*unpack_to_dest*/>(0, icb)));
        PACK((llk_pack<true /*out_of_order*/>(0, ocb, t)));
        MATH((llk_math_dest_section_done<DST_ACCUM_MODE>()));
        PACK((llk_pack_dest_section_done<DST_ACCUM_MODE>()));
    }
}
#endif

void kernel_main() {
    constexpr uint32_t W = get_arg(args::row_width_tiles);
    constexpr uint32_t rows = get_arg(args::tile_rows);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::out);
    tilize_init(dfb::in, W, dfb::out);
    for (uint32_t r = 0; r < rows; ++r) {
        in.wait_front(1);
        out.reserve_back(W);
#ifdef FORCE_MATH_TO_DEST_ROUTE
        tilize_block_math_to_dest(dfb::in, W, dfb::out);
#else
        tilize_block(dfb::in, W, dfb::out);
#endif
        in.pop_front(1);
        out.push_back(W);
    }
    tilize_uninit(dfb::in, dfb::out);
}
