// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/pack_untilize.h"
#include "api/compute/transpose.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

template <std::uint32_t BatchSize = 1, typename InDFB, typename OutDFB>
FORCE_INLINE void transpose(InDFB& in_dfb, std::uint32_t in_id, OutDFB& out_dfb, std::uint32_t out_id) {
    in_dfb.wait_front(BatchSize);

    tile_regs_acquire();
    tile_regs_wait();

    transpose_init(in_id);
    for (std::uint32_t i = 0; i < BatchSize; i++) {
        transpose_tile(in_id, i, i);
    }

    out_dfb.reserve_back(BatchSize);
    pack_untilize_dest<1>(out_id, BatchSize);

    tile_regs_commit();
    tile_regs_release();

    out_dfb.push_back(BatchSize);
    in_dfb.pop_front(BatchSize);
}

void kernel_main() {
    constexpr std::uint32_t total_tiles_per_block = get_arg(args::total_tiles_per_block);
    constexpr std::uint32_t total_sticks_per_block = get_arg(args::total_sticks_per_block);
    constexpr std::uint32_t total_num_blocks = get_arg(args::total_num_blocks);

    DataflowBuffer in_batch(dfb::in_batch);
    DataflowBuffer tiled_in(dfb::tiled_in);
    DataflowBuffer transpose_in0(dfb::transpose_in0);
    DataflowBuffer transpose_in1(dfb::transpose_in1);

    compute_kernel_hw_startup(dfb::in_batch, dfb::tiled_in);

    for (std::uint32_t block_idx = 0; block_idx < total_num_blocks; block_idx++) {
        compute_kernel_lib::tilize<
            total_tiles_per_block,
            dfb::in_batch,
            dfb::tiled_in,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure>(
            in_batch, tiled_in, 1, total_sticks_per_block);

        // Transpose reads the tilized intermediate and packs straight into the output format.
        reconfig_data_format_srca(dfb::tiled_in);
        pack_untilize_init(dfb::tiled_in, dfb::transpose_in0);
        transpose_init(dfb::tiled_in);
        pack_untilize_dest_init<1>(dfb::transpose_in0);

        for (std::uint32_t idx = 0; idx < total_tiles_per_block; idx++) {
            if (idx % 2 == 0) {
#ifdef ARCH_QUASAR
                // Quasar's pack untilize bakes the output buffer in at init.
                pack_untilize_dest_init<1>(dfb::transpose_in0);
#endif
                transpose<1>(tiled_in, dfb::tiled_in, transpose_in0, dfb::transpose_in0);
            } else {
#ifdef ARCH_QUASAR
                pack_untilize_dest_init<1>(dfb::transpose_in1);
#endif
                transpose<1>(tiled_in, dfb::tiled_in, transpose_in1, dfb::transpose_in1);
            }
        }
        pack_untilize_uninit(dfb::transpose_in0);
    }
}
