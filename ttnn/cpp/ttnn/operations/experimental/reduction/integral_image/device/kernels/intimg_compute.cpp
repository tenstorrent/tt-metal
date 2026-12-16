// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/cumsum.h"

#include "api/compute/eltwise_binary.h"

#define APPROX false
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"

#include "api/compute/bcast.h"

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#include "common.hpp"

// Quasar binds the pack destination buffer at pack_init; pack_reconfig_data_format only changes the format there,
// so every switch of pack destination needs a pack_init. WH/BH need no re-init.
#ifdef ARCH_QUASAR
#define QSR_PACK_INIT(cb) pack_init(cb)
#else
#define QSR_PACK_INIT(cb)
#endif

namespace {

// The DFB indices that used to live in this struct are now Metal 2.0 DFB bindings, referenced as
// dfb::<name> at the call sites; only the scalar CTAs remain here.
struct IntImgComputeCTAs {
    const uint32_t tile_height;
    const uint32_t tile_width;
    const uint32_t block_depth;
    const uint32_t num_channels;  // axis 4/4
    const uint32_t input_height;  // axis 3/4
    const uint32_t input_depth;   // axis 2/4
    const uint32_t num_batches;   // axis 1/4
    const uint32_t cores_x;
    const uint32_t cores_y;
};

FORCE_INLINE constexpr IntImgComputeCTAs get_ctas() {
    return IntImgComputeCTAs{
        .tile_height = get_arg(args::tile_height),
        .tile_width = get_arg(args::tile_width),
        .block_depth = get_arg(args::block_depth),
        .num_channels = get_arg(args::num_channels),
        .input_height = get_arg(args::input_height),
        .input_depth = get_arg(args::input_depth),
        .num_batches = get_arg(args::num_batches),
        .cores_x = get_arg(args::cores_x),
        .cores_y = get_arg(args::cores_y),
    };
}

template <typename StartDFB, typename AccDFB, typename InputDFB, typename Stage0DFB, typename Axis2DFB>
FORCE_INLINE void cumsum_cube_axis_2(
    StartDFB& start_cb,
    AccDFB& acc_cb,
    InputDFB& input_cb,
    Stage0DFB& cumsum_stage_0_cb,
    Axis2DFB& axis_2_buffer_cb,
    bool save_last_tile,
    uint32_t block_depth) {
    const uint32_t cb_start = start_cb.get_id();
    const uint32_t cb_acc = acc_cb.get_id();
    const uint32_t cb_input = input_cb.get_id();
    const uint32_t cb_cumsum_stage_0 = cumsum_stage_0_cb.get_id();
    const uint32_t cb_axis_2_buffer = axis_2_buffer_cb.get_id();
    const ReadCBGuard start_cb_read_guard{start_cb, ONE_TILE};

    bool enable_reload = false;

    reconfig_data_format(cb_input, cb_acc);
    for (uint32_t tile_i = 0; tile_i < block_depth; ++tile_i) {
        const WriteCBGuard cumsum_stage_cb_write_guard{cumsum_stage_0_cb, ONE_TILE};
        tile_regs_acquire();
        const uint32_t cb_op = enable_reload ? cb_acc : cb_start;
        input_cb.wait_front(ONE_TILE);

        add_init(cb_input, cb_op);
        add_tiles(cb_input, cb_op, FIRST_TILE, FIRST_TILE, WORKING_REG);

        input_cb.pop_front(ONE_TILE);
        if (enable_reload) {
            acc_cb.pop_front(ONE_TILE);
        }

        tile_regs_commit();
        tile_regs_wait();

        acc_cb.reserve_back(ONE_TILE);
        pack_reconfig_data_format(cb_acc);
        QSR_PACK_INIT(cb_acc);
        pack_tile(WORKING_REG, cb_acc);
        acc_cb.push_back(ONE_TILE);

        tile_regs_release();

        tile_regs_acquire();

        acc_cb.wait_front(ONE_TILE);
        copy_init(cb_acc);
        copy_tile(cb_acc, FIRST_TILE, WORKING_REG);

        tile_regs_commit();
        tile_regs_wait();

        pack_reconfig_data_format(cb_cumsum_stage_0);
        QSR_PACK_INIT(cb_cumsum_stage_0);
        pack_tile(WORKING_REG, cb_cumsum_stage_0, FIRST_TILE);

        if ((tile_i == block_depth - 1) && save_last_tile) {
            const WriteCBGuard axis_2_buffer_cb_guard{axis_2_buffer_cb, ONE_TILE};
            pack_reconfig_data_format(cb_axis_2_buffer);
            QSR_PACK_INIT(cb_axis_2_buffer);
            pack_tile(WORKING_REG, cb_axis_2_buffer, FIRST_TILE);
        }

        tile_regs_release();

        enable_reload = true;
    }

    acc_cb.pop_front(ONE_TILE);
}

template <typename WipDFB, typename OutputDFB>
FORCE_INLINE void cumsum_cube_axis_3(WipDFB& cumsum_stage_wip_cb, OutputDFB& cumsum_output_cb, uint32_t block_depth) {
    const uint32_t cb_cumsum_stage_wip = cumsum_stage_wip_cb.get_id();
    const uint32_t cb_cumsum_output = cumsum_output_cb.get_id();
    for (uint32_t tile_i = 0; tile_i < block_depth; ++tile_i) {
        const ReadCBGuard read_cumsum_guard{cumsum_stage_wip_cb, ONE_TILE};
        const WriteCBGuard cumsum_output_write_guard{cumsum_output_cb, ONE_TILE};
        tile_regs_acquire();
        copy_init(cb_cumsum_stage_wip);
        copy_tile(cb_cumsum_stage_wip, FIRST_TILE, WORKING_REG);

        cumsum_tile_init();
        cumsum_tile(WORKING_REG);

        tile_regs_commit();
        tile_regs_wait();

        pack_reconfig_data_format(cb_cumsum_output);
        QSR_PACK_INIT(cb_cumsum_output);
        pack_tile(WORKING_REG, cb_cumsum_output, FIRST_TILE);

        tile_regs_release();
    }
}

template <typename Axis2DFB, typename StageADFB, typename StageBDFB>
FORCE_INLINE void propagate_tile_into_cube(
    Axis2DFB& axis_2_buffer_cb,
    StageADFB& cumsum_stage_a_cb,
    StageBDFB& cumsum_stage_b_cb,
    bool save_last_tile,
    uint32_t block_depth) {
    const uint32_t cb_axis_2_buffer = axis_2_buffer_cb.get_id();
    const uint32_t cb_cumsum_stage_a = cumsum_stage_a_cb.get_id();
    const uint32_t cb_cumsum_stage_b = cumsum_stage_b_cb.get_id();
    axis_2_buffer_cb.wait_front(ONE_TILE);
    for (uint32_t tile_i = 0; tile_i < block_depth; ++tile_i) {
        const ReadCBGuard cb_cumsum_stage_0_guard{cumsum_stage_a_cb, ONE_TILE};
        const WriteCBGuard cb_cumsum_stage_1_guard{cumsum_stage_b_cb, ONE_TILE};
        tile_regs_acquire();

        add_init(cb_axis_2_buffer, cb_cumsum_stage_a);
        add_tiles(cb_axis_2_buffer, cb_cumsum_stage_a, FIRST_TILE, FIRST_TILE, WORKING_REG);

        tile_regs_commit();
        tile_regs_wait();

        pack_reconfig_data_format(cb_cumsum_stage_b);
        QSR_PACK_INIT(cb_cumsum_stage_b);
        pack_tile(WORKING_REG, cb_cumsum_stage_b, FIRST_TILE);
        if (tile_i == block_depth - 1) {  // when last tile in block gets propagated on, finally release the axis 2
                                          // buffer CB and save last tile only when there's a specific request. it
                                          // must be released to get ready for the processing of the next row chunk.
            axis_2_buffer_cb.pop_front(ONE_TILE);
            if (save_last_tile) {
                const WriteCBGuard axis_2_buffer_cb_guard{axis_2_buffer_cb, ONE_TILE};
                pack_reconfig_data_format(cb_axis_2_buffer);
                QSR_PACK_INIT(cb_axis_2_buffer);
                pack_tile(WORKING_REG, cb_axis_2_buffer, FIRST_TILE);
            }
        }

        tile_regs_release();
    }
}

template <typename StageXDFB, typename Axis3DFB, typename OutputDFB>
FORCE_INLINE void get_and_propagate_adder_cube(
    StageXDFB& cumsum_stage_X_cb, Axis3DFB& axis_3_buffer_read_cb, OutputDFB& output_cb, uint32_t block_depth) {
    // there is the necessity to receive a block
    const uint32_t cb_cumsum_stage_X = cumsum_stage_X_cb.get_id();
    const uint32_t cb_axis_3_buffer_read = axis_3_buffer_read_cb.get_id();
    const uint32_t cb_output = output_cb.get_id();

    for (uint32_t tile_i = 0; tile_i < block_depth; ++tile_i) {
        const ReadCBGuard cb_cumsum_stage_X_read_guard{cumsum_stage_X_cb, ONE_TILE};
        const ReadCBGuard cb_axis_3_buffer_read_guard{axis_3_buffer_read_cb, ONE_TILE};
        const WriteCBGuard cb_output_write_guard{output_cb, ONE_TILE};
        tile_regs_acquire();

        reconfig_data_format(cb_cumsum_stage_X, cb_axis_3_buffer_read);
        bcast_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW>(cb_cumsum_stage_X, cb_axis_3_buffer_read);

#ifdef ARCH_QUASAR
        // Quasar broadcasts only row 0; the writer has already copied the last row there.
        constexpr uint32_t LAST_ROW_INDEX = 0;
#else
        constexpr uint32_t LAST_ROW_INDEX = TILE_HEIGHT - 1;
#endif

        add_tiles_bcast_rows(
            cb_cumsum_stage_X, cb_axis_3_buffer_read, FIRST_TILE, FIRST_TILE, WORKING_REG, LAST_ROW_INDEX);

        tile_regs_wait();
        tile_regs_commit();

        pack_reconfig_data_format(cb_output);
        QSR_PACK_INIT(cb_output);
        pack_tile(WORKING_REG, cb_output, FIRST_TILE);

        tile_regs_release();
    }
}

template <
    typename StartDFB,
    typename AccDFB,
    typename InputDFB,
    typename Stage0DFB,
    typename Stage1DFB,
    typename Stage2DFB,
    typename Axis2DFB,
    typename Axis3DFB,
    typename OutputDFB>
struct IntImgComputeDFBs {
    StartDFB& start;
    AccDFB& acc;
    InputDFB& input;
    Stage0DFB& cumsum_stage_0;
    Stage1DFB& cumsum_stage_1;
    Stage2DFB& cumsum_stage_2;
    Axis2DFB& axis_2_buffer;
    Axis3DFB& axis_3_buffer;
    OutputDFB& output;
};

template <typename... DFBs>
IntImgComputeDFBs(DFBs&...) -> IntImgComputeDFBs<DFBs...>;

template <typename ctas_t, typename DFBs>
FORCE_INLINE void perform_intimg_along_row_chunk(
    const ctas_t& ctas, const DFBs& dfbs, uint32_t num_blocks_in_row, uint32_t rows_block_i) {
    for (uint32_t column_block_i = 0; column_block_i < num_blocks_in_row; ++column_block_i) {  // go along a row
        const uint32_t block_depth = std::min(ctas.input_depth - (column_block_i * ctas.block_depth), ctas.block_depth);
        const bool save_last_tile_after_cumsum_cube_axis_2 = (column_block_i == 0) && (num_blocks_in_row > 1);
        const bool save_last_tile_after_tile_into_cube_propagation =
            (column_block_i > 0) && (column_block_i != (num_blocks_in_row - 1));
        cumsum_cube_axis_2(
            dfbs.start,
            dfbs.acc,
            dfbs.input,
            dfbs.cumsum_stage_0,
            dfbs.axis_2_buffer,
            save_last_tile_after_cumsum_cube_axis_2,
            block_depth);
        if (column_block_i > 0) {
            // axis 2/4's propagation
            propagate_tile_into_cube(
                dfbs.axis_2_buffer,
                dfbs.cumsum_stage_0,
                dfbs.cumsum_stage_1,
                save_last_tile_after_tile_into_cube_propagation,
                block_depth);  // working with cb_axis_2_buffer
            if (rows_block_i > 0) {
                // axis 3/4's propagation
                cumsum_cube_axis_3(dfbs.cumsum_stage_1, dfbs.cumsum_stage_2, block_depth);
                get_and_propagate_adder_cube(dfbs.cumsum_stage_2, dfbs.axis_3_buffer, dfbs.output, block_depth);
            } else {
                cumsum_cube_axis_3(dfbs.cumsum_stage_1, dfbs.output, block_depth);
            }
        } else {
            if (rows_block_i > 0) {
                // axis 3/4's propagation
                cumsum_cube_axis_3(dfbs.cumsum_stage_0, dfbs.cumsum_stage_1, block_depth);
                get_and_propagate_adder_cube(dfbs.cumsum_stage_1, dfbs.axis_3_buffer, dfbs.output, block_depth);
            } else {
                cumsum_cube_axis_3(dfbs.cumsum_stage_0, dfbs.output, block_depth);
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr auto ctas{get_ctas()};

    // The helpers below all run inside loops, so the startup goes here.
    // Its operands are cumsum_cube_axis_2's: the first helper to run.
    compute_kernel_hw_startup(dfb::input, dfb::acc, dfb::cumsum_stage_0);

    DataflowBuffer start(dfb::start);
    DataflowBuffer acc(dfb::acc);
    DataflowBuffer input(dfb::input);
    DataflowBuffer cumsum_stage_0(dfb::cumsum_stage_0);
    DataflowBuffer cumsum_stage_1(dfb::cumsum_stage_1);
    DataflowBuffer cumsum_stage_2(dfb::cumsum_stage_2);
    DataflowBuffer axis_2_buffer(dfb::axis_2_buffer);
    DataflowBuffer axis_3_buffer(dfb::axis_3_buffer);
    DataflowBuffer output(dfb::output);
    const IntImgComputeDFBs dfbs{
        start, acc, input, cumsum_stage_0, cumsum_stage_1, cumsum_stage_2, axis_2_buffer, axis_3_buffer, output};

    constexpr uint32_t num_blocks_in_row = ceil(ctas.input_depth, ctas.block_depth);
    constexpr uint32_t num_blocks_in_column = ceil(ctas.input_height, ctas.tile_height);

    // Each core processes num_slices / num_cores channel slices in turn (matches reader/writer striding).
    const uint32_t num_slices = ceil(ctas.num_channels, ctas.tile_width);
    const uint32_t slices_per_core = num_slices / (ctas.cores_x * ctas.cores_y);
    for (uint32_t slice_i = 0; slice_i < slices_per_core; ++slice_i) {
        for (uint32_t rows_block_i = 0; rows_block_i < num_blocks_in_column; ++rows_block_i) {
            perform_intimg_along_row_chunk(ctas, dfbs, num_blocks_in_row, rows_block_i);
        }
    }
}
