// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

template <
    bool kDecodeMode,
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t out_cb,
    typename DFB0,
    typename DFB1,
    typename DFB2>
ALWI void mul_tiles_chain(DFB0& cb_in0, DFB1& cb_in1, DFB2& cb_out, uint32_t in1_idx) {
    ASSERT(cb_in0.get_id() == in0_cb);
    ASSERT(cb_in1.get_id() == in1_cb);
    ASSERT(cb_out.get_id() == out_cb);
    using namespace compute_kernel_lib;
    if constexpr (kDecodeMode) {
        eltwise_chain(
            IterationShape::one_tile(),
            BinaryFpu<
                BinaryFpuOp::Mul,
                input(in0_cb, WaitPolicy::PerTile, PopPolicy::PerTile, DataFormatReconfig::Disabled),
                // We don't pop in1 in decode which is sin/cos since we don't stream
                input(
                    in1_cb,
                    BroadcastDim::Row,
                    WaitPolicy::Upfront,
                    PopPolicy::None,
                    InputTileMapping::Scalar,
                    DataFormatReconfig::Disabled,
                    compute_kernel_lib::TileAddressing::Offset)>{cb_in0, cb_in1, 0u, in1_idx},
            PackTile<output(out_cb, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled)>{
                cb_out});
    } else {
        (void)in1_idx;
        mul<input(in0_cb, WaitPolicy::PerTile, PopPolicy::PerTile, DataFormatReconfig::Disabled),
            input(in1_cb, WaitPolicy::PerTile, PopPolicy::PerTile, DataFormatReconfig::Disabled),
            output(out_cb, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled)>(
            IterationShape::one_tile(), cb_in0, cb_in1, cb_out);
    }
}

template <uint32_t num_tiles, uint32_t in0_cb, uint32_t out_cb, typename In0DFB, typename OutDFB>
ALWI void UNTILIZE_TILES(In0DFB& in0, OutDFB& out) {
    compute_kernel_lib::untilize<
        num_tiles,
        in0_cb,
        out_cb,
        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::untilize_config::WaitMode::WaitUpfront,
        compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(in0, out, 1);
}

template <uint32_t num_tiles, uint32_t in0_cb, uint32_t out_cb, typename In0DFB, typename OutDFB, typename SyncDFB>
ALWI void TILIZE_ROWS(In0DFB& in0, OutDFB& out, SyncDFB& cb_sync) {
    cb_sync.wait_front(num_tiles);
    compute_kernel_lib::tilize<
        num_tiles,
        in0_cb,
        out_cb,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(in0, out, 1);
    cb_sync.pop_front(num_tiles);
}

void kernel_main() {
    constexpr uint32_t onetile = 1;

    constexpr uint32_t in_cb = dfb::input;
    constexpr uint32_t rotated_in_cb = dfb::rotated_input;
    constexpr uint32_t cos_cb = dfb::cos;
    constexpr uint32_t sin_cb = dfb::sin;
    constexpr uint32_t scalar_cb = dfb::scalar;
    constexpr uint32_t rotated_in_interm_cb = dfb::rotated_input_interm;
    constexpr uint32_t cos_interm_cb = dfb::cos_interm;
    constexpr uint32_t sin_interm_cb = dfb::sin_interm;
    constexpr uint32_t out_cb = dfb::output;
    constexpr uint32_t num_rows = get_arg(args::num_rows);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t half_Wt = get_arg(args::half_Wt);
    constexpr bool kDecodeMode = get_arg(args::decode_mode) != 0;

    DataflowBuffer cb_scalar(scalar_cb);  // FIFO and chain-side handle for the same buffer
    DataflowBuffer cb_in(in_cb);
    DataflowBuffer cb_rotated_in(rotated_in_cb);
    DataflowBuffer cb_rotated_in_interm(rotated_in_interm_cb);
    DataflowBuffer cb_cos_interm(cos_interm_cb);
    DataflowBuffer cb_sin_interm(sin_interm_cb);
    DataflowBuffer cb_out(out_cb);
    cb_scalar.wait_front(onetile);

#ifdef DECODE_MODE
    constexpr uint32_t untilized_cos_cb = dfb::untilized_cos;
    constexpr uint32_t untilized_cos_sync_cb = dfb::untilized_cos_sync;
    constexpr uint32_t untilized_sin_cb = dfb::untilized_sin;
    constexpr uint32_t untilized_sin_sync_cb = dfb::untilized_sin_sync;
    constexpr uint32_t retilized_cos_cb = dfb::retilized_cos;
    constexpr uint32_t retilized_sin_cb = dfb::retilized_sin;
    DataflowBuffer cb_sin(sin_cb);
    DataflowBuffer cb_cos(cos_cb);
    DataflowBuffer cb_untilized_sin(untilized_sin_cb);
    DataflowBuffer cb_untilized_cos(untilized_cos_cb);
    DataflowBuffer cb_untilized_sin_sync(untilized_sin_sync_cb);
    DataflowBuffer cb_untilized_cos_sync(untilized_cos_sync_cb);
    DataflowBuffer cb_updated_cos(retilized_cos_cb);
    DataflowBuffer cb_updated_sin(retilized_sin_cb);
    compute_kernel_hw_startup(sin_cb, scalar_cb, untilized_sin_cb);
    UNTILIZE_TILES<Wt, sin_cb, untilized_sin_cb>(cb_sin, cb_untilized_sin);
    UNTILIZE_TILES<Wt, cos_cb, untilized_cos_cb>(cb_cos, cb_untilized_cos);
    reconfig_data_format_srca(cos_cb, untilized_sin_cb);
    pack_reconfig_data_format(untilized_cos_cb, retilized_sin_cb);
    TILIZE_ROWS<Wt, untilized_sin_cb, retilized_sin_cb>(cb_untilized_sin, cb_updated_sin, cb_untilized_sin_sync);
    TILIZE_ROWS<Wt, untilized_cos_cb, retilized_cos_cb>(cb_untilized_cos, cb_updated_cos, cb_untilized_cos_sync);
    constexpr uint32_t updated_cos_cb = retilized_cos_cb;
    constexpr uint32_t updated_sin_cb = retilized_sin_cb;
#else
    compute_kernel_hw_startup(rotated_in_cb, scalar_cb, rotated_in_interm_cb);
    constexpr uint32_t updated_cos_cb = cos_cb;
    constexpr uint32_t updated_sin_cb = sin_cb;
    DataflowBuffer cb_updated_cos(updated_cos_cb);
    DataflowBuffer cb_updated_sin(updated_sin_cb);
#endif
    for (uint32_t i = 0; i < num_rows; ++i) {
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t in1_idx = kDecodeMode ? j : 0;
            if (j < half_Wt) {
                // Multiply half of the rotated input by scalar (-1)
                compute_kernel_lib::mul<
                    compute_kernel_lib::input(rotated_in_cb),
                    compute_kernel_lib::input(
                        scalar_cb,
                        compute_kernel_lib::BroadcastDim::Scalar,
                        compute_kernel_lib::WaitPolicy::None,
                        compute_kernel_lib::PopPolicy::None),
                    compute_kernel_lib::output(rotated_in_interm_cb)>(
                    compute_kernel_lib::IterationShape::tiles(onetile), cb_rotated_in, cb_scalar, cb_rotated_in_interm);
                reconfig_data_format_srcb(scalar_cb, updated_sin_cb);
                pack_reconfig_data_format(rotated_in_interm_cb, sin_interm_cb);
                // Multiply rotated input by sin
                mul_tiles_chain<kDecodeMode, rotated_in_interm_cb, updated_sin_cb, sin_interm_cb>(
                    cb_rotated_in_interm, cb_updated_sin, cb_sin_interm, in1_idx);
            } else {
                reconfig_data_format(rotated_in_cb, updated_sin_cb);
                pack_reconfig_data_format(out_cb, sin_interm_cb);
                // Multiply rotated input by sin
                mul_tiles_chain<kDecodeMode, rotated_in_cb, updated_sin_cb, sin_interm_cb>(
                    cb_rotated_in, cb_updated_sin, cb_sin_interm, in1_idx);
            }

            // Multiply input by cos
            mul_tiles_chain<kDecodeMode, in_cb, updated_cos_cb, cos_interm_cb>(
                cb_in, cb_updated_cos, cb_cos_interm, in1_idx);

            // Add applied sin/cos tensors
            compute_kernel_lib::add<
                compute_kernel_lib::input(cos_interm_cb),
                compute_kernel_lib::input(sin_interm_cb),
                compute_kernel_lib::output(out_cb)>(
                compute_kernel_lib::IterationShape::tiles(onetile), cb_cos_interm, cb_sin_interm, cb_out);
        }
    }
}
