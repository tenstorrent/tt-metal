// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of reduce.cpp. Identical compute; CB indices → dfb:: bindings (in / scaler / out, no
// self-loop), CTAs → named args.

#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    compute_kernel_hw_startup(dfb::in, dfb::scaler, dfb::out);

    DataflowBuffer in(dfb::in);
    DataflowBuffer scaler(dfb::scaler);
    DataflowBuffer out(dfb::out);

    uint32_t Ht = get_arg(args::Ht);
    uint32_t Wt = get_arg(args::Wt);
    uint32_t NC = get_arg(args::NC);

    // the right post_mul bits? JIT kernel, so this shows on rerun with no ninja. If RPM_OFF prints
    // (or bits != 0x3ca72f05) while the host factory said use_post_mul=true, the compiled kernel is
    // stale/wrong (hash/cache). If RPM_ON with correct bits but output is still x1.15, the bug is in
    // the reduce/GAPOOL sum, not the post-mul.
#ifdef REDUCE_POST_MUL
#else
#endif

    compute_kernel_lib::reduce<
        REDUCE_OP,
        REDUCE_DIM,
        dfb::in,
        dfb::scaler,
        dfb::out,
        compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT>(
        in,
        scaler,
        out,
        compute_kernel_lib::ReduceInputBlockShape::of(Ht, Wt, NC),
        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
        compute_kernel_lib::NoAccumulation{},
#ifdef REDUCE_POST_MUL
        [](uint32_t dst_idx) {
            constexpr uint32_t post_mul_scaler_bits = get_arg(args::post_mul_scaler_bits);
            constexpr DataFormat reduce_format = static_cast<DataFormat>(unpack_src_format[dfb::in]);
            compute_kernel_lib::detail::
                reduce_post_mul_tile<reduce_format, compute_kernel_lib::reduce_output_iterations<REDUCE_DIM>>(
                    dst_idx, post_mul_scaler_bits, compute_kernel_lib::reduce_output_vector_mode<REDUCE_DIM>);
        }
#else
        compute_kernel_lib::NoOp{}
#endif
    );

    // The reduce helper waits on the scaler DFB but never pops it (the single scaler tile is reused for
    // the whole reduction). Pop it here so the DFB is left balanced.
    scaler.pop_front(1);
}
