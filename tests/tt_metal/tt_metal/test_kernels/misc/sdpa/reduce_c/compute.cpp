// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"

void kernel_main() {
    // The buffers are DataflowBuffers that this kernel is both the producer and the consumer of; each borrows the
    // memory of a host-preloaded L1 tensor.
    constexpr uint32_t qk_im_cb = dfb::qk_im;
    constexpr uint32_t prev_max_cb = dfb::prev_max;
    constexpr uint32_t out_max_cb = dfb::out_max;
    constexpr uint32_t scale_cb = dfb::scale;
    constexpr uint32_t Sq_chunk_t = get_arg(args::Sq_chunk_t);
    constexpr uint32_t Sk_chunk_t = get_arg(args::Sk_chunk_t);
    constexpr uint32_t do_eltwise = get_arg(args::do_eltwise);

    // Init compute
    compute_kernel_hw_startup<SrcOrder::Reverse>(qk_im_cb, qk_im_cb, qk_im_cb);
    matmul_init(qk_im_cb, qk_im_cb);

    // Inputs: qk_im (rows * cols tiles), prev_max (rows tiles if used), scale (1 tile)
    cb_push_back(qk_im_cb, Sq_chunk_t * Sk_chunk_t);
    cb_push_back(scale_cb, 1);
    if (do_eltwise) {
        cb_push_back(prev_max_cb, Sq_chunk_t);
    }

    reconfig_data_format(qk_im_cb, scale_cb);
    pack_reconfig_data_format(out_max_cb);

    // Use the runtime version of reduce_c to match actual SDPA decode usage
    // This version takes cols as a runtime parameter (4th function param)
    // instead of a template parameter
    reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, qk_im_cb, scale_cb, Sq_chunk_t>(
        out_max_cb, prev_max_cb, Sk_chunk_t, do_eltwise);

    // Ensure outputs are produced before exiting
    cb_wait_front(out_max_cb, Sq_chunk_t);
}
