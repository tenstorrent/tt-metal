// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "api/compute/reduce_custom.h"
#include "api/compute/binary_max_min.h"
#include "tensor_shape.h"

void kernel_main() {
    // The buffers are DataflowBuffers that this kernel is both the producer and the consumer of; each borrows the
    // memory of a host-preloaded L1 tensor.
    constexpr std::uint32_t qk_im_cb = dfb::qk_im;
    constexpr std::uint32_t prev_max_cb = dfb::prev_max;
    constexpr std::uint32_t out_max_cb = dfb::out_max;
    constexpr std::uint32_t scale_cb = dfb::scale;
    constexpr std::uint32_t Sq_chunk_t = get_arg(args::Sq_chunk_t);
    constexpr std::uint32_t Sk_chunk_t = get_arg(args::Sk_chunk_t);
    constexpr std::uint32_t do_eltwise = get_arg(args::do_eltwise);
    // Operand tile geometry: 4 faces for a 32x32 tile, 2 faces for a 16x32 tiny tile.
    constexpr std::uint32_t num_faces = get_arg(args::num_faces);
    // 16x32 tiny tile (num_faces=2) is a single face-row (num_faces_r_dim=1); 32x32 (num_faces=4) is 2x2.
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(ckernel::MAX_FACE_R_DIM, num_faces);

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

    // Custom block-based reduce_block_max_row implementation
    constexpr std::uint32_t rows = Sq_chunk_t;
    constexpr std::uint32_t cols = Sk_chunk_t;
    constexpr std::uint32_t num_tiles = rows * cols;
    cb_wait_front(scale_cb, 1);
    cb_wait_front(qk_im_cb, num_tiles);
    cb_reserve_back(out_max_cb, rows);

    constexpr std::uint32_t reduce_dst_idx = 0;
    constexpr std::uint32_t prev_max_dst_idx = 1;

    for (std::uint32_t i = 0; i < rows; i++) {
        tile_regs_acquire();
        reduce_block_max_row_init<cols, /*respect_trigger=*/false>(tensor_shape, qk_im_cb, scale_cb, out_max_cb);
        reduce_block_max_row<cols, /*respect_trigger=*/false>(
            tensor_shape, qk_im_cb, scale_cb, i * cols, reduce_dst_idx);
        reduce_block_max_row_uninit(qk_im_cb);

        if (do_eltwise) {
            copy_init(prev_max_cb);
            copy_tile(prev_max_cb, i, prev_max_dst_idx);
            binary_max_tile_init();
            binary_max_tile(reduce_dst_idx, prev_max_dst_idx, reduce_dst_idx);
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(reduce_dst_idx, out_max_cb);
        tile_regs_release();
    }

    cb_push_back(out_max_cb, rows);

    // Ensure outputs are produced before exiting
    cb_wait_front(out_max_cb, Sq_chunk_t);
}
