// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/alignment.h"
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#if defined(ROW_BCAST_CACHE_BYTES)
#include "api/scratchpad.h"
#endif
#include "ttnn/operations/eltwise/binary_ng/device/kernels/dataflow/fill_tile_utils.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/kernels_ng/dataflow/reader_rm_stride.hpp"

void kernel_main() {
    const uint32_t dst_num_tiles = get_arg(args::dst_num_tiles);

    const uint32_t aD = get_arg(args::aD);
    const uint32_t aN = get_arg(args::aN);
    const uint32_t aC = get_arg(args::aC);
    const uint32_t aHt = get_arg(args::aHt);
    const uint32_t aND = get_arg(args::aND);

    const uint32_t bD = get_arg(args::bD);
    const uint32_t bN = get_arg(args::bN);
    const uint32_t bC = get_arg(args::bC);
    const uint32_t bHt = get_arg(args::bHt);
    const uint32_t bND = get_arg(args::bND);

    const uint32_t cHt = get_arg(args::cHt);
    const uint32_t cC = get_arg(args::cC);
    const uint32_t cND = get_arg(args::cND);
    const uint32_t current_block_start = get_arg(args::current_block_start);
    const uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    const uint32_t row_width_elements = get_arg(args::row_width_elements);
    const uint32_t alignment_a = get_arg(args::alignment_a);
    const uint32_t alignment_b = get_arg(args::alignment_b);
    const uint32_t tiles_per_row = get_arg(args::tiles_per_row);
    const uint32_t stride_size_bytes = get_arg(args::stride_size_bytes);

    constexpr auto cb_id_src = dfb::in_a;
    constexpr auto cb_id_src_b = dfb::in_b;

    Noc noc;
    DataflowBuffer cb_src(cb_id_src);
    DataflowBuffer cb_src_b(cb_id_src_b);

    constexpr uint32_t tile_hw = get_tile_hw(cb_id_src);
    constexpr uint32_t element_size_a = get_tile_size(cb_id_src) / tile_hw;
    constexpr uint32_t element_size_b = get_tile_size(cb_id_src_b) / tile_hw;
    const uint32_t row_width_bytes_a = row_width_elements * element_size_a;

    const uint32_t outHt = cHt;
    const uint32_t outC = cC;
    const uint32_t outN = (aN > bN) ? aN : bN;
    const uint32_t outD = (aD > bD) ? aD : bD;
    const uint32_t outND = cND;

    // The tensor bindings carry each row-major operand's aligned page size, refreshed on every dispatch.
    const auto src = TensorAccessor(tensor::src_a);
    const auto src_b = TensorAccessor(tensor::src_b);

    const uint32_t s_h_a = (aHt == 1) ? 0 : 1;
    const uint32_t s_c_a = (aC == 1) ? 0 : aHt;
    const uint32_t s_n_a = (aN == 1) ? 0 : aC * aHt;
    const uint32_t s_d_a = (aD == 1) ? 0 : aN * aC * aHt;
    const uint32_t s_nd_a = (aND == 1) ? 0 : aD * aN * aC * aHt;

    const uint32_t s_h_b = (bHt == 1) ? 0 : 1;
    const uint32_t s_c_b = (bC == 1) ? 0 : bHt;
    const uint32_t s_n_b = (bN == 1) ? 0 : bC * bHt;
    const uint32_t s_d_b = (bD == 1) ? 0 : bN * bC * bHt;
    const uint32_t s_nd_b = (bND == 1) ? 0 : bD * bN * bC * bHt;

#if SRC_BCAST
    const auto& bcast_src = src;
#else
    const auto& bcast_src = src_b;
#endif

#if defined(ROW_BCAST_CACHE_BYTES)
    const Scratchpad<uint32_t> row_cache(scratch::rm_row_cache);
    const uint32_t row_cache_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(row_cache.local_mem()));
    const uint32_t bcast_page_size = bcast_src.get_aligned_page_size();
#if SRC_BCAST
    const bool use_row_cache = s_h_a == 0 && bcast_page_size <= ROW_BCAST_CACHE_BYTES;
#else
    const bool use_row_cache = s_h_b == 0 && bcast_page_size <= ROW_BCAST_CACHE_BYTES;
#endif
    uint32_t cached_page = 0xFFFFFFFFu;
#endif

    const auto read_bcast = [&](uint32_t page_id, uint32_t offset_bytes, uint32_t read_bytes, uint32_t dst_addr) {
#if defined(ROW_BCAST_CACHE_BYTES)
        if (use_row_cache) {
            // Refill only when the broadcast page changes. All chunks use the same L1 copy.
            if (cached_page != page_id) {
                noc.async_read(bcast_src, row_cache, bcast_page_size, {.page_id = page_id}, {});
                noc.async_read_barrier();
                cached_page = page_id;
            }
            noc.async_read(
                CoreLocalMem<uint32_t>(row_cache_addr + offset_bytes),
                CoreLocalMem<uint32_t>(dst_addr),
                read_bytes,
                {},
                {});
            return;
        }
#endif
        noc.async_read(
            bcast_src,
            CoreLocalMem<uint32_t>(dst_addr),
            read_bytes,
            {.page_id = page_id, .offset_bytes = offset_bytes},
            {});
    };

    const uint32_t row_blocks_per_channel = (outHt + rows_per_tile - 1) / rows_per_tile;

    uint32_t tmp = current_block_start;
    uint32_t start_th = (tmp % row_blocks_per_channel) * rows_per_tile;
    tmp /= row_blocks_per_channel;
    uint32_t start_c = tmp % outC;
    tmp /= outC;
    uint32_t start_n = tmp % outN;
    tmp /= outN;
    uint32_t start_d = tmp % outD;
    tmp /= outD;
    uint32_t start_nd = tmp;

    uint32_t row_blocks_pushed = 0;

    for (uint32_t nd = start_nd; nd < outND && row_blocks_pushed < dst_num_tiles; ++nd, start_d = 0) {
        const uint32_t ptr_nd_a = nd * s_nd_a;
        const uint32_t ptr_nd_b = nd * s_nd_b;

        for (uint32_t d = start_d; d < outD && row_blocks_pushed < dst_num_tiles; ++d, start_n = 0) {
            const uint32_t ptr_d_a = ptr_nd_a + d * s_d_a;
            const uint32_t ptr_d_b = ptr_nd_b + d * s_d_b;

            for (uint32_t n = start_n; n < outN && row_blocks_pushed < dst_num_tiles; ++n, start_c = 0) {
                const uint32_t ptr_n_a = ptr_d_a + n * s_n_a;
                const uint32_t ptr_n_b = ptr_d_b + n * s_n_b;

                for (uint32_t c = start_c; c < outC && row_blocks_pushed < dst_num_tiles; ++c, start_th = 0) {
                    const uint32_t ptr_c_a = ptr_n_a + c * s_c_a;
                    const uint32_t ptr_c_b = ptr_n_b + c * s_c_b;

                    for (uint32_t th = start_th; th < outHt && row_blocks_pushed < dst_num_tiles; th += rows_per_tile) {
                        const uint32_t rows_remaining_in_block = outHt - th;
                        const uint32_t limit =
                            (rows_remaining_in_block < rows_per_tile) ? rows_remaining_in_block : rows_per_tile;

                        const uint32_t row_block_a = ptr_c_a + th * s_h_a;
                        const uint32_t row_block_b = ptr_c_b + th * s_h_b;

                        for (uint32_t t_i = 0; t_i < tiles_per_row; ++t_i) {
                            const RmOperandChunk chunk = rm_operand_chunk(
                                t_i,
                                stride_size_bytes,
                                row_width_bytes_a,
                                element_size_a,
                                element_size_b,
                                alignment_a,
                                alignment_b);

                            cb_src.reserve_back(1);
                            const uint32_t l1_write_addr_src = cb_src.get_write_ptr();

                            cb_src_b.reserve_back(1);
                            const uint32_t l1_write_addr_src_b = cb_src_b.get_write_ptr();

#if SRC_BCAST
                            read_bcast(row_block_a, chunk.offset_a, chunk.read_len_a, l1_write_addr_src);

                            uint32_t curr_l1_b = l1_write_addr_src_b;
                            for (uint32_t k = 0; k < limit; ++k) {
                                const uint32_t row_idx_b = row_block_b + k * s_h_b;
                                noc.async_read(
                                    src_b,
                                    CoreLocalMem<uint32_t>(curr_l1_b),
                                    chunk.read_len_b,
                                    {.page_id = row_idx_b, .offset_bytes = chunk.offset_b},
                                    {});
                                curr_l1_b += chunk.bytes_b;
                            }
                            noc.async_read_barrier();
                            FILL_TILE_WITH_FIRST_ROW_RM(l1_write_addr_src, chunk.elements, limit);
#else
                            uint32_t curr_l1_a = l1_write_addr_src;
                            for (uint32_t k = 0; k < limit; ++k) {
                                const uint32_t row_idx_a = row_block_a + k * s_h_a;
                                noc.async_read(
                                    src,
                                    CoreLocalMem<uint32_t>(curr_l1_a),
                                    chunk.read_len_a,
                                    {.page_id = row_idx_a, .offset_bytes = chunk.offset_a},
                                    {});
                                curr_l1_a += chunk.bytes_a;
                            }

                            read_bcast(row_block_b, chunk.offset_b, chunk.read_len_b, l1_write_addr_src_b);

                            noc.async_read_barrier();
                            FILL_TILE_WITH_FIRST_ROW_RM_B(l1_write_addr_src_b, chunk.elements, limit);
#endif

                            cb_src.push_back(1);
                            cb_src_b.push_back(1);
                        }

                        row_blocks_pushed++;
                    }
                }
            }
        }
    }
}
