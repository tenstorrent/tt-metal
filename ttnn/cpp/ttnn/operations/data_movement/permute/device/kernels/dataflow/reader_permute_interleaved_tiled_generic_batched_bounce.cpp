// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar fork of reader_permute_interleaved_tiled_generic.cpp. KEEP IN SYNC with that kernel, which Wormhole and
// Blackhole compile. The block walk, the arguments and the layout of a block are the same. Two things differ:
//
// - A line whose source and destination differ in their low address bits is still read into the scratchpad and
//   copied into place, but every such line of a block has its own slot, so all of them are in flight together
//   and wait on the block's one read barrier. The copies follow that barrier, in 8-byte words through the
//   uncached alias of L1, because a DM hart pays for every access through that alias and a byte-wise copy makes
//   eight times as many.
// - Padding rows with a zero pad value are cleared by the iDMA zero device (noc.async_write_zeros) in one
//   transaction instead of a store loop. The zero barrier is taken before the block's reads are issued. A
//   non-zero pad value keeps the stores.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "api/scratchpad.h"

void kernel_main() {
    // X = output width
    // Y = output height
    // input shape = (..., H, W)
    // output shape = (..., Y, X)

    /**
     * This kernel reads in a TILE_HEIGHT x TILE_WIDTH block of data from the input tensor
     * The block's height is across the X dimension, the output width
     * The block's width is the W dimension, the input width
     * If the X dimension is not a multiple of TILE_WIDTH, we pad until it is
     * We take this block, and transpose it from an XW block to a WX block in the compute kernel.
     * In the writer kernel, we write out the data values to its final position in the output tensor
     */

    // ------------------------------------------------------------------------
    // 1) Compile-time arguments
    // ------------------------------------------------------------------------

    constexpr uint32_t RANK = get_arg(args::rank);
    constexpr uint32_t element_size = get_arg(args::element_size);
    constexpr uint32_t TILE_HEIGHT = get_arg(args::tile_height);
    constexpr uint32_t TILE_WIDTH = get_arg(args::tile_width);
    constexpr uint32_t FACE_HEIGHT = get_arg(args::face_height);
    constexpr uint32_t FACE_WIDTH = get_arg(args::face_width);
    constexpr uint32_t x_dim_index_in_input = get_arg(args::x_dim_index_in_input);
    constexpr uint32_t X = get_arg(args::X);
    constexpr uint32_t W = get_arg(args::W);
    constexpr uint32_t H = get_arg(args::H);
    constexpr uint32_t X_p = get_arg(args::X_p);
    constexpr uint32_t W_p = get_arg(args::W_p);
    constexpr uint32_t H_p = get_arg(args::H_p);
    constexpr uint32_t H_t = get_arg(args::H_t);
    constexpr uint32_t W_t = get_arg(args::W_t);
    constexpr uint32_t final_tile_real_w = get_arg(args::final_tile_real_w);
    constexpr uint32_t final_tile_real_faces_w = get_arg(args::final_tile_real_faces_w);
    constexpr uint32_t xw_blocks = get_arg(args::xw_blocks);
    constexpr uint32_t x_blocks = get_arg(args::x_blocks);
    constexpr uint32_t w_blocks = get_arg(args::w_blocks);
    constexpr uint32_t num_writes = get_arg(args::num_writes);
    constexpr uint32_t padding_val_packed = get_arg(args::padding_val_packed);
    constexpr bool needs_x_padding = static_cast<bool>(get_arg(args::needs_x_padding));
    // needs_y_padding is promoted to the NEEDS_Y_PADDING preprocessor define (it gates the
    // conditionally-bound cb_pad DFB — see the #ifdef block below).
    constexpr uint32_t rows_per_x = get_arg(args::rows_per_x);
    constexpr uint32_t misalignment = get_arg(args::misalignment);
    constexpr uint32_t read_alignment = get_arg(args::read_alignment);
    // The bounce scratchpad is bound only when this is set, hence get_token_if_present below.
    constexpr bool bounce_in_scratchpad = static_cast<bool>(get_arg(args::bounce_in_scratchpad));
    constexpr bool zero_pad = padding_val_packed == 0;

    // ------------------------------------------------------------------------
    // 2) Derived Constants (kept as constexpr)
    // ------------------------------------------------------------------------
    constexpr uint32_t TILE_HW = TILE_HEIGHT * TILE_WIDTH;
    constexpr uint32_t FACE_HW = FACE_HEIGHT * FACE_WIDTH;
    constexpr uint32_t FACE_HW_BYTES = FACE_HW * element_size;
    constexpr uint32_t SUBTILE_LINE_BYTES = FACE_WIDTH * element_size;
    constexpr uint32_t TILE_LINE_BYTES = TILE_WIDTH * element_size;
    constexpr uint32_t NUM_FACES_W = TILE_WIDTH / FACE_WIDTH;
    constexpr uint32_t NUM_FACES_H = TILE_HEIGHT / FACE_HEIGHT;
    constexpr uint32_t x_block_size = TILE_HEIGHT;
    constexpr uint32_t w_block_size = TILE_WIDTH;
    constexpr uint32_t FACE_H_STRIDE_BYTES = NUM_FACES_W * FACE_HW_BYTES;
    constexpr uint32_t read_alignment_minus_one = read_alignment - 1;
    // The first of the aligned slots, one of read_alignment bytes for every line of a block. A line lands at the
    // source's offset within its slot and ends inside it, as lines sit at multiples of their size in a page.
    static_assert(!bounce_in_scratchpad || (SUBTILE_LINE_BYTES % 8 == 0 && SUBTILE_LINE_BYTES <= read_alignment));
    [[maybe_unused]] uint32_t bounce_window = 0;
    if constexpr (bounce_in_scratchpad) {
        const Scratchpad<uint32_t> bounce(*scratch::get_token_if_present<"bounce">());
        const uint32_t bounce_base =
            static_cast<uint32_t>(local_mem::detail::AddressAccess::address(bounce.local_mem()));
        bounce_window = (bounce_base + read_alignment_minus_one) & ~read_alignment_minus_one;
    }

    // For x-padding logic:
    constexpr uint32_t final_face_real_w = (W % FACE_WIDTH);
    constexpr uint32_t ratio = sizeof(uint32_t) / element_size;
    // If the last tile in W dimension is partially filled, we might need fewer writes
    constexpr uint32_t final_x_pad_write =
        (final_face_real_w == 0) ? num_writes : (final_face_real_w + ratio - 1) / ratio;

    // ------------------------------------------------------------------------
    // 3) Runtime Args
    // ------------------------------------------------------------------------
    uint32_t start_block = get_arg(args::start_block);
    uint32_t end_block = get_arg(args::end_block);

    // Rank-length arrays (count = RANK, a CTA) delivered as runtime varargs:
    // input_shape in varargs [0, RANK), dims in [RANK, 2*RANK).
    uint32_t input_shape[RANK];
    [[maybe_unused]] uint32_t dims[RANK];
    for (uint32_t i = 0; i < RANK; i++) {
        input_shape[i] = get_vararg(i);
        dims[i] = get_vararg(i + RANK);
    }

    // ------------------------------------------------------------------------
    // 4) Build padded/tiled shapes & strides
    // ------------------------------------------------------------------------
    uint32_t input_tiled_shape[RANK];
    for (uint32_t i = 0; i < RANK; i++) {
        if (i < RANK - 2) {
            input_tiled_shape[i] = input_shape[i];
        } else if (i == RANK - 2) {
            input_tiled_shape[i] = H_t;
        } else {
            input_tiled_shape[i] = W_t;  // i == RANK - 1
        }
    }

    uint32_t src_tiled_strides[RANK];
    src_tiled_strides[RANK - 1] = 1;
    for (int i = RANK - 2; i >= 0; i--) {
        src_tiled_strides[i] = src_tiled_strides[i + 1] * input_tiled_shape[i + 1];
    }
    const auto s = TensorAccessor(tensor::input);
    Noc noc;

    // Stride for stepping along x_dim_index_in_input
    const uint32_t X_stride_tile = src_tiled_strides[x_dim_index_in_input];

    // We'll map our multi-dim index into 'idxs'
    uint32_t idxs[RANK];
    idxs[RANK - 1] = 0;

    // Decide how many faces to read in final W block
    // (If final_tile_real_faces_w < NUM_FACES_W, we have partial data in the last block.)
    uint32_t real_faces_w = 0;
    if constexpr (NUM_FACES_W == final_tile_real_faces_w) {
        // Full tile all the time
        real_faces_w = NUM_FACES_W;
    }

    // One DataflowBuffer for the whole loop: on Quasar a DataflowBuffer drains when it goes out of scope (#60848),
    // so a per-block one would wait after every push for the compute to pop that block (no double buffering).
    DataflowBuffer dfb(dfb::cb_in);

    // ------------------------------------------------------------------------
    // 5) Main loop over [start_block..end_block)
    // ------------------------------------------------------------------------
    for (uint32_t block = start_block; block < end_block; ++block) {
        // Decompose block => w_block, x_block, h, xw_block
        uint32_t rem = block;
        const uint32_t w_block = rem % w_blocks;
        rem /= w_blocks;

        const uint32_t x_block = rem % x_blocks;
        rem /= x_blocks;

        uint32_t h = rem % H;
        // Next is sub-tile offsets
        uint32_t sub_tile_line = h % FACE_HEIGHT;
        uint32_t face_h = (h % TILE_HEIGHT) / FACE_HEIGHT;
        uint32_t base_face_line_offset_bytes = face_h * FACE_H_STRIDE_BYTES + sub_tile_line * SUBTILE_LINE_BYTES;

        uint32_t xw_block = rem % rows_per_x;
        uint32_t remainder = xw_block;

        // X range for this block
        uint32_t x_start = x_block * x_block_size;
        uint32_t x_end = (x_start + x_block_size < X) ? (x_start + x_block_size) : X;

        // Fill idxs[] except for x_dim_index_in_input
        for (int32_t d = RANK - 2; d >= 0; --d) {
            if (d == (int32_t)x_dim_index_in_input) {
                idxs[d] = 0;
                continue;
            }
            idxs[d] = remainder % input_shape[d];
            remainder /= input_shape[d];
        }
        idxs[RANK - 1] = w_block;

        // Compute tile offset ignoring x_dim_index_in_input
        uint64_t base_tile_offset = 0;
        for (uint32_t d = 0; d < RANK; d++) {
            if (d == x_dim_index_in_input) {
                continue;
            }
            uint32_t tile_index = (d == (RANK - 2)) ? (idxs[d] / TILE_HEIGHT) : idxs[d];
            base_tile_offset += static_cast<uint64_t>(tile_index) * src_tiled_strides[d];
        }

        // If the final W-block can be partial, figure out how many faces
        if constexpr (NUM_FACES_W != final_tile_real_faces_w) {
            real_faces_w = (w_block == (W_t - 1)) ? final_tile_real_faces_w : NUM_FACES_W;
        }

        // Reserve a slot in the circular buffer, get L1 pointer
        dfb.reserve_back(1);
        uint32_t src_buffer_l1_addr = dfb.get_write_ptr();

        if constexpr (needs_x_padding && zero_pad) {
            // The padding rows follow the data rows of the last X-block. Whole rows are cleared, also the faces
            // past the tensor's width, which nothing reads.
            if (x_block == x_blocks - 1) {
                noc.async_write_zeros(
                    CoreLocalMem<uint32_t>(src_buffer_l1_addr + (x_end - x_start) * TILE_LINE_BYTES),
                    (X_p - x_end) * TILE_LINE_BYTES);
                noc.write_zeros_l1_barrier();
            }
        }
        // Lines of this block that wait in the scratchpad: where each belongs and where it landed.
        uint32_t num_bounced = 0;
        [[maybe_unused]] uint32_t bounce_dst[TILE_HEIGHT * NUM_FACES_W];
        [[maybe_unused]] uint32_t bounce_src[TILE_HEIGHT * NUM_FACES_W];

        // --------------------------------------------------------------------
        // 5.1) Async read for [x_start..x_end)
        // --------------------------------------------------------------------
        {
            uint64_t tile = base_tile_offset + (static_cast<uint64_t>(x_start) * X_stride_tile);
            uint32_t page_offset = 0;

            for (uint32_t x = x_start; x < x_end; ++x) {
                uint32_t l1_col_base = src_buffer_l1_addr + page_offset;

                uint16_t w_offset = 0;
                uint16_t cb_w_offset = 0;
                for (uint8_t i = 0; i < real_faces_w; i++) {
                    uint32_t total_offset = base_face_line_offset_bytes + w_offset;
                    if constexpr (misalignment > 0) {
                        // Recompute noc addr only to check alignment vs L1.
                        uint64_t final_src_addr = s.get_noc_addr((uint32_t)tile, total_offset);
                        uint32_t l1_base = l1_col_base + cb_w_offset;
                        if ((final_src_addr & read_alignment_minus_one) != (l1_base & read_alignment_minus_one)) {
                            // The gap is a multiple of SUBTILE_LINE_BYTES and at most misalignment, so the landing
                            // spot fits in the cb_in entry's spare bytes.
                            uint32_t misaligned_addr =
                                l1_base + (((uint32_t)final_src_addr - l1_base) & read_alignment_minus_one);
                            if constexpr (bounce_in_scratchpad) {
                                // Land the line at the source's offset within its own aligned slot of the
                                // scratchpad, as the DFB entries here hold exactly one tile and have no room
                                // for it. It is copied into place after the block's read barrier.
                                const uint32_t src_offset = (uint32_t)final_src_addr & read_alignment_minus_one;
                                misaligned_addr = bounce_window + num_bounced * read_alignment + src_offset;
                            }
                            CoreLocalMem<uint32_t> mis_dst(misaligned_addr);
                            noc.async_read(
                                s,
                                mis_dst,
                                SUBTILE_LINE_BYTES,
                                {.page_id = (uint32_t)tile, .offset_bytes = total_offset},
                                {.offset_bytes = 0});
                            if constexpr (bounce_in_scratchpad) {
                                bounce_dst[num_bounced] = l1_base;
                                bounce_src[num_bounced] = misaligned_addr;
                                ++num_bounced;
                                w_offset += FACE_HW_BYTES;
                                cb_w_offset += SUBTILE_LINE_BYTES;
                                continue;
                            }
                            noc.async_read_barrier();
#ifdef ARCH_QUASAR
                            // Quasar: tt_memmove's 16B-aligned path is a NoC self-copy (L1 -> same-core L1
                            // loopback), which Gen2 can stall on or drop (quasar_porting.md section 6). Use the
                            // shared RISC memmove fallback instead; it is the copy tt_memmove itself falls back
                            // to, and it normalises the uncached DFB aliases on Quasar DM.
                            tt::data_movement::common::copy_via_memmove<false>(
                                l1_base, misaligned_addr, SUBTILE_LINE_BYTES);
#else
                            tt::data_movement::common::tt_memmove<true, false, false, SUBTILE_LINE_BYTES>(
                                noc, l1_base, misaligned_addr, SUBTILE_LINE_BYTES);
#endif
                        } else {
                            CoreLocalMem<uint32_t> dst(l1_col_base + cb_w_offset);
                            noc.async_read(
                                s,
                                dst,
                                SUBTILE_LINE_BYTES,
                                {.page_id = (uint32_t)tile, .offset_bytes = total_offset},
                                {.offset_bytes = 0});
                        }
                    } else {
                        CoreLocalMem<uint32_t> dst(l1_col_base + cb_w_offset);
                        noc.async_read(
                            s,
                            dst,
                            SUBTILE_LINE_BYTES,
                            {.page_id = (uint32_t)tile, .offset_bytes = total_offset},
                            {.offset_bytes = 0});
                    }

                    w_offset += FACE_HW_BYTES;
                    cb_w_offset += SUBTILE_LINE_BYTES;
                }
                tile += X_stride_tile;
                page_offset += TILE_LINE_BYTES;
            }
        }

        // --------------------------------------------------------------------
        // 5.2) X Padding if needed
        // --------------------------------------------------------------------
        if constexpr (needs_x_padding && !zero_pad) {
            // If this is the last X-block, fill leftover space up to X_p
            if (x_block == x_blocks - 1) {
                // We'll keep track of page_offset for the padding region
                uint32_t padding_page_offset = (x_end - x_start) * TILE_LINE_BYTES;

                for (uint32_t px = x_end; px < X_p; ++px) {
                    uint32_t l1_col_base = src_buffer_l1_addr + padding_page_offset;

                    for (uint8_t i = 0; i < real_faces_w; i++) {
                        // Possibly differentiate final_x_pad_write vs num_writes
                        // if the final face is partial. E.g.:
                        if constexpr (num_writes != final_x_pad_write) {
                            // If we truly need that logic:
                            bool last_face_in_final_wblock = (w_block == (w_blocks - 1)) && (i == real_faces_w - 1);
                            uint32_t writes = last_face_in_final_wblock ? final_x_pad_write : num_writes;
                            tt::data_movement::common::fill_with_val(
                                l1_col_base + i * SUBTILE_LINE_BYTES, writes, padding_val_packed);
                        } else {
                            // simpler route if final_x_pad_write == num_writes
                            tt::data_movement::common::fill_with_val(
                                l1_col_base + i * SUBTILE_LINE_BYTES, num_writes, padding_val_packed);
                        }
                    }
                    padding_page_offset += TILE_LINE_BYTES;
                }
            }
        }

        // Wait for reads to complete, push the tile
        noc.async_read_barrier();
        if (num_bounced != 0) {
            // The NoC wrote the lines, so they are loaded through the uncached alias of L1 and stored through it
            // too, which puts them in L1 for the compute kernel without a cache flush. One fence orders the
            // stores of the block before the push.
            for (uint32_t k = 0; k < num_bounced; ++k) {
                const uint32_t from =
                    bounce_src[k] >= MEM_L1_UNCACHED_BASE ? bounce_src[k] : bounce_src[k] + MEM_L1_UNCACHED_BASE;
                const uint32_t to =
                    bounce_dst[k] >= MEM_L1_UNCACHED_BASE ? bounce_dst[k] : bounce_dst[k] + MEM_L1_UNCACHED_BASE;
                volatile tt_l1_ptr uint64_t* src_words =
                    reinterpret_cast<volatile tt_l1_ptr uint64_t*>(static_cast<uintptr_t>(from));
                volatile tt_l1_ptr uint64_t* dst_words =
                    reinterpret_cast<volatile tt_l1_ptr uint64_t*>(static_cast<uintptr_t>(to));
                for (uint32_t w = 0; w < SUBTILE_LINE_BYTES / 8; ++w) {
                    dst_words[w] = src_words[w];
                }
            }
            __asm__ __volatile__("fence" ::: "memory");
        }
        dfb.push_back(1);
    }

    // ------------------------------------------------------------------------
    // 6) Y Padding (only when NEEDS_Y_PADDING — cb_pad is conditionally bound)
    // ------------------------------------------------------------------------
#ifdef NEEDS_Y_PADDING
    {
        // We store one chunk of padding in cb_pad (legacy c_3)
        DataflowBuffer dfb3(dfb::cb_pad);
        dfb3.reserve_back(1);
        uint32_t l1_write_addr = dfb3.get_write_ptr();
        tt::data_movement::common::fill_with_val(l1_write_addr, num_writes, padding_val_packed);
        dfb3.push_back(1);
    }
#endif
}
