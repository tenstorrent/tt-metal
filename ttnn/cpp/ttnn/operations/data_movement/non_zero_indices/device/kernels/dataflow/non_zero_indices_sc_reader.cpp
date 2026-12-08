// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"

// L1 address of a scratchpad's first byte, as a plain integer.
template <typename T>
inline uintptr_t scratchpad_addr(const Scratchpad<T>& sp) {
    return static_cast<uintptr_t>(local_mem::detail::AddressAccess::address(sp.local_mem()));
}

// L1 address the CPU should read NoC-written data through.
// Quasar DM: the CPU's L1 D$ and L2 are not coherent with NoC writes to L1, and an earlier page may still be
// cached at the same address. Read through the uncached alias (base + MEM_L1_UNCACHED_BASE) so the CPU sees
// what the NoC just wrote. WH/BH: the plain address (the CPU and NoC are coherent there).
inline uintptr_t cpu_read_addr(uintptr_t l1_addr) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    return l1_addr + MEM_L1_UNCACHED_BASE;
#else
    return l1_addr;
#endif
}

// Drop any cached copy of [l1_addr, l1_addr + num_bytes) before the NoC writes there.
// Quasar DM: firmware doesn't clear the data caches between programs, so an earlier kernel may have left a dirty
// line over this range. If it were written back after the NoC fills the range, it would overwrite the new data.
// Push the L1 D$ down to L2 (so no dirty line stays above it), then discard L2's lines for the range.
// No-op on WH/BH.
inline void discard_cached_copy(uintptr_t l1_addr, size_t num_bytes) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    flush_l1_dcache(0);
    invalidate_l2_cache_range(l1_addr, num_bytes);
#endif
}

// Make the CPU's stores to [l1_addr, l1_addr + num_bytes) visible to the NoC.
// Quasar DM: CPU stores land in the write-back L1 D$ / L2 first, and the NoC reads L1 directly, so flush them.
// No-op on WH/BH.
inline void flush_for_noc(uintptr_t l1_addr, size_t num_bytes) {
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    flush_l2_cache_range(l1_addr, num_bytes);
#endif
}

void kernel_main() {
    uint32_t aligned_output_bytes = get_arg(args::aligned_output_bytes);

    const auto out0 = TensorAccessor(tensor::out_num_indices);
    const auto out1 = TensorAccessor(tensor::out_indices);

    Noc noc;
    Scratchpad<uint8_t> input_sp(scratch::input);
    Scratchpad<volatile uint32_t> count_sp(scratch::count);
    Scratchpad<uint32_t> indices_sp(scratch::indices);

    // Indices are staged here, then written out to the output tensor in one NoC write at the end.
    const uintptr_t indices_l1_addr = scratchpad_addr(indices_sp);
    volatile tt_l1_ptr uint32_t* indices_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(indices_l1_addr);
    // The NoC fills the input scratchpad and the CPU reads it through the uncached alias (see cpu_read_addr), so
    // this kernel never caches it. Drop any copy an earlier kernel left cached before the first NoC read.
    discard_cached_copy(scratchpad_addr(input_sp), input_sp.size_in_bytes());
    const uintptr_t input_read_addr = cpu_read_addr(scratchpad_addr(input_sp));

    uint32_t num_non_zero = 0;

#ifndef INPUT_IS_TILE
    // ── ROW_MAJOR path ────────────────────────────────────────────────────────
    // Pages are rows (or batches of the last dimension). TensorAccessor handles
    // any underlying buffer layout (interleaved or sharded) transparently.
    uint32_t total_rows = get_arg(args::total_rows);
    // Elements per page: the shard width for WIDTH/BLOCK_SHARDED, the full row width
    // otherwise. Not the tensor's last dim — for [1,1,8,16] with shard [2,8] it is 8.
    // padded_shape==logical_shape is enforced by validate_on_program_cache_miss, so this
    // is safe to use as the page loop bound, the page-byte count and the column stride.
    uint32_t elements_per_page = get_arg(args::elements_per_page);
    uint32_t aligned_page_size = get_arg(args::aligned_page_size);
    uint32_t shards_per_row = get_arg(args::shards_per_row);
    uint32_t logical_N = get_arg(args::logical_N);
    uint32_t logical_H = get_arg(args::logical_H);

    // TensorAccessor computes a page's NOC address as: bank_base + bank_page_id * page_size_bytes.
    // Buffers are addressed with allocator-aligned page spacing, even when only the
    // first elements_per_page * NUM_BYTES bytes of a row-major shard page are valid payload.
    const auto s0 = TensorAccessor(tensor::input);
    constexpr bool input_is_sharded = !decltype(s0)::DSpec::is_interleaved;
    const uint32_t input_page_bytes = elements_per_page * NUM_BYTES;

    // Iterate in logical row-major order so that (b,n,h,c) index tuples are emitted in
    // strictly increasing order, matching torch.nonzero() output. Row r decomposes as:
    //   h = r % logical_H, n = (r / logical_H) % logical_N, b = r / (logical_H * logical_N)
    // For WIDTH/BLOCK_SHARDED (shards_per_row>1), each logical row r is split across
    // that many column shards, which are consecutive logical page ids. TensorAccessor
    // maps those to the correct physical shard bank and offset.
    for (uint32_t r = 0; r < total_rows; ++r) {
        const uint32_t h = r % logical_H;
        const uint32_t n = (r / logical_H) % logical_N;
        const uint32_t b = r / (logical_H * logical_N);

        for (uint32_t shard_col = 0; shard_col < shards_per_row; ++shard_col) {
            const uint32_t page_id = r * shards_per_row + shard_col;

            uint32_t input_l1_offset = 0;
            if constexpr (input_is_sharded) {
                const uint64_t input_noc_addr = s0.get_noc_addr(page_id);
                input_l1_offset = input_noc_addr & 15;
                noc.async_read(s0, input_sp, input_page_bytes, {.page_id = page_id}, {.offset_bytes = input_l1_offset});
            } else {
                noc.async_read(s0, input_sp, aligned_page_size, {.page_id = page_id}, {.offset_bytes = 0});
            }
            noc.async_read_barrier();

            const uintptr_t input_l1_addr = input_read_addr + input_l1_offset;
// nonzero_mask strips the IEEE sign bit for float dtypes so that -0.0
// (sign bit set, all others clear) compares equal to zero.  For integer
// dtypes IS_FLOAT is not defined and the mask is all-ones (no-op).
#if NUM_BYTES == 4
            volatile tt_l1_ptr uint32_t* input_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_l1_addr);
#ifdef IS_FLOAT
            constexpr uint32_t nonzero_mask = 0x7FFFFFFFu;
#else
            constexpr uint32_t nonzero_mask = 0xFFFFFFFFu;
#endif
#elif NUM_BYTES == 2
            volatile tt_l1_ptr uint16_t* input_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(input_l1_addr);
#ifdef IS_FLOAT
            constexpr uint16_t nonzero_mask = 0x7FFFu;
#else
            constexpr uint16_t nonzero_mask = 0xFFFFu;
#endif
#elif NUM_BYTES == 1
            volatile tt_l1_ptr uint8_t* input_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(input_l1_addr);
#ifdef IS_FLOAT
            constexpr uint8_t nonzero_mask = 0x7Fu;
#else
            constexpr uint8_t nonzero_mask = 0xFFu;
#endif
#endif
            for (uint32_t i = 0; i < elements_per_page; ++i) {
                if ((input_ptr[i] & nonzero_mask) != 0u) {
                    indices_ptr[num_non_zero * 4 + 0] = b;
                    indices_ptr[num_non_zero * 4 + 1] = n;
                    indices_ptr[num_non_zero * 4 + 2] = h;
                    indices_ptr[num_non_zero * 4 + 3] = shard_col * elements_per_page + i;
                    ++num_non_zero;
                }
            }
        }
    }

#else  // INPUT_IS_TILE
    // ── TILE path ─────────────────────────────────────────────────────────────
    // Pages are 32×32 tiles. Elements within each tile are stored in face layout
    // (4 faces of 16×16, ordered: top-left, top-right, bottom-left, bottom-right).
    // We map each memory offset m → logical (tile_row, tile_col) and skip padding.
    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t TILE_W = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t FACE_SIZE = FACE_H * FACE_W;  // 256 elements per face

    uint32_t B = get_arg(args::B);
    uint32_t N = get_arg(args::N);
    uint32_t logical_H = get_arg(args::logical_H);
    uint32_t logical_C = get_arg(args::logical_C);
    uint32_t num_tile_rows = get_arg(args::num_tile_rows);
    uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    uint32_t tile_page_size = get_arg(args::tile_page_size);

    const auto s0 = TensorAccessor(tensor::input);

    const uint32_t tiles_per_slice = num_tile_rows * num_tile_cols;

    // Iterate in logical row-major order: for each tile row th, iterate each logical row within
    // it first, and for each logical row visit all tile columns tc.  This ensures (b,n,h,c) tuples
    // are emitted in strictly increasing order, matching torch.nonzero() output.  The trade-off is
    // that each tile is loaded once per logical row it contributes (up to TILE_H re-reads per tile).
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t th = 0; th < num_tile_rows; ++th) {
                const uint32_t abs_row_start = th * TILE_H;
                const uint32_t abs_row_end = (abs_row_start + TILE_H < logical_H) ? abs_row_start + TILE_H : logical_H;

                for (uint32_t tile_row = 0; tile_row < TILE_H; ++tile_row) {
                    const uint32_t abs_row = abs_row_start + tile_row;
                    if (abs_row >= abs_row_end) {
                        break;  // remaining rows in this tile are H-padding
                    }

                    for (uint32_t tc = 0; tc < num_tile_cols; ++tc) {
                        // Determine the valid col range within this tile column.
                        const uint32_t abs_col_start = tc * TILE_W;
                        const uint32_t abs_col_end =
                            (abs_col_start + TILE_W < logical_C) ? abs_col_start + TILE_W : logical_C;

                        const uint32_t tile_page_id =
                            b * (N * tiles_per_slice) + n * tiles_per_slice + th * num_tile_cols + tc;

                        noc.async_read(s0, input_sp, tile_page_size, {.page_id = tile_page_id}, {.offset_bytes = 0});
                        noc.async_read_barrier();

                        const uintptr_t tile_l1_addr = input_read_addr;
#if NUM_BYTES == 4
                        volatile tt_l1_ptr uint32_t* tile_ptr =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1_addr);
#ifdef IS_FLOAT
                        constexpr uint32_t nonzero_mask = 0x7FFFFFFFu;
#else
                        constexpr uint32_t nonzero_mask = 0xFFFFFFFFu;
#endif
#elif NUM_BYTES == 2
                        volatile tt_l1_ptr uint16_t* tile_ptr =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_l1_addr);
#ifdef IS_FLOAT
                        constexpr uint16_t nonzero_mask = 0x7FFFu;
#else
                        constexpr uint16_t nonzero_mask = 0xFFFFu;
#endif
#elif NUM_BYTES == 1
                        volatile tt_l1_ptr uint8_t* tile_ptr =
                            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile_l1_addr);
#ifdef IS_FLOAT
                        constexpr uint8_t nonzero_mask = 0x7Fu;
#else
                        constexpr uint8_t nonzero_mask = 0xFFu;
#endif
#endif
                        // Map logical (tile_row, tile_col) → face-layout offset.
                        // face 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right.
                        for (uint32_t tile_col = 0; tile_col < TILE_W; ++tile_col) {
                            const uint32_t abs_col = abs_col_start + tile_col;
                            if (abs_col >= abs_col_end) {
                                break;  // remaining cols in this tile column are W-padding
                            }

                            // face_idx: bit 1 = row-half (0=top, 1=bottom), bit 0 = col-half (0=left, 1=right)
                            const uint32_t face_idx = ((tile_row >> 4) << 1) | (tile_col >> 4);
                            const uint32_t face_row = tile_row & (FACE_H - 1);
                            const uint32_t face_col = tile_col & (FACE_W - 1);
                            const uint32_t m = face_idx * FACE_SIZE + face_row * FACE_W + face_col;

                            if ((tile_ptr[m] & nonzero_mask) != 0u) {
                                indices_ptr[num_non_zero * 4 + 0] = b;
                                indices_ptr[num_non_zero * 4 + 1] = n;
                                indices_ptr[num_non_zero * 4 + 2] = abs_row;
                                indices_ptr[num_non_zero * 4 + 3] = abs_col;
                                ++num_non_zero;
                            }
                        }
                    }
                }
            }
        }
    }
#endif  // INPUT_IS_TILE

    // ── Write count ───────────────────────────────────────────────────────────
    count_sp[0] = num_non_zero;
    flush_for_noc(scratchpad_addr(count_sp), sizeof(uint32_t));
    noc.async_write(count_sp, out0, 32, {.offset_bytes = 0}, {.page_id = 0});

    // ── Write indices ─────────────────────────────────────────────────────────
    // Only the first num_non_zero tuples were written; the rest of the page is left as is.
    flush_for_noc(indices_l1_addr, num_non_zero * 4 * sizeof(uint32_t));
    noc.async_write(indices_sp, out1, aligned_output_bytes, {.offset_bytes = 0}, {.page_id = 0});
    noc.async_write_barrier();
}
