// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router top-k, reader. Per row tile (head h, row tile r) of the scores and biased scores ([H, T, E] fp32 TILE):
// each row's top_k experts by biased score (integer compares of order-preserving keys; ties: the lower expert), in
// descending order. Hands on the ids (global: h * E + e) to the writer, and the selected unbiased scores to the
// compute kernel as top_k fp32 tiles (choice j of row i in tile j, row i, column 0).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {

// fp32 bits -> a key whose unsigned order is the float order
FORCE_INLINE uint32_t order_key(uint32_t bits) { return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u); }

// word offset of element (row i, column c) in a 32 x 32 tile (four 16 x 16 faces, row-major)
FORCE_INLINE uint32_t tile_offset(uint32_t i, uint32_t c) {
    return ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_tiles = get_named_compile_time_arg_val("cb_tiles");
    constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
    constexpr uint32_t cb_ids = get_named_compile_time_arg_val("cb_ids");
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t ids_row_words = get_named_compile_time_arg_val("ids_row_words");

    constexpr auto scores_args = TensorAccessorArgs<0>();
    constexpr auto biased_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();

    constexpr uint32_t ET = num_experts / 32;
    constexpr uint32_t TILE_BYTES = 32 * 32 * 4;
    const auto scores_acc = TensorAccessor(scores_args, get_common_arg_val<uint32_t>(0), TILE_BYTES);
    const auto biased_acc = TensorAccessor(biased_args, get_common_arg_val<uint32_t>(1), TILE_BYTES);

    Noc noc;
    CircularBuffer cbt(cb_tiles), cbsel(cb_selected), cbids(cb_ids);
    cbt.reserve_back(2 * ET);  // this kernel's own: the unit's score tiles, then its biased score tiles
    const uint32_t scores_l1 = cbt.get_write_ptr();
    const uint32_t biased_l1 = scores_l1 + ET * TILE_BYTES;
    const uint32_t* scores = reinterpret_cast<const uint32_t*>(scores_l1);
    const uint32_t* biased = reinterpret_cast<const uint32_t*>(biased_l1);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t h = u / row_tiles;
        for (uint32_t t = 0; t < ET; ++t) {
            noc.async_read(
                scores_acc,
                CoreLocalMem<uint32_t>(scores_l1 + t * TILE_BYTES),
                TILE_BYTES,
                {.page_id = u * ET + t},
                {});
            noc.async_read(
                biased_acc,
                CoreLocalMem<uint32_t>(biased_l1 + t * TILE_BYTES),
                TILE_BYTES,
                {.page_id = u * ET + t},
                {});
        }
        noc.async_read_barrier();
        // Blackhole: this RISC's L1 cache may hold these addresses from the previous unit; the NoC does not update it.
        // (The fence also keeps the plain loads below after it.)
        asm volatile("fence" ::: "memory");

        cbsel.reserve_back(top_k);
        cbids.reserve_back(1);
        volatile tt_l1_ptr uint32_t* selected = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsel.get_write_ptr());
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbids.get_write_ptr());
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t key[top_k], id[top_k];
            uint32_t n = 0;
            for (uint32_t t = 0; t < ET; ++t) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t* row = biased + t * 1024 + tile_offset(i, half * 16);
                    for (uint32_t c = 0; c < 16; ++c) {
                        const uint32_t k = order_key(row[c]);
                        if (n == top_k && k <= key[top_k - 1]) {
                            continue;
                        }
                        uint32_t p = n < top_k ? n++ : top_k - 1;
                        while (p > 0 && key[p - 1] < k) {
                            key[p] = key[p - 1];
                            id[p] = id[p - 1];
                            --p;
                        }
                        key[p] = k;
                        id[p] = t * 32 + half * 16 + c;
                    }
                }
            }
            for (uint32_t j = 0; j < top_k; ++j) {
                ids[i * ids_row_words + j] = h * num_experts + id[j];
                selected[j * 1024 + tile_offset(i, 0)] = scores[(id[j] >> 5) * 1024 + tile_offset(i, id[j] & 31)];
            }
        }
        asm volatile("fence" ::: "memory");  // the stores reach L1 before the pages are handed on
        cbsel.push_back(top_k);
        cbids.push_back(1);
    }
}
