// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// row_linear: a core's one or two weight columns are one run of tiles per K row of its bank's shard. The reader streams
// the low half of K, the writer the high half, each into its own buffer, handed on in blocks of K_BLOCK rows.
// Both kernels' first compile-time args: 0 K tiles, 1 bytes of a K row in the bank, 2 tile bytes, 3 buffer tiles per K
// row. Their first runtime args: 0 the run's address in the bank, 1 the bank, 2 the run's tiles.
#pragma once
#include <cstdint>

constexpr uint32_t CB_X = 0, CB_LOW = 1, CB_HIGH = 2, CB_OUT = 3;
constexpr uint32_t K_BLOCK = 8, HALF_BYTES = 1024;
// Activation tiles a core has in flight. Every core reads all of them from the same L1 banks: with the whole row in
// flight the replies block each other in the NoC (66 cores, 80 tiles: 22 us, eight at a time 5 us).
constexpr uint32_t ACTIVATION_BATCH = 8;

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"

struct WeightHalf {
    static constexpr uint32_t rows = get_compile_time_arg_val(0) / 2, row_bytes = get_compile_time_arg_val(1);
    static constexpr uint32_t tile_bytes = get_compile_time_arg_val(2), width = get_compile_time_arg_val(3);
    static_assert(rows % K_BLOCK == 0, "each half of K is whole blocks");
    uint32_t cb, first;

    FORCE_INLINE void issue() const {
        const uint32_t address = get_arg_val<uint32_t>(0) + first * row_bytes, bank = get_arg_val<uint32_t>(1);
        const uint32_t bytes = get_arg_val<uint32_t>(2) * tile_bytes;
        cb_reserve_back(cb, rows * width);
        const uint32_t to = get_write_ptr(cb);
        for (uint32_t k = 0; k < rows; ++k) {
            if (k % K_BLOCK == 0) {
                noc_async_read_set_trid(1 + k / K_BLOCK);
            }
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, address + k * row_bytes), to + k * width * tile_bytes, bytes);
        }
        noc_async_read_set_trid(0);
    }
    FORCE_INLINE void land() const {
        for (uint32_t b = 0; b < rows / K_BLOCK; ++b) {
            noc_async_read_barrier_with_trid(1 + b);
            cb_push_back(cb, K_BLOCK * width);
        }
    }
};
#endif
