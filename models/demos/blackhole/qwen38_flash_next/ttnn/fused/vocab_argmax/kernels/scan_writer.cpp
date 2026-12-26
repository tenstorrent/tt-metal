// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// vocab_argmax scan core, writer: each row's maximum over the core's tiles and the lowest id that holds it, to the
// row's core; core r < rows then picks row r's entry among the scan cores (in id order, so the first maximum is the
// lowest id) and writes its page. No core writes into a row core before that core has started the program
// (kernels/started.h). Compile-time args: 0 rows, 1 scan cores, then TensorAccessorArgs output. Runtime args: 0 core, 1
// first tile, 2 tiles. Common runtime args: 0 output address, 1-2 the started counts, 3.. the scan cores' NoC (x, y).
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "../../kernels/settle.h"

constexpr uint32_t rows = get_compile_time_arg_val(0), cores = get_compile_time_arg_val(1);
constexpr uint32_t cb_tiles = 0, cb_max = 1, cb_land = 2, cb_page = 3, sem_pairs = 0;
constexpr uint32_t half_words = 512, face_words = 256, face_columns = 16, columns = 32, pair_bytes = 16,
                   entry_words = 16;

// bf16 bits in the order of their values (a negative zero just below zero).
FORCE_INLINE uint32_t rank_of(uint32_t bits) { return bits & 0x8000 ? 0xFFFF - bits : bits | 0x8000; }
constexpr uint32_t offset(uint32_t row, uint32_t column) {
    return column < face_columns ? row * face_columns + column : face_words + (row - 1) * face_columns + column;
}

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    const auto xy = [](uint32_t c, uint32_t addr) {
        return get_noc_addr(get_common_arg_val<uint32_t>(3 + 2 * c), get_common_arg_val<uint32_t>(4 + 2 * c), addr);
    };
    const uint32_t started = get_common_arg_val<uint32_t>(1);
    if (core < rows) {
        for (uint32_t c = 0; c < cores; ++c) {
            noc_semaphore_inc(xy(c, started), 1);
        }
    }
    const uint32_t tiles = get_read_ptr(cb_tiles);  // the buffer's base: the reader fills it once
    cb_wait_front(cb_max, 1);
    invalidate_l1_cache();
    const uint16_t* maxima = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_max));
    const uint16_t* logits = reinterpret_cast<const uint16_t*>(tiles);
    const uint32_t stage = get_write_ptr(cb_page);
    volatile tt_l1_ptr uint32_t* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_land));
    const fused_started::Started all{started, get_common_arg_val<uint32_t>(2)};
    all.begin_and_wait(rows);
    const uint32_t land = get_write_ptr(cb_land) + core * pair_bytes;
    volatile tt_l1_ptr uint32_t* pair = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t best = 0;
        for (uint32_t c = 0; c < columns; ++c) {
            const uint32_t rank = rank_of(maxima[offset(r, c)]);
            best = rank > best ? rank : best;
        }
        // only the columns whose maximum it is can hold it: the first tile over them, then the lowest column
        uint32_t tile = count, column = 0;
        for (uint32_t c = 0; c < columns; ++c) {
            if (rank_of(maxima[offset(r, c)]) != best) {
                continue;
            }
            const uint16_t* at = logits + offset(r, c);
            for (uint32_t t = 0; t < tile; ++t, at += half_words) {
                if (rank_of(*at) == best) {
                    tile = t;
                    column = c;
                }
            }
        }
        noc_async_writes_flushed();
        const uint32_t bits = best & 0x8000 ? best ^ 0x8000 : 0xFFFF - best;
        pair[0] = bits << 16;
        pair[1] = (first + tile) * columns + column;
        settle(stage + 4);
        noc_async_write(stage, xy(r, land), 8);
        noc_semaphore_inc(xy(r, get_semaphore(sem_pairs)), 1);
    }
    noc_async_write_barrier();
    if (core < rows) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_pairs)), cores);
        invalidate_l1_cache();
        const uint32_t* landed = const_cast<const uint32_t*>(pairs);
        uint32_t best = 0, from = 0;
        for (uint32_t c = 0; c < cores; ++c) {
            const uint32_t rank = rank_of(landed[c * pair_bytes / 4] >> 16);
            if (rank > best) {
                best = rank;
                from = c;
            }
        }
        for (uint32_t w = 2; w < entry_words; ++w) {
            pair[w] = 0;
        }
        pair[0] = landed[from * pair_bytes / 4];
        pair[1] = landed[from * pair_bytes / 4 + 1];
        constexpr auto out_args = TensorAccessorArgs<2>();
        settle(stage + 4);
        const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
        noc_async_write(stage, out.get_noc_addr(core), entry_words * 4);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
