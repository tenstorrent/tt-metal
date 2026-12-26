// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weight worker NCRISC of gdn_core, two phases on one core: raise the exchange core's `ready`, stream this core's
// in-proj weight columns from program start (phase A), then, on the cores that also own out-proj columns (has_b), wait
// for PROJ_READY and stream the whole out-proj slice into its own CB (phase B; it lands during the units phase).  A
// bank shard is [k x bank_tiles] tiles, row major; a phase pushes chunk by chunk, kb K tiles at a time (kb x nc tiles).
// Compile-time args: 0 ready sem, 1 stamp cb, 2 has_b, 3 proj_ready sem; phase A 4-10: cb, k_tiles, kb, chunks, nc,
//   bank_tiles, tile bytes; phase B 11-17: the same.
// Runtime args: 0-1 exchange core NoC (x, y); phase A 2-4: weight addr, bank, col0; phase B 5-7: the same.
// GR phase (named gr_role 1 down / 2 gate, 0 none; ttnn/fused/gr_head): before phase A, this core's GR weight pages
// (outer x inner pages: first + o x outer_stride + i x inner_stride, gr_batch at a time, through the TensorAccessor at
// compile-time arg 18) into gr_cb; runtime 8 GR weight addr, 9 first page.  They come first because the compute runs
// the GR phase before phase A: behind phase A's weights in this one reader they could never arrive.

#include "../../halfprog/kernels/halfprog.h"

template <uint32_t first>
FORCE_INLINE void stream(uint32_t arg0) {
    constexpr uint32_t cb = get_compile_time_arg_val(first);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(first + 1);
    constexpr uint32_t kb = get_compile_time_arg_val(first + 2);
    constexpr uint32_t chunks = get_compile_time_arg_val(first + 3);
    constexpr uint32_t nc = get_compile_time_arg_val(first + 4);
    constexpr uint32_t bank_tiles = get_compile_time_arg_val(first + 5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(first + 6);
    const uint32_t w_addr = get_arg_val<uint32_t>(arg0);
    const uint32_t bank = get_arg_val<uint32_t>(arg0 + 1);
    const uint32_t col0 = get_arg_val<uint32_t>(arg0 + 2);
    for (uint32_t c = 0; c < chunks; ++c) {
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            cb_reserve_back(cb, kb * nc);
            const uint32_t l1 = get_write_ptr(cb);
            for (uint32_t kk = 0; kk < kb; ++kk) {
                const uint32_t offset = ((k + kk) * bank_tiles + col0 + c * nc) * tile_bytes;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, w_addr + offset), l1 + kk * nc * tile_bytes, nc * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb, kb * nc);
        }
    }
}

template <uint32_t role, typename Args>
FORCE_INLINE void stream_gr(const Args& args) {
    constexpr uint32_t cb = get_named_compile_time_arg_val("gr_cb");
    constexpr uint32_t outer = get_named_compile_time_arg_val("gr_outer");
    constexpr uint32_t inner = get_named_compile_time_arg_val("gr_inner");
    constexpr uint32_t inner_stride = get_named_compile_time_arg_val("gr_inner_stride");
    constexpr uint32_t outer_stride = get_named_compile_time_arg_val("gr_outer_stride");
    constexpr uint32_t batch = get_named_compile_time_arg_val("gr_batch");
    static_assert((outer * inner) % batch == 0, "the GR weight pages stream in whole batches");
    const auto weight = TensorAccessor(args, get_arg_val<uint32_t>(8));
    const uint32_t first = get_arg_val<uint32_t>(9);
    const uint32_t tile_bytes = get_tile_size(cb);
    uint32_t pending = 0;
    for (uint32_t o = 0; o < outer; ++o) {
        for (uint32_t i = 0; i < inner; ++i) {
            if (pending == 0) {
                cb_reserve_back(cb, batch);
            }
            noc_async_read(
                weight.get_noc_addr(first + o * outer_stride + i * inner_stride),
                get_write_ptr(cb) + pending * tile_bytes,
                tile_bytes);
            if (++pending == batch) {
                noc_async_read_barrier();
                cb_push_back(cb, batch);
                pending = 0;
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t gr_role = get_named_compile_time_arg_val("gr_role");
    constexpr auto gr_args = TensorAccessorArgs<18>();
    constexpr uint32_t ready_sem = get_compile_time_arg_val(0);
    constexpr uint32_t stamp_cb = get_compile_time_arg_val(1);
    constexpr uint32_t has_b = get_compile_time_arg_val(2);
    constexpr uint32_t proj_ready_sem = get_compile_time_arg_val(3);
    const uint32_t t_start = get_timestamp_32b();
    halfprog::Ready::arrive(ready_sem, get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
    if constexpr (gr_role != 0) {
        stream_gr<gr_role>(gr_args);
    }
    stream<4>(2);
    const uint32_t t_a = get_timestamp_32b();
    uint32_t t_b = t_a;
    if constexpr (has_b) {
        halfprog::Flag(proj_ready_sem).wait(1);
        stream<11>(5);
        t_b = get_timestamp_32b();
    }
    volatile tt_l1_ptr uint32_t* marks = halfprog::word(get_write_ptr(stamp_cb) + 64);
    marks[0] = t_start;
    marks[1] = t_a;
    marks[2] = t_b;
    noc_async_atomic_barrier();
}
