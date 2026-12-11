// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Generic tile streamer for the LLK 2.0 regen compare harness (tools/llk2_regen/compare/cmp_program.py).
// Reads up to 4 interleaved DRAM tensors into CBs c_0..c_3, one tile window per input.
//
// Compile-time args: [n_in, then TensorAccessorArgs of inputs 0..3 chained (the host repeats input 0's for unused
//                    slots)].
// Runtime args:      [steps, then 9 words per input: addr, start, nrows, ncols, row_stride, nbatch, batch_stride,
//                    col_major, per_step].
// Window i yields, for b < nbatch, the tiles start + b*batch_stride + r*row_stride + c over r < nrows, c < ncols,
// c fastest (row major) or r fastest (col_major = 1).
// An input with per_step = 0 is preloaded whole before the first step (its CB holds the whole window); the others
// get per_step tiles per step, inputs in index order, for `steps` steps.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {

struct Window {
    uint32_t start, nrows, ncols, row_stride, nbatch, batch_stride, col_major, per_step;
    uint32_t b = 0, r = 0, c = 0;

    uint32_t total() const { return nrows * ncols * nbatch; }

    uint32_t next() {
        uint32_t id = start + b * batch_stride + r * row_stride + c;
        if (col_major) {
            if (++r == nrows) {
                r = 0;
                if (++c == ncols) {
                    c = 0;
                    ++b;
                }
            }
        } else {
            if (++c == ncols) {
                c = 0;
                if (++r == nrows) {
                    r = 0;
                    ++b;
                }
            }
        }
        return id;
    }
};

template <typename Accessor>
void push_tiles(Noc& noc, const Accessor& s, uint32_t cb, Window& w, uint32_t count, uint32_t chunk) {
    DataflowBuffer dfb(cb);
    const uint32_t page_bytes = get_local_cb_interface(cb).fifo_page_size;
    while (count > 0) {
        const uint32_t n = count < chunk ? count : chunk;
        dfb.reserve_back(n);
        for (uint32_t k = 0; k < n; ++k) {
            noc.async_read(s, dfb, page_bytes, {.page_id = w.next()}, {.offset_bytes = k * page_bytes});
        }
        noc.async_read_barrier();
        dfb.push_back(n);
        count -= n;
    }
}

uint32_t preload_chunk(uint32_t total) {
    // The CB of a preloaded input holds exactly `total` tiles: any chunk that divides it never wraps.
    for (uint32_t c : {8u, 4u, 2u}) {
        if (total % c == 0) {
            return c;
        }
    }
    return 1;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t n_in = get_compile_time_arg_val(0);
    constexpr auto a0 = TensorAccessorArgs<1>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();

    const uint32_t steps = get_arg_val<uint32_t>(0);
    uint32_t addr[4] = {0, 0, 0, 0};
    Window w[4];
    for (uint32_t i = 0; i < n_in; ++i) {
        const uint32_t base = 1 + 9 * i;
        addr[i] = get_arg_val<uint32_t>(base + 0);
        w[i].start = get_arg_val<uint32_t>(base + 1);
        w[i].nrows = get_arg_val<uint32_t>(base + 2);
        w[i].ncols = get_arg_val<uint32_t>(base + 3);
        w[i].row_stride = get_arg_val<uint32_t>(base + 4);
        w[i].nbatch = get_arg_val<uint32_t>(base + 5);
        w[i].batch_stride = get_arg_val<uint32_t>(base + 6);
        w[i].col_major = get_arg_val<uint32_t>(base + 7);
        w[i].per_step = get_arg_val<uint32_t>(base + 8);
    }

    const auto s0 = TensorAccessor(a0, addr[0]);
    const auto s1 = TensorAccessor(a1, addr[1]);
    const auto s2 = TensorAccessor(a2, addr[2]);
    const auto s3 = TensorAccessor(a3, addr[3]);
    Noc noc;

    auto push = [&](uint32_t i, uint32_t count, uint32_t chunk) {
        switch (i) {
            case 0: push_tiles(noc, s0, 0, w[0], count, chunk); break;
            case 1: push_tiles(noc, s1, 1, w[1], count, chunk); break;
            case 2: push_tiles(noc, s2, 2, w[2], count, chunk); break;
            default: push_tiles(noc, s3, 3, w[3], count, chunk); break;
        }
    };

    for (uint32_t i = 0; i < n_in; ++i) {
        if (w[i].per_step == 0) {
            push(i, w[i].total(), preload_chunk(w[i].total()));
        }
    }
    for (uint32_t step = 0; step < steps; ++step) {
        for (uint32_t i = 0; i < n_in; ++i) {
            if (w[i].per_step != 0) {
                push(i, w[i].per_step, w[i].per_step);
            }
        }
    }
}
