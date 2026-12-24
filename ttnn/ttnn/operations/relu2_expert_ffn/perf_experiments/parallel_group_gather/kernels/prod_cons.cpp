// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Stand-in for the op's compute kernel (NCRISC): produces my cb_a_local slice for each chunk and consumes the
// gathered chunk one chunk behind (so the 2-slot cb_a_gathered ring is exercised), checking the bytes.
//   word w of slice from member (g, r) at chunk n = ((g*S + r) << 24) | ((n & 0xfff) << 12) | w
//   full_check = 1: every word written + checked; 0: only words {0, mid, last} stamped + checked (timing run).
// Writes [errors, checked_words, first_bad_r, first_bad_n, first_bad_w, first_bad_val, ...] to out page g*S+s.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t S = get_named_compile_time_arg_val("group_size");
constexpr uint32_t A_LOCAL_TILES = get_named_compile_time_arg_val("slice_tiles");
constexpr uint32_t N_CHUNKS = get_named_compile_time_arg_val("n_chunks");
constexpr uint32_t FULL = get_named_compile_time_arg_val("full_check");
constexpr uint32_t cb_a_local_id = get_named_compile_time_arg_val("cb_a_local");
constexpr uint32_t cb_a_gathered_id = get_named_compile_time_arg_val("cb_a_gathered");
constexpr uint32_t cb_scratch_id = get_named_compile_time_arg_val("cb_scratch");
constexpr auto out_args = TensorAccessorArgs<0>();

FORCE_INLINE uint32_t val(uint32_t gs, uint32_t n, uint32_t w) { return (gs << 24) | ((n & 0xfff) << 12) | w; }

void kernel_main() {
    const uint32_t g = get_arg_val<uint32_t>(0);
    const uint32_t s = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    CircularBuffer cb_a_local(cb_a_local_id);
    CircularBuffer cb_a_gathered(cb_a_gathered_id);
    CircularBuffer cb_scratch(cb_scratch_id);
    const uint32_t words = A_LOCAL_TILES * get_tile_size(cb_a_local_id) / 4;
    const uint32_t me = g * S + s;
    uint32_t errors = 0, checked = 0, bad_r = 0, bad_n = 0, bad_w = 0, bad_v = 0;

    auto produce = [&](uint32_t n) {
        cb_a_local.reserve_back(A_LOCAL_TILES);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_a_local.get_write_ptr());
        if constexpr (FULL) {
            for (uint32_t w = 0; w < words; ++w) {
                p[w] = val(me, n, w);
            }
        } else {
            p[0] = val(me, n, 0);
            p[words / 2] = val(me, n, words / 2);
            p[words - 1] = val(me, n, words - 1);
        }
        cb_a_local.push_back(A_LOCAL_TILES);
    };
    auto check = [&](volatile tt_l1_ptr uint32_t* q, uint32_t r, uint32_t n, uint32_t w) {
        const uint32_t v = q[r * words + w];
        ++checked;
        if (v != val(g * S + r, n, w)) {
            if (errors == 0) {
                bad_r = r;
                bad_n = n;
                bad_w = w;
                bad_v = v;
            }
            ++errors;
        }
    };
    auto consume = [&](uint32_t n) {
        cb_a_gathered.wait_front(S * A_LOCAL_TILES);
        volatile tt_l1_ptr uint32_t* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_a_gathered.get_read_ptr());
        for (uint32_t r = 0; r < S; ++r) {
            if constexpr (FULL) {
                for (uint32_t w = 0; w < words; ++w) {
                    check(q, r, n, w);
                }
            } else {
                check(q, r, n, 0);
                check(q, r, n, words / 2);
                check(q, r, n, words - 1);
            }
        }
        cb_a_gathered.pop_front(S * A_LOCAL_TILES);
    };

    for (uint32_t n = 0; n < N_CHUNKS; ++n) {
        produce(n);
        if (n >= 1) {
            consume(n - 1);
        }
    }
    consume(N_CHUNKS - 1);

    cb_scratch.reserve_back(1);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scratch.get_write_ptr());
    o[0] = errors;
    o[1] = checked;
    o[2] = bad_r;
    o[3] = bad_n;
    o[4] = bad_w;
    o[5] = bad_v;
    o[6] = me;
    for (uint32_t i = 7; i < 16; ++i) {
        o[i] = 0;
    }
    const auto out_acc = TensorAccessor(out_args, out_addr, 64);
    noc_async_write(cb_scratch.get_write_ptr(), out_acc.get_noc_addr(me), 64);
    noc_async_write_barrier();
}
