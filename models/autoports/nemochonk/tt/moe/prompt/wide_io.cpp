// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "events.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "../topk.hpp"

namespace {
constexpr uint32_t rows = get_compile_time_arg_val(0);
constexpr uint32_t helpers = get_compile_time_arg_val(1);
constexpr uint32_t links = get_compile_time_arg_val(2);
constexpr uint32_t packets = get_compile_time_arg_val(3);
constexpr auto a = TensorAccessorArgs<4>();
constexpr uint32_t senders = 18, plan = senders + links, gated = plan + 1, shared = gated + 40;
uint64_t peer(uint32_t index, uint32_t ptr) {
    uint32_t xy = get_arg_val<uint32_t>(index);
    return get_noc_addr(xy >> 16, xy & 65535, ptr);
}
void notify(uint32_t base, uint32_t n, uint32_t sem, uint32_t amount = 1) {
    for (uint32_t j = 0; j < n; ++j) {
        noc_semaphore_inc(peer(base + j, get_semaphore(sem)), amount);
    }
    noc_async_atomic_barrier();
}
void wait(uint32_t sem, uint32_t n) {
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), n);
}
}  // namespace

void kernel_main() {
    events::stamp(0);
    uint32_t first = get_arg_val<uint32_t>(0);
    notify(senders, links, 5);
    cb_reserve_back(6, 1);
    auto scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t j = 0; j < 512; ++j) {
        scale[j] = j % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    auto read_res = [&](uint32_t base, uint32_t row) {
        const auto src = TensorAccessor(a, base, 6144);
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(src.get_noc_addr(row * 3 + j), get_write_ptr(3) + j * 6144, 6144);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
    };
    for (uint32_t pass = 0; pass < 2; ++pass) {
        auto gamma = TensorAccessor(a, get_arg_val<uint32_t>(5 + pass), 6144);
        cb_reserve_back(5, 3);
        noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
        noc_async_read_barrier();
        cb_push_back(5, 3);
        auto x = TensorAccessor(a, get_arg_val<uint32_t>(3 + pass), 6144);
        for (uint32_t row = first; row < rows; row += helpers) {
            read_res(get_arg_val<uint32_t>(1 + pass), row);
            cb_wait_front(10, 3);
            noc_async_write(get_read_ptr(10), x.get_noc_addr(row), 6144);
            noc_async_write_barrier();
            cb_pop_front(10, 3);
#ifdef NEMO_SHORTCUT_PANELS
            // The final producer for a partial panel need not have index
            // helpers-1. Notify once per helper whose stripe is nonempty.
            if (pass == 0 && (row % 128 + helpers >= 128 || row + helpers >= rows)) {
                uint32_t panel = row / 128;
#ifdef NEMO_L1_PROJECTION
                notify(shared + 32, 16, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
#else
                notify(gated, 40, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
#endif
            }
#endif
        }
        events::stamp(1 + pass);
        if (pass == 0) {
#ifndef NEMO_SHORTCUT_PANELS
            notify(gated, 40, 0);
#endif
        } else {
            notify(shared, 32, 0);
        }
    }
#ifndef NEMO_PARALLEL_ROUTE
    auto bias = TensorAccessor(a, get_arg_val<uint32_t>(7), 2048);
    auto scores = TensorAccessor(a, get_arg_val<uint32_t>(8), 2048);
#endif
    auto selected = TensorAccessor(a, get_arg_val<uint32_t>(9), 128);
    auto products = TensorAccessor(a, get_arg_val<uint32_t>(10), 2048);
    auto partial = TensorAccessor(a, get_arg_val<uint32_t>(11), 8192);
    auto normed = TensorAccessor(a, get_arg_val<uint32_t>(12), 2048);
    auto routed = TensorAccessor(a, get_arg_val<uint32_t>(13), 6144);
    auto update = TensorAccessor(a, get_arg_val<uint32_t>(14), 6144);
    auto out = TensorAccessor(a, get_arg_val<uint32_t>(15), 6144);
    const uint32_t scratch = get_write_ptr(21);
#ifndef NEMO_PARALLEL_ROUTE
    noc_async_read(bias.get_noc_addr(0), scratch, 2048);
#endif
    cb_reserve_back(16, 1);
    noc_async_read(peer(17, get_arg_val<uint32_t>(16)), get_write_ptr(16), 2048);
    noc_async_read_barrier();
    cb_push_back(16, 1);
#ifndef NEMO_PARALLEL_ROUTE
    auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 4096);
    for (uint32_t j = 0; j < 32; ++j) {
        record[j] = 0;
    }
    wait(4, 40);
    events::stamp(3);
    for (uint32_t row = first; row < rows; row += helpers) {
        noc_async_read(scores.get_noc_addr(row), scratch + 2048, 2048);
        noc_async_read_barrier();
        select_experts(scratch);
        noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
        noc_async_write_barrier();
    }
    events::stamp(4);
    notify(plan, 1, 4);
#endif
    // Expert scatter writes the first 768 values in each 1024-value page.
    // Install zero tails once; each row reuses this same ten-page CB.
    for (uint32_t e = 0; e < 10; ++e) {
        auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18) + 2048 * e + 1536);
        for (uint32_t j = 0; j < 128; ++j) {
            p[j] = 0;
        }
    }
#ifndef NEMO_STREAM_TAIL
    wait(6, 24);
#endif
#ifdef NEMO_PARALLEL_ROUTE
    constexpr uint32_t last = 3;
#else
    constexpr uint32_t last = 5;
#endif
    events::stamp(last);
    auto sum_row = [&](uint32_t row) {
        cb_reserve_back(18, 10);
        noc_async_read(selected.get_noc_addr(row), scratch, 128);
        for (uint32_t e = 0; e < 10; ++e) {
            noc_async_read(products.get_noc_addr(10 * row + e), get_write_ptr(18) + 2048 * e, 1536);
        }
        noc_async_read_barrier();
        cb_push_back(18, 10);
        invalidate_l1_cache();
        auto weights = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64);
        for (uint32_t e = 0; e < 10; ++e) {
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, weights[e]);
        }
        cb_wait_front(19, 1);
        noc_async_write(get_read_ptr(19), partial.get_noc_addr(row) + 6144, 2048);
        noc_async_write_barrier();
        cb_pop_front(19, 1);
    };
#ifndef NEMO_STREAM_TAIL
    for (uint32_t row = first; row < rows; row += helpers) {
        sum_row(row);
    }
    events::stamp(last + 1);
    notify(senders, links, 6);
#endif
    constexpr uint32_t panel = NEMO_MOE_WINDOW;
    for (uint32_t base = 0; base < rows; base += panel) {
        const uint32_t end = base + panel < rows ? base + panel : rows;
        const uint32_t completed = (end + helpers - 1 - first) / helpers;
        const uint32_t window = completed - base / helpers;
#ifdef NEMO_STREAM_TAIL
        static_assert(panel == 128 && helpers == 16);
        uint32_t p = base / panel;
        uint32_t shift = 8 * (3 - p % 4);
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
        noc_semaphore_wait_min(flag, 24 * (0x01010101u & (~0u << shift)));
        for (uint32_t row = base + first; row < end; row += helpers) {
            sum_row(row);
        }
        notify(senders, links, 8 + p / 4, 1u << shift);
        if (!base) {
            events::stamp(last + 1);
        }
#endif
        // A later window can arrive first. Count one complete group of
        // packets per slot, including the empty lanes of a partial tail.
        const uint32_t generation = base / 256;
        const uint32_t slot = base % 256 / panel;
        wait(slot, (generation * (panel / 16) + window) * (1 + 3 * packets));
        if (base == 0) {
            events::stamp(last + 2);
        }
        if (window) {
            cb_reserve_back(4, window * 16);
            cb_push_back(4, window * 16);
        }
        for (uint32_t row = base + first; row < end; row += helpers) {
            cb_wait_front(15, 1);
            noc_async_write(get_read_ptr(15), normed.get_noc_addr(row), 2048);
            noc_async_write_barrier();
            cb_pop_front(15, 1);
        }
        notify(shared, 32, 6);
        if (base == 0) {
            events::stamp(last + 3);
        }
        wait(7, 32 * (1 + base / panel));
        for (uint32_t row = base + first; row < end; row += helpers) {
            cb_reserve_back(14, 3);
            noc_async_read(routed.get_noc_addr(row), get_write_ptr(14), 6144);
            read_res(get_arg_val<uint32_t>(2), row);
            cb_push_back(14, 3);
            cb_wait_front(12, 9);
            noc_async_write(get_write_ptr(13), update.get_noc_addr(row), 6144);
            for (uint32_t j = 0; j < 3; ++j) {
                noc_async_write(get_read_ptr(12) + 6144 * j, out.get_noc_addr(row * 3 + j), 6144);
            }
            noc_async_write_barrier();
            cb_pop_front(12, 9);
        }
        if (base + 256 < rows) {
            notify(senders, links, 5);
        }
    }
    events::stamp(last + 4);
    if (first == 0) {
        events::flush(0);
    }
}
