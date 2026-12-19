// SPDX-License-Identifier: Apache-2.0
#include "projection_io.hpp"

#ifdef NEMO_SIDE_SHORTCUT
// All shared workers are idle until the post-mixer readout completes.
// Produce the pre-mixer shortcut from the other residual in that interval.
static void shortcut() {
    using namespace projection;
#if NEMO_SPLIT_SHARED == 2 || defined(NEMO_EARLY_SHARED)
    constexpr uint32_t base = shared + 2 * shared_workers;
    constexpr uint32_t panel_rows = batch > 2048 ? 256 : 128;
#else
    constexpr uint32_t base = shared + shared_workers;
    constexpr uint32_t panel_rows = 128;
#endif
    const auto old = TensorAccessor(accessor, get_arg_val<uint32_t>(base), 6144);
    const auto gamma = TensorAccessor(accessor, get_arg_val<uint32_t>(base + 1), 6144);
    const auto out = TensorAccessor(accessor, get_arg_val<uint32_t>(base + 2), 6144);
    cb_reserve_back(5, 3);
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    cb_reserve_back(6, 1);
    auto scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t j = 0; j < 512; ++j) {
        scale[j] = j % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(5, 3);
    auto read_input = [&](uint32_t row) {
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(old.get_noc_addr(3 * row + j), get_write_ptr(3) + 6144 * j, 6144);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
    };
    const uint32_t first = get_arg_val<uint32_t>(0);
#if NEMO_EARLY_SHARED == 2
    static_assert(shared_workers == 16 && batch == 4096);
    constexpr auto stride = 24;
    const auto begin = first < 8 ? 16 : 8;
#elif defined(NEMO_EARLY_SHARED)
    constexpr auto stride = 2 * shared_workers;
    constexpr auto begin = shared_workers;
#else
    constexpr auto stride = shared_workers;
    constexpr auto begin = 0;
#endif
    for (uint32_t row = first + begin; row < batch; row += stride) {
#ifdef NEMO_STREAM_SHARED
        if (row == first) {
            read_input(row);
        }
        if (row + shared_workers < batch) {
            read_input(row + shared_workers);
        }
#else
        read_input(row);
#endif
        cb_wait_front(10, 3);
        noc_async_write(get_read_ptr(10), out.get_noc_addr(row), 6144);
        noc_async_write_barrier();
        cb_pop_front(10, 3);
        if (row % panel_rows + stride >= panel_rows || row + stride >= batch) {
            const auto panel = row / panel_rows;
#if NEMO_EARLY_SHARED == 2
            if (first >= 8) {
                // The spare workers stage normalized shared W1 panels.
                signal(shared + shared_workers, 16, 4 + panel / 4, 1u << (8 * (3 - panel % 4)));
                continue;
            }
#endif
            signal(base + 3, 16, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
        }
    }
}
#endif
void kernel_main() {
#ifdef NEMO_SIDE_SHORTCUT
    shortcut();
#ifdef NEMO_SHARED_PREFIX
    events::stamp(0);
#endif
#ifdef NEMO_STREAM_SHARED
    // Stage W1 on the spare projection workers and retire all remote
    // readers before W2 tilization reuses the same memory.
    using namespace projection;
    static_assert(batch % 512 == 0 && shared_workers == 16);
    const auto x = TensorAccessor(accessor, arg(36), 6144);
    const auto first = arg(0);
    if (!first) {
        signal(shared, 16, 3, get_write_ptr(24));
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 16);
    constexpr uint32_t step = batch > 2048 ? 256 : 128;
    auto retire = [](uint32_t p) {
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
        noc_semaphore_wait_min(flag, 0x10101010u & (~0u << (8 * (3 - p % 4))));
    };
    for (uint32_t base = shared_prefix; base < batch; base += step) {
        const uint32_t p = (base - shared_prefix) / step;
        if (base >= shared_prefix + 512) {
            retire(p - 512 / step);
        }
        for (uint32_t row = base; row < base + step; row += 32) {
            cb_reserve_back(25, 8);
            const auto dst = get_write_ptr(25);
            for (uint32_t j = 0; j < 32; ++j) {
                noc_async_read_one_packet(x.get_noc_addr(row + j) + first * 384, dst + j * 384, 384);
            }
            noc_async_read_barrier();
            cb_push_back(25, 8);
        }
        constexpr uint32_t tiles = step / 32 * 6;
        cb_wait_front(24, tiles);
        signal(shared, 16, 8 + p / 4, 1u << (8 * (3 - p % 4)));
        cb_pop_front(24, tiles);
    }
    // W1 acknowledges each panel after all of its outputs have landed.
    for (uint32_t p = (batch - shared_prefix - 512) / step; p < (batch - shared_prefix) / step; ++p) {
        retire(p);
    }
#endif
#if defined(NEMO_PROMPT_EVENTS) && !defined(NEMO_EARLY_SHARED)
    if (!get_arg_val<uint32_t>(0)) {
        events::stamp(1);
        events::flush(56);
    }
#endif
#endif
    projection::run();
}
