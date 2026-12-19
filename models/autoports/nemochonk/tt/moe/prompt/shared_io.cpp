// SPDX-License-Identifier: Apache-2.0
#include "../../terminal/prompt_residual.hpp"
#include "projection_io.hpp"

#ifdef NEMO_SIDE_SHORTCUT
// All shared workers are idle until the post-mixer readout completes.
// Produce the pre-mixer shortcut from the other residual in that interval.
static void shortcut() {
    using namespace projection;
#if NEMO_SPLIT_SHARED == 2 || defined(NEMO_EARLY_SHARED) || defined(NEMO_ASSIST_INPUT)
    constexpr uint32_t base = shared + 2 * shared_workers;
#ifdef NEMO_HALF_SHORTCUT
#ifdef NEMO_ASSIST_INPUT
    static_assert(batch == 4096 && shared_workers == 16 && (NEMO_SPLIT_SHARED == 2 || NEMO_SPLIT_SHARED == 1));
#else
    static_assert(batch == 4096 && shared_workers == 16 && NEMO_SPLIT_SHARED == 2);
#endif
    constexpr uint32_t panel_rows = 128;
#else
    constexpr uint32_t panel_rows = batch > 2048 ? 256 : 128;
#endif
#else
    constexpr uint32_t base = shared + shared_workers;
    constexpr uint32_t panel_rows = 128;
#endif
    const auto old = TensorAccessor(accessor, get_arg_val<uint32_t>(base), residual_bytes);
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
            noc_async_read(old.get_noc_addr(3 * row + j), get_write_ptr(3) + residual_bytes * j, residual_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
    };
    const uint32_t first = get_arg_val<uint32_t>(0);
#ifdef NEMO_ASSIST_INPUT
    // W2 handles shortcut residues 0..15, the regular helpers do
    // the same for the post-mixer input. W1 covers residues 16..23
    // on each side before starting the first shared projection.
    static_assert(batch == 4096 && shared_workers == 16);
    constexpr uint32_t stride = 24;
    const uint32_t begin = NEMO_SPLIT_SHARED == 2 ? 0 : first < 8 ? 16 : 8;
#elif NEMO_EARLY_SHARED == 2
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
#if defined(NEMO_STREAM_SHARED) && defined(NEMO_ASSIST_INPUT)
        if (row == first + begin) {
            read_input(row);
        }
        if (row + stride < batch) {
            read_input(row + stride);
        }
#elif defined(NEMO_STREAM_SHARED)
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
#if defined(NEMO_ASSIST_INPUT) && NEMO_SPLIT_SHARED == 1
        if (first >= 8) {
            if (row + stride >= batch) {
                // W1 and W2 both wait for all 24 post-mixer workers.
                signal(shared, 2 * shared_workers, 0);
            }
            continue;
        }
#endif
        if (row % panel_rows + stride >= panel_rows || row + stride >= batch) {
            const auto panel = row / panel_rows;
#ifdef NEMO_SHORTCUT_CLOCK
#ifdef NEMO_ASSIST_INPUT
            if (panel == 0 || (panel + 1) * panel_rows == batch / 2) {
#else
            if (panel == 0 || row + stride - first == batch / 2) {
#endif
                events::stamp(panel == 0 ? 2 : 3);
            }
#endif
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
#if defined(NEMO_SHARED_PREFIX) || defined(NEMO_SHORTCUT_CLOCK)
    events::stamp(0);
#endif
#if defined(NEMO_STREAM_SHARED) && (!defined(NEMO_ASSIST_INPUT) || NEMO_SPLIT_SHARED == 2)
    // Stage W1 on the spare projection workers and retire all remote
    // readers before W2 tilization reuses the same memory.
    using namespace projection;
    static_assert(batch % 512 == 0 && shared_workers == 16);
    const auto x = TensorAccessor(accessor, arg(36), 6144);
    const auto first = arg(0);
    if (!first) {
        signal(shared, 16, 3, get_write_ptr(24));
    }
#ifdef NEMO_ASSIST_INPUT
    constexpr uint32_t producers = 24;
#else
    constexpr uint32_t producers = 16;
#endif
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), producers);
#ifdef NEMO_HIDDEN_L1
    // W2 and the tiler use distinct storage. Prime two panels here,
    // then stage each successive panel inside the W2 loop.
    for (uint32_t p = 0; p < hidden_l1::inputs; ++p) {
        stage_input<hidden_l1::panel>(x, first, p * hidden_l1::panel, p);
    }
#else
    constexpr uint32_t step = batch > 2048 ? 256 : 128;
    for (uint32_t base = shared_prefix; base < batch; base += step) {
        const uint32_t p = (base - shared_prefix) / step;
        if (base >= shared_prefix + 512) {
            wait_for_w1(p - 512 / step);
        }
        stage_input<step>(x, first, base, p);
    }
    // W1 acknowledges each panel after all of its outputs have landed.
    for (uint32_t p = (batch - shared_prefix - 512) / step; p < (batch - shared_prefix) / step; ++p) {
        wait_for_w1(p);
    }
#endif
#endif
#if defined(NEMO_PROMPT_EVENTS) && !defined(NEMO_EARLY_SHARED) && \
    (!defined(NEMO_ASSIST_INPUT) || NEMO_SPLIT_SHARED == 2)
    if (!get_arg_val<uint32_t>(0)) {
        events::stamp(1);
        events::flush(56);
    }
#endif
#endif
    projection::run();
}
