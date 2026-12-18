// SPDX-License-Identifier: Apache-2.0
#include "projection_io.hpp"

#ifdef NEMO_SIDE_SHORTCUT
// All shared workers are idle until the post-mixer readout completes.
// Produce the pre-mixer shortcut from the other residual in that interval.
static void shortcut() {
    using namespace projection;
#if NEMO_SPLIT_SHARED == 2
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
    for (uint32_t row = get_arg_val<uint32_t>(0); row < batch; row += shared_workers) {
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(old.get_noc_addr(3 * row + j), get_write_ptr(3) + 6144 * j, 6144);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
        cb_wait_front(10, 3);
        noc_async_write(get_read_ptr(10), out.get_noc_addr(row), 6144);
        noc_async_write_barrier();
        cb_pop_front(10, 3);
        if (row % panel_rows + shared_workers >= panel_rows || row + shared_workers >= batch) {
            const auto panel = row / panel_rows;
            signal(base + 3, 16, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
        }
    }
}
#endif
void kernel_main() {
#ifdef NEMO_SIDE_SHORTCUT
    shortcut();
#ifdef NEMO_PROMPT_EVENTS
    if (!get_arg_val<uint32_t>(0)) {
        events::stamp(1);
        events::flush(56);
    }
#endif
#endif
    projection::run();
}
