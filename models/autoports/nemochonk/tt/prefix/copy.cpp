// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto config = TensorAccessorArgs<0>();
    const auto hist = TensorAccessor(config, get_arg_val<uint32_t>(0), 4224);
    const auto state = TensorAccessor(config, get_arg_val<uint32_t>(1), 4096);
    const auto worker = get_arg_val<uint32_t>(2);
    const auto saved_hist = TensorAccessor(config, get_arg_val<uint32_t>(3), 4224);
    const auto saved_state = TensorAccessor(config, get_arg_val<uint32_t>(4), 4096);
    const auto live = get_arg_val<uint32_t>(5) * 6 + (worker % 3) * 2;
    const auto slot = get_arg_val<uint32_t>(6) * 192 + worker * 2;
    const auto save = get_arg_val<uint32_t>(7) != 0;
    cb_reserve_back(0, 19);
    const auto base = get_write_ptr(0);
    for (uint32_t i = 0; i < 16; ++i) {
        const auto p = (i + worker) % 16;
        noc_async_read(
            save ? state.get_noc_addr(8 * live + p) : saved_state.get_noc_addr(8 * slot + p), base + p * 4096, 4096);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        noc_async_read(
            save ? hist.get_noc_addr(live + i) : saved_hist.get_noc_addr(slot + i), base + 16 * 4096 + i * 4224, 4224);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < 16; ++i) {
        const auto p = (i + worker) % 16;
        noc_async_write(
            base + p * 4096, save ? saved_state.get_noc_addr(8 * slot + p) : state.get_noc_addr(8 * live + p), 4096);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        noc_async_write(
            base + 16 * 4096 + i * 4224, save ? saved_hist.get_noc_addr(slot + i) : hist.get_noc_addr(live + i), 4224);
    }
    noc_async_write_barrier();
}
