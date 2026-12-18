// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#ifdef MOE_PAYLOAD
#include "projection_reader.hpp"
#include "../topk.hpp"
#include "events.hpp"

void route_rows() {
    constexpr auto a = TensorAccessorArgs<5>();
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    const uint32_t first = get_arg_val<uint32_t>(11);
    const uint32_t planner = get_arg_val<uint32_t>(12);
    auto bias = TensorAccessor(a, get_arg_val<uint32_t>(13), 2048);
    auto scores = TensorAccessor(a, get_arg_val<uint32_t>(14), 2048);
    auto selected = TensorAccessor(a, get_arg_val<uint32_t>(15), 128);
    const uint32_t scratch = get_write_ptr(22);
    noc_async_read(bias.get_noc_addr(0), scratch, 2048);
    auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 4096);
    for (uint32_t i = 0; i < 32; ++i) {
        record[i] = 0;
    }
    noc_async_read_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 16);
#ifdef NEMO_STREAM_PLAN
    for (uint32_t base = 0; base < rows; base += 224) {
        const uint32_t end = base + 224 < rows ? base + 224 : rows;
        for (uint32_t row = base + first; row < end; row += 56) {
#else
    for (uint32_t row = first; row < rows; row += 56) {
#endif
            noc_async_read(scores.get_noc_addr(row), scratch + 2048, 2048);
            noc_async_read_barrier();
            select_experts(scratch);
            noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
            noc_async_write_barrier();
        }
#ifdef NEMO_STREAM_PLAN
        const uint32_t batch = base / 224;
        noc_semaphore_inc(
            get_noc_addr(planner >> 16, planner & 65535, get_semaphore(8 + batch / 4)), 1u << (8 * (3 - batch % 4)));
    }
#else
    noc_semaphore_inc(get_noc_addr(planner >> 16, planner & 65535, get_semaphore(4)), 1);
#endif
    noc_async_atomic_barrier();
}
#endif
void kernel_main() {
#ifdef MOE_PAYLOAD
    read_projection();
#ifdef NEMO_PARALLEL_ROUTE
    route_rows();
#endif
#endif
    constexpr uint32_t k = get_compile_time_arg_val(0);
    constexpr uint32_t readers = 96 / k;
    uint32_t bank = get_arg_val<uint32_t>(0);
    uint32_t r = get_arg_val<uint32_t>(1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    invalidate_l1_cache();
    const auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const uint32_t groups = records[0];
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t id = records[(1 + g) * ((MOE_GROUP + 17) / 16) * 16];
        uint64_t src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2 + id / 64));
        src += (readers * (id % 64) + r) * k * 1088;
        cb_reserve_back(1, k);
        uint32_t dst = get_write_ptr(1);
#ifdef NEMO_PROBE_WEIGHTS
#ifdef MOE_PAYLOAD
#error Timing only
#endif
        if (g < 4) {
#endif
            for (uint32_t i = 0; i < k * 1088; i += 4352) {
                noc_async_read_one_packet(src + i, dst + i, 4352);
            }
            noc_async_read_barrier();
#ifdef NEMO_PROBE_WEIGHTS
        }
#endif
        cb_push_back(1, k);
    }
}
