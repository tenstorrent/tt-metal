// NoC microbenchmark sender: n writes of `size` bytes from this core's CB 0 into CB 1 of the receivers (slot i % slots,
// receiver i % receivers), then a write barrier, timed as zone NOC-W. mode 1: every `unit` writes, wait for them to be
// acked (all) and add 1 to a word on each receiver that got some (the hand-off's landed counter). Args: n, size,
// receivers, slots, mode, unit, receivers' noc xy (x | y << 16)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0), size = get_arg_val<uint32_t>(1), recv = get_arg_val<uint32_t>(2);
    const uint32_t slots = get_arg_val<uint32_t>(3), mode = get_arg_val<uint32_t>(4), unit = get_arg_val<uint32_t>(5);
    const uint32_t src = get_write_ptr(tt::CBIndex::c_0), dst = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t counter = get_write_ptr(tt::CBIndex::c_2);
    // (lean: the receivers' addresses precomputed, counters instead of divisions; mode 2: one receiver, stateful)
    uint64_t base[32];
    for (uint32_t r = 0; r < recv && r < 32; ++r) {
        const uint32_t xy = get_arg_val<uint32_t>(6 + r);
        base[r] = get_noc_addr(xy & 0xFFFF, xy >> 16, dst);
    }
    {
        DeviceZoneScopedN("NOC-W");
        if (mode == 2) {
            noc_async_write_one_packet_set_state(base[0], size);
            uint32_t off = 0;
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_one_packet_with_state(src, dst + off);
                off = off + size == slots * size ? 0 : off + size;
            }
        } else {
            uint32_t r = 0, off = 0, in_unit = 0;
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_one_packet(src, base[r] + off, size);
                r = r + 1 == recv ? 0 : r + 1;
                if (r == 0) {
                    off = off + size == slots * size ? 0 : off + size;
                }
                if (mode == 1 && ++in_unit == unit) {
                    in_unit = 0;
                    noc_async_write_barrier();
                    for (uint32_t q = 0; q < recv && q < unit; ++q) {
                        noc_semaphore_inc((base[q] & ~uint64_t(0xFFFFFFFF)) | counter, 1);
                    }
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
