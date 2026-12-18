// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "multi.hpp"
#if NEMO_REUSE
#include "reuse.hpp"
#endif

template <uint32_t cb, uint32_t tiles, uint32_t bytes>
void pull(uint64_t src) {
    constexpr uint32_t bytes_per_packet = 4 * bytes;
    cb_reserve_back(cb, tiles);
    uint32_t dst = get_write_ptr(cb);
    for (uint32_t i = 0; i < tiles * bytes; i += bytes_per_packet) {
        noc_async_read_one_packet(src + i, dst + i, bytes_per_packet);
    }
    noc_async_read_barrier();
    cb_push_back(cb, tiles);
}
void kernel_main() {
    Timeline<28, role> tape;
    tape.mark(0);
    uint32_t bank = get_arg_val<uint32_t>(0);
    uint32_t r = get_arg_val<uint32_t>(1);
    if constexpr (role != expert) {
        uint32_t offset = get_arg_val<uint32_t>(2);
        uint32_t base = get_arg_val<uint32_t>(3);
        auto addr = get_noc_addr_from_bank_id<true>(bank, base) + offset * 2048;
        pull<1, 96, 2048>(addr);
        tape.mark(1);
        if constexpr (role == shared) {
            for (uint32_t c = 0; c < 3; ++c) {
                pull<3, 32, 2048>(addr + (96 + 32 * c) * 2048);
                tape.mark(2 + c);
            }
            for (uint32_t c = 0; c < 3; ++c) {
                pull<5, 24, 2048>(addr + (192 + 24 * c) * 2048);
                tape.mark(5 + c);
            }
        }
    }
    if constexpr (role != shared) {
        constexpr uint32_t kt = routed ? 24 : 32;
        constexpr uint32_t n = routed ? 4 : 3;
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), routers);
        tape.mark(2);
        cb_reserve_back(6, 1);
        auto buf = get_write_ptr(6);
        for (uint32_t u = 0; u < batch; ++u) {
            auto xy = get_arg_val<uint32_t>(5 + u);
            noc_async_read(get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(4)), buf + 128 * u, 128);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
#if NEMO_REUSE
        cache_columns<kt, n>(bank, r, ids, tape);
#else
        for (uint32_t u = 0; u < batch; ++u) {
            for (uint32_t e = 0; e < 10; ++e) {
                uint32_t id = ids[u * 32 + e];
                auto addr = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + batch + id / 64));
                pull<3, kt, 1088>(addr + (n * (id % 64) + r) * kt * 1088);
            }
            tape.mark(3 + u / 2);
        }
#endif
    }
    tape.mark(15);
    auto target_xy = get_arg_val<uint32_t>(5);
    tape.finish(target_xy >> 16, target_xy & 65535, bank | (role == expert ? r - 2 : r));
}
