// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"

// One core per index shard streams full pairs of 32-key pages. Its
// consumers use the normal read path on both edges of the shared range.
void kernel_main() {
    using namespace pf;
    static_assert(PACKED_KEYS);
    constexpr uint32_t block = get_compile_time_arg_val(5);
    const auto shard = get_arg_val<uint32_t>(0);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(1), POS_BYTES);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(2), TABLE_BYTES);
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(3), 256);
    const auto offset = get_arg_val<uint32_t>(4);
    const auto packets = get_arg_val<uint32_t>(5);
    auto send = [&](uint32_t src_addr, uint32_t dst_addr, bool signal) {
        for (uint32_t j = 0; j < packets; ++j) {
            const auto first = get_arg_val<uint32_t>(6 + 3 * j);
            const auto last = get_arg_val<uint32_t>(7 + 3 * j);
            const auto n = get_arg_val<uint32_t>(8 + 3 * j);
            if (n == 1) {
                noc_async_write(src_addr, get_noc_addr(first >> 16, first & 65535, dst_addr), signal ? 4 : PAIR_BYTES);
                continue;
            }
            const auto a = noc_index == 0 ? first : last;
            const auto b = noc_index == 0 ? last : first;
            const auto dst = get_noc_multicast_addr(a >> 16, a & 65535, b >> 16, b & 65535, dst_addr);
            if (signal) {
                noc_semaphore_set_multicast(src_addr, dst, n);
            } else {
                noc_async_write_multicast(src_addr, dst, PAIR_BYTES, n);
            }
        }
    };
    const auto meta = get_write_ptr(INFO);
    noc_async_read(pos.get_noc_addr(0), meta, POS_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto start = words(meta)[0] + offset;
#ifdef DYNAMIC_ROWS
    const uint32_t count = words(meta)[2];
    words(meta)[2] = count > offset ? count - offset : 0;
#endif
    const auto lo = shared_begin(start, shard);
    const auto hi = shared_end(start, valid_rows(meta), shard);
    if (lo == hi) {
        return;
    }
    const auto pt = get_write_ptr(TEMP) + 8192;
    const auto bytes = (((hi - 1) / block + 1) * 4 + 63) & ~63u;
    noc_async_read(table.get_noc_addr(0), pt, bytes < TABLE_BYTES ? bytes : TABLE_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto base = get_write_ptr(SUMS);
    const auto ready = get_semaphore(ARRIVED);
    noc_semaphore_wait(words(get_semaphore(REGISTER)), READERS);
    for (uint32_t pair = 0; pair < (hi - lo) / 64; ++pair) {
        const auto slot = pair % PAIRS;
        for (uint32_t page = 0; page < 2; ++page) {
            const auto logical = lo + pair * 64 + page * 32;
            const auto index = words(pt)[logical / block] * block + logical % block;
            for (uint32_t i = 0; i < 8; ++i) {
                const auto bank = (i + shard) & 7;
                noc_async_read(ik.get_noc_addr(index + bank), base + page * 8192 + bank * 1024, 1024);
            }
        }
        noc_async_read_barrier();
        // Count acknowledgements separately per slot. A fast consumer
        // releasing slot 1 cannot mask a missing release of slot 0.
        if (pair >= PAIRS) {
            noc_semaphore_wait(words(get_semaphore(CREDIT + slot)), (pair / PAIRS) * READERS);
        }
        send(base, base + (slot + 1) * PAIR_BYTES, false);
        noc_async_write_barrier();
        noc_semaphore_set(words(ready), pair + 1);
        send(ready, ready, true);
        noc_async_write_barrier();
    }
}
