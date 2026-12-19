// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"

void kernel_main() {
    using namespace pf;
    using namespace pf::spare_kv;
    const auto id = get_arg_val<uint32_t>(0);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(1), POS_BYTES);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(2), TABLE_BYTES);
#ifdef NEMO_KV_PHASE
    const auto kv = packed_kv::BankOrder{TensorAccessor(ka, get_arg_val<uint32_t>(3), 1024)};
#else
    const auto kv = TensorAccessor(ka, get_arg_val<uint32_t>(3), 1024);
#endif
    const auto offset = get_arg_val<uint32_t>(4);
    const auto info = get_write_ptr(INFO);
    noc_async_read(pos.get_noc_addr(0), info, POS_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto meta = words(info);
#ifdef DYNAMIC_ROWS
    const auto count = meta[2];
    meta[2] = count > offset ? count - offset : 0;
#endif
    const auto live = valid_rows(info);
    const auto end = meta[0] + offset + live;
    const auto skip = skip_rows(end);
    if (!live || !spare_kv::active(skip)) {
        return;
    }
    // The final 8192 rows are covered by LOCAL_KV. Nothing here
    // depends on a cache write from this 384-row invocation.
    constexpr auto block = get_compile_time_arg_val(5);
    const auto pt = get_write_ptr(TEMP);
    const auto needed = (((end - 1) / block + 1) * 4 + 63) & ~63u;
    noc_async_read(table.get_noc_addr(0), pt, needed < TABLE_BYTES ? needed : TABLE_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    // Wait until the workers have loaded their local K/V and IK.
    // Limit outstanding reads while their NoC score scan proceeds.
    noc_semaphore_wait(words(get_semaphore(ready)), 1);
    const auto base = get_write_ptr(rows_cb);
    auto dst = base;
    for (uint32_t flat = id; flat < spare_kv::size(skip); flat += peers) {
        const auto row = spare_kv::token(flat, skip);
        const auto slot = words(pt)[row / block] * block + row % block;
        noc_async_read(kv.get_noc_addr(slot), dst, 1024);
        dst += 1024;
        if (((flat / peers) & 31) == 31) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    // INFO is the common CB following IDS. The private stripe base
    // is sent explicitly. Registration follows the first cache barrier
    // so no publication can arrive before the recipient has started.
    const auto addr = info + packet + id * stride;
    words(addr)[0] = get_arg_val<uint32_t>(5);
    words(addr)[1] = base;
    for (uint32_t i = 0; i < WORKERS; ++i) {
        const auto xy = get_arg_val<uint32_t>(6 + i);
        noc_async_write(addr, get_noc_addr(xy >> 16, xy & 65535, addr), stride);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < WORKERS; ++i) {
        const auto xy = get_arg_val<uint32_t>(6 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(ready)), 1);
    }
    noc_async_atomic_barrier();
}
