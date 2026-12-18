// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"
#include "striped.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"

void kernel_main() {
    using namespace pf;
    static_assert(SHARDS == 6 && READERS == 16 && PACKED_KEYS);
    constexpr auto block = get_compile_time_arg_val(5);
    const auto port = get_arg_val<uint32_t>(0);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(1), POS_BYTES);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(2), TABLE_BYTES);
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(3), 256);
    const auto offset = get_arg_val<uint32_t>(4);
    const auto meta = get_write_ptr(INFO);
    const auto pt = get_write_ptr(TEMP) + 8192;
    noc_async_read(pos.get_noc_addr(0), meta, POS_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
#ifdef DYNAMIC_ROWS
    const uint32_t count = words(meta)[2];
    words(meta)[2] = count > offset ? count - offset : 0;
#endif
    const auto start = words(meta)[0] + offset;
    const auto stream = shared_stream(start, valid_rows(meta), SHARDS - 1);
    const auto total = stream.size() / 32;
    const auto n = stripe::pages(total, port);
    // TRISC always needs one mailbox message, even on idle, short, or
    // partial windows. No consumer registers if this interval is empty.
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, n);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, n);
    if (!n) {
        return;
    }
    const auto limit = stream.width ? start : stream.hi;
    const auto bytes = (((limit - 1) / block + 1) * 4 + 63) & ~63u;
    noc_async_read(table.get_noc_addr(0), pt, bytes < TABLE_BYTES ? bytes : TABLE_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto status = meta + stripe::status(port);
    const auto base = get_read_ptr(SOURCE_TILES);
    const auto groups = stripe::group_count(n);
    noc_semaphore_wait(words(get_semaphore(REGISTER)), READERS);
    auto wait = [&](uint32_t group) {
        noc_semaphore_wait(words(get_semaphore(stripe::credit(group))), stripe::generation(group) * READERS);
    };
    for (uint32_t g = 0; g < groups; ++g) {
        // Gate the input of the tilizer. No output slot can be overwritten
        // until all readers of the preceding generation have finished.
        if (g >= stripe::DEPTH) {
            wait(g - stripe::DEPTH);
        }
        const auto first = g * stripe::RUN;
        const auto length = n - first < stripe::RUN ? n - first : stripe::RUN;
        for (uint32_t i = 0; i < length; ++i) {
            cb_reserve_back(SOURCE_RM, 4);
            const auto dst = get_write_ptr(SOURCE_RM);
            const auto logical = stream.logical(32 * ((first + i) * stripe::PORTS + port));
            const auto index = words(pt)[logical / block] * block + logical % block;
            for (uint32_t j = 0; j < 8; ++j) {
                const auto bank = (j + port) & 7;
                noc_async_read(ik.get_noc_addr(index + bank), dst + bank * 1024, 1024);
            }
            noc_async_read_barrier();
            cb_push_back(SOURCE_RM, 4);
        }
        // The gate above owns the lifetime of every remote read. Pop
        // one page at a time to keep partial groups aligned on wrap.
        for (uint32_t i = 0; i < length; ++i) {
            cb_wait_front(SOURCE_TILES, 4);
            cb_pop_front(SOURCE_TILES, 4);
        }
        // Publish the fixed ring base with a monotonically increasing
        // watermark. A slow reader may see any later publication.
        noc_semaphore_set(words(status), stripe::value(g) | base);
        for (uint32_t i = 0; i < READERS; ++i) {
            const auto xy = get_arg_val<uint32_t>(5 + i);
            noc_async_write(status, get_noc_addr(xy >> 16, xy & 65535, status), 4);
        }
        noc_async_write_barrier();
    }
    // Readers also release short and final groups. No outstanding read
    // may outlive this kernel or race dispatch reuse of the source L1.
    for (uint32_t g = groups > stripe::DEPTH ? groups - stripe::DEPTH : 0; g < groups; ++g) {
        wait(g);
    }
}
