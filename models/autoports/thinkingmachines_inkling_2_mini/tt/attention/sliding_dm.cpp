// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "prologue_dm.hpp"
#include "sdpa.hpp"
#include "sliding.hpp"

namespace {
void issue(unsigned ticket) {
    DataflowBuffer request(1);
    request.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(request.get_write_ptr()) = ticket;
    request.push_back(1);
}

inline uint64_t remote(unsigned xy, unsigned addr) { return get_noc_addr(xy & 255, xy >> 8, addr); }

// Read every unchanged byte, including any masked K columns. Never
// read a byte being written by this visit. V high also zeros future
// rows, exactly like read_page_values. The source and destination
// offsets stay congruent modulo 64, including on partial transfers.
template <typename KV>
void prior_rows(const KV& kv, unsigned head, unsigned page, unsigned valid, unsigned dst) {
    using namespace ink::attn;
    const bool value = head >= 2;
    const unsigned hi = kv_tile(page, head, 0);
    const unsigned lo = kv_tile(page, head, 0, 1);
    if (valid < 128) {
        const Noc noc;
        noc.async_write_zeros(CoreLocalMem<uint32_t>(dst), sliding::page_bytes);
        noc.write_zeros_l1_barrier();
    }
    for (unsigned i = 0; i < 16; ++i) {
        unsigned j = (i + 4 * head + page) % 16;
        unsigned target = dst + sliding::tile(j, value) * 2048;
        unsigned code = target + sliding::high_bytes;
        unsigned packed = lo + j / 2;
        unsigned half = j % 2 * 1024;
        if (j / 4 != valid / 32) {
            if (!value || j / 4 < valid / 32) {
                noc_async_read(kv.get_noc_addr(hi + j), target, 2048);
            }
            noc_async_read(kv.get_noc_addr(packed, half), code, 1024);
            continue;
        }
        for (unsigned face = 0; face < 4; ++face) {
            unsigned row = valid % 32;
            unsigned start = face / 2 * 16;
            unsigned before = row < start ? 0 : row >= start + 16 ? 16 : row - start;
            unsigned after = row < start ? 0 : row >= start + 16 ? 16 : row - start + 1;
            unsigned begin = face * 256;
            if (before) {
                noc_async_read(kv.get_noc_addr(hi + j, begin * 2), target + begin * 2, before * 32);
                noc_async_read(kv.get_noc_addr(packed, half + begin), code + begin, before * 16);
            }
            if (after < 16) {
                unsigned end = begin + after * 16;
                if (!value) {
                    noc_async_read(kv.get_noc_addr(hi + j, end * 2), target + end * 2, (16 - after) * 32);
                }
                noc_async_read(kv.get_noc_addr(packed, half + end), code + end, (16 - after) * 16);
            }
        }
    }
    noc_async_read_barrier();
}
}  // namespace

// Each helper has a single data movement kernel on its own NoC.
// K uses the reader and V the writer. CB0 holds the page and a
// scratch tile for the prologue row. Its address never rotates.
void kernel_main() {
    using namespace ink::attn;
    const unsigned owner = get_arg_val<uint32_t>(0);
    const bool value = get_arg_val<uint32_t>(1);
    const unsigned recipient = get_arg_val<uint32_t>(2);
    const unsigned source = get_arg_val<uint32_t>(3);
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto positions = TensorAccessor(a, get_arg_val<uint32_t>(4));
    const auto pages = TensorAccessor(b, get_arg_val<uint32_t>(5));
    const auto kv = TensorAccessor(c, get_arg_val<uint32_t>(6));
    const unsigned base = DataflowBuffer(0).get_write_ptr();
    const unsigned scratch = base + sliding::page_bytes;
    stage_positions(positions, scratch, 1);
    noc_async_read_barrier();
    unsigned pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    Schedule plan(pos, owner, 1, false);
    if (!plan.count) {
        issue(0);
        return;
    }
    const unsigned page = plan.page(0);
    const unsigned start = page / 8 * 8;
    noc_async_read(pages.get_noc_addr(0, start * 4), scratch + start % 16 * 4, 32);
    noc_async_read_barrier();
    unsigned id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[page % 16];
    const bool tail = page == pos / 128;
    prior_rows(kv, owner / 32 + 2 * value, id, tail ? pos % 128 : 128, base);
    issue(base | (tail ? sliding::updated : 0) | (value ? sliding::is_value : 0));

    // Earlier rows can be prepared throughout the front. Only the
    // new row and owner writes need the post-publication credit.
    auto credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait_min(credit, 1);
    noc_semaphore_set(credit, 0);
    if (tail) {
        unsigned out = DataflowBuffer(result_cb).get_read_ptr();
        noc_async_read(remote(source, out), scratch, 256);
        for (unsigned j = 0; j < 8; ++j) {
            // Each vector of 16 bytes occupies the start of a 32-byte
            // group in Output.low. Concatenate only the live bytes.
            unsigned addr = out + __builtin_offsetof(Output, low) + j * 32;
            noc_async_read(remote(source, addr), scratch + 256 + j * 16, 16);
        }
        noc_async_read_barrier();
        issue(pos % 128 + 1);
    }
    DataflowBuffer done(2);
    done.wait_front(1);
    done.pop_front(1);
    unsigned target = DataflowBuffer(value ? 22 : 21).get_write_ptr();
    noc_async_write(base, remote(recipient, target), sliding::page_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(remote(recipient, get_semaphore(value ? 1 : 0)), 1);
    noc_async_atomic_barrier();
}
