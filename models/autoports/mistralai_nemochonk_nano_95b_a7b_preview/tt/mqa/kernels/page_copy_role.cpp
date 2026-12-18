// SPDX-License-Identifier: Apache-2.0
// Paged cache <-> contiguous copy (prefill cache fill and prefix gather) for the MQA caches.
//
// Sequence-sharded paged caches: a block of the page table covers S * nd logical pages; sub-slice k of a block (S pages)
// lives on chip k % nd... i.e. logical page lu: sub = lu / S, chip = sub % nd, physical page pt[sub / nd] * S + lu % S
// on that chip (nd = 1: a replicated cache, S = pages per block).
// direction 0 (fill):   contiguous page j -> cache page of logical page (logical_start + j), on its own chip only
// direction 1 (gather): cache page of logical page (logical_start + j) -> contiguous page j (use nd = 1 with the
//                       chip-local page space: block-major, S pages per block)
// Pages are moved by NCRISC in batches through a scratch CB; BRISC and TRISC idle.
//
// named CT args: page_bytes, S (pages per sub-slice), nd, direction, batch (pages per batch), cb_scratch, cb_pt
// common RT args: src_addr, dst_addr, pt_addr, pt_bytes, logical_start, chip
// per-core RT args (NCRISC): first page j, count
#include "../../fused/kernels/fused_common.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t page_bytes = get_named_compile_time_arg_val("page_bytes");
    constexpr uint32_t S = get_named_compile_time_arg_val("S");
    constexpr uint32_t nd = get_named_compile_time_arg_val("nd");
    constexpr uint32_t direction = get_named_compile_time_arg_val("direction");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
    constexpr uint32_t cb_pt = get_named_compile_time_arg_val("cb_pt");
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pt_bytes = get_common_arg_val<uint32_t>(3);
    const uint32_t logical_start = get_common_arg_val<uint32_t>(4);
    const uint32_t chip = get_common_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }
    const InterleavedAddrGen<true> pt_gen{.bank_base_address = pt_addr, .page_size = pt_bytes};
    const uint32_t pt_l1 = get_write_ptr(cb_pt);
    noc_async_read(pt_gen.get_noc_addr(0), pt_l1, pt_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt_l1);

    const InterleavedAddrGen<true> src_gen{.bank_base_address = src_addr, .page_size = page_bytes};
    const InterleavedAddrGen<true> dst_gen{.bank_base_address = dst_addr, .page_size = page_bytes};
    const uint32_t buf = get_write_ptr(cb_scratch);
    uint32_t srcp[batch], dstp[batch];
    uint32_t n = 0;
    auto flush = [&]() {
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read(src_gen.get_noc_addr(srcp[k]), buf + k * page_bytes, page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write(buf + k * page_bytes, dst_gen.get_noc_addr(dstp[k]), page_bytes);
        }
        noc_async_write_barrier();
        n = 0;
    };
    for (uint32_t j = first; j < first + count; ++j) {
        const uint32_t lu = logical_start + j;
        const uint32_t sub = lu / S;
        if (nd > 1 && sub % nd != chip) {
            continue;
        }
        const uint32_t phys = pt[sub / nd] * S + lu % S;
        srcp[n] = direction == 0 ? j : phys;
        dstp[n] = direction == 0 ? phys : j;
        if (++n == batch) {
            flush();
        }
    }
    if (n) {
        flush();
    }
#endif
}
