// SPDX-License-Identifier: Apache-2.0
// Paged cache <-> contiguous copy (prefill cache fill and prefix gather) for the MQA caches.
//
// Logical page i of a sequence lives at physical page  pt[i / P] * P + i % P  of the cache, P = pages per block.
// (KV cache: page = one 1 KB row [K | V], P = block_size; indexer key cache: page = one bfp8 tile, P = block_size/32*4.)
// direction 0 (fill):   contiguous page j -> cache page of logical page (logical_start + j)
// direction 1 (gather): cache page of logical page (logical_start + j) -> contiguous page j
// Pages are moved by NCRISC in batches through a scratch CB; BRISC and TRISC idle.
//
// named CT args: page_bytes, ppb (pages per block), direction, batch (pages per batch), cb_scratch, cb_pt
// common RT args: src_addr, dst_addr, pt_addr, pt_bytes, logical_start
// per-core RT args (NCRISC): first page j, count
#include "../../fused/kernels/fused_common.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t page_bytes = get_named_compile_time_arg_val("page_bytes");
    constexpr uint32_t ppb = get_named_compile_time_arg_val("ppb");
    constexpr uint32_t direction = get_named_compile_time_arg_val("direction");
    constexpr uint32_t batch = get_named_compile_time_arg_val("batch");
    constexpr uint32_t cb_scratch = get_named_compile_time_arg_val("cb_scratch");
    constexpr uint32_t cb_pt = get_named_compile_time_arg_val("cb_pt");
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pt_bytes = get_common_arg_val<uint32_t>(3);
    const uint32_t logical_start = get_common_arg_val<uint32_t>(4);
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
    for (uint32_t j0 = first; j0 < first + count; j0 += batch) {
        const uint32_t n = (first + count - j0) < batch ? (first + count - j0) : batch;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t j = j0 + k;
            const uint32_t lg = logical_start + j;
            const uint32_t phys = pt[lg / ppb] * ppb + lg % ppb;
            const uint32_t src_page = direction == 0 ? j : phys;
            noc_async_read(src_gen.get_noc_addr(src_page), buf + k * page_bytes, page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t j = j0 + k;
            const uint32_t lg = logical_start + j;
            const uint32_t phys = pt[lg / ppb] * ppb + lg % ppb;
            const uint32_t dst_page = direction == 0 ? phys : j;
            noc_async_write(buf + k * page_bytes, dst_gen.get_noc_addr(dst_page), page_bytes);
        }
        noc_async_write_barrier();
    }
#endif
}
