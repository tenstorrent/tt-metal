// SPDX-License-Identifier: Apache-2.0
// SLOT role (embed.py SlotTable): the per-step GDP slot table, slot[b] = pos[b] < 0 ? dummy : b (rows >= B: dummy),
// so inactive rows (pos -1) update a dummy state slot instead of a sequence's. NCRISC only.
// Per-core args: pos DRAM addr (int32 [B], one page), pos page bytes, slot table DRAM addr (uint32 [1, 32], one
// page), B, dummy slot, padded pos copy DRAM addr (int32 [1, 32], one page; rows >= B get -1; 0 = none),
// page table src addr (int32 [B, W], page per row; 0 = none), W, padded copy addr (int32 [B, W16], zero padded), W16.
#include "fused_common.hpp"

namespace {
constexpr uint32_t cb_scr = get_named_compile_time_arg_val("slot_cb_scr");
}

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t pos_addr = a.next();
    const uint32_t pos_bytes = a.next();
    const uint32_t slot_addr = a.next();
    const uint32_t B = a.next();
    const uint32_t dummy = a.next();
    const uint32_t pos32_addr = a.next();
    const uint32_t pt_src = a.next();
    const uint32_t W = a.next();
    const uint32_t pt_dst = a.next();
    const uint32_t W16 = a.next();
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t out = scr + 256;
    const InterleavedAddrGen<true> pos_gen = {.bank_base_address = pos_addr, .page_size = pos_bytes};
    noc_async_read(get_noc_addr(0, pos_gen), scr, pos_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr);
    volatile tt_l1_ptr uint32_t* slot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    for (uint32_t b = 0; b < 32; ++b) {
        slot[b] = (b < B && pos[b] >= 0) ? b : dummy;
    }
    const InterleavedAddrGen<true> slot_gen = {.bank_base_address = slot_addr, .page_size = 128};
    noc_async_write(out, get_noc_addr(0, slot_gen), 128);
    if (pos32_addr != 0) {
        volatile tt_l1_ptr int32_t* p32 = reinterpret_cast<volatile tt_l1_ptr int32_t*>(out + 128);
        for (uint32_t b = 0; b < 32; ++b) {
            p32[b] = b < B ? pos[b] : -1;
        }
        const InterleavedAddrGen<true> p32_gen = {.bank_base_address = pos32_addr, .page_size = 128};
        noc_async_write(out + 128, get_noc_addr(0, p32_gen), 128);
    }
    noc_async_write_barrier();
    if (pt_src != 0) {
        // the stage reads page-table rows of W16 entries: a zero-padded copy (W16 * 4 <= the scratch page)
        const uint32_t row = scr + 512;
        const InterleavedAddrGen<true> src_gen = {.bank_base_address = pt_src, .page_size = W * 4};
        const InterleavedAddrGen<true> dst_gen = {.bank_base_address = pt_dst, .page_size = W16 * 4};
        for (uint32_t b = 0; b < B; ++b) {
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
            for (uint32_t i = 0; i < W16; ++i) {
                z[i] = 0;
            }
            noc_async_read(get_noc_addr(b, src_gen), row, W * 4);
            noc_async_read_barrier();
            noc_async_write(row, get_noc_addr(b, dst_gen), W16 * 4);
            noc_async_write_barrier();
        }
    }
    tr.mark(0x7F0);
#endif
}
