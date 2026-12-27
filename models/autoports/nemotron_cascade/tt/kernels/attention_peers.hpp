// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef GQA_SHARE
namespace cascade_prefill {
inline void rendezvous(uint32_t peer, uint32_t sem, uint32_t seq) {
    noc_semaphore_inc(get_noc_addr(peer & 255, peer >> 8, sem), 1);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), seq);
}

// Two workers compute the two four-head groups of a query tile.
// Both use identical page order, so the double-buffer offsets match
// even after wrap. Issue half the page each and exchange through L1.
inline void read_pair(
    uint32_t core,
    uint32_t seq,
    uint32_t base,
    uint32_t kb,
    uint32_t vb,
    const InterleavedAddrGen<true>& keys,
    const InterleavedAddrGen<true>& low,
    const InterleavedAddrGen<true>& values) {
#ifdef SPLIT_VALUE
    const uint32_t peer = get_arg_val<uint32_t>(12);
    const InterleavedAddrGen<true> vlow = {.bank_base_address = get_arg_val<uint32_t>(11), .page_size = 2048};
#else
    const uint32_t peer = get_arg_val<uint32_t>(11);
#endif
    const uint32_t side = (core / lanes) & 1;
    const auto& selected = side ? low : keys;
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t j = (i + core) % 16;
        noc_async_read_page(base + j, selected, kb + (side * 16 + (j % 4) * 4 + j / 4) * 2048);
    }
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t j = side * 8 + (i + core) % 8;
        noc_async_read_page(base + j, values, vb + j * 2048);
#ifdef SPLIT_VALUE
        noc_async_read_page(base + j, vlow, vb + (16 + j) * 2048);
#endif
    }
    noc_async_read_barrier();
    rendezvous(peer, get_semaphore(2), seq);
    const uint32_t ksrc = kb + (1 - side) * 32768;
    const uint32_t vsrc = vb + (1 - side) * 16384;
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t at = ksrc + j * 8192;
        noc_async_read(get_noc_addr(peer & 255, peer >> 8, at), at, 8192);
    }
    for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t at = vsrc + j * 8192;
        noc_async_read(get_noc_addr(peer & 255, peer >> 8, at), at, 8192);
#ifdef SPLIT_VALUE
        noc_async_read(get_noc_addr(peer & 255, peer >> 8, at + 32768), at + 32768, 8192);
#endif
    }
    noc_async_read_barrier();
    // Do not zero a partial page or let compute recycle a CB until
    // both readers have finished pulling their peer's half.
    rendezvous(peer, get_semaphore(3), seq);
}
}  // namespace cascade_prefill
#endif
