// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime KSPLIT: the cluster's data-movement hart besides the wave.
//
// 1. cb_band is the input's block shard (borrowed): reserved and pushed whole, no byte moved.
// 2. cb_ident: the 32 x 32 identity in bfloat16, row-major (the owner's adds unpack it by UNPACR_TILIZE at a row pitch
//    of one tile), written by this hart (the NEOs wait for it only at their adds).
// 3. The partials out: cb_send (BLOCKED by a pass's 2 x N_blk tiles, block j Q + q = pass j, row-pair q, from NEO
//    q mod C) holds every block of the cluster's passes j < g_k - 1 (no slot reused). Block (j, q) of a real row-pair
//    (q < ks_rows) is one NoC write into cb_recv of the owner of N block b_j = (k + 1 + j) mod g_k (cluster (m, b_j),
//    NoC address ks_own<b_j>), at block (j, q) of its ring: every program core holds cb_recv at the same address. When
//    the pass's blocks are written and acknowledged, the owner's semaphore ks_p<j> goes up by ks_rows. (At the owner,
//    sender k sits at slot j = (b - k - 1) mod g_k: one sender a slot.)
// 4. The partials in: once ks_p<s> reaches ks_rows (sender s's blocks have landed here) blocks (s, 0 .. Q - 1) of
//    cb_recv are pushed to the NEOs (ALL; a dummy row-pair's block is pushed unwritten: its owner computes garbage
//    rows that are never stored).
// 3 runs first (the cluster's own passes j < g_k - 1), then 4: the owner's NEOs add the partials at their last pass.
//
// Explicit sync on every ring (the host lists them in disable_dfb_implicit_sync_for); every NoC write carries the
// user id 2 (the weight reader's transfers are id 0), handed back as 0 at the end.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t G_k = get_arg(args::k_groups);
    static_assert(G_k >= 2 && G_k <= 4, "two to four K groups (ks_p0..2, ks_own0..3)");
    constexpr uint32_t U = get_arg(args::units_per_neo);
    constexpr uint32_t N_blk = get_arg(args::n_block_tiles);
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    constexpr uint32_t blk = 2 * N_blk;
    constexpr uint32_t Q = U * C;
    constexpr uint32_t n_send = (G_k - 1) * Q;  // blocks of cb_send (and of cb_recv)

    const uint32_t k = get_arg(args::ks_k);
    const uint32_t rows = get_arg(args::ks_rows);  // the cluster's real row-pairs
    const uint32_t own[4] = {
        get_arg(args::ks_own0), get_arg(args::ks_own1), get_arg(args::ks_own2), get_arg(args::ks_own3)};

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer ident(dfb::cb_ident);
    DataflowBuffer send(dfb::cb_send);
    DataflowBuffer recv(dfb::cb_recv);
    Noc noc;
    constexpr NocOptVals txn = {.trid = 2};
    noc_async_write_set_trid(2, noc.get_noc_id());  // the semaphore increments (untagged) take the sticky tag
    Semaphore<> p0(sem::ks_p0), p1(sem::ks_p1), p2(sem::ks_p2);
    Semaphore<>* parts[3] = {&p0, &p1, &p2};

    // 1. the band
    band.reserve_back(band_entries);
    band.push_back(band_entries);
    // 2. the identity
    ident.reserve_back(1);
    // Zeros by one NoC write, then the diagonal by 32 RISC stores: an uncached store to L1 is slow for this hart, and
    // a zeroing loop would be 512 word stores.
    noc.async_write_zeros(ident, 32 * 32 * 2, {.offset_bytes = 0});
    noc.write_zeros_l1_barrier();
    {
        volatile uint16_t* h = reinterpret_cast<volatile uint16_t*>(ident.get_write_ptr());
        for (uint32_t r = 0; r < 32; ++r) {
            h[r * 32 + r] = 0x3F80;  // bfloat16 1.0
        }
    }
    ident.push_back(1);
    // 3. The partials out, pass by pass as the NEOs push them (blocking: a pass's sends depend on this cluster's own
    // compute alone).
    recv.reserve_back(n_send * blk);
    // The ring's L1 address as a NoC destination: get_write_ptr() is the RISC's uncached alias (MEM_L1_UNCACHED_BASE
    // above the L1 address), which a unicast write does not take as its destination.
    const uint32_t recv_base = recv.get_write_ptr() - MEM_L1_UNCACHED_BASE;
    const uint32_t bytes = send.get_entry_size() * blk;
    for (uint32_t j = 0; j + 1 < G_k; ++j) {
        const uint32_t xy = own[(k + 1 + j) % G_k];
        for (uint32_t q = 0; q < Q; ++q) {
            send.wait_front(blk);
            if (q < rows) {
                noc.async_write<NocOptions::TXN_ID>(
                    UnicastEndpoint{},
                    PrecomposedUnicastEndpoint{},
                    bytes,
                    {.addr = send.get_read_ptr()},
                    {.noc_addr = get_noc_addr(xy >> 16, xy & 0xffff, recv_base + (j * Q + q) * bytes)},
                    txn);
            }
            send.pop_front(blk);  // the ring holds every block of the call: the slot is never written again
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // landed at the owner before it counts them
        parts[j]->up(noc, xy >> 16, xy & 0xffff, rows);
    }
    // 4. The partials in, slot by slot (sender s at slot s); the owner's NEOs add them at their last pass.
    for (uint32_t s = 0; s + 1 < G_k; ++s) {
        parts[s]->wait_min(rows);
        recv.push_back(Q * blk);
    }
    noc.async_atomic_barrier();
    noc_async_write_set_trid(0, noc.get_noc_id());
}
