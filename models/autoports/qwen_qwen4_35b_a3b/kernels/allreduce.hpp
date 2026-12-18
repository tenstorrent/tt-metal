// SPDX-License-Identifier: Apache-2.0
// Row-compact 2-chip all-reduce of a [B, 2048] bf16 tensor held as 64 column tiles on 64 "HC" cores.
//
//   1. HC core j copies rows 0..B-1 of its partial tile (64 B per row: face0 row r + face1 row r, or face2/3 for
//      r >= 16) into the gather buffer G on the AR core at G[r][j*64], then increments sem_g there.
//   2. The AR core sends row r (4 KB, one fabric packet) into the receive buffer R of the AR core on the other chip
//      (fused write + increment of sem_rr there). Rows alternate between link 0 (NCRISC) and link 1 (BRISC).
//   3. When sem_rr reaches B, the AR core's BRISC multicasts an increment of sem_r to the HC rectangle.
//   4. HC core j reads its 64 B of each row from R into the matching face rows of a local tile (cb_r) and adds it
//      to its own partial on TRISC.
// G and R are L1 buffers (sharded tensors on the AR core): their addresses are runtime args and equal on both chips.
#pragma once
#include "common.hpp"
#if defined(DM)
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif

namespace q4::ar {

#if defined(DM)
// byte offset of row r's first 16 columns inside a bf16 tile; the next 16 columns are +512
FORCE_INLINE uint32_t row_off(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

// HC core: push rows of tile at l1 `src` to the AR core's gather buffer, then bump its semaphore.
FORCE_INLINE void hc_push_rows(
    uint32_t src, uint32_t B, uint32_t j, uint32_t ar_x, uint32_t ar_y, uint32_t g_addr, uint32_t sem_g) {
    for (uint32_t r = 0; r < B; r++) {
        const uint64_t dst = get_noc_addr(ar_x, ar_y, g_addr + r * 4096 + j * 64);
        noc_async_write(src + row_off(r), dst, 32);
        noc_async_write(src + row_off(r) + 512, dst + 32, 32);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(ar_x, ar_y, sem_g), 1);
}

// HC core: fetch its 64 B per row from the AR core's receive buffer into tile at l1 `dst`.
FORCE_INLINE void hc_pull_rows(uint32_t dst, uint32_t B, uint32_t j, uint32_t ar_x, uint32_t ar_y, uint32_t r_addr) {
    for (uint32_t r = 0; r < B; r++) {
        const uint64_t src = get_noc_addr(ar_x, ar_y, r_addr + r * 4096 + j * 64);
        noc_async_read(src, dst + row_off(r), 32);
        noc_async_read(src + 32, dst + row_off(r) + 512, 32);
    }
    noc_async_read_barrier();
}

// AR core: send rows r = link, link + nlink, ... < B of G to R on the other chip. Fabric args at arg_idx.
// (sx, sy): the AR core's coordinates as the host gives them (worker_core_from_logical_core); the remote router
// delivers with translated coordinates, which my_x/my_y are not.
FORCE_INLINE void ar_send_rows(
    uint32_t B,
    uint32_t link,
    uint32_t nlink,
    uint32_t g_addr,
    uint32_t r_addr,
    uint32_t sem_rr,
    uint32_t sx,
    uint32_t sy,
    size_t arg_idx) {
    arg_idx += 2;  // per-core args: [dst_mesh, dst_chip (unused: 1D, one hop)], then the fabric connection args
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    conn.open();
    auto rid = PacketHeaderPool::allocate_header_n(1);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
    fabric_set_unicast_route<false>(hdr, 1);
    // one row = 4 KB = two 2 KB packets (a 4 KB payload exceeds the fabric channel slot)
    for (uint32_t r = link; r < B; r += nlink) {
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t off = r * 4096 + h * 2048;
            hdr->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    get_noc_addr(sx, sy, r_addr + off), get_noc_addr(sx, sy, sem_rr), 1, false},
                2048);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(g_addr + off, 2048);
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
        }
    }
    conn.close();
    noc_async_full_barrier();
}

// ---------------------------------------------------------------------------------------------------------------
// Packed tile all-reduce (the layer halves' path: 64 HC cores, one partial tile each, gathered on the AR core,
// fabric to the other chip's HC cores, persistent receive slot rb + global semaphore per HC core).
// For B <= 16 only rows 0..r8-1 (r8 = B rounded up to 8) of each bf16 tile are live: a "piece" = those rows of
// faces 0 and 1 (2 * r8 * 32 B) and g = 2048 / piece tiles share one 2 KB fabric packet (g = 4 at B <= 8, 2 at
// B <= 16; B > 16: g = 1, whole tiles, as before). The packet goes to the group's first HC core ("carrier"), which
// forwards the other g - 1 pieces to its neighbours' rb slots over the NOC. 64 / g packets instead of 64.
// Rows >= r8 of the received tile are zero (all consumers are row-local; rows >= B belong to inactive users).
FORCE_INLINE uint32_t pk_rows(uint32_t B) { return (B + 7) & ~7u; }
FORCE_INLINE uint32_t pk_group(uint32_t B) { return B > 16 ? 1 : 32 / pk_rows(B); }
FORCE_INLINE uint32_t pk_piece(uint32_t B) { return B > 16 ? 2048 : 64 * pk_rows(B); }

// HC core j: partial tile (L1 src) -> gather buffer gg on the AR core, packed slot j, then sem_g += 1 there.
FORCE_INLINE void hc_push_packed(
    uint32_t src, uint32_t B, uint32_t j, uint32_t ar_x, uint32_t ar_y, uint32_t gg, uint32_t sem_g) {
    const uint32_t piece = pk_piece(B);
    const uint64_t dst = get_noc_addr(ar_x, ar_y, gg + j * piece);
    if (B > 16) {
        noc_async_write(src, dst, 2048);
    } else {
        noc_async_write(src, dst, piece / 2);                    // face 0 rows 0..r8-1
        noc_async_write(src + 512, dst + piece / 2, piece / 2);  // face 1 rows 0..r8-1
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(ar_x, ar_y, sem_g), 1);
}

// AR core: send packets [link * n / 2, (link + 1) * n / 2) of gg (n = 64 / g, 2 KB each) to the carriers on the
// other chip: fused write into rb + increment of the global semaphore there. hct_arg: common-arg index of the 64
// (x, y) HC core coordinates. Fabric connection args at arg_idx + 2 (dst_mesh, dst_chip first, unused: 1D).
FORCE_INLINE void fabric_send_packed(
    uint32_t B, uint32_t link, uint32_t gg, uint32_t hct_arg, uint32_t rb, uint32_t gsem, size_t arg_idx) {
    arg_idx += 2;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    conn.open();
    auto rid = PacketHeaderPool::allocate_header_n(1);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
    fabric_set_unicast_route<false>(hdr, 1);
    const uint32_t g = pk_group(B), n = 64 / g;
    for (uint32_t p = link * n / 2; p < (link + 1) * n / 2; p++) {
        const uint32_t c = p * g;
        const uint32_t x = get_common_arg_val<uint32_t>(hct_arg + 2 * c),
                       y = get_common_arg_val<uint32_t>(hct_arg + 2 * c + 1);
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(x, y, rb), get_noc_addr(x, y, gsem), 1, false},
            2048);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(gg + p * 2048, 2048);
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    }
    conn.close();
    noc_async_full_barrier();
}

// HC core j: wait for its slot (global semaphore: decremented, not reset, so an increment from the other chip's
// next all-reduce is never lost), forward the group's pieces if it is a carrier, unpack its piece into the bf16
// tile at L1 dst (rows >= r8 zeroed).
FORCE_INLINE void hc_recv_packed(uint32_t dst, uint32_t B, uint32_t j, uint32_t hct_arg, uint32_t rb, uint32_t gsem) {
    volatile tt_l1_ptr uint32_t* gs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem);
    noc_semaphore_wait_min(gs, 1);
    noc_semaphore_inc(get_noc_addr(gsem), 0xFFFFFFFFu);
    noc_async_atomic_barrier();
    if (B > 16) {
        noc_async_read(get_noc_addr(rb), dst, 2048);
        noc_async_read_barrier();
        return;
    }
    const uint32_t g = pk_group(B), piece = pk_piece(B);
    if (j % g == 0) {
        for (uint32_t k = 1; k < g; k++) {
            const uint32_t x = get_common_arg_val<uint32_t>(hct_arg + 2 * (j + k)),
                           y = get_common_arg_val<uint32_t>(hct_arg + 2 * (j + k) + 1);
            noc_async_write(rb + k * piece, get_noc_addr(x, y, rb), piece);
        }
        noc_async_write_barrier();
        for (uint32_t k = 1; k < g; k++) {
            const uint32_t x = get_common_arg_val<uint32_t>(hct_arg + 2 * (j + k)),
                           y = get_common_arg_val<uint32_t>(hct_arg + 2 * (j + k) + 1);
            noc_semaphore_inc(get_noc_addr(x, y, gsem), 1);
        }
        noc_async_atomic_barrier();
    }
    for (uint32_t o = 0; o < 2048; o += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + o, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(rb), dst, piece / 2);
    noc_async_read(get_noc_addr(rb + piece / 2), dst + 512, piece / 2);
    noc_async_read_barrier();
}
#endif

}  // namespace q4::ar
