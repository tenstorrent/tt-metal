// SPDX-License-Identifier: Apache-2.0
// All-reduce microtest: 64 HC cores per chip hold one bf16 partial tile each (column tile j of [B, 2048]).
// They gather to a sender core, which sends tile j over fabric straight into core j's receive CB on the other chip
// (fused write + semaphore increment). Each core then adds local + remote. NCRISC uses link 0 (tiles 0..31), BRISC
// link 1 (tiles 32..63).
#include "common.hpp"
#include "allreduce.hpp"
#if defined(DM)
#include <type_traits>
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#endif

using namespace q4;

struct Role {
    static constexpr bool hc = NCT("is_hc") == 1;
    static constexpr bool snd = NCT("is_snd") == 1;
};
constexpr uint32_t cb_p = NCT("cb_p"), cb_g = NCT("cb_g"), cb_r = NCT("cb_r"), cb_o = NCT("cb_o"), cb_ts = NCT("cb_ts");
constexpr uint32_t SEM_G = NCT("sem_g"), SEM_R = NCT("sem_r");
constexpr uint32_t NLINK = NCT("nlink");
constexpr uint32_t COMPACT = NCT("compact");
constexpr uint32_t CBBUF = NCT("cbbuf");
constexpr uint32_t SEM_RR = NCT("sem_rr");

#if defined(DM)
// Send tiles [t0, t1) of cb_g to core j's cb_r slot 0 on the neighbour chip; per-core rt args from arg_idx:
// dst_mesh, dst_chip, then fabric connection args. Tile j goes to the core whose noc coords are in the table at
// common args [8 + 2j], [9 + 2j].
FORCE_INLINE void fabric_send_tiles(uint32_t t0, uint32_t t1, size_t arg_idx) {
    const uint32_t dst_mesh = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_chip = get_arg_val<uint32_t>(arg_idx++);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    conn.open();
    auto rid = PacketHeaderPool::allocate_header_n(1);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = PacketHeaderPool::header_table[rid].first;
    fabric_set_unicast_route<false>(hdr, 1);  // FABRIC_1D: one hop to the other chip of the card
    const uint32_t tsz = get_tile_size(cb_g);
    const uint32_t src0 = get_read_ptr(cb_g);
    const uint32_t dst_l1 = get_write_ptr(cb_r);
    const uint32_t sem_l1 = get_semaphore(SEM_R);
    for (uint32_t j = t0; j < t1; j++) {
        uint32_t x = get_common_arg_val<uint32_t>(8 + 2 * j), y = get_common_arg_val<uint32_t>(9 + 2 * j);
        uint32_t d = dst_l1, sm = sem_l1;
        if constexpr (NCT("dstar")) {  // experiment: deliver to the AR core of the other chip instead
            x = get_common_arg_val<uint32_t>(3);
            y = get_common_arg_val<uint32_t>(4);
            d = get_write_ptr(NCT("cb_gr")) + 32 * 4096 + j * tsz;
            sm = get_semaphore(SEM_RR);
        }
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                get_noc_addr(x, y, d), get_noc_addr(x, y, sm), 1, false},
            tsz);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(src0 + j * tsz, tsz);
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    }
    conn.close();
    noc_async_full_barrier();
}
#endif

#if defined(DM)
// G/R buffer base: a CB declared on every core of the program (same address on both chips), or an L1 tensor.
FORCE_INLINE uint32_t GR_ADDR() {
    if constexpr (CBBUF) {
        return get_write_ptr(NCT("cb_gr"));
    } else {
        return get_common_arg_val<uint32_t>(6);
    }
}
#endif

constexpr uint32_t GSEM = NCT("gsem");
#if defined(DM)
FORCE_INLINE uint32_t RR_SEM() {
    if constexpr (GSEM) {
        return get_common_arg_val<uint32_t>(141);
    } else {
        return get_semaphore(SEM_RR);
    }
}
#endif

void kernel_main() {
#if defined(DM)
    const uint32_t a_in = get_common_arg_val<uint32_t>(0), a_out = get_common_arg_val<uint32_t>(1),
                   a_ts = get_common_arg_val<uint32_t>(2), sx = get_common_arg_val<uint32_t>(3),
                   sy = get_common_arg_val<uint32_t>(4);
    const uint32_t j = get_arg_val<uint32_t>(0), cidx = get_arg_val<uint32_t>(1);
    stamp<cb_ts>(0);
#endif
#if defined(COMPILE_FOR_NCRISC)
    if constexpr (Role::hc) {
        cb_reserve_back(cb_p, 1);
        read_pages(a_in, cb_p, 0, j, 1, 1);
        noc_async_read_barrier();
        cb_push_back(cb_p, 1);
        stamp<cb_ts>(1);
        wait_sem(get_semaphore(SEM_R), 1);
        stamp<cb_ts>(2);
        cb_reserve_back(cb_r, 1);
        if constexpr (COMPACT) {
            ar::hc_pull_rows(get_write_ptr(cb_r), get_common_arg_val<uint32_t>(7), j, sx, sy, GR_ADDR() + 32 * 4096);
        }
        cb_push_back(cb_r, 1);
    }
    if constexpr (Role::snd) {
        const uint32_t spin = get_common_arg_val<uint32_t>(5);
        if (spin) {  // clock calibration: busy-wait `spin` wall-clock ticks
            const uint64_t t = get_timestamp();
            while (get_timestamp() - t < spin) {
            }
        }
        wait_sem(get_semaphore(SEM_G), 64);
        stamp<cb_ts>(1);
        if constexpr (COMPACT) {
            const uint32_t gb = GR_ADDR();
            ar::ar_send_rows(
                get_common_arg_val<uint32_t>(7),
                0,
                NLINK,
                gb,
                gb + get_common_arg_val<uint32_t>(142) * 4096,
                RR_SEM(),
                sx,
                sy,
                2);
        } else {
            fabric_send_tiles(0, NLINK == 2 ? 32 : 64, 2);
        }
        stamp<cb_ts>(2);
    }
    ts_flush<cb_ts>(a_ts, cidx);
#elif defined(COMPILE_FOR_BRISC)
    if constexpr (Role::hc) {
        cb_wait_front(cb_p, 1);
        if constexpr (COMPACT) {
            ar::hc_push_rows(
                get_read_ptr(cb_p), get_common_arg_val<uint32_t>(7), j, sx, sy, GR_ADDR(), get_semaphore(SEM_G));
        } else {
            send_tiles(cb_p, 0, 1, sx, sy, cb_g, j, get_semaphore(SEM_G));
        }
        stamp<cb_ts>(1);
        cb_wait_front(cb_o, 1);
        stamp<cb_ts>(2);
        write_pages(a_out, cb_o, 0, j, 1, 1);
        noc_async_write_barrier();
    }
    if constexpr (Role::snd) {
        if constexpr (NLINK == 2) {
            wait_sem(get_semaphore(SEM_G), 64);
            stamp<cb_ts>(1);
            if constexpr (COMPACT) {
                const uint32_t gb = GR_ADDR();
                ar::ar_send_rows(
                    get_common_arg_val<uint32_t>(7),
                    1,
                    2,
                    gb,
                    gb + get_common_arg_val<uint32_t>(142) * 4096,
                    RR_SEM(),
                    sx,
                    sy,
                    2);
            } else {
                fabric_send_tiles(32, 64, 2);
            }
            stamp<cb_ts>(2);
        }
        if constexpr (COMPACT) {
            // persistent (global) semaphore: the other chip may increment it before this program launches
            const uint32_t s_rr = RR_SEM();
            wait_sem(s_rr, 2 * get_common_arg_val<uint32_t>(7));
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_rr), 0);
            stamp<cb_ts>(3);
            noc_semaphore_inc_multicast(
                mc_addr(
                    get_common_arg_val<uint32_t>(136),
                    get_common_arg_val<uint32_t>(137),
                    get_common_arg_val<uint32_t>(138),
                    get_common_arg_val<uint32_t>(139),
                    get_semaphore(SEM_R)),
                1,
                get_common_arg_val<uint32_t>(140));
            noc_async_atomic_barrier();
        }
    }
    ts_flush<cb_ts>(a_ts, cidx);
#elif defined(COMPILE_FOR_TRISC)
    if constexpr (Role::hc) {
        compute_kernel_hw_startup(cb_p, cb_r, cb_o);
        cb_wait_front(cb_p, 1);
        cb_wait_front(cb_r, 1);
        cb_reserve_back(cb_o, 1);
        add_init(cb_p, cb_r);
        tile_regs_acquire();
        add_tiles(cb_p, cb_r, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_o);
        tile_regs_release();
        cb_push_back(cb_o, 1);
    }
#endif
}
