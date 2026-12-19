// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common.hpp"

#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;
constexpr uint32_t W = get_compile_time_arg_val(0);
constexpr uint32_t NL = get_compile_time_arg_val(1);
constexpr uint32_t FABRIC = get_compile_time_arg_val(2);
constexpr uint32_t IDS_SEG = get_compile_time_arg_val(3);  // bytes an ids packet
constexpr uint32_t B = get_compile_time_arg_val(4);        // rows a packet (RPP)
constexpr uint32_t RPP = B;
constexpr uint32_t PKT = get_compile_time_arg_val(5);     // inbox page = a full packet (RPP windows)
constexpr uint32_t META_P = get_compile_time_arg_val(6);  // meta pages a source region
constexpr uint32_t REGION = get_compile_time_arg_val(7);  // pages a source region (meta + entries)
constexpr auto in_args = TensorAccessorArgs<8>();
constexpr auto all_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
constexpr auto ib_args = TensorAccessorArgs<all_args.next_compile_time_args_offset()>();

inline void route_to(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint32_t node) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, static_cast<uint16_t>(node & 0xFFFF), static_cast<uint16_t>(node >> 16));
#else
#error "the engram exchange needs a 2D fabric"
#endif
}

void kernel_main() {
    size_t a = 0;
    const uint32_t ids_in = get_arg_val<uint32_t>(a++);
    const uint32_t ids_all = get_arg_val<uint32_t>(a++);
    const uint32_t inbox = get_arg_val<uint32_t>(a++);
    const uint32_t my_q = get_arg_val<uint32_t>(a++);
    const uint32_t my_r = get_arg_val<uint32_t>(a++);
    const uint32_t hub_xy = get_arg_val<uint32_t>(a++);
    const uint32_t ids_sem = get_arg_val<uint32_t>(a++);
    const uint32_t rows_sem = get_arg_val<uint32_t>(a++);
    const uint32_t done_sem = get_arg_val<uint32_t>(a++);
    const uint32_t n_hash = get_arg_val<uint32_t>(a++);
    const uint32_t req_sem = get_arg_val<uint32_t>(a++);
    const uint32_t early_sem = get_arg_val<uint32_t>(a++);
    const uint32_t count_hash = get_arg_val<uint32_t>(a++);
    const size_t hash_xy = a;
    a += n_hash;
    const uint32_t n_node = get_arg_val<uint32_t>(a++);  // fabric node of every chip (mesh << 16 | chip)
    const size_t nodes = a;
    a += n_node;
    const uint32_t n_peer = get_arg_val<uint32_t>(a++);  // column peers I send my ids to (chip indices)
    const size_t peers = a;
    a += n_peer;
    const uint32_t n_mine = get_arg_val<uint32_t>(a++);  // destination chips I serve
    const size_t mine = a;
    a += n_mine;
    const auto IN = TensorAccessor(in_args, ids_in, W * 4);
    const auto ALL = TensorAccessor(all_args, ids_all, W * 4);
    cb_reserve_back(1, 1);
    const uint32_t buf = (get_write_ptr(1) + 63) & ~63u;  // used for IDs, then request lists
    const uint32_t hx = hub_xy >> 16, hy = hub_xy & 0xFFFF;
    const uint64_t rows_noc = get_noc_addr(hx, hy, rows_sem);
    const uint32_t items_base = get_write_ptr(0);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = nullptr;
    WorkerToFabricEdmSender conn;
    if constexpr (FABRIC) {
        conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        hdr = PacketHeaderPool::allocate_header();
        conn.open();
        // my mesh row's ids to the column peers whose route starts on my port
        if (n_peer) {
            noc_async_read(IN.get_noc_addr(0), buf, W * 4);
            noc_async_read_barrier();
            const uint64_t ids_noc = get_noc_addr(hx, hy, ids_sem);
            for (uint32_t i = 0; i < n_peer; ++i) {
                route_to(hdr, get_arg_val<uint32_t>(nodes + get_arg_val<uint32_t>(peers + i)));
                for (uint32_t off = 0; off < W * 4; off += IDS_SEG) {
                    const uint32_t bytes = (W * 4 - off) < IDS_SEG ? (W * 4 - off) : IDS_SEG;
                    const uint64_t dst = ALL.get_noc_addr(my_r, off);
                    if (off + bytes >= W * 4) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{dst, ids_noc, 1, true}, bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(buf + off, bytes, reinterpret_cast<uint32_t>(hdr));
                    noc_async_writes_flushed();
                }
            }
        }
    }
    const uint32_t done = get_semaphore(done_sem);
    const bool ok = wait_min(done, count_hash * 2);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done), 0);
    const auto IB = TensorAccessor(ib_args, inbox, PKT);
    const uint32_t meta = buf;  // four lists for one owner
    volatile tt_l1_ptr uint32_t* mv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta);

    // Group packets share a destination. Rotate four headers before waiting for reuse.
    constexpr uint32_t NH = 4;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* row_headers[NH];
    if constexpr (FABRIC) {
        for (uint32_t h = 0; h < NH; ++h) {
            row_headers[h] = PacketHeaderPool::allocate_header();
        }
    }
    auto send = [&](uint32_t d, uint32_t page, uint32_t src, uint32_t bytes, bool last, uint64_t signal) {
        const uint64_t dst = IB.get_noc_addr(page);
        if constexpr (FABRIC) {
            noc_async_writes_flushed();  // (the header's previous packet left L1 before it is rewritten)
            route_to(hdr, get_arg_val<uint32_t>(nodes + d));
            if (last) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, signal, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
        } else {
            noc_async_write(src, dst, bytes);
            noc_async_write_barrier();
            if (last) {
                noc_semaphore_inc(signal, 1);
                noc_async_atomic_barrier();
            }
        }
    };
    // First half of the exchange. A descriptor packs the owner in bits 0..5
    // and two 12-bit records (count, first slot, second slot). Lists contain
    // bank and byte offsets in token order. Group parity identifies the slot.
    const uint64_t req_noc = get_noc_addr(hx, hy, req_sem);
    for (uint32_t m = 0; m < n_mine; ++m) {
        const uint32_t desc = get_arg_val<uint32_t>(mine + m);
        const uint32_t d = desc & 63u;
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t l = g / 2;
            const uint32_t record = desc >> (6 + 12 * l);
            const uint32_t first = (record >> 2) & 31u;
            const uint32_t which = (g ^ first) & 1u;
            // One fixed-stride request per owner. Unused groups must have a zero count.
            mv[g * REQUEST_WORDS] = 0;
            if (ok && which < (record & 3u)) {
                const uint32_t slot = (record >> (2 + 5 * which)) & 31u;
                const uint32_t xy = get_arg_val<uint32_t>(hash_xy + slot);
                const uint32_t addr = items_base + (l * 3 + d % 3) * REQUEST_BYTES;
                noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFF, addr), meta + g * REQUEST_BYTES, REQUEST_BYTES);
            }
        }
        noc_async_read_barrier();
        send(d, my_q * REGION, meta, 4 * REQUEST_BYTES, true, req_noc);
        noc_async_writes_flushed();
    }
    noc_async_writes_flushed();
    for (uint32_t wave = 0; wave < 2u; ++wave) {
        // Second half. Read exactly the requested rows. Their final positions
        // follow the request order, so no return-side index parsing is needed.
        for (uint32_t m = 0; m < n_mine; ++m) {
            const uint32_t cur = get_arg_val<uint32_t>(mine + m) & 63u;
            if constexpr (FABRIC) {
                for (uint32_t h = 0; h < NH; ++h) {
                    route_to(row_headers[h], get_arg_val<uint32_t>(nodes + cur));
                }
            }
            for (uint32_t g = 1; g <= 4; ++g) {
                cb_wait_front(2, 1);
                const uint32_t head = (get_read_ptr(2) + 63) & ~63u;
                const uint32_t previous = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(head);
                for (uint32_t j = 0; j < previous; j += RPP) {
                    const uint32_t n = previous - j < RPP ? previous - j : RPP;
                    const uint32_t page =
                        my_q * REGION + META_P + ((g - 1) * RESPONSE_ROWS + (wave ? PREFIX_ROWS : 0) + j) / RPP;
                    const uint32_t src = head + 64 + j * STAGE_BYTES;
                    if constexpr (FABRIC) {
                        const uint32_t index = (j / RPP) % NH;
                        if (j && !index) {
                            noc_async_writes_flushed();
                        }
                        auto packet = row_headers[index];
                        packet->to_noc_unicast_write(NocUnicastCommandHeader{IB.get_noc_addr(page)}, n * STAGE_BYTES);
                        conn.wait_for_empty_write_slot();
                        conn.send_current_slot_non_blocking(src, n * STAGE_BYTES, reinterpret_cast<uint32_t>(packet));
                    } else {
                        noc_async_write(src, IB.get_noc_addr(page), n * STAGE_BYTES);
                    }
                }
                // Local completion is an atomic following the writes, so await acknowledgement.
                if constexpr (FABRIC) {
                    noc_async_writes_flushed();
                } else {
                    noc_async_write_barrier();
                }
                cb_pop_front(2, 1);
            }
            uint64_t completion = rows_noc;
            if (!wave) {
                completion = get_noc_addr(hx, hy, early_sem);
            }
            send(cur, (my_q + 1) * REGION - 1, meta, 64, true, completion);
            noc_async_writes_flushed();
        }
    }
    if constexpr (FABRIC) {
        conn.close();
    }
}
