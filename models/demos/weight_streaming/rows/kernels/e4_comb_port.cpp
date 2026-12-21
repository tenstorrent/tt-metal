// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// EP-4 combine (ep4_layer.build_combine), port (one fabric connection: a direction of the mesh row and a link). The
// adders write partial rows into their slots of this core's ring (NSL a feeder, at its feeder index) and raise their
// flag word (rows written); the port sends every ready row of a feeder, in the adder's order, round robin over its
// feeders (the adders whose token range sends it rows; one that is done leaves the scan, so a pass costs a load a
// feeder still sending), as a fabric write into P page t S5 + CS of the home chip (the descriptor after the row: t |
// home << 16), up to PIPE packets in flight (a header each, from this port's header ring); once a packet has left
// L1, its adder's credit (rows of it retired, into its credit word for this port; one write for a run of an adder's
// packets). E4C_NB 0: the in-flight packets are retired together by a blocking flush when PIPE are out or a pass
// finds no row; 1: each is retired by the NoC's sent-write counter once it has left, without blocking. Done once
// every feeder's end word (rows + 1) is in and every row sent; then, per home it sent n rows to, one atomic
// increment by n of the home's counter for this chip (the gate core's word CS: the home pass waits for it), flushed:
// the last router waits for every write it delivered to be acknowledged first, and every row of this connection to
// that home took the same path ahead of it, so the counter counts landed rows. Start: flags and ends zeroed, then +
// 1 on every adder's semaphore 0 (the adders wait for every port's).
// E4C_PULL (L1 address of the retired counts, NA words): no credit writes; each adder reads its count from there.
// E4C_RELAY (ring reduce; E4C_R_ADDR the relay rows R, E4C_RCNT the adders' relay counters, L1): a row whose
// descriptor has bit 18 is a partial for the 1-hop relay chip (bits 16-17), written with its 16-B descriptor (the
// tag the relay's reader checks) to its R page side TX + t (pages of row + 64 B; side 0 if the relay is CS + 1, else
// 1); bits 19-22 > 0: fused with that increment of counter (side, this port's link) on
// the relay's adder at the feeder's core, after the write is acknowledged. CT_ACCESSORS: TensorAccessorArgs(R) after
// P's. Diagnostics: E4C_SYN n sends, before the go, n rows to every home this port serves (rows of the right link
// parity, into P rows the real ones overwrite later on the same path; E4C_SYN_L1: into that L1 address of the home's
// core at this port's position instead), flushed every PIPE; E4C_NOSEND: rows retired without being sent. Arguments:
// kernel_args.E4_COMB_PORT_CT / E4_COMB_PORT_RT / E4_COMB_PORT_TAIL (homes = S5 - 1).
//   CT_NA, CT_NSL, CT_SLOTB, CT_RING (L1), CT_FLAGS (L1), CT_ENDS (L1), CT_ROW_BYTES, CT_S5, CT_COUNTERS (L1 on the
//     gate core), CT_ADDER_CREDITS (L1), CT_ACCESSORS: TensorAccessorArgs(P). Defines: E4C_PIPE, E4C_NB, E4C_HDR (L1:
//     the header ring, (4 PIPE + 1) x HDRB, then 3 NA words), E4C_TX, E4C_MESH_Y (mesh rows: the route's X
//     actions follow its Y ones), E4C_SYN, E4C_SYN_L1, E4C_NOSEND.
//   RT_P_ADDR: P addr, RT_PORT: this port's index, RT_CS: CS, RT_GATE_XY: gate core NoC x | y << 8, RT_MESH_ID: dst
//     mesh id, RT_CHIPS + h: home h's chip id (0xFF none), RT_STAMPS + homes: stamps (0 start, 63 end, 10 sent rows,
//     11 cycles waiting for router space, 12 loop cycles, 13 / 14 synthetic rows' cycles / router-space wait, 15
//     cycles of passes that sent nothing, 16 cycles retiring (flush or a full pipe), 17 the router channel's slots, 18
//     its slot bytes, 19 / 20 / 21 cycles building headers / issuing sends / crediting, 22 passes, 56 port index + 1,
//     57 this core's NOC0 x | y << 8), RT_ADDERS + homes + k: adder k's NoC x | y << 8, then the fabric connection
//     args, then (RTF_*, from arg_idx) RTF_HOMES: the homes this port serves (bit mask), RTF_LINK: its link,
//     RTF_SELF_XY: its own NoC x | y << 8, RTF_NF: the feeder count, RTF_FEEDERS + j: each feeder's adder index (NA
//     words, the count's first), RTF_FEEDERS + NA: the homes it reaches the other way round the ring (bit mask).
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
using namespace tt::tt_fabric::mesh::experimental;

#ifndef E4C_PIPE
#define E4C_PIPE 3
#endif
#ifndef E4C_NB
#define E4C_NB 0
#endif
#define E4C_SYN 0
#define E4C_SYN_L1 0
#define E4C_NOSEND 0
#define E4C_PULL 0

#include "e4_join.hpp"
FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t NA = get_compile_time_arg_val(CT_NA);
    constexpr uint32_t NSL = get_compile_time_arg_val(CT_NSL);
    constexpr uint32_t SLOTB = get_compile_time_arg_val(CT_SLOTB);
    constexpr uint32_t ring = get_compile_time_arg_val(CT_RING);
    constexpr uint32_t flags = get_compile_time_arg_val(CT_FLAGS);
    constexpr uint32_t ends = get_compile_time_arg_val(CT_ENDS);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(CT_ROW_BYTES);
    constexpr uint32_t S5 = get_compile_time_arg_val(CT_S5);
    constexpr uint32_t cnt = get_compile_time_arg_val(CT_COUNTERS);
    constexpr uint32_t acred = get_compile_time_arg_val(CT_ADDER_CREDITS);
    constexpr auto pargs = TensorAccessorArgs<CT_ACCESSORS>();
#if E4C_RELAY
    constexpr auto rargs = TensorAccessorArgs<pargs.next_compile_time_args_offset()>();
    const auto rs = TensorAccessor(rargs, E4C_R_ADDR, row_bytes + 64);
#endif
    constexpr uint32_t PIPE = E4C_PIPE, HDRB = 256;
    static_assert(sizeof(PACKET_HEADER_TYPE) <= HDRB && PIPE >= 1 && PIPE <= 16);

    const auto ps = TensorAccessor(pargs, get_arg_val<uint32_t>(RT_P_ADDR), row_bytes);
    const uint32_t me_port = get_arg_val<uint32_t>(RT_PORT), CS = get_arg_val<uint32_t>(RT_CS);
    const uint32_t gxy = get_arg_val<uint32_t>(RT_GATE_XY);
    const uint16_t mesh = get_arg_val<uint32_t>(RT_MESH_ID);
    constexpr uint32_t homes = S5 - 1;
    static_assert(homes == 4 || homes == 8);
    uint8_t chip[homes];
    for (uint32_t h = 0; h < homes; ++h) {
        chip[h] = get_arg_val<uint32_t>(RT_CHIPS + h);
    }
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(RT_STAMPS + homes));
    stamps[0] = wall();
    auto adder_at = [&](uint32_t k, uint32_t addr) {
        const uint32_t v = get_arg_val<uint32_t>(RT_ADDERS + homes + k);
        return get_noc_addr(v & 0xFF, v >> 8, addr);
    };
    size_t arg_idx = RT_ADDERS + homes + NA;
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    const uint32_t hmask = get_arg_val<uint32_t>(arg_idx + RTF_HOMES),
                   my_link = get_arg_val<uint32_t>(arg_idx + RTF_LINK);
    const uint32_t self_xy = get_arg_val<uint32_t>(arg_idx + RTF_SELF_XY), NF = get_arg_val<uint32_t>(arg_idx + RTF_NF);
    (void)hmask;
    (void)my_link;
    (void)self_xy;
    conn.open();
    // (headers routed once: one a (home, packet in flight), then the counter increments')
    auto hdr = [](uint32_t h, uint32_t q) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(E4C_HDR + (h * PIPE + q) * HDRB);
    };
    for (uint32_t i = 0; i < (homes * PIPE + 1) * HDRB / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(E4C_HDR)[i] = 0;
    }
    for (uint32_t h = 0; h < homes; ++h) {
        if (chip[h] == 0xFF) {
            continue;
        }
        for (uint32_t i = 0; i < PIPE; ++i) {
            (void)fabric_set_unicast_route(hdr(h, i), chip[h], mesh);
        }
    }
    // (homes this port reaches the other way round the ring: the fabric's tie split sends them the other way, so
    // their routes leave this chip's X action flipped; every other chip on the way keeps the table's action)
    const uint32_t flip = get_arg_val<uint32_t>(arg_idx + RTF_FEEDERS + NA);
    for (uint32_t h = 0; h < homes; ++h) {
        if (!((flip >> h) & 1)) {
            continue;
        }
        for (uint32_t i = 0; i < PIPE; ++i) {
            volatile tt_l1_ptr uint8_t* a = &hdr(h, i)->route_buffer[E4C_MESH_Y + CS];
            *a = *a ^ (Routing2DCodec::ACTION_EAST | Routing2DCodec::ACTION_WEST);
        }
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* chdr = hdr(homes, 0);
    auto w = [](uint32_t addr) -> volatile tt_l1_ptr uint32_t& {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    };
    for (uint32_t k = 0; k < NA; ++k) {
        w(flags + k * 16) = 0;
        w(ends + k * 16) = 0;
    }
    const uint32_t go = get_semaphore(0);
    for (uint32_t k = 0; k < NA; ++k) {
        noc_semaphore_inc(adder_at(k, go), 1);
    }
    noc_async_atomic_barrier();
    const uint64_t cnt_noc = get_noc_addr(gxy & 0xFF, gxy >> 8, cnt + CS * 16);
    // (in L1 after the header ring: rows sent / retired an adder, the feeders still sending)
    uint32_t* sent = reinterpret_cast<tt_l1_ptr uint32_t*>(E4C_HDR + (homes * PIPE + 1) * HDRB);
    volatile tt_l1_ptr uint32_t* ret = sent + NA;  // (E4C_PULL: the adders read these)
    uint32_t* act = sent + 2 * NA;
    uint32_t* fpos = act + NA;  // (an adder's feeder index: its NSL slots in the ring)
    for (uint32_t k = 0; k < NA; ++k) {
        sent[k] = 0;
        ret[k] = 0;
    }
    for (uint32_t j = 0; j < NF; ++j) {
        act[j] = get_arg_val<uint32_t>(arg_idx + RTF_FEEDERS + j);
        fpos[act[j]] = j;
    }
    uint32_t nact = NF, nsent = 0, t_space = 0, t_idle = 0, t_ret = 0, nh[homes] = {};
    uint32_t t_hdr = 0, t_send = 0, t_cred = 0, npass = 0;
    // in-flight FIFO: the adder of each packet and the NoC's non-posted write count once it was issued
    uint32_t q_k[PIPE], q_snap[PIPE], qh = 0, qt = 0;
    const uint32_t t0 = wall();
    auto retire = [&](bool all) {  // (packets that have left L1: credit their adders)
        if (qh == qt) {
            return;
        }
        if (all) {
            const uint32_t s0 = wall();
            noc_async_writes_flushed();
            t_ret += wall() - s0;
        }
        const uint32_t c0 = wall();
        const uint32_t sc = NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT);
        uint32_t lk = NA;
        while (qh != qt && (all || static_cast<int32_t>(sc - q_snap[qh % PIPE]) >= 0)) {
            const uint32_t k = q_k[qh % PIPE];
            if (!E4C_PULL && lk != NA && lk != k) {
                noc_inline_dw_write(adder_at(lk, acred + me_port * 16), ret[lk]);
            }
            ++ret[k];
            lk = k;
            ++qh;
        }
        if (!E4C_PULL && lk != NA) {
            noc_inline_dw_write(adder_at(lk, acred + me_port * 16), ret[lk]);
        }
        t_cred += wall() - c0;
    };
    while (nact) {
        const uint32_t p0 = wall();
        ++npass;
        if constexpr (E4C_NB) {
            retire(false);
        }
        invalidate_l1_cache();
        bool any = false;
        for (uint32_t j = 0; j < nact;) {
            const uint32_t k = act[j];
            const uint32_t f = w(flags + k * 16);
            if (f <= sent[k]) {
                const uint32_t e = w(ends + k * 16);
                if (e != 0 && sent[k] + 1 == e) {
                    act[j] = act[--nact];  // (done: out of the scan)
                    continue;
                }
                ++j;
                continue;
            }
            ++j;
            while (f > sent[k] && sent[k] - ret[k] < NSL) {
                if (qt - qh == PIPE) {
                    const uint32_t s0 = wall();
                    while (qt - qh == PIPE) {
                        retire(false);
                    }
                    t_ret += wall() - s0;
                }
                const uint32_t h0 = wall();
                const uint32_t src = ring + (fpos[k] * NSL + sent[k] % NSL) * SLOTB;
                const uint32_t d = w(src + row_bytes), t = d & 0xFFFF, home = (d >> 16) & (homes - 1);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hd = hdr(home, qt % PIPE);
                uint32_t prow = 1;  // (a row of P: counted for the home's gate)
#if E4C_RELAY
                if ((d >> (homes == 8 ? 23 : 18)) & 1) {
                    // (a partial for the relay chip "home" (1 hop): R page side TX + t, side 0 if the relay is CS + 1;
                    // inc > 0: then, once the write is acknowledged, + inc on counter (side, link) of the relay's adder
                    // k: the same core and token range as this row's adder)
                    // On EP8 the original home indexes the relay page and its two link counters.
                    const uint32_t side = homes == 8 ? ((d >> 24) & 7) : (home == (CS + 1) % 4 ? 0 : 1);
                    const uint32_t inc = (d >> 19) & 15;
                    const uint64_t dst = tt::tt_fabric::addrgen_detail::get_noc_address(rs, side * E4C_TX + t, 0);
                    if (inc) {
                        hd->to_noc_fused_unicast_write_atomic_inc(
                            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                                dst, adder_at(k, E4C_RCNT + (side * 2 + my_link) * 16), inc, true},
                            row_bytes + 16);
                    } else {
                        hd->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, row_bytes + 16);
                    }
                    prow = 0;
                } else
#endif
                {
                    const uint64_t paddr = tt::tt_fabric::addrgen_detail::get_noc_address(ps, t * S5 + CS, 0);
                    const uint64_t dest = t < JOIN_KEEP ? join_page(t, CS, home, homes) : paddr;
                    const uint32_t count = JOIN_BATCH > 1 ? d >> 24 : 1;
                    if (count) {
                        hd->to_noc_fused_unicast_write_atomic_inc(
                            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dest, join_counter(t), count, true},
                            row_bytes);
                    } else {
                        hd->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dest}, row_bytes);
                    }
                }
                const uint32_t s0 = wall();
                t_hdr += s0 - h0;
                conn.wait_for_empty_write_slot();
                const uint32_t s1 = wall();
                t_space += s1 - s0;
                conn.send_current_slot_non_blocking(src, row_bytes + (prow ? 0 : 16), reinterpret_cast<uint32_t>(hd));
                t_send += wall() - s1;

                q_k[qt % PIPE] = k;
                q_snap[qt % PIPE] = noc_nonposted_writes_num_issued[noc_index];
                ++qt;
                ++sent[k];
                ++nsent;
                any = true;
                if (!E4C_NB && qt - qh == PIPE) {
                    retire(true);
                }
            }
        }
        if (!any) {
            retire(!E4C_NB);
            t_idle += wall() - p0;
        }
    }
    retire(true);
    for (uint32_t h = 0; h < homes; ++h) {
        if (nh[h] == 0) {
            continue;
        }
        while (!conn.edm_has_space_for_packet()) {
        }
        fabric_unicast_noc_unicast_atomic_inc(
            &conn, chdr, chip[h], mesh, tt::tt_fabric::NocUnicastAtomicIncCommandHeader(cnt_noc, nh[h], true));
        noc_async_writes_flushed();
    }
    conn.close();
    noc_async_full_barrier();
    stamps[10] = nsent;
    stamps[11] = t_space;
    stamps[12] = wall() - t0;
    stamps[15] = t_idle;
    stamps[16] = t_ret;
    stamps[17] = conn.num_buffers_per_channel;
    stamps[18] = conn.buffer_size_bytes;
    stamps[19] = t_hdr;
    stamps[20] = t_send;
    stamps[21] = t_cred;
    stamps[22] = npass;
    stamps[56] = me_port + 1;
    stamps[57] = my_x[0] | (my_y[0] << 8);
    stamps[63] = wall();
}
