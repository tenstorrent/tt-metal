// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// EP-4 pre-sum (ep4_layer.build_combine), adder writer (NCRISC, NOC1: L1 transfers and posted DRAM writes). Per run of
// the core's range with count > 0, in order (group token g = home TX + t), its packed partial (the first row bytes of
// the 4 tiles in CB 16):
//   - home == CS (this chip's column): to P page t S5 + CS of this chip's P (posted);
//   - else: to this adder's slot of the port for (direction of home, link g & 1): the row plus a descriptor word
//     (t | home << 16) after it, in one write, then the port's flag word for this adder (rows written, same command
//     buffer: it lands after the row); a slot is reused once the port's credit (rows it sent) allows (NSL slots).
// Start: this core's credit words zeroed, then the ports' go (semaphore 0 reaches NPORT: each port zeroed its words).
// End: each port's end word for this adder = rows sent to it + 1; once the compute's last page (CB 17) is in, TAB_FLAG
// = 0 for the next launch; the posted writes' fence (an acknowledged 4-B write into every DRAM bank).
// Arguments: kernel_args.E4_COMB_WR_CT / E4_COMB_WR_RT (nports = 2 (S5 - 1)).
//   CT_TX, CT_ROW_BYTES, CT_TAB (L1), CT_TAB_FLAG, CT_NPORT, CT_NSL, CT_SLOTB, CT_PORT_RING (L1), CT_PORT_FLAGS (L1,
//     16 B an adder), CT_PORT_ENDS (L1, 16 B an adder), CT_CREDITS (L1 here, 16 B a port), CT_S5, CT_SCRATCH (L1, 16 B
//     a port + 16), CT_ACCESSORS: TensorAccessorArgs(P), (fence).
//   RT_ME, RT_A, RT_NT, RT_CS, RT_P_ADDR, RT_FENCE_ADDR, RT_STAMPS: stamps (7 credit wait cycles, 8 row wait cycles,
//     56 me + 1, 57 this core's NOC0 x | y << 8 (its NoC node id), 58 end, 59 go: the ports' go and the run table
//     in), RT_PORTS + 2 h + l: the port index for home h on link l (0xFF: none), RT_PORT_XY + nports + p: port p's NoC
//     x | y << 8, RT_ALT_PORTS + nports + 2 h + l: the port the other way round the ring for home h on link l (0xFF:
//     none; the tokens with bit 1 set go there), RT_FEEDERS + 2 nports + p: this adder's feeder index in port p (its
//     slots in the port's ring). E4C_LSEL 1: the link is (me >> 2 ^ me) & 1, not
//     the token's parity (aperm 1 gives adder me a range of home me % 4), E4C_PULL (the ports' retired counts, L1):
//     the credit is read from the port, not written by it, and with split the odd tokens go the other way.
// E4C_RELAY RB (ring reduce, no split): the rows of the opposite home go to the port toward its relay (relay_of in
//     e4_lists.cpp) on link (g >> 1) & 1 (E4C_LSEL: the adder's), descriptor t | relay << 16 | 1 << 18 | inc << 19,
//     inc the relay counter's increment (every RB-th row of a (relay, link) and its last; else 0).
#include "api/dataflow/dataflow_api.h"
#if E8_RELAY
#include "e8_relay.hpp"
#endif

#define E4C_LSEL 0
#define E4C_PULL 0
#define E4C_RTAG 0x5E1A7A6Du

#include "e4_join.hpp"
FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t TX = get_compile_time_arg_val(CT_TX);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(CT_ROW_BYTES);
    constexpr uint32_t tab = get_compile_time_arg_val(CT_TAB);
    constexpr uint32_t tab_flag = get_compile_time_arg_val(CT_TAB_FLAG);
    constexpr uint32_t NPORT = get_compile_time_arg_val(CT_NPORT);
    constexpr uint32_t NSL = get_compile_time_arg_val(CT_NSL);
    constexpr uint32_t SLOTB = get_compile_time_arg_val(CT_SLOTB);
    constexpr uint32_t pring = get_compile_time_arg_val(CT_PORT_RING);
    constexpr uint32_t pflags = get_compile_time_arg_val(CT_PORT_FLAGS);
    constexpr uint32_t pends = get_compile_time_arg_val(CT_PORT_ENDS);
    constexpr uint32_t cred = get_compile_time_arg_val(CT_CREDITS);
    constexpr uint32_t S5 = get_compile_time_arg_val(CT_S5);
    constexpr uint32_t scr = get_compile_time_arg_val(CT_SCRATCH);
    constexpr auto pargs = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto fargs = TensorAccessorArgs<pargs.next_compile_time_args_offset()>();
    constexpr uint32_t out_cb = tt::CBIndex::c_16, done_cb = tt::CBIndex::c_17, TPR = 4;
    static_assert(NPORT <= 8 && SLOTB >= row_bytes + 16);

    const uint32_t me = get_arg_val<uint32_t>(RT_ME), a = get_arg_val<uint32_t>(RT_A),
                   nt = get_arg_val<uint32_t>(RT_NT);
    const uint32_t CS = get_arg_val<uint32_t>(RT_CS);
    const auto ps = TensorAccessor(pargs, get_arg_val<uint32_t>(RT_P_ADDR), row_bytes);
    const auto fs = TensorAccessor(fargs, get_arg_val<uint32_t>(RT_FENCE_ADDR), 64);
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(RT_STAMPS));
    auto w = [](uint32_t addr) -> volatile tt_l1_ptr uint32_t& {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    };
    // Runtime tables: 2 ports per home, 8 coordinates, 2 alternate
    // ports per home, then 8 feeder indices. S5 includes the shared slot.
    constexpr uint32_t nports = 2 * (S5 - 1);
    auto port_at = [&](uint32_t pi, uint32_t addr) {
        const uint32_t v = get_arg_val<uint32_t>(RT_PORT_XY + nports + pi);
        return get_noc_addr(v & 0xFF, v >> 8, addr);
    };
    uint32_t fidx[8];
    for (uint32_t pi = 0; pi < NPORT; ++pi) {
        for (uint32_t q = 0; q < 4; ++q) {
            w(cred + pi * 16 + q * 4) = 0;
        }
        fidx[pi] = get_arg_val<uint32_t>(RT_FEEDERS + 2 * nports + pi);
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NPORT);
    while (w(tab_flag) == 0) {
        invalidate_l1_cache();
    }
    const uint32_t t_go = wall();
    uint32_t seq[8] = {};
#if E8_RELAY
    // One home per adder. Count per outgoing neighbor and link so the
    // last short batch flushes without depending on another home's rows.
    auto rel_lk = [&](uint32_t g) { return E4C_LSEL ? ((me >> 2) ^ me) & 1 : (g >> 1) & 1; };
    auto rel_b = [&](uint32_t dst, uint32_t g) { return (dst == ((CS + 1) & 7) ? 0 : 2) + rel_lk(g); };
    uint32_t rtot[4] = {}, rsent[4] = {}, rlast[4] = {};
    for (uint32_t i = 0; i < nt; ++i) {
        const uint32_t g = a + i, h = g / TX, dst = e8_parent(CS, h, g % TX);
        if (dst != h && w(tab + i * 128 + 4)) {
            ++rtot[rel_b(dst, g)];
        }
    }
#elif E4C_RELAY
    // (ring reduce: this chip's partials of the opposite home go to its relay, the neighbour relay_of(home, t), on
    // link lk; per (relay, link) every E4C_RELAY-th row and the last carry the relay's counter increment (the rows
    // since the previous one), so the relay's reader waits on whole batches)
    const uint32_t opp = (CS + 2) % 4;
    auto rel_of = [&](uint32_t t) { return (opp + 1 + 2 * (t & 1)) % 4; };
    auto rel_lk = [&](uint32_t g) { return E4C_LSEL ? ((me >> 2) ^ me) & 1 : (g >> 1) & 1; };
    auto rel_b = [&](uint32_t g) { return (rel_of(g % TX) == (CS + 1) % 4 ? 0 : 2) + rel_lk(g); };
    uint32_t rtot[4] = {}, rsent[4] = {}, rlast[4] = {};
    for (uint32_t i = 0; i < nt; ++i) {
        if (w(tab + i * 128 + 4) != 0 && (a + i) / TX == opp) {
            ++rtot[rel_b(a + i)];
        }
    }
#endif
#if JOIN_BATCH > 1
    // Each slice has exactly one home. Only adjacent ranks send final
    // partials. Batch by receiving worker AND link to preserve ordering.
    const uint32_t h = a / TX;
    const bool final_sender = (h + 1) % (S5 - 1) == CS || (CS + 1) % (S5 - 1) == h;
    if (final_sender) {
        constexpr uint32_t chunk = JOIN_BATCH * JOIN_FAN;
        for (uint32_t base = 0; base < nt; base += chunk) {
            uint32_t last[2 * JOIN_FAN] = {}, count[2 * JOIN_FAN] = {};
            for (uint32_t i = base; i < nt && i < base + chunk; ++i) {
                if (!w(tab + i * 128 + 4)) {
                    continue;
                }
                uint32_t link = ((a + i) >> (S5 == 9 ? 1 : 0)) & 1;
                uint32_t k = (i % JOIN_FAN) * 2 + link;
                last[k] = i;
                ++count[k];
                w(tab + i * 128 + 116) = 0;
            }
            for (uint32_t k = 0; k < 2 * JOIN_FAN; ++k) {
                if (count[k]) {
                    w(tab + last[k] * 128 + 116) = count[k];
                }
            }
        }
    }
#endif
    uint32_t t_cred = 0, t_row = 0;
    for (uint32_t i = 0; i < nt; ++i) {
        if (w(tab + i * 128 + 4) == 0) {
            continue;
        }
        const uint32_t g = a + i, home = g / TX, t = g % TX;
        uint32_t s0 = wall();
        cb_wait_front(out_cb, TPR);
        t_row += wall() - s0;
        const uint32_t src = get_read_ptr(out_cb);
        if (home == CS) {
            const uint64_t dst = t < JOIN_KEEP ? join_page(t, CS, CS, S5 - 1) : ps.get_noc_addr(t * S5 + CS);
            noc_async_write(src, dst, row_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(join_counter(t), 1);
        } else {
#if E8_RELAY
            const uint32_t dst = e8_parent(CS, home, t);
            const uint32_t pi = get_arg_val<uint32_t>(RT_PORTS + 2 * dst + rel_lk(g));
            uint32_t desc = t | dst << 16;
            if (dst != home) {
                const uint32_t b = rel_b(dst, g), k = ++rsent[b];
                const uint32_t inc = k % E4C_RELAY == 0 || k == rtot[b] ? k - rlast[b] : 0;
                if (inc) {
                    rlast[b] = k;
                }
                // 16:18 next rank, 19:22 increment, 23 relay, 24:26 original home.
                desc |= (inc << 19) | (1u << 23) | (home << 24);
            }
#elif E4C_RELAY
            uint32_t pi, desc;
            if (home == opp) {
                const uint32_t b = rel_b(g), k = ++rsent[b];
                const uint32_t inc = k % E4C_RELAY == 0 || k == rtot[b] ? k - rlast[b] : 0;
                rlast[b] = inc ? k : rlast[b];
                pi = get_arg_val<uint32_t>(RT_PORTS + 2 * rel_of(t) + rel_lk(g));
                desc = t | rel_of(t) << 16 | 1u << 18 | inc << 19;
            } else {
                pi = get_arg_val<uint32_t>(RT_PORTS + 2 * home + (E4C_LSEL ? ((me >> 2) ^ me) & 1 : g & 1));
                desc = t | home << 16;
            }
#else
            // (the opposite chip's rows: every other pair of tokens to the port the other way round the ring, if any)
#if E4C_LSEL
            const uint32_t lk = ((me >> 2) ^ me) & 1, other = g & 1;
#else
            const uint32_t lk = g & 1, other = (g >> 1) & 1;
#endif
            const uint32_t alt = get_arg_val<uint32_t>(RT_ALT_PORTS + nports + 2 * home + lk);
            const uint32_t pi = alt != 0xFF && other ? alt : get_arg_val<uint32_t>(RT_PORTS + 2 * home + lk);
            const uint32_t desc = t | home << 16;
#endif
            const uint32_t n = seq[pi];
            s0 = wall();
            while (n >= NSL && w(cred + pi * 16) + NSL <= n) {
                invalidate_l1_cache();
            }
            t_cred += wall() - s0;
#if JOIN_BATCH > 1
            // The high byte is unused on final sends. Preserve relay tags.
            w(src + row_bytes) = final_sender ? desc | (w(tab + i * 128 + 116) << 24) : desc;
#else
            w(src + row_bytes) = desc;
#endif
#if E4C_RELAY
            w(src + row_bytes + 4) = E4C_RTAG;  // (a relayed row's tag, e4_comb_rd.cpp)
#endif
            noc_async_write(src, port_at(pi, pring + (fidx[pi] * NSL + n % NSL) * SLOTB), row_bytes + 16);
            w(scr + pi * 16) = n + 1;
            noc_async_write(scr + pi * 16, port_at(pi, pflags + me * 16), 4);
            noc_async_writes_flushed();
            seq[pi] = n + 1;
        }
        cb_pop_front(out_cb, TPR);
    }
    noc_async_atomic_barrier();
    for (uint32_t pi = 0; pi < NPORT; ++pi) {
        w(scr + pi * 16) = seq[pi] + 1;
        noc_async_write(scr + pi * 16, port_at(pi, pends + me * 16), 4);
    }
    noc_async_writes_flushed();
    cb_wait_front(done_cb, 1);
    cb_pop_front(done_cb, 1);
    w(tab_flag) = 0;
    noc_async_posted_writes_flushed();
    for (uint32_t b = 0; b < NUM_DRAM_BANKS; ++b) {
        noc_async_write(scr + NPORT * 16, fs.get_noc_addr(b), 4);
    }
    noc_async_write_barrier();
    stamps[7] = t_cred;
    stamps[8] = t_row;
    stamps[56] = me + 1;
    stamps[57] = my_x[0] | (my_y[0] << 8);
    stamps[59] = t_go;
    stamps[58] = wall();
}
