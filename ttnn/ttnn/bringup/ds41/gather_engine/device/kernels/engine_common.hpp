// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The gather engine (deepseek_v41_flash_d_p GE.1): one launch a gather-hide region walks a static piece table (built on
// the host at the chunk's start, a DRAM buffer) and sends each piece's rows in quanta, paced by a control word the
// compute side writes (engine_signal.cpp). The send of one quantum is tt/owned_gather.py's owned send (owned_home /
// owned_port of ttnn/cpp/ttnn/operations/chunk_program) restricted to the quantum's rows; completion is counted in
// pages at the receiver, a counter a deadline slot, so a sender may stop between any two quanta.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
using namespace tt::tt_fabric;

constexpr uint32_t N = get_compile_time_arg_val(0);        // chips
constexpr uint32_t C = get_compile_time_arg_val(1);        // mesh columns
constexpr uint32_t L = get_compile_time_arg_val(2);        // links (port cores) a direction
constexpr uint32_t NS = get_compile_time_arg_val(3);       // entry slots a piece
constexpr uint32_t NW = get_compile_time_arg_val(4);       // destination-map words a piece (8 chips a word)
constexpr uint32_t B = get_compile_time_arg_val(5);        // packets a half batch
constexpr uint32_t SPIN = get_compile_time_arg_val(6);     // polls of a bounded wait
constexpr uint32_t TW = get_compile_time_arg_val(7);       // words a piece (a table page: TW x 4 bytes)
constexpr uint32_t PAYLOAD = get_compile_time_arg_val(8);  // bytes a packet slot (<= 6208, the owner's limit)
constexpr uint32_t NSLOT = get_compile_time_arg_val(9);    // deadline slots (arrival counters on the home core)
// every buffer the table names is DRAM interleaved, as the table: one accessor config, page sizes at run time
constexpr auto t_args = TensorAccessorArgs<10>();

// a piece's words (tt/gather_engine.py PIECE_WORDS)
constexpr uint32_t W_OUT = 0;   // destination buffer (every chip: the same address)
constexpr uint32_t W_R = 1;     // pages an owner slot of the destination
constexpr uint32_t W_AXIS = 2;  // 0: the group is the whole mesh (owner = chip), 1: a mesh column (owner = row)
constexpr uint32_t W_PAGE = 3;  // bytes a page (every buffer of the piece)
constexpr uint32_t W_K = 4;     // pages a packet at most
constexpr uint32_t W_Q = 5;     // pages a quantum
constexpr uint32_t W_A = 6;     // the piece's rows [a, b) (every entry's [lo, hi) inside)
constexpr uint32_t W_B = 7;
constexpr uint32_t W_READY = 8;   // ready-event bit (a region walks a piece only once its bit is in the ready mask)
constexpr uint32_t W_SLOT = 9;    // deadline slot (the arrival counter)
constexpr uint32_t W_FLAGS = 10;  // F_OOB: out of band (sent whole by the launch that names it, skipped by the walk)
constexpr uint32_t W_SRC = 11;    // NS source buffers (entry k), then NS lo, NS hi, NW map words
constexpr uint32_t W_LO = W_SRC + NS;
constexpr uint32_t W_HI = W_LO + NS;
constexpr uint32_t W_MAP = W_HI + NS;
static_assert(W_MAP + NW <= TW, "a piece's words fit a table page");
constexpr uint32_t F_OOB = 1;
// F_MCAST (deepseek_v41_flash_d_p GS.1): a whole-mesh piece (axis 0) whose every chip receives the same entry: each
// port sends its runs ONCE as its direction's branch of a 2D multicast anchored at this chip (N / S: the Y half-ring
// with E / W teeth, E / W: this row's X half-ring; a 2D torus), instead of one unicast a destination (each byte then
// crosses each tree link once: the ring all-gather's link load, ~1 / 3 of the unicasts' on an 8x4 torus)
constexpr uint32_t F_MCAST = 2;

// common args (per call): mode, gen, ready mask, upto, drained slots (a mask), tag, pieces, oob piece
constexpr uint32_t MODE_REGION = 0, MODE_DRAIN = 1;
// the control word: (gen << 2) | state, written by engine_signal.cpp on the compute side
constexpr uint32_t ST_RUN = 0, ST_BACKOFF = 1, ST_STOP = 2;

FORCE_INLINE uint32_t seg_of(volatile tt_l1_ptr uint32_t* w, uint32_t d) {
    return (w[W_MAP + d / 8] >> (4 * (d % 8))) & 0xFu;
}
FORCE_INLINE bool in_group(uint32_t axis, uint32_t d, uint32_t me) { return axis == 0 || (d % C) == (me % C); }
FORCE_INLINE uint32_t owner(uint32_t axis, uint32_t d) { return axis == 0 ? d : d / C; }
FORCE_INLINE uint32_t group_size(uint32_t axis) { return axis == 0 ? N : N / C; }

FORCE_INLINE bool wait_min(uint32_t addr, uint32_t v) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < SPIN; ++i) {
        invalidate_l1_cache();
        if (*p >= v) {
            return true;
        }
    }
    return false;
}

FORCE_INLINE void take_back(uint32_t addr, uint32_t v) {
    if (v) {
        noc_semaphore_inc(get_noc_addr(addr), 0u - v);
        noc_async_atomic_barrier();
    }
}

// DRAM banks of an interleaved buffer: page j is in the bank of page 0 again at j = banks (probe, <= 64)
template <typename A>
FORCE_INLINE uint32_t banks_of(const A& acc, uint32_t page) {
    const uint64_t a0 = acc.get_noc_addr(0);
    for (uint32_t j = 1; j <= 64; ++j) {
        if (acc.get_noc_addr(j) == a0 + page) {
            return j;
        }
    }
    return 1;
}

// runs of rows [lo, hi): blocks of nb K rows from lo; in a block, bank class b's rows first, first + nb, ... (one DRAM
// bank, contiguous in both buffers). Chunk c = block c / nb, class c % nb. (owned_common.hpp, K at run time)
FORCE_INLINE uint32_t n_chunks(uint32_t lo, uint32_t hi, uint32_t nb, uint32_t K) {
    if (hi <= lo) {
        return 0;
    }
    const uint32_t full = (hi - lo) / (nb * K), rem = (hi - lo) - full * nb * K;
    return full * nb + (rem < nb ? rem : nb);
}
FORCE_INLINE void chunk_at(
    uint32_t c, uint32_t lo, uint32_t hi, uint32_t nb, uint32_t K, uint32_t& first, uint32_t& cnt) {
    const uint32_t i0 = lo + (c / nb) * nb * K;
    const uint32_t end = i0 + nb * K < hi ? i0 + nb * K : hi;
    first = i0 + c % nb;
    cnt = (end - first + nb - 1) / nb;
}

// true: stop the walk (this launch's STOP, or a back-off that outlasted the bounded wait); false: go on
FORCE_INLINE bool stop_now(uint32_t ctl_addr, uint32_t gen) {
    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctl_addr);
    for (uint32_t i = 0; i < SPIN; ++i) {
        invalidate_l1_cache();
        const uint32_t c = *ctl;
        if ((c >> 2) != (gen & 0x3FFFFFFFu)) {
            return false;  // (no word for this launch yet: run)
        }
        const uint32_t s = c & 3u;
        if (s == ST_STOP) {
            return true;
        }
        if (s != ST_BACKOFF) {
            return false;
        }
    }
    return true;
}

FORCE_INLINE void load_piece(uint32_t table, uint32_t p, uint32_t desc) {
    const auto T = TensorAccessor(t_args, table, TW * 4);
    noc_async_read(T.get_noc_addr(p), desc, TW * 4);
    noc_async_read_barrier();
}

// The walk of one launch (both kernels): the out-of-band piece whole first, then the table's pieces a quantum at a
// time, each piece's progress (quanta sent) per core in the table's progress page of this core (page ``pbase + ci``,
// zeroed by the host's table write at the chunk's start; read at the launch's start, written back at its end: the MoE
// between the regions owns the gather column's L1). Every quantum goes to the FIRST piece in table order that is not
// done and (region) whose ready bit is in the mask. Region, lookahead off (GE.1): the walk stops at the first not-done
// piece that is not ready (strict table order). Region, lookahead on (GZ.1, OV-108): such a piece is passed over and
// the next ready one walked (table order stays the priority: a ready piece always goes before a later one; a started
// quantum completes). The control word's STOP is checked before every quantum. Drain: every piece before ``upto``.
// Device readiness (GZ.1, lookahead bit 1): the ready word (GE.1's cursor semaphore, written by a signal launch in
// queue order on the compute side: (gen & 0xFFFFFF) << 8 | bits) adds its bits 0-7 to the launch's mask while it
// carries this launch's generation (read before every quantum's choice). No new wait: a walk with nothing ready ends,
// as GE.1's.
constexpr uint32_t MAXPIECE = 32;  // (table pieces at most: tt/gather_engine.MAXP <= 32; a progress page holds them)
template <typename Q>
FORCE_INLINE void walk(
    uint32_t table, uint32_t ctl_addr, uint32_t rdy_addr, uint32_t ci, uint32_t desc, uint32_t scratch, Q&& quantum) {
    const uint32_t mode = get_common_arg_val<uint32_t>(0);
    const uint32_t gen = get_common_arg_val<uint32_t>(1);
    const uint32_t ready = get_common_arg_val<uint32_t>(2);
    const uint32_t upto = get_common_arg_val<uint32_t>(3);
    const uint32_t np0 = get_common_arg_val<uint32_t>(6);
    const uint32_t oob = get_common_arg_val<uint32_t>(7);
    const uint32_t look = get_common_arg_val<uint32_t>(8) & 1u;
    const bool dyn = (get_common_arg_val<uint32_t>(8) & 2u) != 0 && mode == MODE_REGION;
    volatile tt_l1_ptr uint32_t* rdyp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_addr);
    auto ready_now = [&]() -> uint32_t {
        if (!dyn) {
            return ready;
        }
        invalidate_l1_cache();
        const uint32_t rw = *rdyp;
        return (rw >> 8) == (gen & 0xFFFFFFu) ? (ready | (rw & 0xFFu)) : ready;
    };
    const uint32_t pbase = get_common_arg_val<uint32_t>(9);
    const uint32_t np = np0 < MAXPIECE ? np0 : MAXPIECE;
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(desc);
    if (oob < np) {
        load_piece(table, oob, desc);
        const uint32_t a = w[W_A], b = w[W_B], Qn = w[W_Q] ? w[W_Q] : 1;
        for (uint32_t qa = a; qa < b; qa += Qn) {
            quantum(w, qa, qa + Qn < b ? qa + Qn : b);
        }
    }
    // the pieces' ready bits and quantum counts (0: out of band / empty), and this core's progress
    // (L1 scratch, 3 x MAXPIECE words: progress (the page image), ready bits, quantum counts)
    volatile tt_l1_ptr uint32_t* prog = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    volatile tt_l1_ptr uint32_t* rbit = prog + MAXPIECE;
    volatile tt_l1_ptr uint32_t* nq = rbit + MAXPIECE;
    for (uint32_t p = 0; p < np; ++p) {
        load_piece(table, p, desc);
        const uint32_t a = w[W_A], b = w[W_B], Qn = w[W_Q] ? w[W_Q] : 1;
        rbit[p] = w[W_READY];
        nq[p] = ((w[W_FLAGS] & F_OOB) != 0 || b <= a) ? 0 : (b - a + Qn - 1) / Qn;
    }
    const auto T = TensorAccessor(t_args, table, TW * 4);
    noc_async_read(T.get_noc_addr(pbase + ci), scratch, MAXPIECE * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t loaded = 0xFFFFFFFFu;
    while (true) {
        uint32_t sel = np;
        const uint32_t rd = ready_now();
        for (uint32_t p = 0; p < np; ++p) {
            if (mode != MODE_REGION && p >= upto) {
                break;
            }
            if (prog[p] >= nq[p]) {
                continue;
            }
            if (mode == MODE_REGION && ((rd >> rbit[p]) & 1u) == 0) {
                if (look) {
                    continue;
                }
                break;
            }
            sel = p;
            break;
        }
        if (sel >= np) {
            break;
        }
        if (mode == MODE_REGION && stop_now(ctl_addr, gen)) {
            break;
        }
        if (loaded != sel) {
            load_piece(table, sel, desc);
            loaded = sel;
        }
        const uint32_t a = w[W_A], b = w[W_B], Qn = w[W_Q] ? w[W_Q] : 1;
        const uint32_t qa = a + prog[sel] * Qn;
        quantum(w, qa, qa + Qn < b ? qa + Qn : b);
        prog[sel] = prog[sel] + 1;
    }
    noc_async_write(scratch, T.get_noc_addr(pbase + ci), MAXPIECE * 4);
    noc_async_write_barrier();
}
