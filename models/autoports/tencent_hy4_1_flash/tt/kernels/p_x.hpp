// Prefill, experts stage: L1 map (offsets from one address that is the same on all cores) and helpers. Defines from the host:
// PT tokens, PCAP tokens per task, PNI index cores, PW worker cores, PSLOTS weight slots, PXH/PACC/PINB/PRING region offsets.
//
// Workers 0..PNI-1 sort the ids: core i has tokens i*n..i*n+n (n = PT / PNI) and leaves one entry {token, weight} per use,
// sorted by expert. Core e % PNI adds up expert e. Worker 0 cuts experts into tasks of at most PCAP tokens, sorts them by
// size and multicasts the list; workers take the next task with an atomic add. A bank-side reader core sends each slice of
// an expert (one per bank) into a slot of the worker; sums go row by row into the inbox of token t's adder, core t % 32.
#pragma once
#include <cstdint>

constexpr uint32_t TOPK = 16, NE = 512, NR = 32, NHOME = 110, ROWB = 3072, EXPERT = 124416, BURST = 16384;
constexpr uint32_t XB = (EXPERT + BURST - 1) / BURST, LAST = EXPERT - (XB - 1) * BURST, STOP = 0xffff, INBOX = 32, HDRS = 8, HDRB = 1024;
enum : uint32_t {
    C_ROWS = 0x00, C_SCHED = 0x10, C_LIST = 0x20, C_TICKET = 0x30, C_RET = 0x40, C_FREED = 0x50, C_ONE = 0x60, C_HEAD = 0x70,
    FLAGS = 0x80, STAMPS = 0x100, LIST = 0x200, OWNIN = 0x1E00, OWNROW = 0x2600, MAIL = 0x2E00, TOTIN = 0x3000, TOTOUT = 0x3400,
    STAGE = 0x3480, OWNOUT = 0x3800, HDR = 0x4000, SCR = 0x6000, BRET = 0x7000, BTRL = 0x7200, COORD = 0x7400, HLAND = 0x7800 /* [32] x 16 */, ENT = 0x8000, IDS = 0xC000, WTS = 0xE000
};
// reader 0: the task counter; sums over the tasks done of their numbers and of the squares; workers that have reported
enum : uint32_t { C_TASK = C_SCHED, C_SUM = C_ROWS, C_SQ = C_RET, C_ENDS = C_FREED };
// adders: C_TICKET counts contributions handed out, C_HEAD those added; inbox trailers behind the rows
constexpr uint32_t PTRL = PINB + INBOX * ROWB;

inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline volatile uint16_t* W16(uint32_t a) { return reinterpret_cast<volatile uint16_t*>(a); }
inline volatile uint32_t* hdr(uint32_t base, uint32_t t) { return W32(base + HDR + (t % HDRS) * HDRB); }  // seq, units, tokens, -; weights; tokens
constexpr uint32_t H_W = 16, H_T = H_W + 4 * PCAP;
static_assert(H_T + 2 * PCAP <= HDRB);
static_assert(PT * TOPK * 8 / PNI <= IDS - ENT && PT * TOPK * 2 / PNI <= WTS - IDS && PT * TOPK * 4 / PNI <= 0x4000);

#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
inline uint64_t at(uint32_t base, uint32_t i, uint32_t addr) {  // i: 0.. home cores, 110.. readers, 142.. workers
    const uint32_t c = W32(base + COORD)[i];
    return get_noc_addr(c & 0xff, c >> 8, addr);
}
constexpr uint32_t RD = NHOME, WK = NHOME + NR;
inline void wait_eq(uint32_t a, uint32_t v) {  // also drops what the cache holds of the data behind the word
    do invalidate_l1_cache();
    while (*W32(a) != v);
}
// adds 1 at `to`; the value before lands in this core's L1 at ret, before the atomics' barrier passes. `to` must be on a core that has
// no atomic of its own under way on this NoC: the write of that one's answer into its L1 is an atomic too, and a request served in the
// same cycles can be answered with the word at that address instead of its own (Blackhole; tt-isa-documentation,
// WormholeB0/NoC/Atomics.md, "a response can carry the wrong Result"). The reader cores issue none in this stage: PREFILL.md.
inline void fetch_add(uint64_t to, uint32_t ret) {
    noc_fast_atomic_increment<noc_mode, true>(noc_index, write_at_cmd_buf, to, NOC_UNICAST_WRITE_VC, 1, 31, false, false, ret);
}
inline void fetch_add_end() {
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
}
// reader 0, when its slices are out: was every task done once? If not the stage must not end: wrong sums would go on. The stop shows on
// the host as a timeout; STAMPS + 25: {1, sum, squares, tasks}
inline void check_tasks(uint32_t B) {
    wait_eq(B + C_ENDS, PW);
    const uint32_t n = W32(B + LIST)[0];
    uint32_t sum = 0, sq = 0;
    for (uint32_t t = 0; t < n; ++t) sum += t, sq += t * t;
    if (*W32(B + C_SUM) == sum && *W32(B + C_SQ) == sq) return;
    volatile uint32_t* st = W32(B + STAMPS + 25 * 4);
    st[1] = *W32(B + C_SUM); st[2] = *W32(B + C_SQ); st[3] = n; st[0] = 1;
    for (;;) invalidate_l1_cache();
}
#endif
