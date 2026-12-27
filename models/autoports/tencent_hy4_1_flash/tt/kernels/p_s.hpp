// Prefill, shuffle: L1 control words (offsets from the arena's address, the same on all cores). Counters only ever count up.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
// ARR: packets landed on this core; EXP: how many the shuffles so far expected; READY: peers that entered (lane cores), WANT as EXP
enum : uint32_t { S_ARR = 0x00, S_EXP = 0x10, S_READY = 0x20, S_WANT = 0x30, S_HEAD = 0x40, S_TAIL = 0x50, S_TABLE = 0x60, S_NOTE = 0x80, S_STAMP = 0xC0, S_HDRS = 0x400, S_HDRS_END = 0xC00 };
// Two exchanges in one program with the boundary between them (p_be_rd.cpp): ARR2, EXP2 as ARR and EXP for the second one; SEQ: how many
// such programs this core has seen; FLAG: on the lane cores a word per core, how often that core's outputs were ready. CNT: how often
// a path was taken, read by the tests: runs of the second exchange 0 ready when their turn came, 1 waited for, 2 asked for while packets of
// the first were still in this lane's ring; 3 cores that had packets of the second before their first was complete; 4 a peer was not
// there yet; 5 the ring was full. One RISC writes each
enum : uint32_t { S_ARR2 = 0x160, S_EXP2 = 0x170, S_SEQ = 0x180, S_CNT = 0x190, S_FLAG = 0x200 };
#ifndef S_PACKET
#define S_PACKET 4096  // tt/prefill/shuffle.py PKT
#endif
constexpr uint32_t S_MORE = 1 << 25, S_PKT = S_PACKET;
#ifdef S_RING
constexpr uint32_t S_SLOTS = S_RING;  // tests: a ring that is full after so many packets
#else
constexpr uint32_t S_SLOTS = 65536 / S_PKT;
#endif
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
