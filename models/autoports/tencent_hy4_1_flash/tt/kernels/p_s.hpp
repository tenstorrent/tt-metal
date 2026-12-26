// Prefill, shuffle: L1 control words (offsets from the arena's address, the same on all cores). Counters only ever count up.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
// ARR: packets landed on this core; EXP: how many the shuffles so far expected; READY: peers that entered (lane cores), WANT as EXP
enum : uint32_t { S_ARR = 0x00, S_EXP = 0x10, S_READY = 0x20, S_WANT = 0x30, S_HEAD = 0x40, S_TAIL = 0x50, S_TABLE = 0x60, S_NOTE = 0x80, S_STAMP = 0xC0, S_HDRS = 0x400, S_HDRS_END = 0xC00 };
#ifndef S_PACKET
#define S_PACKET 4096  // tt/prefill/shuffle.py PKT
#endif
constexpr uint32_t S_MORE = 1 << 25, S_PKT = S_PACKET, S_SLOTS = 65536 / S_PKT;
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
