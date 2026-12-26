// Prefill, 2D matmul: tokens over the grid's columns, outputs over its rows, inputs in steps. L1 offsets from one address that
// is the same on all cores. Defines: M_STEPS, M_KB input tiles per step, M_NC chunks per step (at most), M_IN1 weight buffer bytes,
// M_ROWS tile rows of tokens (at most), M_COLS output columns (at most), M_HOME, M_OUT offsets.
//
// Why the multicasts keep the rule of p_mc.hpp (one at a time through a router):
//  - Weights go along a grid row on NoC 0, inputs along a grid column on NoC 1; trees of two rows, or of two columns, share no router.
//  - In a row or column the senders take turns in one fixed order: a linked train, data and then its count; the wait for ALL its
//    acknowledgements; only then a token to the next sender, by a unicast atomic. The next one starts behind its token. So two trains never
//    meet, and none can wait for another.
//  - Room is counted by unicast atomics at the first sender of a step; the others have the token as proof. There is no other multicast, and
//    the last one is acknowledged before its kernel ends.
//  - The dispatcher's multicasts use virtual channel 5, these 4.
// The count is one word per row and one per column: the number of chunks (steps) sent so far, the same order for all. It cannot arrive
// before its data: one linked train, same rectangle, virtual channel and command buffer.
#pragma once
#include <cstdint>
constexpr uint32_t GX = 11, GY = 10;
enum : uint32_t { C_RDY1 = 0x00, C_ARR1 = 0x10, C_RDY0 = 0x20, C_ARR0 = 0x30, C_TURN1 = 0x40, C_TURN0 = 0x50, STAMPS = 0x100, LIST = 0x200, TAB = 0x800, XYS = 0x700 };
// LIST: chunks of this grid row, 8 words each: buffer offset, ct, kn, kofs, column, format (0 bfp8, 1 bf16), first,
// first output tile used | output tiles per input tile << 8
// TAB: reads of this core: count, which one it asks for first (M_STAGE), 0, 0, then 4 words each: step, bank | offset / 64 << 3, bytes, buffer offset
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
#if !defined(COMPILE_FOR_TRISC)
#include "p_mc.hpp"
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
#endif
