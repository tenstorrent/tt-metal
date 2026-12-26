// Prefill, 2D matmul: tokens over the grid's columns, outputs over its rows, inputs in steps. L1 offsets from one address that
// is the same on all cores. Defines: M_STEPS, M_KB input tiles per step, M_NC chunks per step (at most), M_IN1 weight buffer bytes,
// M_ROWS tile rows of tokens (at most), M_COLS output columns (at most), M_HOME, M_OUT offsets.
#pragma once
#include <cstdint>
constexpr uint32_t GX = 11, GY = 10;
enum : uint32_t { C_RDY1 = 0x00, C_ARR1 = 0x10, C_RDY0 = 0x20, C_ARR0 = 0x30, STAMPS = 0x100, LIST = 0x200, TAB = 0x800, XYS = 0x700 };
// LIST: chunks of this grid row, 8 words each: buffer offset, ct, kn, kofs, column, format (0 bfp8, 1 bf16), first,
// first output tile used | output tiles per input tile << 8
// TAB: reads of this core: count, which one it asks for first (M_STAGE), 0, 0, then 4 words each: step, bank | offset / 64 << 3, bytes, buffer offset
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
#endif
