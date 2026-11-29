// SCRATCH: per-phase wall-clock marks (KVD_STATS), printed once at the kernel's end
#pragma once
#ifdef KVD_STATS
#include "api/debug/dprint.h"
#define KVD_NOW() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define KVD_T(arr, i) (arr)[i] = KVD_NOW()
#define KVD_T1(arr, i) \
    if ((arr)[i] == 0) \
    (arr)[i] = KVD_NOW()
#else
#define KVD_T(arr, i)
#define KVD_T1(arr, i)
#endif
