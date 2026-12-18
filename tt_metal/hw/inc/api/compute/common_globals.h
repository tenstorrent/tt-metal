// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#define ALWI inline __attribute__((always_inline))

#include "ckernel.h"
#include "internal/firmware_common.h"
#include "ckernel_include.h"
#include "hostdevcommon/kernel_structs.h"

#ifndef LLK_WORK
// Trial only: LLK_NULL_WORK (set per kernel by TT_LLK_NULL) drops the unpack, math and pack work and keeps the
// CB and dest syncs, so the op runs as if the LLK took no time. LLK_NULL_MATH_ONLY (TT_LLK_NULL_MATH) drops only
// the math and SFPU work: unpack and pack still move their tiles, so every counter and hand-off stays intact.
#if defined(LLK_NULL_MATH_ONLY)
#define LLK_WORK_MATH(...) { if (false) { __VA_ARGS__; } }
#define LLK_WORK_PACK(...) __VA_ARGS__
#define LLK_WORK_UNPACK(...) __VA_ARGS__
#elif defined(LLK_NULL_WORK)
#define LLK_WORK_MATH(...) { if (false) { __VA_ARGS__; } }
#define LLK_WORK_PACK(...) { if (false) { __VA_ARGS__; } }
#define LLK_WORK_UNPACK(...) { if (false) { __VA_ARGS__; } }
#elif defined(LLK_SLOW_MATH)
// Trial only: LLK_SLOW_MATH=<cycles> (TT_LLK_SLOW, TT_LLK_SLOW_CYCLES) keeps all the work and makes the math
// thread wait that many cycles after each math call: a known slow-down, to measure how much op time moves.
#define LLK_WORK_MATH(...)                                                                     \
    {                                                                                          \
        __VA_ARGS__;                                                                           \
        const std::uint64_t llk_slow_t0 = ckernel::read_wall_clock();                          \
        while (ckernel::read_wall_clock() - llk_slow_t0 < (std::uint64_t)(LLK_SLOW_MATH)) { } \
    }
#define LLK_WORK_PACK(...) __VA_ARGS__
#define LLK_WORK_UNPACK(...) __VA_ARGS__
#else
#define LLK_WORK_MATH(...) __VA_ARGS__
#define LLK_WORK_PACK(...) __VA_ARGS__
#define LLK_WORK_UNPACK(...) __VA_ARGS__
#endif
#define LLK_WORK(...) LLK_WORK_MATH(__VA_ARGS__)
#endif

#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#define MATH(...) __VA_ARGS__
#define MATH_SYNC(...) __VA_ARGS__
#define MATH_WORK(...) LLK_WORK_MATH(__VA_ARGS__)
#define MAIN math_main()
#else
#define MATH(...)
#define MATH_SYNC(...)
#define MATH_WORK(...)
#endif

#ifdef TRISC_PACK
#define PACK(...) __VA_ARGS__
#define PACK_SYNC(...) __VA_ARGS__
#define PACK_WORK(...) LLK_WORK_PACK(__VA_ARGS__)
#define MAIN pack_main()
#else
#define PACK(...)
#define PACK_SYNC(...)
#define PACK_WORK(...)
#endif

#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#define UNPACK(...) __VA_ARGS__
#define UNPACK_SYNC(...) __VA_ARGS__
#define UNPACK_WORK(...) LLK_WORK_UNPACK(__VA_ARGS__)
#define MAIN unpack_main()
#else
#define UNPACK(...)
#define UNPACK_SYNC(...)
#define UNPACK_WORK(...)
#endif
