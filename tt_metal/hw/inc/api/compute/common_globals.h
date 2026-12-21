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
// LLK_NULL_WORK (set per kernel by TT_LLK_NULL, for perf analysis only) drops the unpack, math and pack work and keeps
// the CB, dest and semaphore syncs marked *_SYNC, so the op runs as if its LLK work took no time.
#ifdef LLK_NULL_WORK
#define LLK_WORK(...) { if (false) { __VA_ARGS__; } }
#else
#define LLK_WORK(...) __VA_ARGS__
#endif
#endif

#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#define MATH(...) LLK_WORK(__VA_ARGS__)
#define MATH_SYNC(...) __VA_ARGS__
#define MAIN math_main()
#else
#define MATH(...)
#define MATH_SYNC(...)
#endif

#ifdef TRISC_PACK
#define PACK(...) LLK_WORK(__VA_ARGS__)
#define PACK_SYNC(...) __VA_ARGS__
#define MAIN pack_main()
#else
#define PACK(...)
#define PACK_SYNC(...)
#endif

#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#define UNPACK(...) LLK_WORK(__VA_ARGS__)
#define UNPACK_SYNC(...) __VA_ARGS__
#define MAIN unpack_main()
#else
#define UNPACK(...)
#define UNPACK_SYNC(...)
#endif
