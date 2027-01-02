// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#define ALWI inline __attribute__((always_inline))

#include "ckernel.h"
#include "internal/firmware_common.h"
#include "ckernel_include.h"
#include "hostdevcommon/kernel_structs.h"

#ifdef TRISC_MATH
#include "llk_math_common_api.h"
#define MATH(...) __VA_ARGS__
#define MAIN math_main()
#else
#define MATH(...)
#endif

#ifdef TRISC_PACK
#define PACK(...) __VA_ARGS__
#define MAIN pack_main()
#else
#define PACK(...)
#endif

#include "api/compute/pack_math_context.h"

#ifdef TRISC_UNPACK
#include "llk_unpack_common_api.h"
#define UNPACK(...) __VA_ARGS__
#define MAIN unpack_main()
#else
#define UNPACK(...)
#endif

// Quasar SFPU thread (TRISC3). Expands to nothing on the other three threads.
#if defined(ARCH_QUASAR) && defined(TRISC_ISOLATE_SFPU)
#define SFPU(...) __VA_ARGS__
#else
#define SFPU(...)
#endif
