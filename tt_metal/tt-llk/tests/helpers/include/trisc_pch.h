// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Precompiled header for the TRISC compiles of the Blackhole tests: the standard headers of
// tt_metal/hw/inc/internal/pch.h, ckernel.h and the HAL, plus the HAL helpers of the TRISC being built.
// test_config.py builds it once per TRISC flag set (see TestConfig._trisc_pch).
//
// Everything here is parsed before the variant's build.h and the test source, so it must not depend on a macro that
// either defines; a variant whose source defines one of the macros these headers test compiles without the PCH.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "ckernel.h"
#include "hal/atomic.h"
#include "hal/cfg.h"
#include "hal/fpu.h"
#include "hal/misc.h"
#include "hal/mop.h"
#include "hal/move.h"
#include "hal/nop.h"
#include "hal/pack.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/tensix_registers.h"
#include "hal/unpack.h"

// The hal_lib headers bring their thread's ckernel helpers (cmath/cpack/cunpack_common.h), which only that TRISC's
// sources include.
#if defined(LLK_TRISC_UNPACK)
#include "hal_lib/unpack_common.h"
#elif defined(LLK_TRISC_MATH)
#include "hal_lib/addr_mod.h"
#include "hal_lib/math_common.h"
#include "hal_lib/move.h"
#elif defined(LLK_TRISC_PACK)
#include "hal_lib/addr_mod.h"
#include "hal_lib/pack_common.h"
#endif
