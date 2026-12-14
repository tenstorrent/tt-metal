// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Precompiled header for compute (TRISC) kernels: the standard headers of pch.h, plus ckernel.h and the
// architecture's HAL, which every compute kernel parses. Built once per TRISC and build state, with that build
// state's include paths and defines (see ensure_project_pch).
//
// Everything included here is parsed before the kernel's own source and generated headers, so it must not depend on
// a macro that a kernel defines: only on the build state's command-line defines.

#pragma once

#include "internal/pch.h"

#if defined(ARCH_BLACKHOLE)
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
// kernels include.
#if defined(UCK_CHLKC_UNPACK)
#include "hal_lib/unpack_common.h"
#elif defined(UCK_CHLKC_MATH)
#include "hal_lib/addr_mod.h"
#include "hal_lib/math_common.h"
#include "hal_lib/move.h"
#elif defined(UCK_CHLKC_PACK)
#include "hal_lib/addr_mod.h"
#include "hal_lib/pack_common.h"
#endif
#endif
