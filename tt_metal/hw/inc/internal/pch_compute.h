// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Precompiled header for compute (TRISC) kernels: the standard headers of pch.h, plus ckernel.h, the architecture's
// HAL and the TRISC's LLK library, which compute kernels parse. Built once per TRISC and build state, with that build
// state's include paths and defines (see ensure_project_pch).
//
// Everything included here is parsed before the kernel's own source and generated headers, so it must not depend on
// a macro that a kernel defines: only on the build state's command-line defines. The metal llk_api and compute API
// headers cannot be included: they read the kernel's generated chlkc_descriptors.h.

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
#include "llk_defs.h"
#include "llk_unpack_A.h"
#include "llk_unpack_AB.h"
#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_AB_reduce.h"
#include "llk_unpack_common.h"
#include "llk_unpack_tilize.h"
#elif defined(UCK_CHLKC_MATH)
#include "hal_lib/addr_mod.h"
#include "hal_lib/math_common.h"
#include "hal_lib/move.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"
#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_math_eltwise_binary_sfpu_params.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "llk_math_eltwise_ternary_sfpu.h"
#include "llk_math_eltwise_ternary_sfpu_params.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "llk_math_matmul.h"
#include "llk_math_reduce.h"
#include "llk_math_transpose_dest.h"
#include "llk_math_welfords_sfpu.h"
#include "llk_math_welfords_sfpu_params.h"
#elif defined(UCK_CHLKC_PACK)
#include "hal_lib/addr_mod.h"
#include "hal_lib/pack_common.h"
#include "llk_defs.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_pack_rows.h"
#include "llk_pack_untilize.h"
#endif
#endif
