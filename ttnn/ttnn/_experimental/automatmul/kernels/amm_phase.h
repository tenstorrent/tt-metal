// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// One phase of a chained program (the fused MLP, _mlp.py): a BANDS kernel (wstream.cpp / astream_out.cpp / compute.cpp)
// is included once per phase inside its own namespace, with its compile-time args read from base AMM_CT_OFF and its
// runtime args from base AMM_RT_OFF (the host appends phase B's args after phase A's). Use:
//   #define AMM_CT_OFF 0 / #define AMM_RT_OFF 0 / namespace pa { AMM_PHASE_ARGS  #include "wstream.cpp" }  (kernel_main
//   renamed to run around the include), then the same with phase B's bases.
// Every header the kernel includes must be included before the first phase (at global scope), so the includes inside
// the namespaces are no-ops.
#pragma once

// get_compile_time_arg_val(i) -> the phase's arg i (tt-metal: #define get_compile_time_arg_val(i) get_ct_arg<i>())
#undef get_compile_time_arg_val
#define get_compile_time_arg_val(arg_idx) get_ct_arg<(arg_idx) + AMM_CT_OFF>()

// get_arg_val<T>(i) -> the phase's runtime arg i (defined inside the phase namespace, after AMM_RT_OFF is set)
#define AMM_PHASE_ARGS                                                     \
    template <typename T>                                                  \
    FORCE_INLINE T amm_phase_arg(int i) {                                  \
        return *((tt_l1_ptr T*)(get_arg_addr(i + AMM_RT_OFF)));            \
    }
#define get_arg_val amm_phase_arg
