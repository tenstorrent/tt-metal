// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA decode stage: builder entry points (tt/mk/qsa_stage.py QsaMk). The builder inlines this header after the stage's
// generated config header (QSA_CB_* / QSA_SEM_* / QSA_KC_PAGES); runtime args from C::RT (qsa_dm.hpp read_args).
#pragma once

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/qsa_dm.hpp"
#endif
#if defined(COMPILE_FOR_TRISC)
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/qsa_compute.hpp"
#endif

#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void qsa_br() {
    qsa::qsa_brisc(qsa::read_args(C::RT));
}
#endif
#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void qsa_nc() {
    qsa::qsa_ncrisc(qsa::read_args(C::RT));
}
#endif
#if defined(COMPILE_FOR_TRISC)
template <class C>
ALWI void qsa_tr() {
    qsa::qsa_tc_shift();
    qsa::qsa_trisc_loop();  // hw startup: the builder's TRISC prologue (HW_A / HW_B / HW_OUT)
}
#endif
