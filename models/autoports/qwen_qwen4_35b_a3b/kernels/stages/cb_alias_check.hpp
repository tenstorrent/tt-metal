// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk test stage (tests/test_mk_builder.py): CB aliasing. CB_A and CB_B share one region (b.cb(..., alias=)), CB_C does
// not. NCRISC: writes a pattern through CB_A, reads it back through CB_B, stores the pointers / sizes to OUT (u32 L1).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void cb_alias_check() {
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(C::RT));
    cb_reserve_back(C::CB_A, 1);
    const uint32_t pa = get_write_ptr(C::CB_A);
    volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pa);
    for (uint32_t i = 0; i < 4; ++i) {
        a[i] = 0xA11A0000u + i;
    }
    cb_push_back(C::CB_A, 1);
    cb_wait_front(C::CB_A, 1);
    cb_pop_front(C::CB_A, 1);
    cb_reserve_back(C::CB_B, 1);
    const uint32_t pb = get_write_ptr(C::CB_B);
    out[0] = pa;
    out[1] = pb;
    out[2] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pb)[3];
    out[3] = get_local_cb_interface(C::CB_A).fifo_size;
    out[4] = get_local_cb_interface(C::CB_B).fifo_size;
    cb_reserve_back(C::CB_C, 1);
    out[5] = get_write_ptr(C::CB_C);
    out[6] = get_local_cb_interface(C::CB_C).fifo_size;
    out[7] = 1;
}
#endif
