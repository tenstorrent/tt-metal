// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk test stage (tests/test_mk_builder.py): NCRISC stores its runtime arg 1 to word C::SLOT of the u32 L1 buffer at
// runtime arg 0 (guest roles: which cores ran which call, and the runtime-arg offsets after a gated call).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void slot_write() {
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(C::RT));
    out[C::SLOT] = get_arg_val<uint32_t>(C::RT + 1);
}
#endif
