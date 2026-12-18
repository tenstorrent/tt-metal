// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "sdpa_compute.hpp"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
#ifdef INKLING_CHUNK
    constexpr bool contiguous = true;
#else
    constexpr bool contiguous = false;
#endif
#ifdef INKLING_SDPA
    compute_kernel_hw_startup<SrcOrder::Reverse>(18, 21, 24);
#endif
    ink::attn::prologue_compute(
        get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), contiguous);
#ifdef INKLING_SDPA
    ink::attn::sdpa_compute(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2));
#endif
}
