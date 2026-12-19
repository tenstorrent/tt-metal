// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../half_math.hpp"

// The ordered W1 producer always emits full tiles to CB16. Explicit
// source reconfiguration restores default strides on Blackhole. Restore
// untilize Z stride and row pitch without another format reconfiguration.
template <uint32_t up>
ALWI void half_untilize() {
    static_assert(get_compile_time_arg_val(4) == 0 && get_compile_time_arg_val(5) == 1);
    half_pack(16);
#if NEMO_GDP_HALF == 2
    PACK((llk_pack_untilize_init<1, up, false, false, 32, false>(16)));
#endif
}
