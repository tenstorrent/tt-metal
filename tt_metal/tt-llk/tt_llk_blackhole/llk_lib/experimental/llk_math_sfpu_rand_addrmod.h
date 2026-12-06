// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef TRISC_MATH
#include "ckernel_addrmod.h"

namespace ckernel
{

// MATH: programs ADDR_MOD_6 to the DEST stride rand_tile's SFPU store walks (dest += 2, SrcA and SrcB still), without
// the PRNG reseed rand_tile_init also does. Run it as the init of llk_math_eltwise_unary_sfpu_init after any op that
// may have reprogrammed ADDR_MOD_6.
inline void _llk_math_sfpu_rand_store_addrmod_init_()
{
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

} // namespace ckernel
#endif // TRISC_MATH
