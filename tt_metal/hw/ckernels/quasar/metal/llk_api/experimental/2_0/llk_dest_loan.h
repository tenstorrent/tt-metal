// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK Dest loan: same names and signatures as Blackhole's experimental/2_0/llk_dest_loan.h.

#include "llk_dest_borrow.h"

/** @brief Lend the current Dest section from FROM to TO (tt-llk _llk_tile_regs_borrow_). */
template <ckernel::DstClient FROM, ckernel::DstClient TO>
inline void llk_tile_regs_borrow() {
    _llk_tile_regs_borrow_<FROM, TO>();
}

/** @brief End the Dest loan from FROM to TO (tt-llk _llk_tile_regs_return_). */
template <ckernel::DstClient FROM, ckernel::DstClient TO>
inline void llk_tile_regs_return() {
    _llk_tile_regs_return_<FROM, TO>();
}
