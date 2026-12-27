// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Blackhole 2.0 LLK Dest loan: same names and signatures as Quasar's. Blackhole has no Dest loan (its unpack-to-Dest
// sync lives inside the datacopy), so both calls are empty.

#include "api/compute/reg_api.h"  // DstClient

template <ckernel::DstClient FROM, ckernel::DstClient TO>
inline void llk_tile_regs_borrow() {}

template <ckernel::DstClient FROM, ckernel::DstClient TO>
inline void llk_tile_regs_return() {}
