// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/reg_api.h"  // DstClient, tile_regs_acquire / commit / wait / release
#include "experimental/2_0/llk_dest_loan.h"

namespace ckernel {
namespace experimental {

// clang-format off
/**
 * Lends the current Dest section from its owner FROM to TO. FROM is MATH between tile_regs_acquire and
 * tile_regs_commit, or PACK between tile_regs_wait and tile_regs_release. TO is UNPACK, for a block of
 * copy_direct_to_dest_* copies, or SFPU. Call it on every thread, like the other tile_regs_* calls; only FROM and TO do
 * any work.
 *
 * Differs from the 1.0 ckernel::tile_regs_borrow: it does not depend on the kernel-wide UnpackToDestEn (the host's
 * UnpackMode), so the loan always runs on Quasar. The 2.0 API that writes Dest picks its route, not the kernel.
 * Blackhole has no Dest loan: there it does nothing.
 *
 * NOTE: Until tile_regs_return, FROM must not touch Dest, and no thread can start a second loan.
 *
 * NOTE: Nothing checks these rules at runtime. Without a borrow, the unpacker writes Dest with no sync and can land in
 * the wrong section. Without a return, the threads lose sync and can hang.
 *
 * | Param Type | Name | Description                         | Type      | Valid Range   | Required |
 * |------------|------|-------------------------------------|-----------|---------------|----------|
 * | Template   | FROM | Current owner of the Dest section   | DstClient | MATH, PACK    | True     |
 * | Template   | TO   | Borrower                            | DstClient | UNPACK, SFPU  | True     |
 */
// clang-format on
template <DstClient FROM, DstClient TO>
ALWI void tile_regs_borrow() {
    llk_tile_regs_borrow<FROM, TO>();
}

// clang-format off
/**
 * Ends a Dest loan started by experimental::tile_regs_borrow with the same FROM and TO. TO waits for its Dest writes
 * to finish, and FROM waits for TO. After this call FROM owns the section again and can use it, commit it, or release
 * it. Like the borrow, it does not depend on UnpackToDestEn; it does nothing on Blackhole.
 *
 * | Param Type | Name | Description                         | Type      | Valid Range   | Required |
 * |------------|------|-------------------------------------|-----------|---------------|----------|
 * | Template   | FROM | Owner the section returns to        | DstClient | MATH, PACK    | True     |
 * | Template   | TO   | Borrower giving the section back    | DstClient | UNPACK, SFPU  | True     |
 */
// clang-format on
template <DstClient FROM, DstClient TO>
ALWI void tile_regs_return() {
    llk_tile_regs_return<FROM, TO>();
}

}  // namespace experimental
}  // namespace ckernel
