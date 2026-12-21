// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"

/*************************************************************************
 * LLK WAITS FOR WHAT A THREAD HAS ISSUED TO RUN
 *************************************************************************/

// Both are always inlined: a call compiles to exactly the code of the ckernel calls it makes.

/**
 * @brief Holds the pack thread until the packer has written everything the thread packed.
 *
 * A pack returns once it is queued. This waits for the Tensix to take every instruction the thread issued
 * (tensix_sync) and then for the packer to be idle (wait_pack_idle): the tiles the thread packed are in L1.
 *
 * @note Pack thread only. Call it before the thread relies on its packs having run by other means than a later pack
 *       or push of the buffer: before it tells another reader of L1 that the tiles are there, or before a packer
 *       setting changes that the packs issued so far must not see.
 */
TT_ALWAYS_INLINE void llk_pack_wait_drained() {
    ckernel::tensix_sync();
    ckernel::wait_pack_idle();
}

/**
 * @brief Holds the unpack thread until the Tensix has taken every instruction the thread issued.
 *
 * An unpack returns once it is queued. Behind this wait (tensix_sync) none of the thread's unpacks is left to start.
 *
 * @note Unpack thread only. Call it between the last unpack of one set-up of the unpackers and the thread's writes of
 *       the next one, e.g. an init with another buffer descriptor or other strides.
 */
TT_ALWAYS_INLINE void llk_unpack_wait_drained() { ckernel::tensix_sync(); }
