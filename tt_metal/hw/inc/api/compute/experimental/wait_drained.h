// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common.h"

#if defined(ARCH_QUASAR)
#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
#include "experimental/llk_wait_drained_api.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Experimental (Quasar): holds the pack thread until the packer has written everything the thread packed.
 *
 * A pack call returns as soon as its instructions are queued, and a push of the buffer waits for them by itself. Use
 * this call where the thread relies on its packs having run by other means: before it tells another reader of L1 that
 * the tiles are there, e.g. with a word it stores itself, or before pack_relu_config where the packs issued so far
 * must keep the mode they were issued under (pack_relu_config_drained makes that one switch without holding the
 * thread).
 *
 * Pack thread only; compiles to nothing on the others. No call has to come before it. This API is experimental and
 * subject to change.
 *
 * Return value: None
 */
// clang-format on
ALWI void pack_wait_drained() { PACK((llk_pack_wait_drained())); }

// clang-format off
/**
 * Experimental (Quasar): holds the unpack thread until the Tensix has taken every instruction the thread issued.
 *
 * An unpack call returns as soon as its instructions are queued. Use this call between the last unpack of one set-up
 * of the unpackers and the init of the next one, e.g. between the loads of a matmul and an mm_tilize_in0_init with
 * another row pitch: the init writes the unpackers' configuration from the thread, and behind this call no unpack
 * issued before it is left to start.
 *
 * Unpack thread only; compiles to nothing on the others. No call has to come before it. This API is experimental and
 * subject to change.
 *
 * Return value: None
 */
// clang-format on
ALWI void unpack_wait_drained() { UNPACK((llk_unpack_wait_drained())); }

}  // namespace ckernel
#endif  // ARCH_QUASAR
