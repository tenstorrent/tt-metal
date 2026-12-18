// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common.h"
#include "api/compute/pack.h"

#if defined(ARCH_QUASAR)
#ifdef TRISC_PACK
#include "experimental/llk_pack_relu_drained_api.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Experimental (Quasar): configures packer ReLU once every pack issued before this call has finished, so the new
 * mode applies exactly from the next pack on. pack_relu_config switches it at once, and a pack still in flight may run
 * with the new mode. Use it to switch the ReLU between packs of one kernel, e.g. on for the output tiles and off for a
 * tilize or a partial sum packed after them. The next program's hardware startup resets it to no ReLU.
 *
 * This API is experimental and subject to change.
 *
 * Return value: None
 *
 * | Param Type | Name   | Description                                    | Type       | Valid Range | Required |
 * |------------|--------|------------------------------------------------|------------|-------------|----------|
 * | Function   | config | ReLU configuration (mode + optional threshold) | ReluConfig | Any         | True     |
 */
// clang-format on
ALWI void pack_relu_config_drained(const ReluConfig& config) { PACK((llk_pack_relu_config_drained(config))); }

}  // namespace ckernel
#endif  // ARCH_QUASAR
