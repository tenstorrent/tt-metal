// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_pack_common_api.h"
#include "llk_sync.h"

/*************************************************************************
 * LLK PACK RELU, SWITCHED WITH THE PACKERS DRAINED
 *************************************************************************/

/**
 * @brief Configures the packer's ReLU once every pack issued before it has finished.
 *
 * llk_pack_relu_config writes the packer's ReLU fields straight away, so a pack still in flight may run with the new
 * mode. This variant first stalls the config write until the packers have drained, so the switch takes effect
 * exactly between the packs issued before and after it: e.g. ReLU on for the output tiles, off for a tilize that
 * follows in the same kernel.
 *
 * @param relu_config: ReLU config (mode + threshold).
 */
TT_ALWAYS_INLINE void llk_pack_relu_config_drained(const ckernel::ReluConfig& relu_config) {
    _llk_stall_cfg_on_<ckernel::p_stall::PACK>();
    llk_pack_relu_config(relu_config);
}
