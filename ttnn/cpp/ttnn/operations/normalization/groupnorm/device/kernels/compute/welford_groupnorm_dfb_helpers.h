// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DFB helpers shared by the Welford GroupNorm compute kernels. Each is a no-op on WH/BH.

#pragma once

#include <cstdint>

#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

// Quasar's pack_tile writes to the DFB the last pack_init set up (pack_reconfig_data_format changes only the
// format), so every raw pack in these kernels names its DFB first. WH/BH pack to the DFB given to pack_tile.
ALWI void pack_select(std::uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    pack_init(dfb_id);
#endif
}

// Quasar needs a packer op between a reserve and its push, and an unpacker op between a wait and its pop, on
// the same DFB (TEN-4746). These stand in for one where a kernel only moves a DFB's counters (the fp32 alias
// DFBs mirror another DFB's counters, and some DFBs are only read through their alias).
ALWI void counters_only_push(std::uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    dummy_pack(dfb_id);
#endif
}
ALWI void counters_only_pop(std::uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    dummy_unpack(dfb_id);
#endif
}
