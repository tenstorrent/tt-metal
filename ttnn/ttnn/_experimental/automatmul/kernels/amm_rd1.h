// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// KRN (DESIGN.md 2.41, the collectives fix): DRAM reads on NoC1 at most 1024 B per command (amm_lock_scheme.hpp
// RD1_MAX). With fabric enabled the routers (EDM) write every incoming payload to this die's DRAM with acked writes on
// NoC1 (edm_to_local_chip_noc = 1; fabric_edm_packet_transmission.hpp), at any time during a collective: a NoC1 DRAM
// read reply longer than 1 KiB can then meet the response-VC lock (AGENT_RULES "Response-VC lock", rule (c)). On NoC0
// the read keeps its size: every DRAM write of the collectives' programs on NoC0 is posted with the writer's fence
// (rule (b)). noc_index is the kernel's compile-time NoC, so a swapped kernel (CCL_SWAP, xrd snd0) gets the right form.
// A transaction id set before the call (noc_async_read_set_trid) tags every piece.
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

#ifndef AMM_RD1_MAX
#define AMM_RD1_MAX 1024u
#endif

FORCE_INLINE void amm_dram_read(uint64_t src, uint32_t dst, uint32_t bytes) {
    if constexpr (noc_index == 1) {
        while (bytes > AMM_RD1_MAX) {
            noc_async_read(src, dst, AMM_RD1_MAX);
            src += AMM_RD1_MAX;
            dst += AMM_RD1_MAX;
            bytes -= AMM_RD1_MAX;
        }
    }
    noc_async_read(src, dst, bytes);
}
