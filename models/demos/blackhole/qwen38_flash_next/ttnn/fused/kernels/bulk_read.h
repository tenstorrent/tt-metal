// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Reads of weights: many large ones at once, more than the DRAM banks serve at a time.  Their requests wait in the
// NoC's routers, and whatever shares their virtual channel waits behind them: they have one of their own, apart from
// the small writes, increments and reads between cores (NOC_UNICAST_WRITE_VC) that programs wait for.  Data-movement
// kernels only.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t BULK_VC = 2;
static_assert(BULK_VC != NOC_UNICAST_WRITE_VC);

// The channel of this RISC's reads is a register that firmware sets once (the reads' own argument is ignored).
FORCE_INLINE void read_channel(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc));
}

FORCE_INLINE void bulk_read(uint64_t from, uint32_t to, uint32_t bytes) {
    read_channel(BULK_VC);
    noc_async_read(from, to, bytes);
    read_channel(NOC_UNICAST_WRITE_VC);
}
