// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"

// Returns when fewer than W reads of this core are in flight (0: no limit). Many cores with all their reads in flight get less out
// of the network than with a few each.
template <uint32_t W>
inline void read_window() {
    if constexpr (W > 0) {
        while (noc_reads_num_issued[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED) >= W) {
        }
    }
}
