// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"

// Zero-fills the entire L1 region backing a local dataflow buffer via
// Noc::async_write_zeros.
//
// Used by e.g. reader_mcast_sender_unary_gn.cpp (the non-welford mcast
// reader) for dfb_ex_external.
//
// Preconditions:
//   * Must be called before the first reserve_back / push_back on this
//     DFB. At that point no consumer has read from it yet, so writing zeros
//     into the full L1 region is race-free.
//   * dfb_id refers to a local DFB on this core.
//
// Sizing:
//   The function reads the DFB's full byte size from the DFB itself
//   (get_total_size_bytes), so it does NOT depend on any DFB sizing
//   parameters from the caller.
//
// Args:
//   dfb_id:
//     ID of a local dataflow buffer on this core. Its full L1 backing region
//     will be overwritten with zeros.
//   noc:
//     NOC handle to use for the async writes and the trailing barrier.
inline void zero_whole_dfb(uint32_t dfb_id, const Noc& noc) {
    const DataflowBuffer dfb(static_cast<uint16_t>(dfb_id));
    noc.async_write_zeros(dfb, dfb.get_total_size_bytes());
    noc.write_zeros_l1_barrier();
}
