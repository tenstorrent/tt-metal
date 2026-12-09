// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_gather / gather — the data-movement kernels' view of the gather regimes: row_gather_common.hpp (dataflow pieces:
// zero_padding_rows, padding / valid row ranges, MaybeDeviceZoneScope) + gather_pick.hpp (the geometry, walk, stage
// view and pick_rows, TRISC-safe: Perf 1 split it out so the TRISCs pick too).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "row_gather_common.hpp"
#include "gather_pick.hpp"
