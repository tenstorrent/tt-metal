// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Upstream tt-metal moved the fabric packet header here; in this fork it lives in tt_metal/fabric. Kernels ported
// from upstream (deepseek_prefill dispatch_fabric2d / combine_fabric2d) include it by the upstream path.
#include "fabric/fabric_edm_packet_header.hpp"
