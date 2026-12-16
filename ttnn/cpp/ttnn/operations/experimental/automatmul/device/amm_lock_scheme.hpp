// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The response-VC lock scheme (KRN, 2026-12-16; DESIGN.md 2.40; AGENT_RULES "Response-VC lock"): the one place that says
// how every automatmul program stays clear of the lock, for the builders and for other readers' defaults (NWT's
// AMM_RD_SPLIT reads LOCK_RD_SPLIT).
//   PostedFence: every automatmul DRAM output write is posted (no ack) and the writer completes it itself with one 64 B
//     read per bank of its last write there, same door, same static VC (kernels/amm_ow_fence.h; ORD probe, exabox
//     285654 / 285744). DRAM reads keep their sizes (16 KiB strip pieces, whole tiles).
//   NocSplit (not used; Plan B): one NoC carries every DRAM read > 1 KiB and no DRAM write; the other carries the acked
//     DRAM writes with every DRAM read on it split to <= 1 KiB.

#pragma once

#include <cstdint>

#include "amm_debug.hpp"

namespace ttnn::experimental::prim::automatmul {

enum class LockScheme : uint8_t { PostedFence = 0, NocSplit = 1 };
inline constexpr LockScheme LOCK_SCHEME = LockScheme::PostedFence;
// DRAM reads must be split to <= 1 KiB only where acked DRAM writes share their NoC (NocSplit)
inline constexpr bool LOCK_RD_SPLIT = LOCK_SCHEME == LockScheme::NocSplit;

// A DRAM output is written posted with the fence. Debug hook OUT_POSTED=0 builds the acked writes of the earlier tree
// for the offline audit only: the launch check (guard::dram::check_program in native_create, always on, run when a
// program is built, never on a cached call) refuses every exposed program, so such a program never reaches a device.
// Device A / B against the acked writes runs the earlier tree.
inline bool out_posted() { return LOCK_SCHEME == LockScheme::PostedFence && debug::get_or("OUT_POSTED", "1") != "0"; }

}  // namespace ttnn::experimental::prim::automatmul
