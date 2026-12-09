// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The fused pass's semaphores, each on its own unified-pass semaphore. A core has 16 and each pass uses 13, so the
// passes share them: the barrier between the passes zeroes them, and any one-to-one assignment works. The host binds
// every unified-pass semaphore on the merged data-movement kernels (hybrid_program_factory.cpp).
#pragma once

namespace hyb_fused::sem {
inline constexpr auto x_ready = ::sem::in1_ready;
inline constexpr auto x_free = ::sem::in1_valid;
inline constexpr auto go = ::sem::in0_ready;
inline constexpr auto data = ::sem::in0_valid;
inline constexpr auto hslice = ::sem::act_ready;
inline constexpr auto xstaged = ::sem::act_valid;
inline constexpr auto h_rdy0 = ::sem::counts_valid;
inline constexpr auto h_rdy1 = ::sem::mcast_go;
inline constexpr auto h_rdy2 = ::sem::mcast_done;
inline constexpr auto h_free = ::sem::down_go;
inline constexpr auto wdsplit = ::sem::down_done;
inline constexpr auto phase_free = ::sem::up_go;
inline constexpr auto hrow_free = ::sem::up_done;
}  // namespace hyb_fused::sem
