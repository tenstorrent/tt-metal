// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The response-VC lock scheme (KRN, 2026-12-16; DESIGN.md 2.41; AGENT_RULES "Response-VC lock"): the one place that says
// how every automatmul program stays clear of the lock, for the builders and for other readers' defaults (NWT's
// AMM_RD_SPLIT reads LOCK_RD_SPLIT).
//   PostedFence: every automatmul DRAM output write is posted (no ack) and the writer completes it itself with one 64 B
//     read per bank of its last write there, same door, same static VC (kernels/amm_ow_fence.h; ORD probe, exabox
//     285654 / 285744). DRAM reads keep their sizes (16 KiB strip pieces, whole tiles).
//   NocSplit (not used; Plan B): one NoC carries every DRAM read > 1 KiB and no DRAM write; the other carries the acked
//     DRAM writes with every DRAM read on it split to <= 1 KiB.

#pragma once

#include <cmath>
#include <cstdint>
#include <string>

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
// Fence-early (KRN, DESIGN.md 2.41 "The fence's cost"): the 1D writer (amm_out_r1.h) issues its fence reads without the
// posted-flush wait (the banks done before the last subblock while it is packed) and barriers once at exit (kernel define
// AMM_FENCE_EARLY, amm_ow_fence.h issue() / close()). KRN7 (exabox 287787): 1D only. The BANDS / ROWS writer
// (astream_out.cpp, fused MLP phase B) measured 0.6-1.7 % slower with it (13 / 13 BANDS cells, noise <= 0.23 %) and keeps
// the flush-first finish(). KRN7 round 2 (coordinator, 2026-12-17): the 1D writer's fence is a per-program pick by price
// (cost1d simulate: Terms::fence_early, carried as Automatmul1DProgramConfig::fence_early into the kernel define and
// the program hash). Debug hook FENCE_EARLY (A / B only): unset the priced pick; 0 flush-first everywhere (=
// 22c9168b6ff); 1 fence-early in every 1D writer; all: also the BANDS / ROWS writers (092b064748b, the zone probe's arm).
enum class FenceEarly { Priced, Off, On1D, All };
inline FenceEarly fence_early_mode() {
    if (!out_posted()) {
        return FenceEarly::Off;
    }
    const auto v = debug::get("FENCE_EARLY");
    if (!v) {
        return FenceEarly::Priced;
    }
    return *v == "0" ? FenceEarly::Off : (*v == "all" ? FenceEarly::All : FenceEarly::On1D);
}
inline bool fence_early_astream() { return fence_early_mode() == FenceEarly::All; }

// Every DRAM read on NoC1 at most RD1_MAX bytes per command (GLM QB2 hang session, 2026-12-16: the fabric routers'
// local writes are acked on NoC1, so NoC1 carries acks whatever automatmul does; reads above 1 KiB stay on NoC0).
inline constexpr uint32_t RD1_MAX = 1024;

// The fabric bit (FAB, DESIGN.md 2.41 item 4; coordinator 2026-12-16: scoped). Set while a call on a mesh of more than
// one device with fabric enabled (tt::tt_fabric::GetFabricConfig(mesh) != DISABLED) is planned and its programs are
// built: every NoC1 DRAM read of the program is then at most RD1_MAX bytes per command (kernels/amm_rd1.h, the kernels'
// AMM_RD1), larger reads only on NoC0, and the planner prices the split reads and offers only programs that can obey it
// (no transposed 2D: its weight strips are NoC1 reads; no swapped BANDS: its weight stream is on NoC1). The bit is in
// the plan key and the program-cache key (NativeLaunch::fabric). Single die, or fabric off: no bit, nothing changes.
// A thread-local scope: the planner's memos that depend on it are banked per bit.
namespace lock_detail {
inline thread_local bool t_fabric = false;
}  // namespace lock_detail
inline bool fabric_bit() { return lock_detail::t_fabric; }
struct FabricScope {
    bool old;
    explicit FabricScope(bool on) : old(lock_detail::t_fabric) { lock_detail::t_fabric = on; }
    ~FabricScope() { lock_detail::t_fabric = old; }
    FabricScope(const FabricScope&) = delete;
    FabricScope& operator=(const FabricScope&) = delete;
};

// The split reads' price applies under the bit, or under the pricing-study hook RD1_SPLIT=1 / 2 (KRN 2026-12-16;
// offline only: 1 the transposed 2D and the swapped BANDS not offered, 2 the transposed 2D re-oriented)
inline bool rd1_split() {
    if (fabric_bit()) {
        return true;
    }
    const auto v = debug::get_or("RD1_SPLIT", "0");
    return v == "1" || v == "2";
}
// RD1_SPLIT=2 (pricing study only): the transposed 2D re-oriented (weight strips on NoC0, the in0 pages on NoC1 split),
// priced with the transposed geometry's other terms unchanged (its multicast routes are the transposed program's)
inline bool rd1_tr_reorient() { return !fabric_bit() && debug::get_or("RD1_SPLIT", "0") == "2"; }
inline uint32_t rd1_pieces(double bytes) { return bytes <= RD1_MAX ? 1u : uint32_t((bytes + RD1_MAX - 1) / RD1_MAX); }
// The issue of each further <= 1 KiB piece of a split read, RISC cycles. amm_dram_read issues every piece as a plain
// noc_async_read: Measured 34.4 cycles a command (RDP probe, exabox 285845, QB2 p01t01 die 0, 1.35 GHz: one core, an
// 8 KiB run cut into 1 KiB plain reads with no per-page address arithmetic; DESIGN.md 2.41 "RDP probe results"). The
// first piece is the kernel's own per-page issue. Pricing-study hook RD1_WS overrides it (unset outside the bit: the
// plain split, every piece a full request at its kernel's issue cost).
inline constexpr double RD1_WS_PLAIN = 34.4;
inline double rd1_ws() {
    const auto v = debug::get_or("RD1_WS", "");
    if (!v.empty()) {
        return std::stod(v);
    }
    return fabric_bit() ? RD1_WS_PLAIN : -1.0;
}
// -> the issue of a read of `pieces` commands, in full requests of c_full cycles
inline double rd1_iss(double pieces, double c_full) {
    const double ws = rd1_ws();
    return (pieces <= 1.0 || ws < 0.0) ? pieces : 1.0 + (pieces - 1.0) * ws / c_full;
}
// the GDDR channel's efficiency by request bytes: 1 / 2 / >= 4 KiB at 0.93 / 0.99 / 1.0, log-linear between (Measured:
// cost1d REQ_EFF, the same table; DESIGN §2.18)
inline double req_eff(double b) {
    if (b >= 4096) {
        return 1.0;
    }
    if (b <= 1024) {
        return 0.93;
    }
    if (b <= 2048) {
        return 0.93 + 0.06 * std::log2(b / 1024.0);
    }
    return 0.99 + 0.01 * std::log2(b / 2048.0);
}

}  // namespace ttnn::experimental::prim::automatmul
