// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/risc_type.hpp>

#include "harness/bringup_env.hpp"

namespace quasar_bringup {

tt::umd::RiscType dm_flag(uint32_t dm);

// qsr.s1 tile reset register values (grendel py/tb/grendel/overlay.py): every DM held after the SMC boot, and every
// DM held after a hold through grendel's reset model, which also sets the reserved bits 27:26.
inline constexpr uint64_t QSR_TILE_RESET_AT_BOOT = 0x1F030D00FF;
inline constexpr uint64_t QSR_TILE_RESET_DMS_HELD = 0x1F0F0D00FF;

// The exact tt-umd reset calls. On the emulator the ALL_NEO_DMS calls are chip-wide. On qsr.s1 hold_dm and release_dm
// send grendel's tile frame, and release_all_dms throws.
void hold_dm(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t dm);
void release_dm(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t dm);
void hold_all_dms(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);
void release_all_dms(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// Create before release_dm: holds the DM again on every way out of the scope, a throw or an early return included.
// hold() is the normal path and throws if the hold fails; once it succeeds the destructor does nothing.
class DmHoldGuard {
public:
    DmHoldGuard(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t dm);
    // Every DM of each node (hold_all_dms). On the emulator that call is chip-wide, so one node covers the chip; on
    // qsr.s1 each DM of each node gets its own command.
    DmHoldGuard(tt::umd::Cluster& cluster, std::vector<tt::umd::CoreCoord> nodes);
    ~DmHoldGuard();
    DmHoldGuard(const DmHoldGuard&) = delete;
    DmHoldGuard& operator=(const DmHoldGuard&) = delete;
    DmHoldGuard(DmHoldGuard&&) = delete;
    DmHoldGuard& operator=(DmHoldGuard&&) = delete;

    // Arms the guard again, then releases what it holds; so a release after hold() is covered too.
    void release();
    void hold();

private:
    std::string what() const;
    void hold_node(const tt::umd::CoreCoord& node);

    tt::umd::Cluster& cluster_;
    std::vector<tt::umd::CoreCoord> nodes_;
    std::optional<uint32_t> dm_;  // empty: every DM
    bool armed_ = true;
};

// Engine e's SOFT_RESET_0; the value must stay within the TRISC bits 0x7800.
void soft_reset0(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t engine, uint32_t value);
uint32_t read_soft_reset0(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t engine);

// TRISC k = 4 * engine + TRISC t; bit 11 + t of engine k / 4's SOFT_RESET_0 holds it.
uint32_t trisc_reset_bit(uint32_t k);
// Read-modify-write of TRISC k's bit; throws if SOFT_RESET_0 holds a bit outside 0x7800.
void release_trisc(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k);
void hold_trisc(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k);
// SOFT_RESET_0 = 0x7800 (every TRISC held) or 0 (every TRISC released) on every engine of node.
void hold_all_triscs(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);
void release_all_triscs(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// TRISC k's start registers: its RESET_PC and its bit of the engine's PC_OVERRIDE.
struct TriscStart {
    uint32_t pc = 0;
    bool override = false;
};
// With pc: RESET_PC = pc, then the override bit set, as dm.cc set_deassert_addresses does. Without: the override bit
// cleared and RESET_PC = 0 (the reset values), so TRISC k starts at the RTL default. Read-modify-write of PC_OVERRIDE.
void set_trisc_start(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k, std::optional<uint32_t> pc);
TriscStart read_trisc_start(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k);

// Emulator only: the coarse Tensix release, which tt-umd sends chip-wide for any TRISC flag.
// Throws on ttsim, where tt-umd maps the TRISC flags onto DM3-DM6.
void coarse_tensix_release(tt::umd::Cluster& cluster, Backend backend, const tt::umd::CoreCoord& node);

// Create before a TRISC release: on every way out SOFT_RESET_0 = 0x7800 on every engine of every node (plain writes).
// hold() is the normal path (TRISC k's bit, or all TRISCs); once it succeeds the destructor does nothing.
class TriscHoldGuard {
public:
    // k empty: all 16 TRISCs of each node.
    TriscHoldGuard(tt::umd::Cluster& cluster, std::vector<tt::umd::CoreCoord> nodes, std::optional<uint32_t> k);
    ~TriscHoldGuard();
    TriscHoldGuard(const TriscHoldGuard&) = delete;
    TriscHoldGuard& operator=(const TriscHoldGuard&) = delete;
    TriscHoldGuard(TriscHoldGuard&&) = delete;
    TriscHoldGuard& operator=(TriscHoldGuard&&) = delete;

    // Arms the guard again, then releases what it holds.
    void release();
    void hold();

private:
    std::string what() const;

    tt::umd::Cluster& cluster_;
    std::vector<tt::umd::CoreCoord> nodes_;
    std::optional<uint32_t> k_;
    bool armed_ = true;
};

// ttsim only: the cores tt-umd reports as held on this node. Bits 11-14 decode as DM3-DM6 and as TRISC groups.
tt::umd::RiscType held_cores(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);
bool dm_held(tt::umd::RiscType held, uint32_t dm);
std::string held_dms_string(tt::umd::RiscType held);

}  // namespace quasar_bringup
