// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "harness/bringup_reset.hpp"

#include <fmt/format.h>

#include <array>
#include <exception>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"
#include "harness/bringup_stubs.hpp"
#include "internal/tt-2xx/quasar/tensix_neo_reg.h"

namespace quasar_bringup {

using tt::umd::RiscType;

static_assert(BRINGUP_SOFT_RESET_0 == NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_SOFT_RESET_0_REG_ADDR);
static_assert(BRINGUP_SOFT_RESET_0 + BRINGUP_ENGINE_STRIDE == NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_SOFT_RESET_0_REG_ADDR);
static_assert(BRINGUP_SOFT_RESET_0_TRISC_MASK == T6_DEBUG_REGS_SOFT_RESET_0_RISC_CONTROL_SOFT_RESET_MASK);
static_assert(BRINGUP_SOFT_RESET_0_TRISC_MASK == (0xF << BRINGUP_SOFT_RESET_0_TRISC_SHIFT));
static_assert(BRINGUP_TRISC_RESET_PC == NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC0_RESET_PC_REG_ADDR);
static_assert(BRINGUP_TRISC_RESET_PC + 4 == NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC1_RESET_PC_REG_ADDR);
static_assert(BRINGUP_TRISC_RESET_PC + 12 == NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC3_RESET_PC_REG_ADDR);
static_assert(
    BRINGUP_TRISC_RESET_PC + (3 * BRINGUP_ENGINE_STRIDE) == NEO_REGS_3__LOCAL_REGS_DEBUG_REGS_TRISC0_RESET_PC_REG_ADDR);
static_assert(BRINGUP_TRISC_PC_OVERRIDE == NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR);
static_assert(
    BRINGUP_TRISC_PC_OVERRIDE + BRINGUP_ENGINE_STRIDE ==
    NEO_REGS_1__LOCAL_REGS_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_REG_ADDR);
static_assert(BRINGUP_TRISC_PC_OVERRIDE_MASK == T6_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE_TRISC_RESET_PC_OVERRIDE_MASK);

namespace {

constexpr std::array<RiscType, 8> DM_FLAGS = {
    RiscType::DM0,
    RiscType::DM1,
    RiscType::DM2,
    RiscType::DM3,
    RiscType::DM4,
    RiscType::DM5,
    RiscType::DM6,
    RiscType::DM7,
};

// qsr.s1: grendel takes a per-DM reset command only in its own tile frame, the descriptor's minus (1,1); a descriptor
// coordinate ends the session. tt-umd sends a LITERAL coordinate unchanged. Reads and writes keep the descriptor's.
tt::umd::CoreCoord reset_coord(const tt::umd::CoreCoord& node) {
    if (Harness::get().backend() != Backend::QSR_S1) {
        return node;
    }
    return tt::umd::CoreCoord(node.x - 1, node.y - 1, node.core_type, tt::CoordSystem::LITERAL);
}

// qsr.s1: a reset command is never answered, and grendel ends the session on one it rejects, so the next read hangs.
// A read right after the first command of each kind to a node, with a log line first, names the command in that case.
void qsr_check_first_command(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, bool release) {
    static std::set<std::tuple<size_t, size_t, bool>> checked;
    if (Harness::get().backend() != Backend::QSR_S1 || !checked.insert({node.x, node.y, release}).second) {
        return;
    }
    const tt::umd::CoreCoord sent = reset_coord(node);
    log_line(
        "qsr.s1: first per-DM {} for {} sent as grendel tile ({},{}); reading N0 NOC_NODE_ID (a hang here means "
        "grendel rejected it)",
        release ? "release" : "hold",
        xy(node),
        sent.x,
        sent.y);
    read32(cluster, Harness::get().n0(), BRINGUP_NOC_NODE_ID);
}

}  // namespace

RiscType dm_flag(uint32_t dm) { return DM_FLAGS.at(dm); }

void hold_dm(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t dm) {
    cluster.assert_risc_reset(0, reset_coord(node), dm_flag(dm));
    qsr_check_first_command(cluster, node, false);
}

void release_dm(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t dm) {
    // A per-DM command for a blocked node moves a DE DM instead, so the release would be recorded for the wrong
    // node. Refused before anything is recorded or released.
    const SingleDmNodes nodes = single_dm_nodes(Harness::get());
    for (const tt::umd::CoreCoord& blocked : nodes.blocked) {
        if (blocked.x == node.x && blocked.y == node.y) {
            throw std::logic_error(
                fmt::format("release_dm: DM{} on {} refused: {}", dm, xy(node), nodes.blocked_reason));
        }
    }
    note_dms_released(node);
    cluster.deassert_risc_reset(0, reset_coord(node), dm_flag(dm), /*staggered_start=*/false);
    qsr_check_first_command(cluster, node, true);
}

void hold_all_dms(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    cluster.assert_risc_reset(0, node, RiscType::ALL_NEO_DMS);
}

void release_all_dms(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    // On the emulator ALL_NEO_DMS is chip-wide: it starts the DMs of every Tensix node and every DE.
    const Harness& h = Harness::get();
    // On qsr.s1 grendel sends a chip-wide release as one multicast that misses the DEs, yet records them as released,
    // so the next per-DM hold of a DE would write that record back and start its other 7 DMs.
    if (h.backend() == Backend::QSR_S1) {
        throw std::logic_error("release_all_dms: qsr.s1 releases DMs only through per-DM commands");
    }
    if (h.is_ttsim()) {
        note_dms_released(node);
    } else {
        for (const auto* nodes : {&h.tensix(), &h.de()}) {
            for (const tt::umd::CoreCoord& any : *nodes) {
                note_dms_released(any);
            }
        }
    }
    cluster.deassert_risc_reset(0, node, RiscType::ALL_NEO_DMS, /*staggered_start=*/false);
}

DmHoldGuard::DmHoldGuard(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t dm) :
    cluster_(cluster), nodes_{node}, dm_(dm) {}

DmHoldGuard::DmHoldGuard(tt::umd::Cluster& cluster, std::vector<tt::umd::CoreCoord> nodes) :
    cluster_(cluster), nodes_(std::move(nodes)) {}

std::string DmHoldGuard::what() const {
    const std::string cores = dm_ ? fmt::format("DM{}", *dm_) : "all DMs";
    if (nodes_.size() == 1) {
        return fmt::format("{} on {}", cores, xy(nodes_.front()));
    }
    return fmt::format("{} on {} nodes", cores, nodes_.size());
}

void DmHoldGuard::hold_node(const tt::umd::CoreCoord& node) {
    if (dm_) {
        hold_dm(cluster_, node, *dm_);
    } else if (Harness::get().backend() == Backend::QSR_S1) {
        // qsr.s1: per-DM commands only, as for the release.
        for (uint32_t dm = 0; dm < DM_FLAGS.size(); dm++) {
            hold_dm(cluster_, node, dm);
        }
    } else {
        hold_all_dms(cluster_, node);
    }
}

// Runs during unwinding too, so it logs a failed hold instead of throwing, and still tries the other nodes.
DmHoldGuard::~DmHoldGuard() {
    if (!armed_) {
        return;
    }
    for (size_t i = 0; i < nodes_.size(); i++) {
        try {
            if (i == 0) {
                log_line("holding {} (early exit)", what());
            }
            hold_node(nodes_[i]);
        } catch (const std::exception& e) {
            log_line("holding on {} failed: {}", xy(nodes_[i]), e.what());
        } catch (...) {
            log_line("holding on {} failed", xy(nodes_[i]));
        }
    }
}

void DmHoldGuard::release() {
    armed_ = true;
    log_line("releasing {}", what());
    for (const tt::umd::CoreCoord& node : nodes_) {
        if (dm_) {
            release_dm(cluster_, node, *dm_);
        } else if (Harness::get().backend() == Backend::QSR_S1) {
            for (uint32_t dm = 0; dm < DM_FLAGS.size(); dm++) {
                release_dm(cluster_, node, dm);
            }
        } else {
            release_all_dms(cluster_, node);
        }
    }
}

void DmHoldGuard::hold() {
    log_line("holding {}", what());
    for (const tt::umd::CoreCoord& node : nodes_) {
        hold_node(node);
    }
    armed_ = false;
}

void soft_reset0(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t engine, uint32_t value) {
    if ((value & ~static_cast<uint32_t>(BRINGUP_SOFT_RESET_0_TRISC_MASK)) != 0 || engine >= BRINGUP_NUM_ENGINES) {
        throw std::invalid_argument(fmt::format("SOFT_RESET_0 engine {} value {:#x} out of range", engine, value));
    }
    // A clear bit lets that TRISC run (on the emulator once the coarse release is sent too).
    const uint32_t running = (~value & BRINGUP_SOFT_RESET_0_TRISC_MASK) >> BRINGUP_SOFT_RESET_0_TRISC_SHIFT;
    note_triscs_released(node, running << (4 * engine));
    write32(cluster, node, BRINGUP_SOFT_RESET_0 + (engine * BRINGUP_ENGINE_STRIDE), value);
}

uint32_t read_soft_reset0(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t engine) {
    if (engine >= BRINGUP_NUM_ENGINES) {
        throw std::invalid_argument(fmt::format("SOFT_RESET_0 engine {} out of range", engine));
    }
    return read32(cluster, node, BRINGUP_SOFT_RESET_0 + (engine * BRINGUP_ENGINE_STRIDE));
}

namespace {

uint32_t trisc_engine(uint32_t k) {
    if (k >= BRINGUP_NUM_TRISCS) {
        throw std::invalid_argument(fmt::format("TRISC {} out of range", k));
    }
    return k / 4;
}

// SOFT_RESET_0 of TRISC k's engine with its bit set (hold) or cleared (release).
void set_trisc_bit(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k, bool hold) {
    const uint32_t engine = trisc_engine(k);
    const uint32_t value = read_soft_reset0(cluster, node, engine);
    if ((value & ~static_cast<uint32_t>(BRINGUP_SOFT_RESET_0_TRISC_MASK)) != 0) {
        throw std::runtime_error(
            fmt::format("{} engine {} SOFT_RESET_0 reads {:#x}: bits outside the TRISC mask", xy(node), engine, value));
    }
    const uint32_t bit = trisc_reset_bit(k);
    soft_reset0(cluster, node, engine, hold ? (value | bit) : (value & ~bit));
}

uint64_t trisc_pc_reg(uint32_t k) {
    return BRINGUP_TRISC_RESET_PC + (uint64_t{trisc_engine(k)} * BRINGUP_ENGINE_STRIDE) + (4 * (k % 4));
}

uint64_t trisc_override_reg(uint32_t k) {
    return BRINGUP_TRISC_PC_OVERRIDE + (uint64_t{trisc_engine(k)} * BRINGUP_ENGINE_STRIDE);
}

}  // namespace

uint32_t trisc_reset_bit(uint32_t k) { return 1U << (BRINGUP_SOFT_RESET_0_TRISC_SHIFT + (k % 4)); }

void release_trisc(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k) {
    set_trisc_bit(cluster, node, k, false);
}

void hold_trisc(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k) {
    set_trisc_bit(cluster, node, k, true);
}

void hold_all_triscs(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        soft_reset0(cluster, node, engine, BRINGUP_SOFT_RESET_0_TRISC_MASK);
    }
}

void release_all_triscs(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    for (uint32_t engine = 0; engine < BRINGUP_NUM_ENGINES; engine++) {
        soft_reset0(cluster, node, engine, 0);
    }
}

void set_trisc_start(
    tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k, std::optional<uint32_t> pc) {
    const uint32_t bit = 1U << (k % 4);
    const uint32_t value = read32(cluster, node, trisc_override_reg(k));
    if ((value & ~static_cast<uint32_t>(BRINGUP_TRISC_PC_OVERRIDE_MASK)) != 0) {
        throw std::runtime_error(fmt::format(
            "{} engine {} PC_OVERRIDE reads {:#x}: bits outside the mask", xy(node), trisc_engine(k), value));
    }
    if (pc) {
        write32(cluster, node, trisc_pc_reg(k), *pc);
        write32(cluster, node, trisc_override_reg(k), value | bit);
    } else {
        write32(cluster, node, trisc_override_reg(k), value & ~bit);
        write32(cluster, node, trisc_pc_reg(k), 0);
    }
}

TriscStart read_trisc_start(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k) {
    return TriscStart{
        .pc = read32(cluster, node, trisc_pc_reg(k)),
        .override = (read32(cluster, node, trisc_override_reg(k)) & (1U << (k % 4))) != 0,
    };
}

void coarse_tensix_release(tt::umd::Cluster& cluster, Backend backend, const tt::umd::CoreCoord& node) {
    if (backend != Backend::AETHER) {
        throw std::logic_error(fmt::format("coarse Tensix release on {}: emulator only", backend_name(backend)));
    }
    log_line("emulator: coarse Tensix release (chip-wide), sent through {}", xy(node));
    cluster.deassert_risc_reset(0, node, RiscType::ALL_NEO_TRISCS, /*staggered_start=*/false);
}

TriscHoldGuard::TriscHoldGuard(
    tt::umd::Cluster& cluster, std::vector<tt::umd::CoreCoord> nodes, std::optional<uint32_t> k) :
    cluster_(cluster), nodes_(std::move(nodes)), k_(k) {}

std::string TriscHoldGuard::what() const {
    const std::string cores = k_ ? fmt::format("TRISC{}", *k_) : "all TRISCs";
    if (nodes_.size() == 1) {
        return fmt::format("{} on {}", cores, xy(nodes_.front()));
    }
    return fmt::format("{} on {} nodes", cores, nodes_.size());
}

// Runs during unwinding too, so it logs a failed hold instead of throwing, and still tries the other nodes.
TriscHoldGuard::~TriscHoldGuard() {
    if (!armed_) {
        return;
    }
    for (size_t i = 0; i < nodes_.size(); i++) {
        try {
            if (i == 0) {
                log_line("holding {} (early exit): SOFT_RESET_0 = {:#x}", what(), BRINGUP_SOFT_RESET_0_TRISC_MASK);
            }
            hold_all_triscs(cluster_, nodes_[i]);
        } catch (const std::exception& e) {
            log_line("holding TRISCs on {} failed: {}", xy(nodes_[i]), e.what());
        } catch (...) {
            log_line("holding TRISCs on {} failed", xy(nodes_[i]));
        }
    }
}

void TriscHoldGuard::release() {
    armed_ = true;
    log_line("releasing {}", what());
    for (const tt::umd::CoreCoord& node : nodes_) {
        if (k_) {
            release_trisc(cluster_, node, *k_);
        } else {
            release_all_triscs(cluster_, node);
        }
    }
}

void TriscHoldGuard::hold() {
    log_line("holding {}", what());
    for (const tt::umd::CoreCoord& node : nodes_) {
        if (k_) {
            hold_trisc(cluster_, node, *k_);
        } else {
            hold_all_triscs(cluster_, node);
        }
    }
    armed_ = false;
}

RiscType held_cores(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node) {
    return cluster.get_risc_reset_state(0, node);
}

bool dm_held(RiscType held, uint32_t dm) { return (held & dm_flag(dm)) != RiscType::NONE; }

std::string held_dms_string(RiscType held) {
    std::string out;
    for (uint32_t dm = 0; dm < DM_FLAGS.size(); dm++) {
        if (dm_held(held, dm)) {
            out += fmt::format("{}DM{}", out.empty() ? "" : ",", dm);
        }
    }
    return out.empty() ? "none" : out;
}

}  // namespace quasar_bringup
