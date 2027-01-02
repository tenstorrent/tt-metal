// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/types/core_coordinates.hpp>

#include "harness/bringup_env.hpp"
#include "harness/bringup_report.hpp"

// Layer 4 helpers that Layer 5 also uses (l4_trisc.cpp), so both layers share one gate and one coarse release.
namespace quasar_bringup {

// Whether SOFT_RESET_0 of every engine of node reads value; each engine that does not goes to why.
bool soft_reset0_reads(
    tt::umd::Cluster& cluster,
    const tt::umd::CoreCoord& node,
    uint32_t value,
    std::string_view when,
    bool always_log,
    std::vector<std::string>& why);

// Gate before a TRISC release: on every Tensix node the TRISC copies read back, the modes are parked and SOFT_RESET_0
// reads 0x7800. Then the emulator coarse release, once per process. False: release nothing.
bool triscs_ready(Harness& h);

// What TRISC k leaves in its slot when it runs its default or override copy in mode.
TriscExpect trisc_expect(uint32_t k, bool override, uint32_t mode);

// Start registers of TRISC k: its override copy, or the RTL default. False, with a failure, if they do not read back.
bool start_from(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, uint32_t k, bool override);

}  // namespace quasar_bringup
