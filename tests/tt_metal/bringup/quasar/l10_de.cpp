// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Layer 10: every DM of each DE runs the DM stub in report mode while the Tensix nodes' DMs park.

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "bringup_layout.h"
#include "harness/bringup_env.hpp"
#include "harness/bringup_io.hpp"
#include "harness/bringup_report.hpp"
#include "harness/bringup_reset.hpp"
#include "harness/bringup_stubs.hpp"
#include "harness/bringup_wait.hpp"
#include "l5_node.hpp"
#include "layers.hpp"

namespace quasar_bringup {

// The DM stub on each DE in report mode, park on every Tensix node, then every DM released: chip-wide on the emulator,
// each node's own release_all_dms on ttsim, and on qsr.s1 one DE at a time through per-DM commands. Pass: all 8 slots
// of each DE report.
void l10_1_de_stub(Harness& h) {
    if (h.de().empty()) {
        GTEST_SKIP() << "S:noDE: the image has no DE";
    }
    tt::umd::Cluster& cluster = h.cluster();
    // On every way out each DE keeps the DM stub its DMs ran at L1[0], with its DM mode words parked: a DM may keep
    // old code in its caches after a rewrite.
    const OnScopeExit park_des([&] {
        for (const CoreCoord& de : h.de()) {
            park_dm_modes(cluster, de);
        }
    });
    GridLetters letters;
    const auto check_de = [&](TargetResult& result) {
        std::vector<uint32_t> silent;
        for (uint32_t dm = 0; dm < 8; dm++) {
            // Released but never ran: ALIVE is 0 and the echo still holds the sentinel. A run that released nothing
            // never read the slots, so they are all 0 and no DM counts.
            if (result.slots[dm].at(BRINGUP_OFF_ALIVE) == 0 &&
                result.slots[dm].at(BRINGUP_OFF_MODE_ECHO) == ECHO_SENTINEL) {
                silent.push_back(dm);
            }
        }
        // A host write that would change code a DM ran fails where it happens: it may still be cached.
        if (!silent.empty()) {
            result.why.push_back(fmt::format(
                "{} DE DM(s) {} never ran the stub: released, but ALIVE 0 and the echo unchanged (they may have run "
                "old code from a cache: see any refused-write failure above)",
                xy(result.node),
                fmt::join(silent, ",")));
        }
        fail_all(result.why);
        record_letter("de_stub", result.node, result.letter);
        letters[key(result.node)] = result.letter;
    };
    if (h.backend() == Backend::QSR_S1) {
        // qsr.s1 releases DE DMs only through per-DM commands, so each DE runs alone, after a control run on N0.
        const std::vector<std::string> control = qsr_n0_dm0_control(h);
        if (!control.empty()) {
            fail_all(control);
            FAIL() << "the per-DM release does not work on N0 " << xy(h.n0()) << ", so a DE result would mean nothing";
        }
        // NE, SE, NW: grendel's own t6x1 tests use only the NE DE.
        std::vector<CoreCoord> des = h.de();
        std::sort(des.begin(), des.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return std::pair(a.x, a.y) > std::pair(b.x, b.y);
        });
        for (const CoreCoord& de : des) {
            const CoreRun run{
                .phase = fmt::format("de_stub_{}", xy(de)),
                .targets = {de},
                .dm_modes = dm_modes_all(BRINGUP_DM_MODE_REPORT)};
            check_de(run_cores(h, wait_budget(), run).front());
        }
        // Log only, after every result: whether grendel's per-DM writes reached each DE.
        for (const CoreCoord& de : des) {
            log_line(
                "qsr.s1: reading the tile reset register of DE {} (expect {:#x} if the per-DM writes landed, {:#x} if "
                "none did)",
                xy(de),
                QSR_TILE_RESET_DMS_HELD,
                QSR_TILE_RESET_AT_BOOT);
            log_line("qsr.s1: DE {} tile reset = {:#018x}", xy(de), read64_ttsim_tile_reset(cluster, de));
        }
    } else {
        const CoreRun run{.phase = "de_stub", .targets = h.de(), .dm_modes = dm_modes_all(BRINGUP_DM_MODE_REPORT)};
        for (TargetResult& result : run_cores(h, wait_budget(), run)) {
            check_de(result);
        }
    }
    print_grid("L10_1 every DM of each DE runs the DM stub in report mode (letter at the DE)", letters);
}

}  // namespace quasar_bringup
