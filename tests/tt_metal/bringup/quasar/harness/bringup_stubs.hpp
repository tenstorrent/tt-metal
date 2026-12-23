// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/types/core_coordinates.hpp>

#include "bringup_layout.h"

namespace quasar_bringup {

// QUASAR_BRINGUP_STUB_DIR from the environment, else the build-tree folder compiled in.
std::filesystem::path stub_dir();

// A stub .bin as words, padded to a multiple of 4 bytes. Throws if missing or larger than max_bytes.
std::vector<uint32_t> read_stub_file(const std::string& file_name, size_t max_bytes);

// Outcome of a write or a read-back compare.
struct StubCheck {
    size_t bytes_checked = 0;
    size_t mismatches = 0;
    std::string first_mismatch;  // empty when all bytes match
};

// Writes DM stub A at L1 0x0 (marker MARK_A at +4), zeros over the DM mode words and the slots, and park in the TRISC
// mode words, once per node per process, then reads every written range back. Later calls only re-check the code.
StubCheck ensure_dm_stub_loaded(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// Re-reads the DM stub code bytes and compares them.
StubCheck verify_dm_stub(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// The DM stub words as written to L1 (the .bin with the marker patched in).
const std::vector<uint32_t>& dm_stub_image();

// Marks node as not loaded, so the next ensure_dm_stub_loaded writes everything again. For tests that overwrite low L1.
void forget_dm_stub(const tt::umd::CoreCoord& node);

// Writes the mode words of DM0-DM7 (the low word of each 8-byte entry; the high word is written 0).
void write_dm_modes(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, const std::array<uint32_t, 8>& modes);

// Every DM mode word = park, the safe state between tests.
void park_dm_modes(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// TRISC k's copy: the default one at its RTL start address, or the override one; and the marker patched into it.
uint64_t trisc_stub_addr(uint32_t k, bool override);
uint32_t trisc_marker(uint32_t k, bool override);

// Writes the 16 default and 16 override TRISC copies, parks the TRISC mode words and zeroes the TRISC slots, once per
// Tensix node per process, then reads every written range back and compares. Later calls only re-check the code bytes.
StubCheck ensure_trisc_stubs_loaded(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// Re-reads the code bytes of the 32 TRISC copies and compares them.
StubCheck verify_trisc_stubs(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// Marks node as not loaded, so the next ensure_trisc_stubs_loaded writes everything again.
void forget_trisc_stubs(const tt::umd::CoreCoord& node);

// Writes the mode words of TRISC0-TRISC15 (the low word of each 8-byte entry; the high word is written 0).
void write_trisc_modes(
    tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node, const std::array<uint32_t, BRINGUP_NUM_TRISCS>& modes);

// Every TRISC mode word = park.
void park_trisc_modes(tt::umd::Cluster& cluster, const tt::umd::CoreCoord& node);

// A core that ran code at an L1 address may keep the old code in its I$, and a DM also in its node's L2, so
// that code must not change for the rest of the process. The release helpers record what each release starts.
void note_dms_released(const tt::umd::CoreCoord& node);
void note_triscs_released(const tt::umd::CoreCoord& node, uint32_t triscs);

// One L1 code range that a core released in this process ran.
struct RanCode {
    uint64_t addr = 0;
    uint64_t bytes = 0;
    std::string name;
};

// The ran code ranges of node that [addr, addr + bytes) overlaps: the DM stub region [0, STUB_MAX_BYTES) once any DM of
// node was released, and both copies of TRISC k once TRISC k was.
std::vector<RanCode> ran_code_overlaps(const tt::umd::CoreCoord& node, uint64_t addr, uint64_t bytes);

}  // namespace quasar_bringup
