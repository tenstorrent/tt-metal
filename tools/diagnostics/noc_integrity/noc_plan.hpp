// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>

// The device kernel's ABI, next to the kernel (tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp),
// which shares its include files with the deployment Ethernet and DRAM kernels
#include "noc_integrity_types.hpp"

// What each case of the NOC integrity screen runs: the NOC_TEST_* settings, each chip's sources and destinations, the
// core layouts, and the slots, waves and batches. The kernel ABI comes from noc_integrity_types.hpp.
namespace tt::tt_metal::noc_integrity {

inline constexpr const char* KERNEL = "tests/tt_metal/tt_metal/deployment/kernels/noc_integrity_kernel.cpp";
// Written over every result before a pass: a kernel that never starts cannot pass on old data
inline constexpr uint32_t STATUS_STALE = 0xBAD0BAD0;
inline constexpr uint32_t ALL_TXNS = (1u << NOC_TXNS) - 1;
inline constexpr uint32_t NUM_ANY_TXNS = 2 * NOC_TXNS;  // a record's failing-types word: unicast or multicast types
inline constexpr uint32_t MAX_DESTS = 64;               // destinations per kernel launch
inline constexpr uint32_t ALIGN = 64;
inline constexpr size_t RECORD_WORDS = NOC_RESULT_WORDS;
inline constexpr uint32_t RECORD_BYTES = RECORD_WORDS * sizeof(uint32_t);
inline constexpr std::array<int, 2> UNUSED_GALAXY_ETH_CHANNELS = {10, 11};  // unused by design on a Blackhole Galaxy
inline constexpr int EXIT_WEDGED = 3;                                       // process exit code when a chip wedges
inline constexpr int RELEASE_S = 60;  // how long a wedged run waits for the VF sweep's forces to be released
// Multicast types 16-31 (NOC_TXN_MCAST); from_eth_multicast runs those without loopback, since an Ethernet sender
// is never inside a Tensix rectangle
inline constexpr uint32_t MCAST_TXNS = ALL_TXNS << NOC_TXNS;
inline constexpr uint32_t MCAST_ETH_TXNS = 0x33330000;
// An Ethernet kernel takes far more runtime args than a Tensix one, so an Ethernet sender reads its whole grid back in
// one launch
inline constexpr uint32_t MCAST_ETH_MAX_DESTS = 256;
// from_tensix_multicast: destination slots by role: 2 for the hops a core receives (one per direction), one per
// corner's fan-out, then one per sweep launch (rows, columns, two band launches). Per NOC when both NOCs run at once.
inline constexpr uint32_t MCAST_ROLE_SLOTS = 10;
// from_host_multicast: host multicasts through the PCIe tile have one transaction type, whatever the multicast TLB
// window sends; its records carry type PCIE_TXN, which txn_str names for that case only
inline constexpr uint32_t PCIE_TXN = NOC_TXNS;
// tt-metal's L1 ECC halt record (l1_ecc_halt_msg_t, tt_metal/hw/inc/hostdev/dev_msgs.h), left by a Blackhole Tensix
// BRISC's ECC interrupt handler before it halts the core: reason, ECC_CTRL, L1 counts (DBE [5:0], SBE [14:7]), the last
// L1 error's valid bit [31], banks 0-15 one-hot [27:12] and row [11:0], its banks 16-31 one-hot [27:12], program id
inline constexpr uint32_t L1_ECC_HALT_WORDS = 6;
inline constexpr uint32_t L1_ECC_HALT_DBE = 0xECC00001;
inline constexpr uint32_t L1_ECC_HALT_UNEXPECTED = 0xECC00003;

using Record = std::array<uint32_t, RECORD_WORDS>;

// The five cases, named for who sends, unicast or multicast
enum class Case {
    FROM_ETH_UNICAST,
    FROM_TENSIX_UNICAST,
    FROM_TENSIX_MULTICAST,
    FROM_ETH_MULTICAST,
    FROM_HOST_MULTICAST
};
std::string_view case_name(Case test_case);
bool is_eth(Case test_case);

// A round of a pass: the burst (how many times a slice is written before its barrier), and whether a multicast round
// sends back to back (NOC_MCAST_SYNC_BACK_TO_BACK: several in flight, one barrier per chain)
struct Round {
    int64_t burst = 1;
    bool back_to_back = false;
    bool operator==(const Round&) const = default;
};

// The NOC_TEST_* settings the case reads, named, defaulted, parsed (Python's int(text, 0)) and checked
struct Settings {
    Case test_case = Case::FROM_ETH_UNICAST;
    // The multicast cases: the NOC_MCAST_SYNC_* their multicasts send around their data (NOC_TEST_MCAST_FLAGS,
    // _ATOMICS); from_host_multicast: the 4-byte flag, as firmware load multicasts 4-byte messages too
    uint32_t mcast_sync = 0;
    int64_t iterations = 1;
    int64_t slice_size = 4096;
    int64_t timeout_ms = 2000;
    int64_t packet_size = 2048;
    // Each pass runs every launch in each round in turn: the unicast cases at burst 1, then at burst 8; the kernel
    // multicast cases one at a time, then back to back; from_host_multicast once
    std::vector<Round> rounds = {{1, false}, {8, false}};
    int64_t vc = 2;
    int64_t tensix_rows = 0;
    int64_t dram_all_nius = 0;
    int64_t pcie = 2;
    int64_t arc = 2;
    int64_t x280 = 2;
    std::optional<std::set<int64_t>> eth_channels;  // none: every channel (Ethernet cases)
    bool every_tensix = false;                      // NOC_TEST_EVERY_TENSIX=1 (from_tensix_unicast)
    std::vector<uint32_t> pcie_nocs = {0, 1};       // NOC_TEST_PCIE_NOCS (from_host_multicast)
    int64_t txn_mask = 0;
    int64_t inject_txn = NOC_INJECT_ANY;
    int64_t inject_chip = -1;
    std::array<int64_t, 2> inject_xy = {NOC_INJECT_ANY, NOC_INJECT_ANY};
    std::optional<std::string> inject_dest;  // NOC_TEST_INJECT_DEST as given
    bool dry_run = false;
    bool exit_on_hang = true;
};

// Throws on a value Python's int() rejects and on a failed check, with the message the Python test gave
Settings read_settings(Case test_case);
// Round r of a pass: "burst <n>", or "one at a time" and "back to back" in a case with a back-to-back round
std::string round_name(const Settings& p, size_t r);
// A pass's rounds for the plan line: "burst 1 and 8", or "burst 1, one at a time, then ... back to back (...)"
std::string rounds_str(const Settings& p);
// What a failure line adds about the rounds (indices into p.rounds) its pair failed in: " at burst 8", " at bursts 1
// and 8", or " back to back only", " one at a time only", " in both rounds"
std::string rounds_suffix(const Settings& p, const std::set<int64_t>& rounds);

// NOC_TEST_WAIT_S as Python's float() reads it, or none when unset or empty
std::optional<double> read_wait_s();

// A destination. x, y are what the kernel gets: a core's virtual coordinate, (NOC_DEST_DRAM_BANK, bank) for a DRAM
// bank through the firmware's bank table, NOC_DEST_PCIE for host memory, with NOC_DEST_* flags in x. Kind "mcast" is a
// core read back after a multicast.
struct Dest {
    std::string kind;  // "tensix", "eth", "dram", "pcie", "arc", "x280" or "mcast"
    uint32_t x = 0;
    uint32_t y = 0;
    std::string label;
    int channel = -1;  // Ethernet channel
    std::string via;   // how a multicast reached it (" by <shape>"), after the destination in the log lines
    // A multicast entry: its shape, e.g. "row" ("row self" for the sender's own slot, "row leak" for the core outside
    // that must keep its poison), its NOC_MCAST_* flags, the acks (the cores of its rectangle other than the sender),
    // the rectangle (virtual x0, y0, x1, y1 in NoC0 order), its group's role slot (from_tensix_multicast) and, for a
    // host multicast, the rectangle in logical coordinates
    std::string shape;
    uint32_t flags = 0;
    uint32_t acks = 0;
    std::array<uint32_t, 4> rect{};
    uint32_t slot = 0;
    std::array<uint32_t, 4> lrect{};

    // The destination's runtime words in the kernel's argument list: NOC_MCAST_ENTRY_WORDS for a multicast entry
    std::vector<uint32_t> words(uint32_t addr) const {
        if (kind == "mcast") {
            return {x | flags, y | acks << 16, addr, rect[0] | rect[1] << 8 | rect[2] << 16 | rect[3] << 24};
        }
        return {x, y, addr};
    }
};

// One destination of a source, at the address this source writes there (its slot)
struct Target {
    std::shared_ptr<const Dest> dest;
    uint32_t addr = 0;
};

struct Source {
    std::string kind = "eth";  // "eth", "tensix" or "pcie" (the host, through the chip's PCIe tile)
    CoreCoord logical;
    CoreCoord virtual_core;  // pcie: the Tensix core its records would be read from on a dry run
    bool active = false;     // Ethernet: an active (linked) core
    int channel = -1;        // Ethernet channel
    bool to_all = true;      // from_tensix_unicast: false for a source that writes only to the Ethernet cores and the
                             // next core in its row
    int64_t key = 0;         // how a launch window names it: its Ethernet channel, or y << 16 | x of a Tensix core
    std::string name;        // as the log lines name it, e.g. "eth ch 4 [active, logical 0-4]"
    uint32_t slot = 0;       // this source's slot in every destination, within its wave (multicast: its index)
    uint32_t wave = 0;
    std::array<std::vector<Target>, 2> targets;  // per NOC: the destinations, then the endpoints targeted on that NOC
};

struct ChipPlan {
    ChipId id = 0;
    distributed::MeshCoordinate coord;
    std::vector<Source> sources;
    std::vector<uint32_t> golden;  // what a read-only destination (ARC) must return, after the destinations
};

// One kernel launch per NOC: a window of its senders' destinations, and the launch's name in the log lines
struct Window {
    uint32_t offset = 0;
    uint32_t size = 0;
    std::optional<std::set<int64_t>> senders;  // the sources' keys that send in the launch; none: every source
    std::string label;
};

// Addresses on a source or destination core (core_layout): per NOC kernel a progress block, source pattern and
// readback buffer (the same address for both NOCs unless both NOCs' kernels run at once), the result records of both
// NOCs, and the destination slots
struct CoreLayout {
    std::array<uint64_t, 2> progress{};
    uint64_t results = 0;
    std::array<uint64_t, 2> src{};
    std::array<uint64_t, 2> readback{};
    uint64_t dest = 0;
    uint64_t end = 0;
};
CoreLayout core_layout(
    uint64_t base,
    uint64_t max_dests,
    uint64_t slice_size,
    uint64_t num_slots,
    uint64_t slot_bytes = 0,
    uint32_t nocs = 1);

// The Ethernet RISCs a kernel may use, from the HAL
struct EthRisc {
    bool active_fw_cooperative = false;
    uint32_t active_eth_riscs = 0;
    uint32_t idle_eth_riscs = 0;
};

struct Plan {
    Settings p;
    CoreCoord grid;
    EthRisc eth_risc;
    bool blackhole_galaxy = false;
    std::vector<ChipId> device_ids;  // mesh order, as OpTestBase's device_ids
    std::vector<ChipPlan> chips;     // mesh coordinate order
    std::map<ChipId, size_t> chip_index;
    uint32_t txn_mask = 0;
    bool mcast = false;          // a kernel multicast case: from_tensix_multicast or from_eth_multicast
    bool host_mcast = false;     // from_host_multicast: the host multicasts, no kernel runs
    uint32_t mcast_sync = 0;     // what the multicasts send around their data (NOC_MCAST_SYNC_*)
    bool nocs_together = false;  // each launch runs its NOC0 and NOC1 kernels at once
    uint32_t role_slots = 0;     // multicast cases: the slots per NOC in each Tensix core
    uint32_t slot_bytes = 0;     // a slot: the slice, and the multicast flag and counter after it
    uint32_t max_dests = 0;
    uint32_t num_slots = 0;
    uint32_t num_waves = 0;
    std::array<std::vector<Window>, 2> windows;
    CoreLayout eth_layout;
    CoreLayout tensix_layout;
    uint32_t dram_base = 0;
    // The Tensix L1 and DRAM regions, alive for the whole test
    std::shared_ptr<distributed::MeshBuffer> tensix_buffer;
    std::shared_ptr<distributed::MeshBuffer> dram_buffer;

    const ChipPlan& chip(ChipId id) const { return chips.at(chip_index.at(id)); }
    // Where a source's records, progress block and buffers are: Ethernet L1 or the Tensix region
    const CoreLayout& layout(const Source& s) const { return s.kind == "eth" ? eth_layout : tensix_layout; }
    // (source index, its destination count in the batch) for the sources of a wave with work in this batch
    std::vector<std::pair<size_t, uint32_t>> batch_sources(
        const ChipPlan& chip, uint32_t noc, uint32_t wave, uint32_t batch) const;
    // Where a source's kernel on noc records its first result of the batch
    uint64_t results_addr(const Source& s, uint32_t noc, uint32_t batch) const;
    // (processor, NOC) of an Ethernet kernel in pass noc
    std::pair<uint32_t, uint32_t> eth_risc_noc(bool active, uint32_t noc) const;
    // The NOC a source's kernel uses in pass noc: the pass's, except on an Ethernet core whose firmware keeps a RISC
    uint32_t kernel_noc(const Source& s, uint32_t noc) const {
        return s.kind == "eth" ? eth_risc_noc(s.active, noc).second : noc;
    }
    // A pair's "noc <pass>", plus the NOC its kernel used where that is the other one
    std::string noc_label(const Source& s, uint32_t noc) const;
    // The NOCs whose launches start a pass's loop (NOC0 alone when both run at once), and those a launch runs on
    std::vector<uint32_t> pass_nocs() const;
    std::vector<uint32_t> launch_nocs(uint32_t noc) const;
    // "pass <p> NOC<n>[ wave <w>/<W>] batch <b>[ (<label>)]" (b from 0); "NOC0+1" for a launch on both NOCs
    std::string where(int64_t passes, const std::vector<uint32_t>& nocs, uint32_t wave, uint32_t batch) const;
    std::string where(int64_t passes, uint32_t noc, uint32_t wave, uint32_t batch) const {
        return where(passes, std::vector<uint32_t>{noc}, wave, batch);
    }
    // "batch <b>/<n>[ (<label>)]" (b from 1)
    std::string batch_str(uint32_t noc, uint32_t batch) const;
    // A pair on an Ethernet channel a Blackhole Galaxy leaves unused by design: only a warning
    bool unused(const Source& s, const Dest& d) const;
};

// Plans the case on mesh, allocates its Tensix L1 and DRAM regions and logs the run's description
Plan make_plan(distributed::MeshDevice& mesh, const Settings& settings);

}  // namespace tt::tt_metal::noc_integrity
