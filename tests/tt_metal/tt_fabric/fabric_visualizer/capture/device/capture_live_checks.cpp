// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Capture's checks for the visualizer fixtures. Each reads the manifest the fixture's fabric wrote the way the capture
// tool does, from the file, so a manifest change that capture doesn't follow fails here, on every fixture.
//
// Mock clusters drop device reads, so the end-to-end checks capture through FakeDeviceReader, which serves made-up
// bytes: every L1 byte and register value is worked out from its chip, core and address.

#include "capture_live_checks.hpp"

#include <gtest/gtest.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <iterator>
#include <tuple>
#include <utility>
#include <vector>

#include <hostdevcommon/fabric_common.h>

#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_device.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_load.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_record.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_targets.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_umd.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../../manifest/support/manifest_checks.hpp"

namespace tt::tt_fabric::visualizer_tests {
namespace {

// The end-to-end checks capture every router's whole L1, so they run only where that is at most this many bytes. A
// galaxy's capture is hundreds of MB.
constexpr uint64_t k_max_end_to_end_capture_bytes = 64ull << 20;

// ============ Helpers ============

// The chips capture finds on this rank, through capture's own UMD code, on the cluster's driver.
capture::ClusterFacts collect_cluster_facts() {
    return capture::collect_umd_cluster_facts(*tt::tt_metal::MetalContext::instance().get_cluster().get_driver());
}

// The plan capture reads the fixture's manifest into.
capture::CapturePlan read_capture_plan(const FixtureManifest& fixture_manifest) {
    return capture::collect_capture_plan(capture::read_manifest_file(fixture_manifest.path).facts);
}

std::byte get_fake_l1_byte(int32_t chip, manifest::CoreCoordinates core, uint64_t address) {
    return static_cast<std::byte>((address + static_cast<uint64_t>(chip) + core.x) & 0xff);
}

uint32_t get_fake_register(int32_t chip, manifest::CoreCoordinates core, uint64_t address) {
    return static_cast<uint32_t>(address) ^ (static_cast<uint32_t>(chip) << 24) ^ (core.x << 16) ^ (core.y << 8);
}

// The bytes FakeDeviceReader gives for one recorded read: L1 bytes for a read inside the plan's L1, else a register.
std::vector<std::byte> make_fake_read_bytes(
    const capture::CapturePlan& plan, int32_t chip, manifest::CoreCoordinates core, const capture::ReadRecord& read) {
    if (read.address >= plan.l1_address && read.address < plan.l1_address + plan.l1_size_bytes) {
        std::vector<std::byte> bytes(read.size_bytes);
        for (uint32_t i = 0; i < read.size_bytes; ++i) {
            bytes[i] = get_fake_l1_byte(chip, core, read.address + i);
        }
        return bytes;
    }
    const auto value =
        std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(get_fake_register(chip, core, read.address));
    return {value.begin(), value.end()};
}

// A DeviceReader that serves the made-up bytes above, and fails one core's L1 reads of one size when told to.
class FakeDeviceReader final : public capture::DeviceReader {
public:
    void read_l1(int32_t chip, manifest::CoreCoordinates core, uint64_t address, std::span<std::byte> out) override {
        if (failing_l1_ == std::tuple(chip, core, out.size())) {
            throw std::runtime_error("fake L1 read failure");
        }
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = get_fake_l1_byte(chip, core, address + i);
        }
    }

    uint32_t read_register(int32_t chip, manifest::CoreCoordinates core, uint64_t address) override {
        return get_fake_register(chip, core, address);
    }

    // Fails `core`'s L1 reads of `size_bytes` bytes, such as its full read or one multi-sampled region's. Its other
    // reads still work.
    void fail_l1_reads_at(int32_t chip, manifest::CoreCoordinates core, size_t size_bytes) {
        failing_l1_ = std::tuple(chip, core, size_bytes);
    }

private:
    std::optional<std::tuple<int32_t, manifest::CoreCoordinates, size_t>> failing_l1_;
};

capture::CaptureRequest make_capture_request(
    const FixtureManifest& fixture_manifest, const std::string& capture_id, uint32_t num_rounds = 2) {
    return capture::CaptureRequest{
        .manifest_path = fixture_manifest.path,
        .capture_id = capture_id,
        .round_options = {.num_rounds = num_rounds, .interval_ms = 1},
        .capture_git_sha = "0123456789abcdef0123456789abcdef01234567",
    };
}

// The record capture_rank wrote reads back and writes again as the same JSON: the record's writer and reader agree on
// every key and value a real capture has.
void expect_record_round_trips(const std::filesystem::path& record_path) {
    std::ifstream in(record_path);
    const nlohmann::ordered_json written_record = nlohmann::ordered_json::parse(in);
    const nlohmann::ordered_json rewritten =
        capture::make_capture_record_json(capture::parse_capture_record(written_record));
    EXPECT_TRUE(rewritten == written_record) << manifest::describe_manifest_diff(written_record, rewritten);
}

// The addresses `reads` were made at, in order.
std::vector<uint64_t> collect_read_addresses(const std::vector<capture::ReadRecord>& reads) {
    std::vector<uint64_t> addresses;
    addresses.reserve(reads.size());
    for (const capture::ReadRecord& read : reads) {
        addresses.push_back(read.address);
    }
    return addresses;
}

// What a round of `router` reads, in order: the core registers, then the multi-sampled arch areas and the router's own.
std::vector<uint64_t> make_round_addresses(const capture::CapturePlan& plan, const capture::PlannedRouter& router) {
    std::vector<uint64_t> addresses;
    addresses.reserve(
        plan.core_registers.size() + plan.multi_sampled_arch_areas.size() + router.multi_sampled_regions.size());
    for (const capture::CoreRegister& core_register : plan.core_registers) {
        addresses.push_back(core_register.address);
    }
    for (const auto* regions : {&plan.multi_sampled_arch_areas, &router.multi_sampled_regions}) {
        for (const capture::MultiSampledRegion& region : *regions) {
            addresses.push_back(region.address);
        }
    }
    return addresses;
}

// What a full read of `router` reads, in order: the core registers, the whole L1, then each stream register once.
std::vector<uint64_t> make_full_read_addresses(const capture::CapturePlan& plan, const capture::PlannedRouter& router) {
    std::vector<uint64_t> addresses;
    addresses.reserve(plan.core_registers.size() + 1 + router.stream_register_addresses.size());
    for (const capture::CoreRegister& core_register : plan.core_registers) {
        addresses.push_back(core_register.address);
    }
    addresses.push_back(plan.l1_address);
    addresses.insert(addresses.end(), router.stream_register_addresses.begin(), router.stream_register_addresses.end());
    return addresses;
}

// The bytes of each of `reads` come back from the loaded .bin exactly as the fake reader gave them.
void expect_reads_give_back_their_bytes(
    const capture::LoadedCapture& loaded,
    const capture::CapturePlan& plan,
    int32_t chip,
    manifest::CoreCoordinates core,
    const std::vector<capture::ReadRecord>& reads) {
    for (const capture::ReadRecord& read : reads) {
        const std::span<const std::byte> bytes = loaded.get_read_bytes(read);
        EXPECT_EQ(std::vector<std::byte>(bytes.begin(), bytes.end()), make_fake_read_bytes(plan, chip, core, read))
            << fmt::format("{:#x}", read.address);
    }
}

// Whether the plan has a chip with `asic_id`.
bool is_planned_chip(const capture::CapturePlan& plan, tt::tt_metal::AsicID asic_id) {
    return std::ranges::any_of(plan.chips, [&](const capture::PlannedChip& chip) { return chip.asic_id == asic_id; });
}

// A chip the reader found that the plan has routers on, and its first router's core, as the manifest names it.
std::pair<int32_t, manifest::CoreCoordinates> find_first_planned_router(
    const capture::CapturePlan& plan, const capture::ClusterFacts& facts) {
    for (const capture::FoundChip& found : facts.chips) {
        const auto planned = std::ranges::find(plan.chips, found.asic_id, &capture::PlannedChip::asic_id);
        if (planned != plan.chips.end() && !planned->routers.empty()) {
            return {found.chip, planned->routers.front().virtual_core};
        }
    }
    throw std::runtime_error("No chip the reader found has a planned router");
}

// Whether capturing every router's L1 on this rank would write more than k_max_end_to_end_capture_bytes.
bool is_capture_too_big(const capture::CapturePlan& plan, const FixtureManifest& fixture_manifest) {
    const uint64_t capture_bytes = static_cast<uint64_t>(plan.l1_size_bytes) * fixture_manifest.routers.size();
    return capture_bytes > k_max_end_to_end_capture_bytes;
}

// ============ Checks ============

// Capture's reading of this manifest matches the live fabric. Capture reads the file itself, as it will after a real
// run, and its plan holds:
//   - this rank's routers, each on ControlPlane's channel, on a chip with the cluster's unique id for it
//   - the HAL's L1 range and core registers, with the low wall clock word before the high one
//   - the multi-sampled arch areas, the heartbeat word and then the telemetry area, and no router region besides
// and matching the plan to the cluster's chips finds every router at its manifest core.
void check_plan(const FixtureManifest& fixture_manifest) {
    const capture::ManifestFile file = capture::read_manifest_file(fixture_manifest.path);
    const capture::CapturePlan plan = capture::collect_capture_plan(file.facts);
    const capture::ManifestIdentity identity = capture::collect_manifest_identity(file);

    const auto world = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    EXPECT_EQ(identity.run_id, fixture_manifest.facts.run.run_id);
    EXPECT_EQ(identity.mpi_rank, static_cast<uint32_t>(*world->rank()));
    EXPECT_EQ(identity.world_size, static_cast<uint32_t>(*world->size()));

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    using tt::tt_metal::HalL1MemAddrType;
    using tt::tt_metal::HalProgrammableCoreType;
    EXPECT_EQ(plan.arch, hal.get_arch());
    EXPECT_EQ(plan.l1_address, hal.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::BASE));
    EXPECT_EQ(plan.l1_size_bytes, hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::BASE));
    const std::vector<capture::CoreRegister> core_registers = {
        {.name = "soft_reset", .address = hal.get_risc_soft_reset_addr()},
        {.name = "wall_clock_low", .address = hal.get_wall_clock_low_addr()},
        {.name = "wall_clock_high", .address = hal.get_wall_clock_high_addr()},
    };
    EXPECT_EQ(plan.core_registers, core_registers);
    const std::vector<capture::MultiSampledRegion> multi_sampled_arch_areas = {
        {.kind = capture::RegionKind::L1,
         .address = hal.get_arch() == tt::ARCH::BLACKHOLE ? FABRIC_KERNEL_HEARTBEAT_ADDR_BLACKHOLE
                                                          : FABRIC_KERNEL_HEARTBEAT_ADDR_WORMHOLE,
         .size_bytes = sizeof(uint32_t)},
        {.kind = capture::RegionKind::L1,
         .address = hal.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::FABRIC_TELEMETRY),
         .size_bytes = hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::FABRIC_TELEMETRY)},
    };
    EXPECT_EQ(plan.multi_sampled_arch_areas, multi_sampled_arch_areas);

    const auto& unique_chip_ids = tt::tt_metal::MetalContext::instance().get_cluster().get_unique_chip_ids();
    size_t num_planned_routers = 0;
    for (const capture::PlannedChip& chip : plan.chips) {
        for (const capture::PlannedRouter& router : chip.routers) {
            SCOPED_TRACE(manifest::router_path(router.path));
            ++num_planned_routers;
            const auto entry =
                std::ranges::find(fixture_manifest.routers, manifest::router_path(router.path), &RouterEntry::path);
            ASSERT_NE(entry, fixture_manifest.routers.end());
            EXPECT_EQ(router.eth_chan, entry->eth_chan);
            const manifest::Chip* manifest_chip = manifest::find_chip(fixture_manifest.facts, entry->node);
            ASSERT_TRUE(manifest_chip != nullptr && manifest_chip->local.has_value());
            EXPECT_EQ(*chip.asic_id, unique_chip_ids.at(manifest_chip->local->physical_chip_id));
            EXPECT_TRUE(router.multi_sampled_regions.empty());
        }
    }
    EXPECT_EQ(num_planned_routers, fixture_manifest.routers.size());

    // The cluster's own UMD driver finds every chip and core the manifest names.
    for (const capture::ChipTarget& chip : capture::resolve_capture_targets(plan, collect_cluster_facts())) {
        EXPECT_EQ(chip.location, capture::ChipLocation::FOUND) << manifest::chip_path(chip.path);
        for (const capture::RouterTarget& target : chip.routers) {
            EXPECT_EQ(target.location, capture::CoreLocation::FOUND)
                << manifest::router_path(target.router.path) << " at " << target.router.virtual_core.x << ","
                << target.router.virtual_core.y;
        }
    }
}

// Captures the rank end to end, then loads it back. Every router has its rounds, each reading the core registers and
// the multi-sampled regions, and then its full read: the core registers, the whole L1, then each stream register once.
// Every read's bytes, a round's or the full read's, come back exactly as the reader returned them, and the record names
// the run and the capture. Loading checks the .bin is the one the record names.
void check_end_to_end(const FixtureManifest& fixture_manifest) {
    const capture::CapturePlan plan = read_capture_plan(fixture_manifest);
    if (is_capture_too_big(plan, fixture_manifest)) {
        GTEST_SKIP() << "capturing every router's L1 here is over " << k_max_end_to_end_capture_bytes << " bytes";
    }
    FakeDeviceReader reader;
    capture::SteadyCaptureClock clock;
    const capture::CaptureResult result = capture::capture_rank(
        make_capture_request(fixture_manifest, "complete"), reader, collect_cluster_facts(), clock);

    EXPECT_EQ(result.outcome, capture::CaptureOutcome::COMPLETE);
    EXPECT_EQ(result.paths.record_path.parent_path(), fixture_manifest.path.parent_path() / "captures" / "complete");
    const capture::LoadedCapture loaded = capture::load_capture(result.paths.record_path);
    const capture::CaptureRecord& record = loaded.get_record();
    EXPECT_EQ(record.manifest.run_id, fixture_manifest.facts.run.run_id);
    EXPECT_EQ(record.capture.capture_id, "complete");
    EXPECT_EQ(record.capture.rounds.num_rounds, 2u);
    expect_record_round_trips(result.paths.record_path);

    size_t num_routers = 0;
    for (const capture::ChipRecord& chip : record.chips) {
        ASSERT_EQ(chip.location, capture::ChipLocation::FOUND) << manifest::chip_path(chip.path);
        for (const capture::RouterRecord& router : chip.routers) {
            SCOPED_TRACE(manifest::router_path(router.target.router.path));
            ++num_routers;
            const manifest::CoreCoordinates core = *router.target.reader_core;
            ASSERT_EQ(router.rounds.size(), 2u);
            for (uint32_t round = 0; round < router.rounds.size(); ++round) {
                EXPECT_EQ(router.rounds[round].round, round);
                const std::vector<capture::ReadRecord>& reads = router.rounds[round].reads;
                EXPECT_EQ(collect_read_addresses(reads), make_round_addresses(plan, router.target.router));
                expect_reads_give_back_their_bytes(loaded, plan, *chip.reader_chip_id, core, reads);
            }
            EXPECT_EQ(collect_read_addresses(router.reads), make_full_read_addresses(plan, router.target.router));
            expect_reads_give_back_their_bytes(loaded, plan, *chip.reader_chip_id, core, router.reads);
        }
    }
    EXPECT_EQ(num_routers, fixture_manifest.routers.size());
}

// With zero rounds, capture reads each core in full only.
void check_no_rounds(const FixtureManifest& fixture_manifest) {
    if (is_capture_too_big(read_capture_plan(fixture_manifest), fixture_manifest)) {
        GTEST_SKIP() << "capturing every router's L1 here is over " << k_max_end_to_end_capture_bytes << " bytes";
    }
    FakeDeviceReader reader;
    capture::SteadyCaptureClock clock;
    const capture::CaptureResult result = capture::capture_rank(
        make_capture_request(fixture_manifest, "no_rounds", 0), reader, collect_cluster_facts(), clock);

    EXPECT_EQ(result.outcome, capture::CaptureOutcome::COMPLETE);
    expect_record_round_trips(result.paths.record_path);
    const capture::LoadedCapture loaded = capture::load_capture(result.paths.record_path);
    for (const capture::ChipRecord& chip : loaded.get_record().chips) {
        for (const capture::RouterRecord& router : chip.routers) {
            EXPECT_TRUE(router.rounds.empty()) << manifest::router_path(router.target.router.path);
            EXPECT_FALSE(router.reads.empty()) << manifest::router_path(router.target.router.path);
        }
    }
}

// A chip the reader didn't find and a core whose full L1 read failed are recorded, not fatal: the files are still
// written, and the outcome says something is missing. The failing core's rounds, which read only small regions, still
// work.
void check_records_what_it_could_not_read(const FixtureManifest& fixture_manifest) {
    const capture::CapturePlan plan = read_capture_plan(fixture_manifest);
    if (is_capture_too_big(plan, fixture_manifest)) {
        GTEST_SKIP() << "capturing every router's L1 here is over " << k_max_end_to_end_capture_bytes << " bytes";
    }
    // The reader misses the last planned chip it found.
    capture::ClusterFacts facts = collect_cluster_facts();
    const auto missing = std::find_if(facts.chips.rbegin(), facts.chips.rend(), [&](const capture::FoundChip& chip) {
        return is_planned_chip(plan, chip.asic_id);
    });
    ASSERT_NE(missing, facts.chips.rend()) << "the reader found no planned chip";
    const tt::tt_metal::AsicID missing_asic_id = missing->asic_id;
    facts.chips.erase(std::next(missing).base());
    // The first router of the planned chips the reader still finds fails its full L1 read.
    const auto [failing_chip, failing_core] = find_first_planned_router(plan, facts);
    FakeDeviceReader reader;
    reader.fail_l1_reads_at(failing_chip, failing_core, plan.l1_size_bytes);
    capture::SteadyCaptureClock clock;

    const capture::CaptureResult result =
        capture::capture_rank(make_capture_request(fixture_manifest, "problems"), reader, facts, clock);

    EXPECT_EQ(result.outcome, capture::CaptureOutcome::PROBLEMS_RECORDED);
    expect_record_round_trips(result.paths.record_path);
    const capture::LoadedCapture loaded = capture::load_capture(result.paths.record_path);
    size_t num_missing_chips = 0;
    size_t num_failed_routers = 0;
    for (const capture::ChipRecord& chip : loaded.get_record().chips) {
        if (chip.asic_id == missing_asic_id) {
            ++num_missing_chips;
            EXPECT_EQ(chip.location, capture::ChipLocation::MISSING);
            for (const capture::RouterRecord& router : chip.routers) {
                EXPECT_TRUE(router.reads.empty() && router.rounds.empty())
                    << manifest::router_path(router.target.router.path);
            }
            continue;
        }
        for (const capture::RouterRecord& router : chip.routers) {
            SCOPED_TRACE(manifest::router_path(router.target.router.path));
            EXPECT_EQ(router.rounds.size(), 2u);
            const bool is_failing = chip.reader_chip_id == failing_chip && router.target.reader_core == failing_core;
            if (!is_failing) {
                EXPECT_TRUE(std::ranges::none_of(
                    router.reads, [](const capture::ReadRecord& read) { return read.error.has_value(); }));
                continue;
            }
            // The failed L1 read is the core's last: it has no offset, and no stream register is read after it.
            ++num_failed_routers;
            ASSERT_FALSE(router.reads.empty());
            const capture::ReadRecord& last = router.reads.back();
            EXPECT_EQ(last.address, plan.l1_address);
            EXPECT_EQ(last.size_bytes, plan.l1_size_bytes);
            EXPECT_TRUE(last.error.has_value());
            EXPECT_FALSE(last.bin_offset.has_value());
            EXPECT_ANY_THROW(loaded.get_read_bytes(last));
        }
    }
    EXPECT_EQ(num_missing_chips, 1u);
    EXPECT_EQ(num_failed_routers, 1u);
}

// A round read that fails ends the router's round and its rounds: it isn't sampled again. Its full read still happens,
// and the outcome says something is missing.
void check_stops_rounds_at_a_failed_read(const FixtureManifest& fixture_manifest) {
    const capture::CapturePlan plan = read_capture_plan(fixture_manifest);
    if (is_capture_too_big(plan, fixture_manifest)) {
        GTEST_SKIP() << "capturing every router's L1 here is over " << k_max_end_to_end_capture_bytes << " bytes";
    }
    ASSERT_EQ(plan.multi_sampled_arch_areas.size(), 2u);
    const capture::MultiSampledRegion& telemetry = plan.multi_sampled_arch_areas.back();
    const capture::ClusterFacts facts = collect_cluster_facts();
    const auto [failing_chip, failing_core] = find_first_planned_router(plan, facts);
    FakeDeviceReader reader;
    reader.fail_l1_reads_at(failing_chip, failing_core, telemetry.size_bytes);
    capture::SteadyCaptureClock clock;

    const capture::CaptureResult result =
        capture::capture_rank(make_capture_request(fixture_manifest, "failed_round"), reader, facts, clock);

    EXPECT_EQ(result.outcome, capture::CaptureOutcome::PROBLEMS_RECORDED);
    expect_record_round_trips(result.paths.record_path);
    const capture::LoadedCapture loaded = capture::load_capture(result.paths.record_path);
    size_t num_failed_routers = 0;
    for (const capture::ChipRecord& chip : loaded.get_record().chips) {
        for (const capture::RouterRecord& router : chip.routers) {
            SCOPED_TRACE(manifest::router_path(router.target.router.path));
            EXPECT_TRUE(std::ranges::none_of(
                router.reads, [](const capture::ReadRecord& read) { return read.error.has_value(); }));
            if (chip.reader_chip_id != failing_chip || router.target.reader_core != failing_core) {
                EXPECT_EQ(router.rounds.size(), 2u);
                continue;
            }
            ++num_failed_routers;
            ASSERT_EQ(router.rounds.size(), 1u);
            const capture::ReadRecord& last = router.rounds.front().reads.back();
            EXPECT_EQ(last.address, telemetry.address);
            EXPECT_TRUE(last.error.has_value());
            EXPECT_FALSE(last.bin_offset.has_value());
        }
    }
    EXPECT_EQ(num_failed_routers, 1u);
}

// A CORE_MISMATCH router is still read at its manifest core, and even when every read succeeds, capture reports
// PROBLEMS_RECORDED rather than COMPLETE.
void check_reports_core_mismatch_as_problem(const FixtureManifest& fixture_manifest) {
    const capture::CapturePlan plan = read_capture_plan(fixture_manifest);
    if (is_capture_too_big(plan, fixture_manifest)) {
        GTEST_SKIP() << "capturing every router's L1 here is over " << k_max_end_to_end_capture_bytes << " bytes";
    }
    capture::ClusterFacts facts = collect_cluster_facts();
    // Swap one planned router's Ethernet channel with another channel on the same chip so the manifest's core remains
    // a valid Ethernet core of the chip, producing CORE_MISMATCH.
    bool swapped = false;
    for (capture::FoundChip& found : facts.chips) {
        const auto planned = std::ranges::find(plan.chips, found.asic_id, &capture::PlannedChip::asic_id);
        if (planned != plan.chips.end() && !planned->routers.empty() && found.eth_cores_by_channel.size() >= 2) {
            const size_t chan = planned->routers.front().eth_chan;
            const size_t other_chan = (chan + 1) % found.eth_cores_by_channel.size();
            std::swap(found.eth_cores_by_channel[chan], found.eth_cores_by_channel[other_chan]);
            swapped = true;
            break;
        }
    }
    ASSERT_TRUE(swapped) << "no planned chip with at least two Ethernet channels";

    FakeDeviceReader reader;
    capture::SteadyCaptureClock clock;
    const capture::CaptureResult result =
        capture::capture_rank(make_capture_request(fixture_manifest, "core_mismatch", 0), reader, facts, clock);

    EXPECT_EQ(result.outcome, capture::CaptureOutcome::PROBLEMS_RECORDED);
    const capture::LoadedCapture loaded = capture::load_capture(result.paths.record_path);
    size_t num_mismatched = 0;
    for (const capture::ChipRecord& chip : loaded.get_record().chips) {
        ASSERT_EQ(chip.location, capture::ChipLocation::FOUND);
        for (const capture::RouterRecord& router : chip.routers) {
            EXPECT_TRUE(std::ranges::none_of(
                router.reads, [](const capture::ReadRecord& read) { return read.error.has_value(); }));
            if (router.target.location == capture::CoreLocation::CORE_MISMATCH) {
                ++num_mismatched;
                // Mismatched routers are read at the manifest's core, not reader_core.
                expect_reads_give_back_their_bytes(
                    loaded, plan, *chip.reader_chip_id, router.target.router.virtual_core, router.reads);
            }
        }
    }
    EXPECT_GE(num_mismatched, 1u);
}

// Capture's checks, in the order each fixture runs them.
const FixtureCheck k_capture_checks[] = {
    {"Plan", check_plan},
    {"EndToEnd", check_end_to_end},
    {"NoRounds", check_no_rounds},
    {"RecordsWhatItCouldNotRead", check_records_what_it_could_not_read},
    {"StopsRoundsAtAFailedRead", check_stops_rounds_at_a_failed_read},
    {"ReportsCoreMismatchAsProblem", check_reports_core_mismatch_as_problem},
};

}  // namespace

std::vector<FixtureCheck> capture_fixture_checks() {
    std::vector<FixtureCheck> checks;
    for (const FixtureCheck& check : k_capture_checks) {
        checks.push_back({fmt::format("Capture_{}", check.name), check.run});
    }
    return checks;
}

}  // namespace tt::tt_fabric::visualizer_tests
