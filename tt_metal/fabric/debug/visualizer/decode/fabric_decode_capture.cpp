// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <string>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::decode {

namespace {

// Why capture didn't read the router: the record has no entry for it, its chip wasn't found or is another
// architecture, or its core wasn't found. Null when capture read it.
std::optional<Unread> find_not_read_reason(const PairedRouter& router) {
    if (router.record == nullptr) {
        return Unread{.code = UnreadCode::NOT_IN_RECORD, .message = "the capture record has no entry for the router"};
    }
    switch (router.chip_record->location) {
        case capture::ChipLocation::FOUND: break;
        case capture::ChipLocation::MISSING:
            return Unread{
                .code = UnreadCode::CHIP_MISSING,
                .message = fmt::format(
                    "the reader found no chip with asic_id {}",
                    manifest::make_asic_id_text(router.chip_record->asic_id.value))};
        case capture::ChipLocation::ARCH_MISMATCH:
            return Unread{
                .code = UnreadCode::CHIP_ARCH_MISMATCH, .message = "the chip isn't the manifest's architecture"};
    }
    const capture::RouterTarget& target = router.record->target;
    TT_FATAL(
        target.location.has_value(),
        "Fabric decode: the capture record found {}'s chip, but has no location for the router",
        router.path);
    switch (*target.location) {
        case capture::CoreLocation::FOUND:
        case capture::CoreLocation::CORE_MISMATCH: return std::nullopt;
        case capture::CoreLocation::CHANNEL_NOT_FOUND:
            return Unread{
                .code = UnreadCode::CHANNEL_NOT_FOUND,
                .message = fmt::format("the chip has no Ethernet core for channel {}", target.router.eth_chan)};
        case capture::CoreLocation::CORE_NOT_FOUND:
            return Unread{
                .code = UnreadCode::CORE_NOT_FOUND,
                .message = fmt::format(
                    "the manifest's core ({}, {}) isn't an Ethernet core of the chip",
                    target.router.virtual_core.x,
                    target.router.virtual_core.y)};
    }
    TT_THROW("Fabric decode: unknown core location {}", static_cast<int>(*target.location));
}

// Whether `read` is the full read's L1 read: the manifest's whole Ethernet core L1. Every other read of the full read
// is a register's word.
bool is_l1_read(const capture::ReadRecord& read, const manifest::EthCoreL1& l1) {
    return read.address == l1.address && read.size_bytes == l1.size_bytes;
}

// A register read, with its word from the .bin.
RegisterRead make_register_read(const capture::LoadedCapture& capture, const capture::ReadRecord& read) {
    const std::span<const std::byte> bytes = capture.get_read_bytes(read);
    TT_FATAL(
        bytes.size() == sizeof(uint32_t),
        "Fabric decode: the capture record's register read at {:#x} is {} bytes, not a word",
        read.address,
        bytes.size());
    std::array<std::byte, sizeof(uint32_t)> word{};
    std::ranges::copy(bytes, word.begin());
    return RegisterRead{.read = &read, .word = std::bit_cast<uint32_t>(word)};
}

// A router's entry in the record, and its chip's.
struct RouterRecordEntry {
    const capture::ChipRecord* chip_record = nullptr;
    const capture::RouterRecord* record = nullptr;
};

// The record's chip and router entries, each looked up by its path.
struct RecordEntriesByPath {
    std::unordered_map<std::string, const capture::ChipRecord*> chips;
    std::unordered_map<std::string, RouterRecordEntry> routers;
};

RecordEntriesByPath collect_record_entries_by_path(const capture::CaptureRecord& record) {
    RecordEntriesByPath entries;
    for (const capture::ChipRecord& chip : record.chips) {
        const std::string chip_path = manifest::chip_path(chip.path);
        TT_FATAL(
            entries.chips.emplace(chip_path, &chip).second,
            "Fabric decode: the capture record has chip {} twice",
            chip_path);
        for (const capture::RouterRecord& router : chip.routers) {
            const std::string path = manifest::router_path(router.target.router.path);
            TT_FATAL(
                entries.routers.emplace(path, RouterRecordEntry{.chip_record = &chip, .record = &router}).second,
                "Fabric decode: the capture record has router {} twice",
                path);
        }
    }
    return entries;
}

}  // namespace

RouterCapture::RouterCapture(
    PairedRouter paired, const capture::LoadedCapture& capture, const manifest::EthCoreL1& l1) :
    paired_(std::move(paired)) {
    unread_reason_ = find_not_read_reason(paired_);
    if (unread_reason_.has_value()) {
        return;
    }

    // The rounds' reads that worked, whatever the full read did. A failed round read has no bytes, and is a finding
    // rather than a gap in the router's bytes.
    for (const capture::RoundRecord& round : paired_.record->rounds) {
        for (const capture::ReadRecord& read : round.reads) {
            if (!read.error.has_value()) {
                round_reads_[read.address].push_back(
                    RoundRead{.round = round.round, .read = &read, .bytes = capture.get_read_bytes(read)});
            }
        }
    }

    // The full read: the core registers, the whole L1, then each stream register. Capture stopped at its first read
    // that failed.
    for (const capture::ReadRecord& read : paired_.record->reads) {
        const bool l1_read = is_l1_read(read, l1);
        if (read.error.has_value()) {
            status_ = RouterReadStatus::PARTIAL;
            unread_reason_ = Unread{
                .code = l1_read ? UnreadCode::L1_READ_FAILED : UnreadCode::REGISTER_READ_FAILED,
                .message = *read.error};
            return;
        }
        if (l1_read) {
            l1_read_ = &read;
            l1_bytes_ = capture.get_read_bytes(read);
            continue;
        }
        const bool first_read = register_reads_.emplace(read.address, make_register_read(capture, read)).second;
        TT_FATAL(
            first_read,
            "Fabric decode: the capture record reads the register at {:#x} of {} twice in its full read",
            read.address,
            paired_.path);
    }
    TT_FATAL(
        l1_read_ != nullptr,
        "Fabric decode: the capture record has no L1 read for {}, though none of its reads failed",
        paired_.path);
    status_ = RouterReadStatus::COMPLETE;
}

const capture::ReadRecord* RouterCapture::find_failed_read() const {
    if (paired_.record == nullptr) {
        return nullptr;
    }
    const auto read = std::ranges::find_if(
        paired_.record->reads, [](const capture::ReadRecord& read) { return read.error.has_value(); });
    return read == paired_.record->reads.end() ? nullptr : &*read;
}

std::optional<RegisterRead> RouterCapture::find_register_read(uint64_t address) const {
    const auto read = register_reads_.find(address);
    return read == register_reads_.end() ? std::nullopt : std::optional(read->second);
}

std::span<const RoundRead> RouterCapture::find_round_reads(uint64_t address) const {
    const auto reads = round_reads_.find(address);
    return reads == round_reads_.end() ? std::span<const RoundRead>{} : std::span<const RoundRead>(reads->second);
}

const RouterCapture* RankCapture::find_router(const manifest::RouterRef& ref) const {
    const auto router = std::ranges::find(routers, ref, &RouterCapture::get_ref);
    return router == routers.end() ? nullptr : &*router;
}

RankCapture index_rank_capture(const DecodeInputs& inputs) {
    const capture::CaptureRecord& record = inputs.capture.get_record();
    RecordEntriesByPath entries = collect_record_entries_by_path(record);
    RankCapture rank;

    // Pair every router of every local chip in the manifest with its entries in the capture record.
    for (const manifest::Mesh& mesh : inputs.manifest.facts.meshes) {
        for (const manifest::Chip& chip : mesh.chips) {
            // Only local chips have routers.
            if (!chip.local.has_value()) {
                continue;
            }
            const FabricNodeId node = manifest::get_fabric_node_id(mesh, chip);
            const auto chip_record = entries.chips.find(manifest::chip_path(node));
            for (const manifest::Router& router : chip.local->routers) {
                PairedRouter paired{
                    .ref = {.node = node, .key = router.key.value},
                    .router = &router,
                    .chip_record = chip_record == entries.chips.end() ? nullptr : chip_record->second,
                };
                paired.path = manifest::router_path(paired.ref);
                // Paired entries are removed, so what's left at the end is what the manifest doesn't have.
                if (const auto entry = entries.routers.find(paired.path); entry != entries.routers.end()) {
                    paired.chip_record = entry->second.chip_record;
                    paired.record = entry->second.record;
                    entries.routers.erase(entry);
                }
                rank.routers.emplace_back(std::move(paired), inputs.capture, inputs.manifest.facts.arch.l1);
            }
        }
    }

    for (const capture::ChipRecord& chip : record.chips) {
        for (const capture::RouterRecord& router : chip.routers) {
            std::string path = manifest::router_path(router.target.router.path);
            if (entries.routers.contains(path)) {
                rank.record_routers_not_in_manifest.push_back(std::move(path));
            }
        }
    }
    return rank;
}

}  // namespace tt::tt_fabric::decode
