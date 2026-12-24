// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <utility>

#include <fmt/format.h>

namespace tt::tt_fabric::decode::detail {

std::variant<std::optional<L1RegionBytes>, Unread> find_l1_region_bytes(
    const RouterCapture& capture, const manifest::content::L1& region) {
    const capture::ReadRecord* l1_read = capture.find_l1_read();
    if (l1_read == nullptr) {
        return std::optional<L1RegionBytes>{};
    }
    const uint64_t region_size_bytes = static_cast<uint64_t>(region.num_elements) * region.element_size;
    const uint64_t l1_end = l1_read->address + l1_read->size_bytes;
    if (region.address < l1_read->address || region.address > l1_end || region_size_bytes > l1_end - region.address) {
        return Unread{
            .code = UnreadCode::OUTSIDE_CAPTURED_L1,
            .message = fmt::format(
                "{:#x} to {:#x} isn't inside the captured L1, {:#x} to {:#x}",
                region.address,
                region.address + region_size_bytes,
                l1_read->address,
                l1_end)};
    }
    const uint64_t offset_in_l1 = region.address - l1_read->address;
    return std::optional(L1RegionBytes{
        .bytes = capture.get_l1_bytes().subspan(offset_in_l1, region_size_bytes),
        .bin_offset = get_read_bin_offset(*l1_read) + offset_in_l1});
}

Unread get_missing_bytes_reason(const RouterCapture& capture, Unread otherwise) {
    return capture.get_unread_reason().value_or(std::move(otherwise));
}

Unread get_l1_not_read_reason(const RouterCapture& capture) {
    return get_missing_bytes_reason(
        capture, Unread{.code = UnreadCode::OUTSIDE_CAPTURED_L1, .message = "capture didn't read the L1"});
}

Unread get_register_not_captured_reason(const RouterCapture& capture, uint64_t address) {
    return get_missing_bytes_reason(
        capture,
        Unread{
            .code = UnreadCode::REGISTER_NOT_CAPTURED,
            .message = fmt::format("capture didn't read the register at {:#x}", address)});
}

uint64_t get_read_bin_offset(const capture::ReadRecord& read) {
    TT_FATAL(
        read.bin_offset.has_value(),
        "Fabric decode: the capture record's read at {:#x} didn't fail, but has no .bin offset",
        read.address);
    return *read.bin_offset;
}

uint32_t read_round_word(const RoundRead& round_read, uint64_t address) {
    TT_FATAL(
        round_read.bytes.size() == sizeof(uint32_t),
        "Fabric decode: round {} read {} bytes of the register at {:#x}, not a word",
        round_read.round,
        round_read.bytes.size(),
        address);
    std::array<std::byte, sizeof(uint32_t)> word{};
    std::ranges::copy(round_read.bytes, word.begin());
    return std::bit_cast<uint32_t>(word);
}

void check_round_read_size(const RoundRead& round_read, uint64_t address, uint64_t region_size_bytes) {
    TT_FATAL(
        round_read.bytes.size() == region_size_bytes,
        "Fabric decode: round {} read {} bytes at {:#x}, but the manifest's region there is {} bytes",
        round_read.round,
        round_read.bytes.size(),
        address,
        region_size_bytes);
}

}  // namespace tt::tt_fabric::decode::detail
