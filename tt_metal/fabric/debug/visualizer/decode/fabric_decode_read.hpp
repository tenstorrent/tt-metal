// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Typed read: one region of a router, read out of its capture as the region's own type. The type comes from the
// model's member, an L1At<T> or a StreamReg<T>, so nothing is looked up by name. The one region whose type the model
// can't name is a channel's RingBuffer, whose header type the run picks; read_ring_buffer takes that type as an
// argument, found once from the manifest (visit_run_packet_header_type).
//
// Reading is a function of the capture and the region. Nothing is stored: a caller reads a region when it needs it.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"

namespace tt::tt_fabric::decode {

static_assert(std::endian::native == std::endian::little, "Decode copies the device's little-endian bytes as they are");

// One read of a region: which of capture's passes made it, when, and the region's elements, read as T. A stream
// register has one element, its word under the manifest's read_mask: the value the router reads.
template <typename T>
struct RegionRead {
    // The round that read it. Null for the full read: the L1 read for an L1 region, or the register's one read.
    std::optional<uint32_t> round;
    // When the read started, on capture's clock.
    uint64_t t_ns = 0;
    // Where the region's bytes start in the .bin: inside the full read's L1 read for an L1 region, or the read's own
    // bytes for a round read or a stream register.
    uint64_t bin_offset = 0;
    // A stream register's whole word, before it's masked to read_mask, so bits the router doesn't read still show.
    // Null for an L1 region.
    std::optional<uint32_t> word;
    std::vector<T> elements;
};

// Every read of one region, in the order capture made them: one per round that read it, for a region the manifest
// marks multi_sampled, then its full read, unless capture didn't make it. Never empty.
template <typename T>
using RegionReads = std::vector<RegionRead<T>>;

// An inactive L1 region's bytes, in the full read's L1 read.
struct InactiveL1 {
    std::span<const std::byte> bytes;
    // Where they start in the .bin.
    uint64_t bin_offset = 0;
};

// An inactive stream register's word, from the full read.
struct InactiveRegister {
    uint32_t word = 0;
    // Where it is in the .bin.
    uint64_t bin_offset = 0;
};

// A region the manifest marks inactive: allocated, but nothing on this run writes it. Its bytes aren't values, so
// they're kept as they are.
using InactiveRegion = std::variant<InactiveL1, InactiveRegister>;

// Everything capture has of one region: its reads, or its bytes if it's inactive, or why it has none.
template <typename T>
using RegionValues = std::variant<RegionReads<T>, InactiveRegion, Unread>;

// The region's reads: one per round that read it, when the manifest marks it multi_sampled, then its read in the full
// read's L1 read. Or its bytes, when it's inactive. Or why it has none: an element is smaller than T, the region isn't
// inside the captured L1, or capture read none of it.
template <typename T>
RegionValues<T> read_region(const RouterCapture& capture, const manifest::L1At<T>& region);

// The register's reads, each its value as T: one per round that read it, when the manifest marks it multi_sampled,
// then its read in the full read. Or its word, when it's inactive. Or why capture read none.
template <typename T>
RegionValues<T> read_region(const RouterCapture& capture, const manifest::StreamReg<T>& stream_register);

// A channel's ring buffer, each slot read as `Header`, the run's packet header type. Fails when the ring buffer names
// another header type: every ring buffer of a run holds the run's header.
template <typename Header>
RegionValues<Header> read_ring_buffer(const RouterCapture& capture, const manifest::RingBuffer& ring_buffer);

// The region's read in capture's full read, not a round's. Null when the region is inactive or unread, or only rounds
// read it.
template <typename T>
const RegionRead<T>* find_full_read(const RegionValues<T>& values);

// Calls on_header(std::type_identity<Header>{}) for the run's packet header type, the one `fabric.packet_header`
// names. Fails when no packet header type has that name, which the reader would have refused.
template <typename OnHeader>
void visit_run_packet_header_type(const manifest::FabricInfo& fabric, OnHeader&& on_header);

namespace detail {

// Where an L1 region is in the full read's L1 read: its bytes, and where they start in the .bin.
struct L1RegionBytes {
    std::span<const std::byte> bytes;
    uint64_t bin_offset = 0;
};

// The region's bytes in the full read's L1 read. Null when the router has no L1 read. Unread when the region isn't
// inside the L1 that was read.
std::variant<std::optional<L1RegionBytes>, Unread> find_l1_region_bytes(
    const RouterCapture& capture, const manifest::content::L1& region);

// Why a region capture has no bytes of is unread: the router's reason when it wasn't read in full, else `otherwise`, a
// reason of the region's own.
Unread get_missing_bytes_reason(const RouterCapture& capture, Unread otherwise);

// Why a region with no L1 read is unread.
Unread get_l1_not_read_reason(const RouterCapture& capture);

// Why a register capture didn't read is unread.
Unread get_register_not_captured_reason(const RouterCapture& capture, uint64_t address);

// Where a read's bytes start in the .bin. Every read the capture keeps worked, and a read that worked has an offset.
uint64_t get_read_bin_offset(const capture::ReadRecord& read);

// A round read's word: the read's four bytes.
uint32_t read_round_word(const RoundRead& round_read, uint64_t address);

// Fails unless a round's read of a region is the region's size.
void check_round_read_size(const RoundRead& round_read, uint64_t address, uint64_t region_size_bytes);

// Element `index` of a region: the sizeof(T) bytes at index * element_size, copied into a T. T is trivially copyable
// (the registry checks), and needn't be default constructible.
template <typename T>
T read_element(std::span<const std::byte> region_bytes, uint32_t element_size, uint32_t index) {
    std::array<std::byte, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), region_bytes.data() + (static_cast<size_t>(index) * element_size), sizeof(T));
    return std::bit_cast<T>(bytes);
}

// A region's elements, each the sizeof(T) bytes at index * element_size of `region_bytes`, which hold the whole region.
template <typename T>
std::vector<T> read_elements(std::span<const std::byte> region_bytes, const manifest::content::L1& region) {
    std::vector<T> elements;
    elements.reserve(region.num_elements);
    for (uint32_t index = 0; index < region.num_elements; ++index) {
        elements.push_back(read_element<T>(region_bytes, region.element_size, index));
    }
    return elements;
}

// A stream register's value read as T, which fits in a word: the word under `read_mask`, the bits the router reads.
// The bits outside it can hold other state (Blackhole keeps a message-info count above a count register's count).
template <typename T>
T read_stream_register_value(uint32_t word, uint32_t read_mask) {
    static_assert(sizeof(T) <= sizeof(uint32_t), "A stream register's value fits in its word");
    const auto value = std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(word & read_mask);
    std::array<std::byte, sizeof(T)> bytes{};
    std::copy_n(value.begin(), sizeof(T), bytes.begin());
    return std::bit_cast<T>(bytes);
}

// An L1 region read as T: read_region's work, for an L1At<T> and a ring buffer alike. The bounds are checked once, so
// each element is read without checks.
template <typename T>
RegionValues<T> read_l1_region_as(const RouterCapture& capture, const manifest::content::L1& region) {
    std::variant<std::optional<L1RegionBytes>, Unread> located = find_l1_region_bytes(capture, region);
    if (Unread* unread = std::get_if<Unread>(&located)) {
        return std::move(*unread);
    }
    const std::optional<L1RegionBytes>& full_read = std::get<std::optional<L1RegionBytes>>(located);

    // The manifest's reader refuses an inactive region that's multi_sampled, so it has no round reads.
    if (!region.active) {
        if (!full_read.has_value()) {
            return get_l1_not_read_reason(capture);
        }
        return InactiveRegion{InactiveL1{.bytes = full_read->bytes, .bin_offset = full_read->bin_offset}};
    }

    if (sizeof(T) > region.element_size) {
        return Unread{
            .code = UnreadCode::TYPE_LARGER_THAN_ELEMENT,
            .message = fmt::format(
                "{} is {} bytes, but the region's elements are {} bytes apart",
                region.type,
                sizeof(T),
                region.element_size)};
    }

    const uint64_t region_size_bytes = static_cast<uint64_t>(region.num_elements) * region.element_size;
    RegionReads<T> reads;
    if (region.multi_sampled.has_value()) {
        for (const RoundRead& round_read : capture.find_round_reads(region.address)) {
            check_round_read_size(round_read, region.address, region_size_bytes);
            reads.push_back(RegionRead<T>{
                .round = round_read.round,
                .t_ns = round_read.read->t_ns,
                .bin_offset = get_read_bin_offset(*round_read.read),
                .elements = read_elements<T>(round_read.bytes, region)});
        }
    }
    if (full_read.has_value()) {
        reads.push_back(RegionRead<T>{
            .t_ns = capture.find_l1_read()->t_ns,
            .bin_offset = full_read->bin_offset,
            .elements = read_elements<T>(full_read->bytes, region)});
    }
    if (reads.empty()) {
        return get_l1_not_read_reason(capture);
    }
    return reads;
}

}  // namespace detail

template <typename T>
RegionValues<T> read_region(const RouterCapture& capture, const manifest::L1At<T>& region) {
    return detail::read_l1_region_as<T>(capture, region);
}

template <typename T>
RegionValues<T> read_region(const RouterCapture& capture, const manifest::StreamReg<T>& stream_register) {
    // The manifest's reader refuses an inactive register that's multi_sampled, so it has no round reads.
    if (!stream_register.active) {
        const std::optional<RegisterRead> register_read = capture.find_register_read(stream_register.address);
        if (!register_read.has_value()) {
            return detail::get_register_not_captured_reason(capture, stream_register.address);
        }
        return InactiveRegion{InactiveRegister{
            .word = register_read->word, .bin_offset = detail::get_read_bin_offset(*register_read->read)}};
    }
    RegionReads<T> reads;
    if (stream_register.multi_sampled.has_value()) {
        for (const RoundRead& round_read : capture.find_round_reads(stream_register.address)) {
            const uint32_t word = detail::read_round_word(round_read, stream_register.address);
            reads.push_back(RegionRead<T>{
                .round = round_read.round,
                .t_ns = round_read.read->t_ns,
                .bin_offset = detail::get_read_bin_offset(*round_read.read),
                .word = word,
                .elements = {detail::read_stream_register_value<T>(word, stream_register.read_mask)}});
        }
    }
    if (const std::optional<RegisterRead> register_read = capture.find_register_read(stream_register.address)) {
        reads.push_back(RegionRead<T>{
            .t_ns = register_read->read->t_ns,
            .bin_offset = detail::get_read_bin_offset(*register_read->read),
            .word = register_read->word,
            .elements = {detail::read_stream_register_value<T>(register_read->word, stream_register.read_mask)}});
    }
    if (reads.empty()) {
        return detail::get_register_not_captured_reason(capture, stream_register.address);
    }
    return reads;
}

template <typename Header>
RegionValues<Header> read_ring_buffer(const RouterCapture& capture, const manifest::RingBuffer& ring_buffer) {
    TT_FATAL(
        ring_buffer.type == manifest::get_manifest_type_name<Header>(),
        "Fabric decode: a ring buffer at {:#x} holds {}, but the run's packet header is {}",
        ring_buffer.address,
        ring_buffer.type,
        manifest::get_manifest_type_name<Header>());
    return detail::read_l1_region_as<Header>(capture, ring_buffer);
}

template <typename T>
const RegionRead<T>* find_full_read(const RegionValues<T>& values) {
    const auto* reads = std::get_if<RegionReads<T>>(&values);
    if (reads == nullptr) {
        return nullptr;
    }
    const auto full_read =
        std::ranges::find_if(*reads, [](const RegionRead<T>& read) { return !read.round.has_value(); });
    return full_read == reads->end() ? nullptr : &*full_read;
}

template <typename OnHeader>
void visit_run_packet_header_type(const manifest::FabricInfo& fabric, OnHeader&& on_header) {
    const bool found =
        manifest::detail::visit_type_named(fabric.packet_header, on_header, manifest::PacketHeaderTypes{});
    TT_FATAL(found, "Fabric decode: the manifest's packet header {} isn't a packet header type", fabric.packet_header);
}

}  // namespace tt::tt_fabric::decode
