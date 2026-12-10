// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <fmt/format.h>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

// Wire-type Serializers for manifest types that aren't plain structs/primitives: typed regions, ring buffers,
// hex-formatted u64s, MeshId, and path-formatted references.
namespace tt::tt_fabric::manifest::detail {

// A typed field's region or register (L1At<T>, StreamReg<T>), written as its Content base. Reading rejects any type
// name other than T's registered name.
template <typename Typed, typename Base, typename T>
struct TypedContentSerializer {
    using Wire = Base;

    static Wire to_wire(const Typed& typed) { return static_cast<const Base&>(typed); }

    static Typed from_wire(const Wire& wire) {
        Typed out{wire};
        if (out.type != get_manifest_type_name<T>()) {
            throw std::invalid_argument(
                fmt::format("has type \"{}\", but the member holds {}", out.type, get_manifest_type_name<T>()));
        }
        return out;
    }
};

}  // namespace tt::tt_fabric::manifest::detail

namespace tt::tt_fabric::visualizer {

template <>
struct Serializer<MeshId> {
    using Wire = uint32_t;

    static Wire to_wire(MeshId mesh_id) { return *mesh_id; }

    static MeshId from_wire(uint32_t value) { return MeshId{value}; }
};

template <typename T>
struct Serializer<manifest::L1At<T>>
    : manifest::detail::TypedContentSerializer<manifest::L1At<T>, manifest::content::L1, T> {};

template <typename T>
struct Serializer<manifest::StreamReg<T>>
    : manifest::detail::TypedContentSerializer<manifest::StreamReg<T>, manifest::content::StreamReg, T> {};

template <>
struct Serializer<manifest::RingBuffer> {
    using Wire = manifest::content::L1;

    static Wire to_wire(const manifest::RingBuffer& ring_buffer) { return ring_buffer; }

    static manifest::RingBuffer from_wire(const Wire& wire) {
        manifest::RingBuffer out{wire};
        const auto on_header = []<typename Header>(std::type_identity<Header>) {};
        if (!manifest::detail::visit_type_named(out.type, on_header, manifest::PacketHeaderTypes{})) {
            throw std::invalid_argument(fmt::format("has type \"{}\", which isn't a packet header type", out.type));
        }
        return out;
    }
};

template <>
struct Serializer<manifest::HexU64> {
    using Wire = std::string;

    static Wire to_wire(const manifest::HexU64& number) { return manifest::make_asic_id_text(number.value); }

    static manifest::HexU64 from_wire(const Wire& text) {
        const std::optional<uint64_t> number = manifest::parse_asic_id_text(text);
        if (!number.has_value()) {
            throw std::invalid_argument(fmt::format("is \"{}\", not 0x and 16 hex digits", text));
        }
        return manifest::HexU64{*number};
    }
};

template <>
struct Serializer<manifest::RouterRef> {
    using Wire = std::string;

    static Wire to_wire(const manifest::RouterRef& router) { return manifest::router_path(router); }

    static manifest::RouterRef from_wire(const Wire& path) {
        try {
            return manifest::parse_router_path(path);
        } catch (const std::exception&) {
            throw std::invalid_argument(fmt::format("is \"{}\", which is not a router path, such as M0/C7/E0", path));
        }
    }
};

template <>
struct Serializer<manifest::SenderChannelRef> {
    using Wire = std::string;

    static Wire to_wire(const manifest::SenderChannelRef& channel) { return manifest::sender_channel_path(channel); }

    static manifest::SenderChannelRef from_wire(const Wire& path) {
        try {
            return manifest::parse_sender_channel_path(path);
        } catch (const std::exception&) {
            throw std::invalid_argument(fmt::format(
                "is \"{}\", which is not a sender channel path, such as M0/C7/E0/channels/senders/vc0/ch1", path));
        }
    }
};

}  // namespace tt::tt_fabric::visualizer
