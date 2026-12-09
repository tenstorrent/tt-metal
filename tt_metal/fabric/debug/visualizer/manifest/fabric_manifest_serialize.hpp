// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <enchantum/enchantum.hpp>
#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_build_identity.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

// The manifest's own serializers, on top of the visualizer's serializer (common/fabric_visualizer_serialize.hpp),
// which writes, reads and describes every other model type by its generic rules: the wrapper types, the Key a
// KeyedList writes, and the types written as a path or a hex string. Each converts its type to a wire type the rules
// handle (a NamedMembers, a string, a content struct), except BuildIdentity's.
//
// docs/SERDE.md has the serializers, with ByEnum's worked through.
namespace tt::tt_fabric::manifest {

namespace detail {

// A wrapper over std::vector written as an object keyed by each element's index, through `key`: {"<key(0)>": T,
// "<key(1)>": T, ...}, in index order. Read in that order too: a key out of sequence fails.
template <typename Wrapper, std::string (*key)(size_t)>
struct IndexKeyedSerializer {
    using Element = typename Wrapper::value_type;
    using Wire = visualizer::NamedMembers<Element>;

    static Wire to_wire(const Wrapper& wrapper) {
        Wire out;
        for (size_t index = 0; index < wrapper.size(); ++index) {
            out.members.emplace_back(key(index), wrapper[index]);
        }
        return out;
    }

    static Wrapper from_wire(const Wire& wire, const visualizer::JsonValueReader& value) {
        Wrapper out;
        for (const auto& [name, element] : wire.members) {
            if (name != key(out.size())) {
                value.find_member(name).fail("is out of order: the key here is {}", key(out.size()));
            }
            out.push_back(element);
        }
        return out;
    }
};

template <typename T>
inline constexpr bool is_key_v = ttsl::is_specialization_v<T, Key>;

// The index of T's one Key member.
template <typename T>
consteval std::size_t key_member_index() {
    static_assert(
        visualizer::detail::count_members_written_by_list<T>() == 1,
        "A KeyedList's element has exactly one Key member");
    return []<std::size_t... Index>(std::index_sequence<Index...>) {
        std::size_t found = 0;
        ((is_key_v<visualizer::member_type_t<Index, T>> ? (found = Index) : 0), ...);
        return found;
    }(std::make_index_sequence<reflect::size<T>()>{});
}

}  // namespace detail

// How a KeyedList of Elements spells their keys: `to_text` writes one, and `parse` reads it back, throwing on text the
// writer wouldn't write. A Key<std::string> is its own text. An element keyed by anything else specializes this.
template <typename Element>
struct KeySpelling {
    static std::string to_text(const std::string& key) { return key; }
    static std::string parse(std::string_view text) { return std::string(text); }
};

// A downstream edge is keyed by the kernel's EDGE_<n>, as edge<n>.
template <>
struct KeySpelling<DownstreamEdge> {
    static std::string to_text(uint32_t edge) { return edge_key(edge); }
    static uint32_t parse(std::string_view text) { return parse_key_number(text, "edge"); }
};

// A mesh is keyed by its id, as M<mesh_id>.
template <>
struct KeySpelling<Mesh> {
    static std::string to_text(MeshId mesh_id) { return mesh_key(mesh_id); }
    static MeshId parse(std::string_view text) { return parse_mesh_key(text); }
};

// A chip is keyed by its id in its mesh, as C<chip_id>.
template <>
struct KeySpelling<Chip> {
    static std::string to_text(LogicalChipId chip_id) { return chip_key(chip_id); }
    static LogicalChipId parse(std::string_view text) { return parse_chip_key(text); }
};

// A router is keyed by its direction and routing plane, as <direction><routing_plane>, such as E0.
template <>
struct KeySpelling<Router> {
    static std::string to_text(const RouterKey& key) { return router_key(key); }
    static RouterKey parse(std::string_view text) { return parse_router_key(text); }
};

// A VC's credit transport is keyed by its VC, as vc<n>.
template <>
struct KeySpelling<VcCreditTransport> {
    static std::string to_text(uint32_t vc) { return vc_key(vc); }
    static uint32_t parse(std::string_view text) { return parse_key_number(text, "vc"); }
};

namespace detail {

// A typed field's region or register (L1At<T>, StreamReg<T>), written as its Content base. The base's type is T's
// registered name, and reading fails on any other: the build that wrote the manifest declared the member as this T.
template <typename Typed, typename Base, typename T>
struct TypedContentSerializer {
    using Wire = Base;

    static Wire to_wire(const Typed& typed) { return static_cast<const Base&>(typed); }

    static Typed from_wire(const Wire& wire, const visualizer::JsonValueReader& value) {
        Typed out{wire};
        if (out.type != get_manifest_type_name<T>()) {
            value.fail("has type \"{}\", but the member holds {}", out.type, get_manifest_type_name<T>());
        }
        return out;
    }
};

}  // namespace detail

}  // namespace tt::tt_fabric::manifest

// The specializations are in the namespace of the templates they specialize.
namespace tt::tt_fabric::visualizer {

// A KeyedList writes each element's Key as the element's key, so the element's object leaves it out.
template <typename T>
inline constexpr bool is_written_by_list_v<manifest::Key<T>> = true;

// {"<lower_enum_name>": T, ...}, every enumerator in E's order.
template <typename E, typename T>
struct Serializer<manifest::ByEnum<E, T>> {
    using Wire = NamedMembers<T, E>;

    static Wire to_wire(const manifest::ByEnum<E, T>& by_enum) {
        Wire out;
        for (const E key : enchantum::values<E>) {
            out.members.emplace_back(lower_enum_name(key), by_enum.get(key));
        }
        return out;
    }

    // The wire has every enumerator's name, in E's order.
    static manifest::ByEnum<E, T> from_wire(const Wire& wire, const JsonValueReader& /*value*/) {
        manifest::ByEnum<E, T> out;
        for (size_t index = 0; index < wire.members.size(); ++index) {
            out.get(enchantum::values<E>[index]) = wire.members[index].second;
        }
        return out;
    }
};

// {"erisc0": T, "erisc1": T, ...}, in ERISC id order, and read in that order.
template <typename T>
struct Serializer<manifest::ByErisc<T>>
    : manifest::detail::IndexKeyedSerializer<manifest::ByErisc<T>, manifest::erisc_key> {};

// {"vc0": T, "vc1": T, ...}, every VC the ByVc has, in VC order, and read in that order.
template <typename T>
struct Serializer<manifest::ByVc<T>> : manifest::detail::IndexKeyedSerializer<manifest::ByVc<T>, manifest::vc_key> {};

// {"ch0": T, "ch1": T, ...}, in channel order, and read in that order.
template <typename T>
struct Serializer<manifest::ByChannel<T>>
    : manifest::detail::IndexKeyedSerializer<manifest::ByChannel<T>, manifest::channel_key> {};

// {"<key>": {...all members but the key}, ...}, in list order, each element keyed by its one Key member, spelled by
// KeySpelling. Two elements with the same key fail to write (NamedMembers).
template <typename T>
struct Serializer<manifest::KeyedList<T>> {
    static constexpr std::size_t k_key_index = manifest::detail::key_member_index<T>();
    using KeyValue = typename member_type_t<k_key_index, T>::value_type;
    using Wire = NamedMembers<T>;

    static Wire to_wire(const manifest::KeyedList<T>& list) {
        Wire out;
        for (const T& element : list) {
            out.members.emplace_back(
                manifest::KeySpelling<T>::to_text(reflect::get<k_key_index>(element).value), element);
        }
        return out;
    }

    static manifest::KeyedList<T> from_wire(const Wire& wire, const JsonValueReader& value) {
        manifest::KeyedList<T> out;
        for (const auto& [key, element] : wire.members) {
            KeyValue key_value{};
            try {
                key_value = manifest::KeySpelling<T>::parse(key);
            } catch (const std::exception&) {
                value.find_member(key).fail(
                    "is keyed \"{}\", which is not a key a {} is written under", key, enchantum::type_name<T>);
            }
            T& read = out.emplace_back(element);
            reflect::get<k_key_index>(read).value = std::move(key_value);
        }
        return out;
    }
};

// A typed field's L1 region, as a content::L1 whose type is T's.
template <typename T>
struct Serializer<manifest::L1At<T>>
    : manifest::detail::TypedContentSerializer<manifest::L1At<T>, manifest::content::L1, T> {};

// A typed field's stream register, as a content::StreamReg whose type is T's.
template <typename T>
struct Serializer<manifest::StreamReg<T>>
    : manifest::detail::TypedContentSerializer<manifest::StreamReg<T>, manifest::content::StreamReg, T> {};

// A ring buffer, as its content::L1. Reading fails unless its type names a packet header type: the reader picks the
// slots' type from it.
template <>
struct Serializer<manifest::RingBuffer> {
    using Wire = manifest::content::L1;

    static Wire to_wire(const manifest::RingBuffer& ring_buffer) { return ring_buffer; }

    static manifest::RingBuffer from_wire(const Wire& wire, const JsonValueReader& value) {
        manifest::RingBuffer out{wire};
        const auto on_header = []<typename Header>(std::type_identity<Header>) {};
        if (!manifest::detail::visit_type_named(out.type, on_header, manifest::PacketHeaderTypes{})) {
            value.fail("has type \"{}\", which isn't a packet header type", out.type);
        }
        return out;
    }
};

// "0x" and 16 hex digits, such as "0x0000000012345678" (make_asic_id_text).
template <>
struct Serializer<manifest::HexU64> {
    using Wire = std::string;

    static Wire to_wire(const manifest::HexU64& number) { return manifest::make_asic_id_text(number.value); }

    static manifest::HexU64 from_wire(const Wire& text, const JsonValueReader& value) {
        const std::optional<uint64_t> number = manifest::parse_asic_id_text(text);
        if (!number.has_value()) {
            value.fail("is \"{}\", not 0x and 16 hex digits", text);
        }
        return manifest::HexU64{*number};
    }
};

// A router as its path, "M0/C7/E0" (fabric_manifest_paths.hpp).
template <>
struct Serializer<manifest::RouterRef> {
    using Wire = std::string;

    static Wire to_wire(const manifest::RouterRef& router) { return manifest::router_path(router); }

    static manifest::RouterRef from_wire(const Wire& path, const JsonValueReader& value) {
        try {
            return manifest::parse_router_path(path);
        } catch (const std::exception&) {
            value.fail("is \"{}\", which is not a router path, such as M0/C7/E0", path);
        }
    }
};

// A sender channel as its path, "M0/C7/N0/channels/senders/vc0/ch1" (fabric_manifest_paths.hpp).
template <>
struct Serializer<manifest::SenderChannelRef> {
    using Wire = std::string;

    static Wire to_wire(const manifest::SenderChannelRef& channel) { return manifest::sender_channel_path(channel); }

    static manifest::SenderChannelRef from_wire(const Wire& path, const JsonValueReader& value) {
        try {
            return manifest::parse_sender_channel_path(path);
        } catch (const std::exception&) {
            value.fail(
                "is \"{}\", which is not a sender channel path, such as M0/C7/E0/channels/senders/vc0/ch1", path);
        }
    }
};

// The build a manifest was written by, as an object of its members. Its members are views of this build's own strings,
// so it can't be read like other structs, and only this build may read the manifest at all: the types it names are
// this build's. No wire type fits, so it writes and describes its members itself, as rule 8 does.
template <>
struct Serializer<BuildIdentity> {
    static SerializedJson to_json(const BuildIdentity& build) { return write_struct_members(build); }

    static TypeDescription describe(TypeDefinitions& definitions) {
        return describe_struct_definition<BuildIdentity>(definitions);
    }

    // This build's identity, failing on any member that isn't this build's.
    static BuildIdentity from_json(const JsonValueReader& value) {
        const BuildIdentity build = get_build_identity();
        value.read_object([&build](JsonObjectReader& object) {
            reflect::for_each(
                [&](auto index) {
                    const auto& expected = reflect::get<index>(build);
                    using Member = std::remove_cvref_t<decltype(expected)>;
                    const JsonValueReader member = object.take(reflect::member_name<index>(build));
                    if constexpr (std::is_same_v<Member, std::string_view>) {
                        const std::string written = member.read<std::string>();
                        if (written != expected) {
                            member.fail(R"(is "{}", not this build's "{}")", written, expected);
                        }
                    } else {
                        const Member written = member.read<Member>();
                        if (written != expected) {
                            member.fail("is {}, not this build's {}", written, expected);
                        }
                    }
                },
                build);
        });
        return build;
    }
};

}  // namespace tt::tt_fabric::visualizer
