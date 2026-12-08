// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/assert.hpp>
#include <tt_stl/concepts.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_build_identity.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

// The walker that writes the manifest model as JSON, and reads it back.
//
// It has no code per struct. It reads each struct's members through reflection and writes them by an ordered list of
// rules (see to_manifest_json), so a member added to the model is written without an edit here, as long as its type
// is one a rule covers. A type no rule covers fails the build rather than being written wrongly.
//
// Most rules write exactly what the C++ type is, e.g. a std::vector is a JSON array, a struct is an object of its
// members. The first rule is the exception to this, where any type with its own ManifestSerializer allows for a more
// expressive interpretation of that type.
//
// The rules, in order:
//   1. A type with a ManifestSerializer: that serializer.
//   2. An integer, bool, std::string or std::string_view: as it is.
//   3. An enum: lower_enum_name.
//   4. std::optional<T>: the value, or null.
//   5. std::vector<T>, std::array<T, N>: an array.
//   6. A variant: the alternative it holds, by the first of these that fits it:
//      a. an alternative with a ManifestSerializer: that serializer (rule 1);
//      b. an enum: the enumerator's name;
//      c. an empty struct: its kind_name;
//      d. another struct: {"kind": kind_name, ...members}.
//      Note: an alternative that 6a writes can't be read since nothing in its JSON says which alternative it is. Hold
//      the type in a struct alternative instead, which 6d writes with its kind. For example, a sender channel's
//      producer is variant<Worker, TensixMux, SiblingRouter>, not variant<Worker, TensixMux, RouterRef>:
//      RouterRef as the alternative:       "producer": "M0/C7/E0"     (a name, or a path? the reader can't tell)
//      SiblingRouter{RouterRef router;}: "producer": {"kind": "sibling_router", "router": "M0/C7/E0"} (sibling_router)
//   7. Any other struct: an object of its members by name, in declaration order. A member the list the struct is an
//      element of writes (is_written_by_list_v) is left out, and such a struct is written only as that list's element.
//      The manifest's one such member is a Key: a KeyedList's serializer writes it as the element's key. For example,
//      a local chip's routers are a KeyedList<Router>, each keyed by its Key<RouterKey>:
//      {"E0": {...E0's other members}, "W0": {...}}.
//   8. Anything else doesn't compile.
//
// from_manifest_json<T> reads back what to_manifest_json<T> writes, by the same rules, through the strict JSON reader
// (fabric_visualizer_json_reader.hpp): every member's key must be there, a key no member reads fails, and each failure
// names the value by its JSON pointer. A ManifestSerializer that's read too has a from_json beside its to_json.
//
// docs/SERDE.md has the rules with a worked ManifestSerializer, ByEnum's.
namespace tt::tt_fabric::manifest {

using ManifestJson = nlohmann::ordered_json;

// Writes a T the generic rules don't. A specialization has `static ManifestJson to_json(const T&)`. Only wrapper types
// and the types that are a path or a hex string have one.
template <typename T>
struct ManifestSerializer;

template <typename T>
ManifestJson to_manifest_json(const T& value);

// ============ Writing ============

namespace detail {

// Ensures that a type with a ManifestSerializer has a static to_json(const T&) member function that returns a
// ManifestJson.
template <typename T>
concept has_manifest_serializer = requires(const T& value) {
    { ManifestSerializer<T>::to_json(value) } -> std::same_as<ManifestJson>;
};

template <typename T>
concept is_text = std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view>;

// Integers, which in C++ include bool and the character types, and so uint8_t. No floats.
template <typename T>
concept is_integer = std::is_integral_v<T>;

// Whether one of T's members is named `name`.
template <typename T>
consteval bool has_member_named(std::string_view name) {
    // `wanted` is the member name we're looking for, and Index is the index of the member we're checking.
    // We check each member of T against `wanted`.
    return []<std::size_t... Index>(std::string_view wanted, std::index_sequence<Index...>) {
        return ((reflect::member_name<Index, T>() == wanted) || ...);
    }(name, std::make_index_sequence<reflect::size<T>()>{});
}

// Whether a member of type T is left out of its struct's object because the list the struct is an element of writes
// it, as a KeyedList writes each element's Key as the element's key. False unless a list's serializer sets it for the
// type, as KeyedList's does for Key (below).
template <typename T>
inline constexpr bool is_written_by_list_v = false;

// Whether rule 7 writes a member of type Member in its struct's object.
template <typename Member>
struct IsWrittenInItsStruct : std::bool_constant<!is_written_by_list_v<Member>> {};

// How many of T's members the list T is an element of writes.
template <typename T>
consteval std::size_t count_members_written_by_list() {
    return []<std::size_t... Index>(std::index_sequence<Index...>) {
        return (std::size_t{0} + ... + (is_written_by_list_v<visualizer::member_type_t<Index, T>> ? 1 : 0));
    }(std::make_index_sequence<reflect::size<T>()>{});
}

// A struct with a member the list it's an element of writes, which only that list writes and reads.
template <typename T>
concept has_member_written_by_list = ttsl::concepts::Reflectable<T> && count_members_written_by_list<T>() > 0;

// A value rules 1 to 3 write whole: it has no members or elements of its own to walk.
template <typename T>
concept is_written_whole = has_manifest_serializer<T> || is_text<T> || is_integer<T> || std::is_enum_v<T>;

// Rule 7 (any other struct): an object of the struct's members by name, in declaration order, leaving out a member
// the list the struct is an element of writes.
template <typename T>
ManifestJson write_struct_members(const T& value) {
    return visualizer::make_struct_members_json<IsWrittenInItsStruct>(
        value, [](const auto& member) { return to_manifest_json(member); });
}

// Rule 6 (a variant): writes the alternative the variant holds, by the first of 6a to 6d that fits it.
template <typename Variant>
ManifestJson write_variant(const Variant& value) {
    return std::visit(
        [](const auto& alternative) -> ManifestJson {
            using Alternative = std::remove_cvref_t<decltype(alternative)>;
            if constexpr (has_manifest_serializer<Alternative>) {
                // 6a (an alternative with a ManifestSerializer): that serializer.
                return to_manifest_json(alternative);
            } else if constexpr (std::is_enum_v<Alternative>) {
                // 6b (an enum): the enumerator's name.
                return visualizer::lower_enum_name(alternative);
            } else if constexpr (std::is_empty_v<Alternative>) {
                // 6c (an empty struct): its kind_name.
                return visualizer::kind_name<Alternative>();
            } else {
                // 6d (another struct): {"kind": kind_name, ...members}.
                static_assert(
                    !has_member_written_by_list<Alternative>,
                    "A variant alternative can't have a member a list writes, such as a Key: only the list writes it");
                static_assert(
                    !has_member_named<Alternative>("kind"),
                    "A variant alternative written as {\"kind\": ..., ...members} can't have a member named kind: "
                    "rename the member");
                ManifestJson out;
                out["kind"] = visualizer::kind_name<Alternative>();
                out.update(write_struct_members(alternative));
                return out;
            }
        },
        value);
}

}  // namespace detail

// Writes `value` as the manifest's JSON, using the rules mentioned above.
template <typename T>
ManifestJson to_manifest_json(const T& value) {
    using Value = std::remove_cvref_t<T>;
    if constexpr (detail::has_manifest_serializer<Value>) {
        return ManifestSerializer<Value>::to_json(value);
    } else if constexpr (detail::is_text<Value>) {
        return ManifestJson(std::string(value));
    } else if constexpr (detail::is_integer<Value>) {
        return ManifestJson(value);
    } else if constexpr (std::is_enum_v<Value>) {
        return visualizer::lower_enum_name(value);
    } else if constexpr (ttsl::is_specialization_v<Value, std::optional>) {
        return value.has_value() ? to_manifest_json(*value) : ManifestJson(nullptr);
    } else if constexpr (ttsl::is_specialization_v<Value, std::vector> || visualizer::is_std_array_v<Value>) {
        return visualizer::make_range_elements_json(
            value, [](const auto& element) { return to_manifest_json(element); });
    } else if constexpr (ttsl::is_specialization_v<Value, std::variant>) {
        return detail::write_variant(value);
    } else if constexpr (ttsl::concepts::Reflectable<Value>) {
        static_assert(
            !detail::has_member_written_by_list<Value>,
            "A struct with a member a list writes, such as a Key, is written only as an element of that list: hold it "
            "in the list, such as a KeyedList");
        return detail::write_struct_members(value);
    } else {
        static_assert(
            ttsl::concepts::always_false_v<Value>,
            "The manifest serializer can't write this type (it is in the instantiation context below): give it a "
            "ManifestSerializer, or change the model member to a type the serializer knows");
        return nullptr;
    }
}

// ============ Reading ============

template <typename T>
T from_manifest_json(const visualizer::JsonValueReader& value);

// Takes T's members out of `object`, which may hold other keys. T is a struct, read by rule 7, or a variant of
// structs, read by rule 6d. A member the list the struct is an element of writes, such as a Key, is left as it is: the
// list reads it.
template <typename T>
T take_manifest_members(visualizer::JsonObjectReader& object);

namespace detail {

// Ensures that a ManifestSerializer that's read has a static from_json(const JsonValueReader&) returning T.
template <typename T>
concept has_manifest_reader = requires(const visualizer::JsonValueReader& value) {
    { ManifestSerializer<T>::from_json(value) } -> std::same_as<T>;
};

// Rule 3: the enum value a lower_enum_name spelling names.
template <typename E>
E read_enum(const visualizer::JsonValueReader& value) {
    const std::string name = value.read<std::string>();
    const std::optional<E> parsed = visualizer::parse_lower_enum_name<E>(name);
    if (!parsed.has_value()) {
        value.fail("is \"{}\", which names no {}", name, enchantum::type_name<E>);
    }
    return *parsed;
}

// The alternatives' type names, for a failure: "StreamRole or ScratchRole".
template <typename... Alternatives>
std::string name_alternatives() {
    std::string names;
    ((names += (names.empty() ? "" : " or ") + std::string(enchantum::type_name<Alternatives>)), ...);
    return names;
}

// Whether a variant alternative is written as a plain name (6b, 6c) rather than an object with its kind (6d).
template <typename Alternative>
inline constexpr bool is_named_alternative = std::is_enum_v<Alternative> || std::is_empty_v<Alternative>;

// 6b and 6c: the one enum or empty struct alternative the name names.
template <typename... Alternatives>
std::variant<Alternatives...> read_named_alternative(const visualizer::JsonValueReader& value) {
    using Variant = std::variant<Alternatives...>;
    const std::string name = value.read<std::string>();
    std::optional<Variant> found;
    size_t num_found = 0;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (std::is_enum_v<Alternative>) {
            if (const auto enumerator = visualizer::parse_lower_enum_name<Alternative>(name)) {
                found.emplace(std::in_place_type<Alternative>, *enumerator);
                ++num_found;
            }
        } else if constexpr (std::is_empty_v<Alternative>) {
            if (name == visualizer::kind_name<Alternative>()) {
                found.emplace(std::in_place_type<Alternative>);
                ++num_found;
            }
        }
    };
    (try_alternative(std::type_identity<Alternatives>{}), ...);
    if (num_found == 0) {
        value.fail("is \"{}\", which names no {}", name, name_alternatives<Alternatives...>());
    }
    if (num_found > 1) {
        value.fail("is \"{}\", which more than one of {} name", name, name_alternatives<Alternatives...>());
    }
    return std::move(*found);
}

// 6d: the struct alternative `kind` names, with its members, out of an object that may hold other keys.
template <typename... Alternatives>
std::variant<Alternatives...> take_struct_alternative(
    visualizer::JsonObjectReader& object, std::type_identity<std::variant<Alternatives...>> /*variant*/) {
    using Variant = std::variant<Alternatives...>;
    const visualizer::JsonValueReader kind = object.take("kind");
    const std::string kind_text = kind.read<std::string>();
    std::optional<Variant> found;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (!is_named_alternative<Alternative>) {
            if (!found.has_value() && kind_text == visualizer::kind_name<Alternative>()) {
                found.emplace(std::in_place_type<Alternative>, take_manifest_members<Alternative>(object));
            }
        }
    };
    (try_alternative(std::type_identity<Alternatives>{}), ...);
    if (!found.has_value()) {
        kind.fail("is \"{}\", which names no {}", kind_text, name_alternatives<Alternatives...>());
    }
    return std::move(*found);
}

// Rule 6: a name for an enum or empty struct alternative, an object for any other.
template <typename... Alternatives>
std::variant<Alternatives...> read_variant(
    const visualizer::JsonValueReader& value, std::type_identity<std::variant<Alternatives...>> variant) {
    static_assert(
        !(has_manifest_serializer<Alternatives> || ...),
        "A variant alternative with a ManifestSerializer (rule 6a) can't be read: its JSON doesn't say which "
        "alternative it is. Hold it in a struct alternative, which is written with its kind (6d)");
    constexpr bool has_named = (is_named_alternative<Alternatives> || ...);
    constexpr bool has_struct = (!is_named_alternative<Alternatives> || ...);
    if constexpr (has_named && has_struct) {
        if (value.is_string()) {
            return read_named_alternative<Alternatives...>(value);
        }
        return value.read_object(
            [&](visualizer::JsonObjectReader& object) { return take_struct_alternative(object, variant); });
    } else if constexpr (has_named) {
        return read_named_alternative<Alternatives...>(value);
    } else {
        return value.read_object(
            [&](visualizer::JsonObjectReader& object) { return take_struct_alternative(object, variant); });
    }
}

}  // namespace detail

template <typename T>
T take_manifest_members(visualizer::JsonObjectReader& object) {
    if constexpr (ttsl::is_specialization_v<T, std::variant>) {
        return detail::take_struct_alternative(object, std::type_identity<T>{});
    } else {
        static_assert(ttsl::concepts::Reflectable<T>, "take_manifest_members takes a struct's or a variant's members");
        T out{};
        reflect::for_each(
            [&](auto index) {
                using Member = visualizer::member_type_t<index, T>;
                if constexpr (!detail::is_written_by_list_v<Member>) {
                    reflect::get<index>(out) =
                        from_manifest_json<Member>(object.take(reflect::member_name<index>(out)));
                }
            },
            out);
        return out;
    }
}

// Reads `value` as to_manifest_json writes a T, rule by rule.
template <typename T>
T from_manifest_json(const visualizer::JsonValueReader& value) {
    if constexpr (detail::has_manifest_reader<T>) {
        return ManifestSerializer<T>::from_json(value);
    } else if constexpr (detail::has_manifest_serializer<T>) {
        // Serializer with no reader fails to read.
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "This type's ManifestSerializer has no from_json, so it can't be read back: give it one");
        return T{};
    } else if constexpr (std::is_same_v<T, std::string_view>) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "A std::string_view member can't be read back, since nothing owns its text: hold a std::string");
        return T{};
    } else if constexpr (detail::is_text<T> || detail::is_integer<T>) {
        return value.read<T>();
    } else if constexpr (std::is_enum_v<T>) {
        return detail::read_enum<T>(value);
    } else if constexpr (ttsl::is_specialization_v<T, std::optional>) {
        return value.is_null() ? T{} : T(from_manifest_json<typename T::value_type>(value));
    } else if constexpr (ttsl::is_specialization_v<T, std::vector>) {
        T out;
        value.read_array([&out](const visualizer::JsonValueReader& element) {
            out.push_back(from_manifest_json<typename T::value_type>(element));
        });
        return out;
    } else if constexpr (visualizer::is_std_array_v<T>) {
        T out{};
        size_t count = 0;
        value.read_array([&](const visualizer::JsonValueReader& element) {
            if (count == out.size()) {
                element.fail("is past the {} elements the array holds", out.size());
            }
            out[count++] = from_manifest_json<typename T::value_type>(element);
        });
        if (count != out.size()) {
            value.fail("holds {} elements, not {}", count, out.size());
        }
        return out;
    } else if constexpr (ttsl::is_specialization_v<T, std::variant>) {
        return detail::read_variant(value, std::type_identity<T>{});
    } else if constexpr (ttsl::concepts::Reflectable<T>) {
        static_assert(
            !detail::has_member_written_by_list<T>,
            "A struct with a member a list writes, such as a Key, is read only as an element of that list: hold it in "
            "the list, such as a KeyedList");
        return value.read_object([](visualizer::JsonObjectReader& object) { return take_manifest_members<T>(object); });
    } else {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "The manifest reader can't read this type (it is in the instantiation context below): give it a "
            "ManifestSerializer with a from_json, or change the model member to a type the reader knows");
        return T{};
    }
}

// ============ The manifest's serializers ============
//
// The rules above name no manifest type. Below are the manifest's own types: its wrappers, the Key a KeyedList writes,
// and the types written as a path or a hex string.

// {"<lower_enum_name>": T, ...}, every enumerator in E's order.
template <typename E, typename T>
struct ManifestSerializer<ByEnum<E, T>> {
    static ManifestJson to_json(const ByEnum<E, T>& by_enum) {
        ManifestJson out = ManifestJson::object();
        for (const E key : enchantum::values<E>) {
            out[visualizer::lower_enum_name(key)] = to_manifest_json(by_enum.get(key));
        }
        return out;
    }

    static ByEnum<E, T> from_json(const visualizer::JsonValueReader& value) {
        return value.read_object([](visualizer::JsonObjectReader& object) {
            ByEnum<E, T> out;
            for (const E key : enchantum::values<E>) {
                out.get(key) = from_manifest_json<T>(object.take(visualizer::lower_enum_name(key)));
            }
            return out;
        });
    }
};

namespace detail {

// A wrapper over std::vector written as an object keyed by each element's index, through `key`: {"<key(0)>": T,
// "<key(1)>": T, ...}, in index order. Read in that order too: a key out of sequence fails.
template <typename Wrapper, std::string (*key)(size_t)>
struct IndexKeyedSerializer {
    using Element = typename Wrapper::value_type;

    static ManifestJson to_json(const Wrapper& wrapper) {
        ManifestJson out = ManifestJson::object();
        for (size_t index = 0; index < wrapper.size(); ++index) {
            out[key(index)] = to_manifest_json(wrapper[index]);
        }
        return out;
    }

    static Wrapper from_json(const visualizer::JsonValueReader& value) {
        return value.read_object([](visualizer::JsonObjectReader& object) {
            Wrapper out;
            object.take_each([&out](std::string_view entry_key, const visualizer::JsonValueReader& entry) {
                if (entry_key != key(out.size())) {
                    entry.fail("is out of order: the key here is {}", key(out.size()));
                }
                out.push_back(from_manifest_json<Element>(entry));
            });
            return out;
        });
    }
};

}  // namespace detail

// {"erisc0": T, "erisc1": T, ...}, in ERISC id order, and read in that order.
template <typename T>
struct ManifestSerializer<ByErisc<T>> : detail::IndexKeyedSerializer<ByErisc<T>, erisc_key> {};

// {"vc0": T, "vc1": T, ...}, every VC the ByVc has, in VC order, and read in that order.
template <typename T>
struct ManifestSerializer<ByVc<T>> : detail::IndexKeyedSerializer<ByVc<T>, vc_key> {};

// {"ch0": T, "ch1": T, ...}, in channel order, and read in that order.
template <typename T>
struct ManifestSerializer<ByChannel<T>> : detail::IndexKeyedSerializer<ByChannel<T>, channel_key> {};

namespace detail {

// A KeyedList writes each element's Key as the element's key, so the element's object leaves it out.
template <typename T>
inline constexpr bool is_written_by_list_v<Key<T>> = true;

template <typename T>
inline constexpr bool is_key_v = ttsl::is_specialization_v<T, Key>;

// The index of T's one Key member.
template <typename T>
consteval std::size_t key_member_index() {
    static_assert(count_members_written_by_list<T>() == 1, "A KeyedList's element has exactly one Key member");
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

// {"<key>": {...all members but the key}, ...}, in list order, each element keyed by its one Key member, spelled by
// KeySpelling. Two elements with the same key fail to write.
template <typename T>
struct ManifestSerializer<KeyedList<T>> {
    static constexpr std::size_t k_key_index = detail::key_member_index<T>();
    using KeyValue = typename visualizer::member_type_t<k_key_index, T>::value_type;

    static ManifestJson to_json(const KeyedList<T>& list) {
        ManifestJson out = ManifestJson::object();
        for (const T& element : list) {
            const std::string key = KeySpelling<T>::to_text(reflect::get<k_key_index>(element).value);
            TT_FATAL(!out.contains(key), "Fabric manifest: two {} are keyed {}", enchantum::type_name<T>, key);
            out[key] = detail::write_struct_members(element);
        }
        return out;
    }

    static KeyedList<T> from_json(const visualizer::JsonValueReader& value) {
        return value.read_object([](visualizer::JsonObjectReader& object) {
            KeyedList<T> out;
            object.take_each([&out](std::string_view key, const visualizer::JsonValueReader& entry) {
                KeyValue key_value{};
                try {
                    key_value = KeySpelling<T>::parse(key);
                } catch (const std::exception&) {
                    entry.fail(
                        "is keyed \"{}\", which is not a key a {} is written under", key, enchantum::type_name<T>);
                }
                T element = entry.read_object(
                    [](visualizer::JsonObjectReader& members) { return take_manifest_members<T>(members); });
                reflect::get<k_key_index>(element).value = std::move(key_value);
                out.push_back(std::move(element));
            });
            return out;
        });
    }
};

namespace detail {

// A typed field's region or register (L1At<T>, StreamReg<T>), written as its Content base. The base's type is T's
// registered name, and reading fails on any other: the build that wrote the manifest declared the member as this T.
template <typename Typed, typename Base, typename T>
struct TypedContentSerializer {
    static ManifestJson to_json(const Typed& typed) { return to_manifest_json(static_cast<const Base&>(typed)); }

    static Typed from_json(const visualizer::JsonValueReader& value) {
        Typed out{from_manifest_json<Base>(value)};
        if (out.type != get_manifest_type_name<T>()) {
            value.fail("has type \"{}\", but the member holds {}", out.type, get_manifest_type_name<T>());
        }
        return out;
    }
};

}  // namespace detail

// A typed field's L1 region, as a content::L1 whose type is T's.
template <typename T>
struct ManifestSerializer<L1At<T>> : detail::TypedContentSerializer<L1At<T>, content::L1, T> {};

// A typed field's stream register, as a content::StreamReg whose type is T's.
template <typename T>
struct ManifestSerializer<StreamReg<T>> : detail::TypedContentSerializer<StreamReg<T>, content::StreamReg, T> {};

// A ring buffer, as its content::L1. Reading fails unless its type names a packet header type: the reader picks the
// slots' type from it.
template <>
struct ManifestSerializer<RingBuffer> {
    static ManifestJson to_json(const RingBuffer& ring_buffer) {
        return to_manifest_json(static_cast<const content::L1&>(ring_buffer));
    }

    static RingBuffer from_json(const visualizer::JsonValueReader& value) {
        RingBuffer out{from_manifest_json<content::L1>(value)};
        const auto on_header = []<typename Header>(std::type_identity<Header>) {};
        if (!detail::visit_type_named(out.type, on_header, PacketHeaderTypes{})) {
            value.fail("has type \"{}\", which isn't a packet header type", out.type);
        }
        return out;
    }
};

// "0x" and 16 hex digits, such as "0x0000000012345678" (make_asic_id_text).
template <>
struct ManifestSerializer<HexU64> {
    static ManifestJson to_json(const HexU64& number) { return make_asic_id_text(number.value); }

    static HexU64 from_json(const visualizer::JsonValueReader& value) {
        const std::string text = value.read<std::string>();
        const std::optional<uint64_t> number = parse_asic_id_text(text);
        if (!number.has_value()) {
            value.fail("is \"{}\", not 0x and 16 hex digits", text);
        }
        return HexU64{*number};
    }
};

// A router as its path, "M0/C7/E0" (fabric_manifest_paths.hpp).
template <>
struct ManifestSerializer<RouterRef> {
    static ManifestJson to_json(const RouterRef& router) { return router_path(router); }

    static RouterRef from_json(const visualizer::JsonValueReader& value) {
        const std::string path = value.read<std::string>();
        try {
            return parse_router_path(path);
        } catch (const std::exception&) {
            value.fail("is \"{}\", which is not a router path, such as M0/C7/E0", path);
        }
    }
};

// A sender channel as its path, "M0/C7/N0/channels/senders/vc0/ch1" (fabric_manifest_paths.hpp).
template <>
struct ManifestSerializer<SenderChannelRef> {
    static ManifestJson to_json(const SenderChannelRef& channel) { return sender_channel_path(channel); }

    static SenderChannelRef from_json(const visualizer::JsonValueReader& value) {
        const std::string path = value.read<std::string>();
        try {
            return parse_sender_channel_path(path);
        } catch (const std::exception&) {
            value.fail(
                "is \"{}\", which is not a sender channel path, such as M0/C7/E0/channels/senders/vc0/ch1", path);
        }
    }
};

// The build a manifest was written by. Its members are views of this build's own strings, so it can't be read like
// other structs, and only this build may read the manifest at all: the types it names are this build's.
template <>
struct ManifestSerializer<visualizer::BuildIdentity> {
    static ManifestJson to_json(const visualizer::BuildIdentity& build) { return detail::write_struct_members(build); }

    // This build's identity, failing on any member that isn't this build's.
    static visualizer::BuildIdentity from_json(const visualizer::JsonValueReader& value) {
        const visualizer::BuildIdentity build = visualizer::get_build_identity();
        value.read_object([&build](visualizer::JsonObjectReader& object) {
            reflect::for_each(
                [&](auto index) {
                    const auto& expected = reflect::get<index>(build);
                    using Member = std::remove_cvref_t<decltype(expected)>;
                    const visualizer::JsonValueReader member = object.take(reflect::member_name<index>(build));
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

}  // namespace tt::tt_fabric::manifest
