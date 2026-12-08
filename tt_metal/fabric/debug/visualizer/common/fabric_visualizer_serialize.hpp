// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/concepts.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"

// The walker that writes the visualizer's own types as JSON, and reads them back.
//
// It has no code per struct. It reads each struct's members through reflection and writes them by an ordered list of
// rules (see write_json), so a member added to a type is written without an edit here, as long as its type is one a
// rule covers. A type no rule covers fails the build rather than being written wrongly.
//
// Most rules write exactly what the C++ type is, e.g. a std::vector is a JSON array, a struct is an object of its
// members. The first rule is the exception to this, where any type with its own Serializer allows for a more
// expressive interpretation of that type.
//
// The rules, in order:
//   1. A type with a Serializer: that serializer.
//   2. An integer, bool, std::string or std::string_view: as it is.
//   3. An enum: lower_enum_name.
//   4. std::optional<T>: the value, or null.
//   5. std::vector<T>, std::array<T, N>: an array. A std::vector<bool>'s elements are bools.
//   6. A variant: the alternative it holds, by the first of these that fits it:
//      a. an alternative with a Serializer: that serializer (rule 1);
//      b. an enum: the enumerator's name;
//      c. an empty struct: its kind_name;
//      d. another struct: {"kind": kind_name, ...members}.
//      Note: an alternative that 6a writes can't be read since nothing in its JSON says which alternative it is. Hold
//      the type in a struct alternative instead, which 6d writes with its kind. For example, the manifest's sender
//      channel producer is variant<Worker, TensixMux, SiblingRouter>, not variant<Worker, TensixMux, RouterRef>:
//      RouterRef as the alternative:       "producer": "M0/C7/E0"     (a name, or a path? the reader can't tell)
//      SiblingRouter{RouterRef router;}: "producer": {"kind": "sibling_router", "router": "M0/C7/E0"} (sibling_router)
//   7. Any other struct: an object of its members by name, in declaration order. A member the list the struct is an
//      element of writes (is_written_by_list_v) is left out, and such a struct is written only as that list's element.
//      The manifest's Key is one: a KeyedList writes it as the element's key.
//   8. Anything else doesn't compile.
//
// read_json<T> reads back what write_json<T> writes, by the same rules, through the strict JSON reader
// (fabric_visualizer_json_reader.hpp): every member's key must be there, a key no member reads fails, and each failure
// names the value by its JSON pointer. A Serializer that's read too has a from_json beside its to_json.
//
// docs/SERIALIZE.md has the rules. The manifest's own serializers are in manifest/fabric_manifest_serialize.hpp.
namespace tt::tt_fabric::visualizer {

// The JSON the serializer writes: an object keeps its keys in the order they were written.
using SerializedJson = nlohmann::ordered_json;

// Writes a T the generic rules don't. A specialization has `static SerializedJson to_json(const T&)`, and a
// `static T from_json(const JsonValueReader&)` when it's read too. The manifest's wrapper types and the types it writes
// as a path or a hex string have one.
template <typename T>
struct Serializer;

template <typename T>
SerializedJson write_json(const T& value);

// ============ Writing ============

// Whether a member of type T is left out of its struct's object because the list the struct is an element of writes
// it, as a KeyedList writes each element's Key as the element's key. False unless a list's serializer sets it for the
// type, as the manifest's does for its Key
// (manifest/fabric_manifest_serialize.hpp).
template <typename T>
inline constexpr bool is_written_by_list_v = false;

namespace detail {

// Ensures that a type with a Serializer has a static to_json(const T&) member function that returns a
// SerializedJson.
template <typename T>
concept has_serializer = requires(const T& value) {
    { Serializer<T>::to_json(value) } -> std::same_as<SerializedJson>;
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

// Whether rule 7 writes a member of type Member in its struct's object.
template <typename Member>
struct IsWrittenInItsStruct : std::bool_constant<!is_written_by_list_v<Member>> {};

// How many of T's members the list T is an element of writes.
template <typename T>
consteval std::size_t count_members_written_by_list() {
    return []<std::size_t... Index>(std::index_sequence<Index...>) {
        return (std::size_t{0} + ... + (is_written_by_list_v<member_type_t<Index, T>> ? 1 : 0));
    }(std::make_index_sequence<reflect::size<T>()>{});
}

// A struct with a member the list it's an element of writes, which only that list writes and reads.
template <typename T>
concept has_member_written_by_list = ttsl::concepts::Reflectable<T> && count_members_written_by_list<T>() > 0;

}  // namespace detail

// A value rules 1 to 3 write whole: it has no members or elements of its own to walk.
template <typename T>
concept is_written_whole =
    detail::has_serializer<T> || detail::is_text<T> || detail::is_integer<T> || std::is_enum_v<T>;

// Rule 7 (any other struct): an object of the struct's members by name, in declaration order, leaving out a member
// the list the struct is an element of writes.
template <typename T>
SerializedJson write_struct_members(const T& value) {
    return make_struct_members_json<detail::IsWrittenInItsStruct>(
        value, [](const auto& member) { return write_json(member); });
}

namespace detail {

// Rule 6 (a variant): writes the alternative the variant holds, by the first of 6a to 6d that fits it.
template <typename Variant>
SerializedJson write_variant(const Variant& value) {
    return std::visit(
        [](const auto& alternative) -> SerializedJson {
            using Alternative = std::remove_cvref_t<decltype(alternative)>;
            if constexpr (has_serializer<Alternative>) {
                // 6a (an alternative with a Serializer): that serializer.
                return write_json(alternative);
            } else if constexpr (std::is_enum_v<Alternative>) {
                // 6b (an enum): the enumerator's name.
                return lower_enum_name(alternative);
            } else if constexpr (std::is_empty_v<Alternative>) {
                // 6c (an empty struct): its kind_name.
                return kind_name<Alternative>();
            } else {
                // 6d (another struct): {"kind": kind_name, ...members}.
                static_assert(
                    !has_member_written_by_list<Alternative>,
                    "A variant alternative can't have a member a list writes, such as a Key: only the list writes it");
                static_assert(
                    !has_member_named<Alternative>("kind"),
                    "A variant alternative written as {\"kind\": ..., ...members} can't have a member named kind: "
                    "rename the member");
                SerializedJson out;
                out["kind"] = kind_name<Alternative>();
                out.update(write_struct_members(alternative));
                return out;
            }
        },
        value);
}

}  // namespace detail

// Writes `value` as JSON, by the rules above.
template <typename T>
SerializedJson write_json(const T& value) {
    using Value = std::remove_cvref_t<T>;
    if constexpr (detail::has_serializer<Value>) {
        return Serializer<Value>::to_json(value);
    } else if constexpr (detail::is_text<Value>) {
        return SerializedJson(std::string(value));
    } else if constexpr (detail::is_integer<Value>) {
        return SerializedJson(value);
    } else if constexpr (std::is_enum_v<Value>) {
        return lower_enum_name(value);
    } else if constexpr (ttsl::is_specialization_v<Value, std::optional>) {
        return value.has_value() ? write_json(*value) : SerializedJson(nullptr);
    } else if constexpr (ttsl::is_specialization_v<Value, std::vector> || is_std_array_v<Value>) {
        return make_range_elements_json(value, [](const auto& element) {
            // A std::vector<bool>'s element is a proxy for its bit, which no rule covers: write the bool it holds.
            if constexpr (std::is_same_v<typename Value::value_type, bool>) {
                return write_json(static_cast<bool>(element));
            } else {
                return write_json(element);
            }
        });
    } else if constexpr (ttsl::is_specialization_v<Value, std::variant>) {
        return detail::write_variant(value);
    } else if constexpr (ttsl::concepts::Reflectable<Value>) {
        static_assert(
            !detail::has_member_written_by_list<Value>,
            "A struct with a member a list writes, such as a Key, is written only as an element of that list: hold it "
            "in the list, such as a KeyedList");
        return write_struct_members(value);
    } else {
        static_assert(
            ttsl::concepts::always_false_v<Value>,
            "The serializer can't write this type (it is in the instantiation context below): give it a Serializer, "
            "or change the member to a type the serializer knows");
        return nullptr;
    }
}

// ============ Reading ============

template <typename T>
T read_json(const JsonValueReader& value);

// Takes T's members out of `object`, which may hold other keys. T is a struct, read by rule 7, or a variant of
// structs, read by rule 6d. A member the list the struct is an element of writes, such as a Key, is left as it is: the
// list reads it.
template <typename T>
T take_struct_members(JsonObjectReader& object);

namespace detail {

// Ensures that a Serializer that's read has a static from_json(const JsonValueReader&) returning T.
template <typename T>
concept has_reader = requires(const JsonValueReader& value) {
    { Serializer<T>::from_json(value) } -> std::same_as<T>;
};

// Rule 3: the enum value a lower_enum_name spelling names.
template <typename E>
E read_enum(const JsonValueReader& value) {
    const std::string name = value.read<std::string>();
    const std::optional<E> parsed = parse_lower_enum_name<E>(name);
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
std::variant<Alternatives...> read_named_alternative(const JsonValueReader& value) {
    using Variant = std::variant<Alternatives...>;
    const std::string name = value.read<std::string>();
    std::optional<Variant> found;
    size_t num_found = 0;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (std::is_enum_v<Alternative>) {
            if (const auto enumerator = parse_lower_enum_name<Alternative>(name)) {
                found.emplace(std::in_place_type<Alternative>, *enumerator);
                ++num_found;
            }
        } else if constexpr (std::is_empty_v<Alternative>) {
            if (name == kind_name<Alternative>()) {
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
    JsonObjectReader& object, std::type_identity<std::variant<Alternatives...>> /*variant*/) {
    using Variant = std::variant<Alternatives...>;
    const JsonValueReader kind = object.take("kind");
    const std::string kind_text = kind.read<std::string>();
    std::optional<Variant> found;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (!is_named_alternative<Alternative>) {
            if (!found.has_value() && kind_text == kind_name<Alternative>()) {
                found.emplace(std::in_place_type<Alternative>, take_struct_members<Alternative>(object));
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
    const JsonValueReader& value, std::type_identity<std::variant<Alternatives...>> variant) {
    static_assert(
        !(has_serializer<Alternatives> || ...),
        "A variant alternative with a Serializer (rule 6a) can't be read: its JSON doesn't say which "
        "alternative it is. Hold it in a struct alternative, which is written with its kind (6d)");
    constexpr bool has_named = (is_named_alternative<Alternatives> || ...);
    constexpr bool has_struct = (!is_named_alternative<Alternatives> || ...);
    if constexpr (has_named && has_struct) {
        if (value.is_string()) {
            return read_named_alternative<Alternatives...>(value);
        }
        return value.read_object([&](JsonObjectReader& object) { return take_struct_alternative(object, variant); });
    } else if constexpr (has_named) {
        return read_named_alternative<Alternatives...>(value);
    } else {
        return value.read_object([&](JsonObjectReader& object) { return take_struct_alternative(object, variant); });
    }
}

}  // namespace detail

template <typename T>
T take_struct_members(JsonObjectReader& object) {
    if constexpr (ttsl::is_specialization_v<T, std::variant>) {
        return detail::take_struct_alternative(object, std::type_identity<T>{});
    } else {
        static_assert(ttsl::concepts::Reflectable<T>, "take_struct_members takes a struct's or a variant's members");
        T out{};
        reflect::for_each(
            [&](auto index) {
                using Member = member_type_t<index, T>;
                if constexpr (!is_written_by_list_v<Member>) {
                    reflect::get<index>(out) = read_json<Member>(object.take(reflect::member_name<index>(out)));
                }
            },
            out);
        return out;
    }
}

// Reads `value` as write_json writes a T, rule by rule.
template <typename T>
T read_json(const JsonValueReader& value) {
    if constexpr (detail::has_reader<T>) {
        return Serializer<T>::from_json(value);
    } else if constexpr (detail::has_serializer<T>) {
        // Serializer with no reader fails to read.
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "This type's Serializer has no from_json, so it can't be read back: give it one");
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
        return value.is_null() ? T{} : T(read_json<typename T::value_type>(value));
    } else if constexpr (ttsl::is_specialization_v<T, std::vector>) {
        T out;
        value.read_array(
            [&out](const JsonValueReader& element) { out.push_back(read_json<typename T::value_type>(element)); });
        return out;
    } else if constexpr (is_std_array_v<T>) {
        T out{};
        size_t count = 0;
        value.read_array([&](const JsonValueReader& element) {
            if (count == out.size()) {
                element.fail("is past the {} elements the array holds", out.size());
            }
            out[count++] = read_json<typename T::value_type>(element);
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
        return value.read_object([](JsonObjectReader& object) { return take_struct_members<T>(object); });
    } else {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "The reader can't read this type (it is in the instantiation context below): give it a Serializer with "
            "a from_json, or change the member to a type the reader knows");
        return T{};
    }
}

}  // namespace tt::tt_fabric::visualizer
