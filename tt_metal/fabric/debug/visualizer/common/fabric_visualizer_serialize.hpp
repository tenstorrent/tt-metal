// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/assert.hpp>
#include <tt_stl/concepts.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_json_reader.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"

// The walker that writes the visualizer's own types as JSON, reads them back, and describes what it writes.
//
// It has no code per struct. It reads each struct's members through reflection and handles them by an ordered list of
// rules, so a member added to a type is written, read and described without an edit here, as long as its type is one a
// rule covers. A type no rule covers fails the build rather than being written wrongly.
//
// Most rules write exactly what the C++ type is, e.g. a std::vector is a JSON array, a struct is an object of its
// members. The first rule is the exception to this, where any type with its own Serializer allows for a more
// expressive interpretation of that type.
//
// The rules, in order:
//   1. A type with a Serializer: that serializer. Most convert the type to a wire type, which the rules write, read and
//      describe; a few write it themselves.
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
//   7. NamedMembers<T>: an object keyed by name, {"<name>": T, ...}. A wire type, for a type written keyed by name.
//   8. Any other struct: an object of its members by name, in declaration order. A member the list the struct is an
//      element of writes (is_written_by_list_v) is left out, and such a struct is written only as that list's element.
//      The manifest's Key is one: a KeyedList writes it as the element's key.
//   9. Anything else doesn't compile.
//
// Each rule is one detail::Rule specialization, which writes, reads and describes, and find_serialize_rule picks a
// type's rule once for all three. So write_json, read_json and describe can't pick different rules for a type, and a
// rule can't be added for one of them alone:
//   - write_json(value) writes by the rule;
//   - read_json<T>(value) reads back what write_json writes, through the strict JSON reader
//     (fabric_visualizer_json_reader.hpp): every member's key must be there, a key no member reads fails, and each
//     failure names the value by its JSON pointer;
//   - describe<T>(definitions) gives the shape write_json writes for any T, as a TypeDescription
//     (fabric_visualizer_describe.hpp).
// A Serializer converts its type to a wire type, or else has a to_json, a from_json when the type is read, and a
// describe when it's described.
//
// docs/SERIALIZE.md and docs/DESCRIBE.md have the rules. The manifest's own serializers are in
// manifest/fabric_manifest_serialize.hpp.
namespace tt::tt_fabric::visualizer {

// The JSON the serializer writes: an object keeps its keys in the order they were written.
using SerializedJson = nlohmann::ordered_json;

// Writes a T the generic rules don't. A specialization has one of two forms.
//
// A wire type, which the rules write, read and describe in T's place, so nothing is described by hand:
//   using Wire = ...;
//   static Wire to_wire(const T&);
//   static T from_wire(const Wire&, const JsonValueReader& value);  // when it's read
// from_wire fails through `value`, the Wire's JSON, so a failure names where it is: value.fail(...), or
// value.find_member(key).fail(...) for one of a NamedMembers' entries.
//
// Or its own writing, for a type no wire type fits:
//   static SerializedJson to_json(const T&);
//   static T from_json(const JsonValueReader&);                     // when it's read
//   static TypeDescription describe(TypeDefinitions&);              // when it's described
// describe says what to_json writes, describing any type it writes inside with describe<U>(definitions).
//
// The manifest's wrapper types, and the types it writes as a path or a hex string, have one.
template <typename T>
struct Serializer;

// An object keyed by name, {"<name>": T, ...}, in the order of `members`: the wire type of a type written keyed by
// name, such as the manifest's ByVc (rule 7). Its names are any, or with a KeyEnum, KeyEnum's lower_enum_names, every
// one, in KeyEnum's order. A T with a member the list writes, such as the manifest's Key, is written without that
// member: the name stands for it, and the Serializer's to_wire and from_wire move it between the two.
template <typename T, typename KeyEnum = void>
struct NamedMembers {
    std::vector<std::pair<std::string, T>> members;
};

template <typename T>
SerializedJson write_json(const T& value);

template <typename T>
T read_json(const JsonValueReader& value);

template <typename T>
TypeDescription describe(TypeDefinitions& definitions);

// Takes T's members out of `object`, which may hold other keys. T is a struct, read by rule 8, or a variant of
// structs, read by rule 6d. A member the list the struct is an element of writes, such as a Key, is left as it is: the
// list reads it.
template <typename T>
T take_struct_members(JsonObjectReader& object);

// Whether a member of type T is left out of its struct's object because the list the struct is an element of writes
// it, as a KeyedList writes each element's Key as the element's key. False unless a list's serializer sets it for the
// type, as the manifest's does for its Key
// (manifest/fabric_manifest_serialize.hpp).
template <typename T>
inline constexpr bool is_written_by_list_v = false;

namespace detail {

// A Serializer in its wire form: a Wire type and a static to_wire(const T&) returning it.
template <typename T>
concept has_wire = requires(const T& value) {
    typename Serializer<T>::Wire;
    { Serializer<T>::to_wire(value) } -> std::same_as<typename Serializer<T>::Wire>;
};

// A wire form Serializer that's read: a static from_wire(const Wire&, const JsonValueReader&) returning T.
template <typename T>
concept has_wire_reader = requires(const typename Serializer<T>::Wire& wire, const JsonValueReader& value) {
    { Serializer<T>::from_wire(wire, value) } -> std::same_as<T>;
};

// A Serializer that writes its type itself: a static to_json(const T&) returning a SerializedJson.
template <typename T>
concept has_json_writer = requires(const T& value) {
    { Serializer<T>::to_json(value) } -> std::same_as<SerializedJson>;
};

// A type with a Serializer, in either form.
template <typename T>
concept has_serializer = has_wire<T> || has_json_writer<T>;

// Ensures that a Serializer that writes its type itself, and is read, has a static from_json(const JsonValueReader&)
// returning T.
template <typename T>
concept has_reader = requires(const JsonValueReader& value) {
    { Serializer<T>::from_json(value) } -> std::same_as<T>;
};

// Ensures that a Serializer that's described has a static describe(TypeDefinitions&) returning a TypeDescription.
template <typename T>
concept has_description = requires(TypeDefinitions& definitions) {
    { Serializer<T>::describe(definitions) } -> std::same_as<TypeDescription>;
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

// Whether rule 8 writes a member of type Member in its struct's object.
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

// Rule 8 (any other struct): an object of the struct's members by name, in declaration order, leaving out a member
// the list the struct is an element of writes.
template <typename T>
SerializedJson write_struct_members(const T& value) {
    return make_struct_members_json<detail::IsWrittenInItsStruct>(
        value, [](const auto& member) { return write_json(member); });
}

// Rule 8's members of T, described: each member by name, in declaration order, leaving out a member the list T is an
// element of writes.
template <typename T>
std::vector<MemberDescription> describe_struct_members(TypeDefinitions& definitions) {
    std::vector<MemberDescription> members;
    [&]<std::size_t... Index>(std::index_sequence<Index...>) {
        const auto describe_member = [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
            using Member = member_type_t<I, T>;
            if constexpr (detail::IsWrittenInItsStruct<Member>::value) {
                members.push_back(
                    {.name = std::string(reflect::member_name<I, T>()), .type = describe<Member>(definitions)});
            }
        };
        (describe_member(std::integral_constant<std::size_t, Index>{}), ...);
    }(std::make_index_sequence<reflect::size<T>()>{});
    return members;
}

// Rule 8's object of T's members, described as a definition: described the first time a description reaches it, and
// referred to by name after. For a Serializer that writes a struct's members itself (write_struct_members).
template <typename T>
TypeDescription describe_struct_definition(TypeDefinitions& definitions) {
    const std::string name = make_definition_name<T>();
    if (definitions.reserve(name, &detail::type_identity_tag<T>)) {
        definitions.define(name, TypeDescription::make_object(describe_struct_members<T>(definitions)));
    }
    return TypeDescription::make_definition(name);
}

// Rule 3, described: an enum's names, and the numbers lower_enum_name writes for a value no enumerator names.
template <typename E>
TypeDescription describe_enum_names() {
    std::vector<std::string> names;
    for (const E value : enchantum::values<E>) {
        names.push_back(lower_enum_name(value));
    }
    return TypeDescription::make_names(std::move(names), /*include_numbers=*/true);
}

namespace detail {

// ============ The rules ============

// Which rule writes, reads and describes a type.
enum class SerializeRule : uint8_t {
    SERIALIZER,     // 1
    TEXT,           // 2
    INTEGER,        // 2, bool included
    ENUM,           // 3
    OPTIONAL,       // 4
    VECTOR,         // 5
    STD_ARRAY,      // 5
    VARIANT,        // 6
    NAMED_MEMBERS,  // 7
    STRUCT,         // 8
    NONE,           // 9
};

template <typename T>
inline constexpr bool is_named_members_v = false;
template <typename T, typename KeyEnum>
inline constexpr bool is_named_members_v<NamedMembers<T, KeyEnum>> = true;

// T's rule: the first that fits it, in the rules' order. The one place a rule is picked.
template <typename T>
consteval SerializeRule find_serialize_rule() {
    if constexpr (has_serializer<T>) {
        return SerializeRule::SERIALIZER;
    } else if constexpr (is_text<T>) {
        return SerializeRule::TEXT;
    } else if constexpr (is_integer<T>) {
        return SerializeRule::INTEGER;
    } else if constexpr (std::is_enum_v<T>) {
        return SerializeRule::ENUM;
    } else if constexpr (ttsl::is_specialization_v<T, std::optional>) {
        return SerializeRule::OPTIONAL;
    } else if constexpr (ttsl::is_specialization_v<T, std::vector>) {
        return SerializeRule::VECTOR;
    } else if constexpr (is_std_array_v<T>) {
        return SerializeRule::STD_ARRAY;
    } else if constexpr (ttsl::is_specialization_v<T, std::variant>) {
        return SerializeRule::VARIANT;
    } else if constexpr (is_named_members_v<T>) {
        return SerializeRule::NAMED_MEMBERS;
    } else if constexpr (ttsl::concepts::Reflectable<T>) {
        return SerializeRule::STRUCT;
    } else {
        return SerializeRule::NONE;
    }
}

// How rule Rule writes, reads and describes a T: one specialization per rule, each with
//   static SerializedJson write(const T&);
//   static T read(const JsonValueReader&);
//   static TypeDescription describe(TypeDefinitions&);
template <typename T, SerializeRule = find_serialize_rule<T>()>
struct Rule;

// Rule 1: the type's Serializer: its wire type, by that type's rule, or its own writing.
template <typename T>
struct Rule<T, SerializeRule::SERIALIZER> {
    static SerializedJson write(const T& value) {
        if constexpr (has_wire<T>) {
            return write_json(Serializer<T>::to_wire(value));
        } else {
            return Serializer<T>::to_json(value);
        }
    }

    static T read(const JsonValueReader& value) {
        if constexpr (has_wire<T>) {
            static_assert(
                has_wire_reader<T>, "This type's Serializer has no from_wire, so it can't be read back: give it one");
            return Serializer<T>::from_wire(read_json<typename Serializer<T>::Wire>(value), value);
        } else {
            static_assert(
                has_reader<T>, "This type's Serializer has no from_json, so it can't be read back: give it one");
            return Serializer<T>::from_json(value);
        }
    }

    static TypeDescription describe(TypeDefinitions& definitions) {
        if constexpr (has_wire<T>) {
            return visualizer::describe<typename Serializer<T>::Wire>(definitions);
        } else {
            static_assert(
                has_description<T>,
                "This type's Serializer has no describe(TypeDefinitions&) (it is in the instantiation context below): "
                "give it a wire type, or a describe that says what its to_json writes");
            return Serializer<T>::describe(definitions);
        }
    }
};

// Rule 2: text, as it is.
template <typename T>
struct Rule<T, SerializeRule::TEXT> {
    static SerializedJson write(const T& value) { return SerializedJson(std::string(value)); }

    static T read(const JsonValueReader& value) {
        static_assert(
            !std::is_same_v<T, std::string_view>,
            "A std::string_view member can't be read back, since nothing owns its text: hold a std::string");
        return value.read<T>();
    }

    static TypeDescription describe(TypeDefinitions& /*definitions*/) { return TypeDescription::make_string(); }
};

// Rule 2: an integer or a bool, as it is.
template <typename T>
struct Rule<T, SerializeRule::INTEGER> {
    static SerializedJson write(const T& value) { return SerializedJson(value); }

    static T read(const JsonValueReader& value) { return value.read<T>(); }

    static TypeDescription describe(TypeDefinitions& /*definitions*/) {
        return std::is_same_v<T, bool> ? TypeDescription::make_boolean() : TypeDescription::make_integer();
    }
};

// Rule 3: an enum, as lower_enum_name.
template <typename T>
struct Rule<T, SerializeRule::ENUM> {
    static_assert(
        enchantum::count<T> > 0,
        "Enchantum finds no enumerator of this enum, so it would be written only as numbers: give it a Serializer that "
        "names its values");

    static SerializedJson write(const T& value) { return lower_enum_name(value); }

    static T read(const JsonValueReader& value) {
        const std::string name = value.read<std::string>();
        const std::optional<T> parsed = parse_lower_enum_name<T>(name);
        if (!parsed.has_value()) {
            value.fail("is \"{}\", which names no {}", name, enchantum::type_name<T>);
        }
        return *parsed;
    }

    static TypeDescription describe(TypeDefinitions& /*definitions*/) { return describe_enum_names<T>(); }
};

// Rule 4: std::optional, as its value or null.
template <typename T>
struct Rule<T, SerializeRule::OPTIONAL> {
    using Value = typename T::value_type;

    static SerializedJson write(const T& value) {
        return value.has_value() ? write_json(*value) : SerializedJson(nullptr);
    }

    static T read(const JsonValueReader& value) { return value.is_null() ? T{} : T(read_json<Value>(value)); }

    static TypeDescription describe(TypeDefinitions& definitions) {
        return TypeDescription::make_nullable(visualizer::describe<Value>(definitions));
    }
};

// Rule 5's writing: an array of the elements. A std::vector<bool>'s element is a proxy for its bit, which no rule
// covers: it's written as the bool it holds.
template <typename T>
SerializedJson write_elements(const T& value) {
    return make_range_elements_json(value, [](const auto& element) {
        if constexpr (std::is_same_v<typename T::value_type, bool>) {
            return write_json(static_cast<bool>(element));
        } else {
            return write_json(element);
        }
    });
}

// Rule 5: std::vector, as an array.
template <typename T>
struct Rule<T, SerializeRule::VECTOR> {
    using Element = typename T::value_type;

    static SerializedJson write(const T& value) { return write_elements(value); }

    static T read(const JsonValueReader& value) {
        T out;
        value.read_array([&out](const JsonValueReader& element) { out.push_back(read_json<Element>(element)); });
        return out;
    }

    static TypeDescription describe(TypeDefinitions& definitions) {
        return TypeDescription::make_array(visualizer::describe<Element>(definitions));
    }
};

// Rule 5: std::array, as an array of exactly its elements.
template <typename T>
struct Rule<T, SerializeRule::STD_ARRAY> {
    using Element = typename T::value_type;

    static SerializedJson write(const T& value) { return write_elements(value); }

    static T read(const JsonValueReader& value) {
        T out{};
        size_t count = 0;
        value.read_array([&](const JsonValueReader& element) {
            if (count == out.size()) {
                element.fail("is past the {} elements the array holds", out.size());
            }
            out[count++] = read_json<Element>(element);
        });
        if (count != out.size()) {
            value.fail("holds {} elements, not {}", count, out.size());
        }
        return out;
    }

    static TypeDescription describe(TypeDefinitions& definitions) {
        return TypeDescription::make_array(visualizer::describe<Element>(definitions), std::tuple_size_v<T>);
    }
};

// ============ Rule 6: a variant's alternatives ============

// Which of 6a to 6d writes, reads and describes a variant alternative.
enum class AlternativeRule : uint8_t {
    SERIALIZER,  // 6a
    ENUM,        // 6b
    EMPTY,       // 6c
    STRUCT,      // 6d
};

// An alternative's rule: the first of 6a to 6d that fits it. The one place an alternative's rule is picked.
template <typename Alternative>
consteval AlternativeRule find_alternative_rule() {
    if constexpr (has_serializer<Alternative>) {
        return AlternativeRule::SERIALIZER;
    } else if constexpr (std::is_enum_v<Alternative>) {
        return AlternativeRule::ENUM;
    } else if constexpr (std::is_empty_v<Alternative>) {
        return AlternativeRule::EMPTY;
    } else {
        return AlternativeRule::STRUCT;
    }
}

// How an alternative is written, read and described: one specialization per rule, each with
//   static SerializedJson write(const Alternative&);
//   static TypeDescription describe(TypeDefinitions&);
// and to read, either (6b, 6c, written as a name)
//   static std::optional<Alternative> parse_name(std::string_view);
// or (6d, written as an object with its kind)
//   static Alternative take_members(JsonObjectReader&);
// 6a has neither: its JSON doesn't say which alternative it is, so a variant with one fails to read.
template <typename Alternative, AlternativeRule = find_alternative_rule<Alternative>()>
struct AlternativeWriter;

// 6a: an alternative with a Serializer, by that serializer.
template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::SERIALIZER> {
    static constexpr bool is_named = false;
    static SerializedJson write(const Alternative& value) { return write_json(value); }
    static TypeDescription describe(TypeDefinitions& definitions) {
        return visualizer::describe<Alternative>(definitions);
    }
};

// 6b: an enum, as the enumerator's name.
template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::ENUM> {
    static constexpr bool is_named = true;
    static SerializedJson write(const Alternative& value) { return lower_enum_name(value); }
    static TypeDescription describe(TypeDefinitions& /*definitions*/) { return describe_enum_names<Alternative>(); }
    static std::optional<Alternative> parse_name(std::string_view name) {
        return parse_lower_enum_name<Alternative>(name);
    }
};

// 6c: an empty struct, as its kind_name.
template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::EMPTY> {
    static constexpr bool is_named = true;
    static SerializedJson write(const Alternative& /*value*/) { return kind_name<Alternative>(); }
    static TypeDescription describe(TypeDefinitions& /*definitions*/) {
        return TypeDescription::make_names({kind_name<Alternative>()});
    }
    static std::optional<Alternative> parse_name(std::string_view name) {
        return name == kind_name<Alternative>() ? std::optional<Alternative>(Alternative{}) : std::nullopt;
    }
};

// 6d: another struct, as {"kind": kind_name, ...members}. Described in place rather than as a definition, since the
// same struct written outside a variant has no kind.
template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::STRUCT> {
    static_assert(
        !has_member_written_by_list<Alternative>,
        "A variant alternative can't have a member a list writes, such as a Key: only the list writes it");
    static_assert(
        !has_member_named<Alternative>("kind"),
        "A variant alternative written as {\"kind\": ..., ...members} can't have a member named kind: rename the "
        "member");

    static constexpr bool is_named = false;

    static SerializedJson write(const Alternative& value) {
        SerializedJson out;
        out["kind"] = kind_name<Alternative>();
        out.update(write_struct_members(value));
        return out;
    }

    static TypeDescription describe(TypeDefinitions& definitions) {
        std::vector<MemberDescription> members;
        members.push_back({.name = "kind", .type = TypeDescription::make_names({kind_name<Alternative>()})});
        for (MemberDescription& member : describe_struct_members<Alternative>(definitions)) {
            members.push_back(std::move(member));
        }
        return TypeDescription::make_object(std::move(members));
    }

    static Alternative take_members(JsonObjectReader& object) { return take_struct_members<Alternative>(object); }
};

// The alternatives' type names, for a failure: "StreamRole or ScratchRole".
template <typename... Alternatives>
std::string name_alternatives() {
    std::string names;
    ((names += (names.empty() ? "" : " or ") + std::string(enchantum::type_name<Alternatives>)), ...);
    return names;
}

// 6b and 6c: the one enum or empty struct alternative the name names.
template <typename... Alternatives>
std::variant<Alternatives...> read_named_alternative(const JsonValueReader& value) {
    using Variant = std::variant<Alternatives...>;
    const std::string name = value.read<std::string>();
    std::optional<Variant> found;
    size_t num_found = 0;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (AlternativeWriter<Alternative>::is_named) {
            if (auto parsed = AlternativeWriter<Alternative>::parse_name(name)) {
                found.emplace(std::in_place_type<Alternative>, std::move(*parsed));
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
        if constexpr (find_alternative_rule<Alternative>() == AlternativeRule::STRUCT) {
            if (!found.has_value() && kind_text == kind_name<Alternative>()) {
                found.emplace(std::in_place_type<Alternative>, AlternativeWriter<Alternative>::take_members(object));
            }
        }
    };
    (try_alternative(std::type_identity<Alternatives>{}), ...);
    if (!found.has_value()) {
        kind.fail("is \"{}\", which names no {}", kind_text, name_alternatives<Alternatives...>());
    }
    return std::move(*found);
}

// Rule 6: the alternative the variant holds, by its alternative's rule.
template <typename... Alternatives>
struct Rule<std::variant<Alternatives...>, SerializeRule::VARIANT> {
    using Variant = std::variant<Alternatives...>;

    static SerializedJson write(const Variant& value) {
        return std::visit(
            []<typename Alternative>(const Alternative& alternative) {
                return AlternativeWriter<Alternative>::write(alternative);
            },
            value);
    }

    // A name for an enum or empty struct alternative, an object for any other.
    static Variant read(const JsonValueReader& value) {
        static_assert(
            ((find_alternative_rule<Alternatives>() != AlternativeRule::SERIALIZER) && ...),
            "A variant alternative with a Serializer (rule 6a) can't be read: its JSON doesn't say which "
            "alternative it is. Hold it in a struct alternative, which is written with its kind (6d)");
        constexpr bool has_named = (AlternativeWriter<Alternatives>::is_named || ...);
        constexpr bool has_struct = (!AlternativeWriter<Alternatives>::is_named || ...);
        const auto read_struct = [&] {
            return value.read_object([](JsonObjectReader& object) {
                return take_struct_alternative(object, std::type_identity<Variant>{});
            });
        };
        if constexpr (has_named && has_struct) {
            if (value.is_string()) {
                return read_named_alternative<Alternatives...>(value);
            }
            return read_struct();
        } else if constexpr (has_named) {
            return read_named_alternative<Alternatives...>(value);
        } else {
            return read_struct();
        }
    }

    static TypeDescription describe(TypeDefinitions& definitions) {
        return TypeDescription::make_one_of({AlternativeWriter<Alternatives>::describe(definitions)...});
    }
};

// ============ Rule 7: NamedMembers ============

// A NamedMembers' value: by its rule, or, for a struct with a member the list writes, as rule 8's object of the rest.
template <typename T>
struct NamedValue {
    // Checked only for a struct rule 8 would write: a type with a Serializer may be one reflect can't read.
    static consteval bool has_member_written_by_list() {
        if constexpr (find_serialize_rule<T>() == SerializeRule::STRUCT) {
            return detail::has_member_written_by_list<T>;
        } else {
            return false;
        }
    }

    static SerializedJson write(const T& value) {
        if constexpr (has_member_written_by_list()) {
            return write_struct_members(value);
        } else {
            return write_json(value);
        }
    }

    static T read(const JsonValueReader& value) {
        if constexpr (has_member_written_by_list()) {
            return value.read_object([](JsonObjectReader& object) { return take_struct_members<T>(object); });
        } else {
            return read_json<T>(value);
        }
    }

    static TypeDescription describe(TypeDefinitions& definitions) {
        if constexpr (has_member_written_by_list()) {
            return describe_struct_definition<T>(definitions);
        } else {
            return visualizer::describe<T>(definitions);
        }
    }
};

template <typename T, typename KeyEnum>
struct Rule<NamedMembers<T, KeyEnum>, SerializeRule::NAMED_MEMBERS> {
    using Named = NamedMembers<T, KeyEnum>;
    static constexpr bool has_key_enum = !std::is_void_v<KeyEnum>;

    static SerializedJson write(const Named& value) {
        if constexpr (has_key_enum) {
            bool has_each_name = value.members.size() == enchantum::count<KeyEnum>;
            for (size_t index = 0; has_each_name && index < value.members.size(); ++index) {
                has_each_name = value.members[index].first == lower_enum_name(enchantum::values<KeyEnum>[index]);
            }
            TT_FATAL(
                has_each_name,
                "Fabric visualizer serializer: a NamedMembers keyed by {} has each of its names once, in its order",
                enchantum::type_name<KeyEnum>);
        }
        SerializedJson out = SerializedJson::object();
        for (const auto& [name, member] : value.members) {
            TT_FATAL(!out.contains(name), "Fabric visualizer serializer: two members are named {}", name);
            out[name] = NamedValue<T>::write(member);
        }
        return out;
    }

    // Every name in the object's order; with a KeyEnum, each of its names, which must all be there.
    static Named read(const JsonValueReader& value) {
        return value.read_object([](JsonObjectReader& object) {
            Named out;
            if constexpr (has_key_enum) {
                for (const KeyEnum key : enchantum::values<KeyEnum>) {
                    std::string name = lower_enum_name(key);
                    T member = NamedValue<T>::read(object.take(name));
                    out.members.emplace_back(std::move(name), std::move(member));
                }
            } else {
                object.take_each([&out](std::string_view name, const JsonValueReader& member) {
                    out.members.emplace_back(std::string(name), NamedValue<T>::read(member));
                });
            }
            return out;
        });
    }

    // An object of each of KeyEnum's names, or one under any names.
    static TypeDescription describe(TypeDefinitions& definitions) {
        TypeDescription member = NamedValue<T>::describe(definitions);
        if constexpr (has_key_enum) {
            std::vector<MemberDescription> members;
            for (const KeyEnum key : enchantum::values<KeyEnum>) {
                members.push_back({.name = lower_enum_name(key), .type = member});
            }
            return TypeDescription::make_object(std::move(members));
        } else {
            return TypeDescription::make_map(std::move(member));
        }
    }
};

// ============ Rule 8: any other struct ============

template <typename T>
struct Rule<T, SerializeRule::STRUCT> {
    static_assert(
        !has_member_written_by_list<T>,
        "A struct with a member a list writes, such as a Key, is written, read and described only as an element of "
        "that list: hold it in the list, such as a KeyedList");

    static SerializedJson write(const T& value) { return write_struct_members(value); }

    static T read(const JsonValueReader& value) {
        return value.read_object([](JsonObjectReader& object) { return take_struct_members<T>(object); });
    }

    // A definition, described the first time a description reaches it and referred to by name after.
    static TypeDescription describe(TypeDefinitions& definitions) { return describe_struct_definition<T>(definitions); }
};

// Rule 9: no rule covers the type.
template <typename T>
struct Rule<T, SerializeRule::NONE> {
    static SerializedJson write(const T& /*value*/) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "The serializer can't write this type (it is in the instantiation context below): give it a Serializer, "
            "or change the member to a type the serializer knows");
        return nullptr;
    }

    static T read(const JsonValueReader& /*value*/) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "The reader can't read this type (it is in the instantiation context below): give it a Serializer with "
            "a from_json, or change the member to a type the reader knows");
        return T{};
    }

    static TypeDescription describe(TypeDefinitions& /*definitions*/) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "describe can't describe this type (it is in the instantiation context below): give it a Serializer, or "
            "change the member to a type the serializer knows");
        return {};
    }
};

}  // namespace detail

// Whether some rule writes T: false only for rule 9. A struct passes on its own type, so one with a member no rule
// writes fails where it's written, not here.
template <typename T>
concept has_serialize_rule = detail::find_serialize_rule<T>() != detail::SerializeRule::NONE;

// Writes `value` as JSON, by its rule.
template <typename T>
SerializedJson write_json(const T& value) {
    return detail::Rule<std::remove_cvref_t<T>>::write(value);
}

// Reads `value` as write_json writes a T, by T's rule.
template <typename T>
T read_json(const JsonValueReader& value) {
    return detail::Rule<T>::read(value);
}

// The shape write_json writes for any T, by T's rule, adding the definitions it refers to to `definitions`.
template <typename T>
TypeDescription describe(TypeDefinitions& definitions) {
    return detail::Rule<std::remove_cvref_t<T>>::describe(definitions);
}

// T's description, with every definition it refers to.
template <typename T>
DescribedType describe_type() {
    DescribedType described;
    described.root = describe<T>(described.definitions);
    return described;
}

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

}  // namespace tt::tt_fabric::visualizer
