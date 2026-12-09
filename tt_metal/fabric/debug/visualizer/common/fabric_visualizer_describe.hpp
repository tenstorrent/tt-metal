// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// How the shape of a JSON value is described: a TypeDescription, with the named TypeDefinitions it refers to.
//
// The serializer (fabric_visualizer_serialize.hpp) describes what it writes for a type, from the type alone, with
// describe<T>(): each of its rules writes, reads and describes, so a type's description is what write_json writes for
// it. This header has the descriptions, and what's done with one:
//   - find_description_mismatches checks JSON against it, so a test can check what write_json wrote against what
//     describe says it writes;
//   - make_json_schema and make_typescript_declarations print it, for readers of the JSON in other languages.
//
// docs/DESCRIBE.md has the rules.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <reflect>

namespace tt::tt_fabric::visualizer {

struct MemberDescription;

// The shape of one JSON value.
struct TypeDescription {
    enum class Kind : uint8_t {
        BOOLEAN,
        INTEGER,
        STRING,
        // A string, one of `names`, or, when `names_include_numbers`, a number written as a string.
        NAMES,
        // An array of `elements[0]`, of exactly `size` elements when it has one.
        ARRAY,
        // An object of exactly `members`, every one required.
        OBJECT,
        // An object under any keys, each value `elements[0]`.
        MAP,
        // null, or `elements[0]`.
        NULLABLE,
        // Any one of `elements`.
        ONE_OF,
        // The definition named `definition`, in the description's TypeDefinitions.
        DEFINITION,
    };

    Kind kind = Kind::OBJECT;
    std::vector<std::string> names;
    bool names_include_numbers = false;
    std::vector<MemberDescription> members;
    std::vector<TypeDescription> elements;
    std::optional<size_t> size;
    std::string definition;

    static TypeDescription make_boolean();
    static TypeDescription make_integer();
    static TypeDescription make_string();
    static TypeDescription make_names(std::vector<std::string> names, bool include_numbers = false);
    static TypeDescription make_array(TypeDescription element, std::optional<size_t> size = std::nullopt);
    static TypeDescription make_object(std::vector<MemberDescription> members);
    static TypeDescription make_map(TypeDescription value);
    static TypeDescription make_nullable(TypeDescription value);
    static TypeDescription make_one_of(std::vector<TypeDescription> alternatives);
    static TypeDescription make_definition(std::string name);
};

// One member of an object: its key, and its value's shape.
struct MemberDescription {
    std::string name;
    TypeDescription type;
};

// Defined here, after MemberDescription, since a TypeDescription holds a vector of them.
inline TypeDescription TypeDescription::make_boolean() { return {.kind = Kind::BOOLEAN}; }
inline TypeDescription TypeDescription::make_integer() { return {.kind = Kind::INTEGER}; }
inline TypeDescription TypeDescription::make_string() { return {.kind = Kind::STRING}; }
inline TypeDescription TypeDescription::make_names(std::vector<std::string> names, bool include_numbers) {
    return {.kind = Kind::NAMES, .names = std::move(names), .names_include_numbers = include_numbers};
}
inline TypeDescription TypeDescription::make_array(TypeDescription element, std::optional<size_t> size) {
    return {.kind = Kind::ARRAY, .elements = {std::move(element)}, .size = size};
}
inline TypeDescription TypeDescription::make_object(std::vector<MemberDescription> members) {
    return {.kind = Kind::OBJECT, .members = std::move(members)};
}
inline TypeDescription TypeDescription::make_map(TypeDescription value) {
    return {.kind = Kind::MAP, .elements = {std::move(value)}};
}
inline TypeDescription TypeDescription::make_nullable(TypeDescription value) {
    return {.kind = Kind::NULLABLE, .elements = {std::move(value)}};
}
inline TypeDescription TypeDescription::make_one_of(std::vector<TypeDescription> alternatives) {
    return {.kind = Kind::ONE_OF, .elements = std::move(alternatives)};
}
inline TypeDescription TypeDescription::make_definition(std::string name) {
    return {.kind = Kind::DEFINITION, .definition = std::move(name)};
}

// The named definitions a description refers to: each struct type it reaches, described once, in the order the walk
// first reached them.
class TypeDefinitions {
public:
    struct Definition {
        std::string name;
        // Which C++ type the definition is, so two types with one name fail rather than share a definition.
        const void* identity = nullptr;
        TypeDescription description;
    };

    // Whether the definition `name` is still to be described: true the first time a type asks for it, after which
    // it's reserved, so a type that holds itself is described once. Fails when another type already has the name.
    bool reserve(std::string_view name, const void* identity);

    // Sets a reserved definition's description.
    void define(std::string_view name, TypeDescription description);

    // The definition `name`. Fails when there's none.
    const TypeDescription& find(std::string_view name) const;

    const std::vector<Definition>& get_definitions() const { return definitions_; }

private:
    std::vector<Definition> definitions_;
};

// A type's description: its own shape, and the definitions it refers to.
struct DescribedType {
    TypeDescription root;
    TypeDefinitions definitions;
};

namespace detail {

// The type arguments of a class template instance, such as <SenderChannelAnalysis> of
// NodeAnalysis<SenderChannelAnalysis>; none for a type that isn't one.
template <typename T>
struct TemplateArguments {
    using type = std::tuple<>;
};
template <template <typename...> typename Template, typename... Arguments>
struct TemplateArguments<Template<Arguments...>> {
    using type = std::tuple<Arguments...>;
};

// `name` as one identifier in upper camel case: "unsigned int" is "UnsignedInt".
std::string make_upper_camel_name(std::string_view name);

// A unique address for each type, to tell types apart at run time.
template <typename T>
inline constexpr char type_identity_tag = 0;

}  // namespace detail

// The name T's definition is under: its type name, and for a class template instance its arguments' names after it,
// such as NodeAnalysisOfSenderChannelAnalysis. reflect's type_name drops the namespace and the template arguments.
template <typename T>
std::string make_definition_name() {
    std::string name = detail::make_upper_camel_name(reflect::type_name<T>());
    using Arguments = typename detail::TemplateArguments<T>::type;
    [&]<typename... Argument>(std::type_identity<std::tuple<Argument...>>) {
        bool first = true;
        ((name += (std::exchange(first, false) ? "Of" : "And") + make_definition_name<Argument>()), ...);
    }(std::type_identity<Arguments>{});
    return name;
}

// Where `json` differs from `description`, each as "<JSON pointer> <what's wrong>", such as
// "/inner/flag is 3, not a boolean"; empty when it matches. Looks definitions up in `definitions`.
std::vector<std::string> find_description_mismatches(
    const nlohmann::ordered_json& json, const TypeDescription& description, const TypeDefinitions& definitions);

// A JSON Schema (draft 2020-12) of `described`: the root's shape, with each definition under $defs.
nlohmann::ordered_json make_json_schema(const DescribedType& described);

// TypeScript declarations of `described`: an interface for each definition, and `root_name` as a type for the root.
std::string make_typescript_declarations(const DescribedType& described, std::string_view root_name);

}  // namespace tt::tt_fabric::visualizer
