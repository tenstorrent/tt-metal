// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_describe.hpp"

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"

namespace tt::tt_fabric::visualizer {

namespace detail {

std::string make_upper_camel_name(std::string_view name) {
    std::string out;
    bool starts_word = true;
    for (const char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) == 0) {
            starts_word = true;
            continue;
        }
        out += starts_word ? static_cast<char>(std::toupper(static_cast<unsigned char>(c))) : c;
        starts_word = false;
    }
    return out;
}

}  // namespace detail

bool TypeDefinitions::reserve(std::string_view name, const void* identity) {
    const auto found = std::ranges::find(definitions_, name, &Definition::name);
    if (found == definitions_.end()) {
        definitions_.push_back({.name = std::string(name), .identity = identity, .description = {}});
        return true;
    }
    TT_FATAL(
        found->identity == identity,
        "Fabric visualizer describe: two types are both named {}: rename one, since each definition is one type",
        name);
    return false;
}

void TypeDefinitions::define(std::string_view name, TypeDescription description) {
    const auto found = std::ranges::find(definitions_, name, &Definition::name);
    TT_FATAL(found != definitions_.end(), "Fabric visualizer describe: {} isn't reserved", name);
    found->description = std::move(description);
}

const TypeDescription& TypeDefinitions::find(std::string_view name) const {
    const auto found = std::ranges::find(definitions_, name, &Definition::name);
    TT_FATAL(found != definitions_.end(), "Fabric visualizer describe: there's no definition {}", name);
    return found->description;
}

namespace {

using Kind = TypeDescription::Kind;

// How a mismatch shows a value: short, so a large object doesn't fill the message.
std::string show_value(const SerializedJson& json) {
    constexpr size_t k_max_length = 40;
    std::string text = json.dump();
    if (text.size() > k_max_length) {
        text = text.substr(0, k_max_length) + "...";
    }
    return text;
}

// Whether `text` is a number as lower_enum_name writes one: digits, after a minus sign for a negative one.
bool is_number_name(std::string_view text) {
    if (text.starts_with('-')) {
        text.remove_prefix(1);
    }
    return !text.empty() &&
           std::ranges::all_of(text, [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
}

// What a description expects, for a mismatch: "a boolean", "one of light, dark_grey".
std::string describe_expected(const TypeDescription& description) {
    switch (description.kind) {
        case Kind::BOOLEAN: return "a boolean";
        case Kind::INTEGER: return "an integer";
        case Kind::STRING: return "a string";
        case Kind::NAMES:
            return fmt::format(
                "one of {}{}",
                fmt::join(description.names, ", "),
                description.names_include_numbers ? ", or a number as a string" : "");
        case Kind::ARRAY:
            return description.size.has_value() ? fmt::format("an array of {} elements", *description.size)
                                                : std::string("an array");
        case Kind::OBJECT: return "an object";
        case Kind::MAP: return "an object";
        case Kind::NULLABLE: return "null or " + describe_expected(description.elements.at(0));
        case Kind::ONE_OF: return fmt::format("one of {} alternatives", description.elements.size());
        case Kind::DEFINITION: return description.definition;
    }
    return "?";
}

void find_mismatches(
    const SerializedJson& json,
    const TypeDescription& description,
    const TypeDefinitions& definitions,
    const std::string& pointer,
    std::vector<std::string>& mismatches) {
    const auto add_mismatch = [&] {
        mismatches.push_back(fmt::format(
            "{} is {}, not {}", pointer.empty() ? "/" : pointer, show_value(json), describe_expected(description)));
    };
    switch (description.kind) {
        case Kind::BOOLEAN:
            if (!json.is_boolean()) {
                add_mismatch();
            }
            return;
        case Kind::INTEGER:
            if (!json.is_number_integer()) {
                add_mismatch();
            }
            return;
        case Kind::STRING:
            if (!json.is_string()) {
                add_mismatch();
            }
            return;
        case Kind::NAMES: {
            if (!json.is_string()) {
                add_mismatch();
                return;
            }
            const auto& text = json.get_ref<const std::string&>();
            const bool is_name = std::ranges::find(description.names, text) != description.names.end();
            if (!is_name && !(description.names_include_numbers && is_number_name(text))) {
                add_mismatch();
            }
            return;
        }
        case Kind::ARRAY:
            if (!json.is_array() || (description.size.has_value() && json.size() != *description.size)) {
                add_mismatch();
                return;
            }
            for (size_t index = 0; index < json.size(); ++index) {
                find_mismatches(
                    json[index],
                    description.elements.at(0),
                    definitions,
                    fmt::format("{}/{}", pointer, index),
                    mismatches);
            }
            return;
        case Kind::OBJECT: {
            if (!json.is_object()) {
                add_mismatch();
                return;
            }
            std::set<std::string_view> member_names;
            for (const MemberDescription& member : description.members) {
                member_names.insert(member.name);
                const std::string member_pointer = pointer + "/" + member.name;
                if (!json.contains(member.name)) {
                    mismatches.push_back(fmt::format("{} is missing", member_pointer));
                    continue;
                }
                find_mismatches(json.at(member.name), member.type, definitions, member_pointer, mismatches);
            }
            for (const auto& item : json.items()) {
                if (!member_names.contains(item.key())) {
                    mismatches.push_back(fmt::format("{}/{} is a key no member has", pointer, item.key()));
                }
            }
            return;
        }
        case Kind::MAP:
            if (!json.is_object()) {
                add_mismatch();
                return;
            }
            for (const auto& item : json.items()) {
                find_mismatches(
                    item.value(), description.elements.at(0), definitions, pointer + "/" + item.key(), mismatches);
            }
            return;
        case Kind::NULLABLE:
            if (!json.is_null()) {
                find_mismatches(json, description.elements.at(0), definitions, pointer, mismatches);
            }
            return;
        case Kind::ONE_OF: {
            const bool matches_one = std::ranges::any_of(description.elements, [&](const TypeDescription& alternative) {
                std::vector<std::string> alternative_mismatches;
                find_mismatches(json, alternative, definitions, pointer, alternative_mismatches);
                return alternative_mismatches.empty();
            });
            if (!matches_one) {
                add_mismatch();
            }
            return;
        }
        case Kind::DEFINITION:
            find_mismatches(json, definitions.find(description.definition), definitions, pointer, mismatches);
            return;
    }
}

SerializedJson make_schema_json(const TypeDescription& description) {
    switch (description.kind) {
        case Kind::BOOLEAN: return {{"type", "boolean"}};
        case Kind::INTEGER: return {{"type", "integer"}};
        case Kind::STRING: return {{"type", "string"}};
        case Kind::NAMES: {
            SerializedJson names = {{"enum", description.names}};
            if (!description.names_include_numbers) {
                return names;
            }
            SerializedJson number = {{"type", "string"}, {"pattern", "^-?[0-9]+$"}};
            return {{"anyOf", SerializedJson::array({std::move(names), std::move(number)})}};
        }
        case Kind::ARRAY: {
            SerializedJson out = {{"type", "array"}, {"items", make_schema_json(description.elements.at(0))}};
            if (description.size.has_value()) {
                out["minItems"] = *description.size;
                out["maxItems"] = *description.size;
            }
            return out;
        }
        case Kind::OBJECT: {
            SerializedJson properties = SerializedJson::object();
            SerializedJson required = SerializedJson::array();
            for (const MemberDescription& member : description.members) {
                properties[member.name] = make_schema_json(member.type);
                required.push_back(member.name);
            }
            return {
                {"type", "object"},
                {"properties", std::move(properties)},
                {"required", std::move(required)},
                {"additionalProperties", false}};
        }
        case Kind::MAP:
            return {{"type", "object"}, {"additionalProperties", make_schema_json(description.elements.at(0))}};
        case Kind::NULLABLE:
            return {
                {"anyOf", SerializedJson::array({make_schema_json(description.elements.at(0)), {{"type", "null"}}})}};
        case Kind::ONE_OF: {
            // anyOf, not oneOf: two enum alternatives can share a name, and then both match.
            SerializedJson alternatives = SerializedJson::array();
            for (const TypeDescription& alternative : description.elements) {
                alternatives.push_back(make_schema_json(alternative));
            }
            return {{"anyOf", std::move(alternatives)}};
        }
        case Kind::DEFINITION: return {{"$ref", "#/$defs/" + description.definition}};
    }
    return nullptr;
}

std::string make_typescript_type(const TypeDescription& description);

// An element type in an array: parenthesized when it's a union, so `(A | B)[]` isn't read as `A | B[]`.
std::string make_typescript_element_type(const TypeDescription& description) {
    std::string type = make_typescript_type(description);
    return type.find(" | ") == std::string::npos ? type : "(" + type + ")";
}

// An object's members: one per line for an interface, `multiline`, or on one line for an object inside a member.
std::string make_typescript_object(const std::vector<MemberDescription>& members, bool multiline) {
    if (members.empty()) {
        return "{}";
    }
    std::vector<std::string> lines;
    for (const MemberDescription& member : members) {
        lines.push_back(fmt::format("{}: {};", member.name, make_typescript_type(member.type)));
    }
    if (multiline) {
        return fmt::format("{{\n    {}\n}}", fmt::join(lines, "\n    "));
    }
    return fmt::format("{{ {} }}", fmt::join(lines, " "));
}

std::string make_typescript_type(const TypeDescription& description) {
    switch (description.kind) {
        case Kind::BOOLEAN: return "boolean";
        case Kind::INTEGER: return "number";
        case Kind::STRING: return "string";
        case Kind::NAMES: {
            std::vector<std::string> names;
            for (const std::string& name : description.names) {
                names.push_back(fmt::format("\"{}\"", name));
            }
            if (description.names_include_numbers) {
                names.emplace_back("`${number}`");
            }
            return fmt::format("{}", fmt::join(names, " | "));
        }
        case Kind::ARRAY: return make_typescript_element_type(description.elements.at(0)) + "[]";
        case Kind::OBJECT: return make_typescript_object(description.members, /*multiline=*/false);
        case Kind::MAP: return fmt::format("Record<string, {}>", make_typescript_type(description.elements.at(0)));
        case Kind::NULLABLE: return make_typescript_type(description.elements.at(0)) + " | null";
        case Kind::ONE_OF: {
            std::vector<std::string> alternatives;
            for (const TypeDescription& alternative : description.elements) {
                alternatives.push_back(make_typescript_type(alternative));
            }
            return fmt::format("{}", fmt::join(alternatives, " | "));
        }
        case Kind::DEFINITION: return description.definition;
    }
    return "never";
}

}  // namespace

std::vector<std::string> find_description_mismatches(
    const SerializedJson& json, const TypeDescription& description, const TypeDefinitions& definitions) {
    std::vector<std::string> mismatches;
    find_mismatches(json, description, definitions, "", mismatches);
    return mismatches;
}

SerializedJson make_json_schema(const DescribedType& described) {
    SerializedJson schema = {{"$schema", "https://json-schema.org/draft/2020-12/schema"}};
    schema.update(make_schema_json(described.root));
    SerializedJson definitions = SerializedJson::object();
    for (const TypeDefinitions::Definition& definition : described.definitions.get_definitions()) {
        definitions[definition.name] = make_schema_json(definition.description);
    }
    schema["$defs"] = std::move(definitions);
    return schema;
}

std::string make_typescript_declarations(const DescribedType& described, std::string_view root_name) {
    std::string out;
    for (const TypeDefinitions::Definition& definition : described.definitions.get_definitions()) {
        // Every definition is a struct, so an object: an interface of its members.
        out += fmt::format(
            "export interface {} {}\n\n",
            definition.name,
            make_typescript_object(definition.description.members, /*multiline=*/true));
    }
    out += fmt::format("export type {} = {};\n", root_name, make_typescript_type(described.root));
    return out;
}

}  // namespace tt::tt_fabric::visualizer
