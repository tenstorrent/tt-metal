// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <nlohmann/json.hpp>
#include <reflect>
#include <tt_stl/assert.hpp>
#include <tt_stl/concepts.hpp>
#include <tt_stl/reflection.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"

// Reflection-based JSON writer, strict reader, and TypeScript declaration emitter for visualizer types.
//
// One rule table (detail::Rule<T>) drives all three operations from find_serialize_rule<T>(), so writing, reading, and
// emitted TypeScript declarations cannot diverge:
//   1. A type with a Wire-type Serializer<T>: delegated to Serializer<T>::Wire.
//   2. Text (std::string, std::string_view) and integers/bool: as-is.
//   3. An enum: lower_enum_name (emits a named TS union alias).
//   4. std::optional<T>: value or null.
//   5. std::vector<T>, std::array<T, N>: JSON array.
//   6. std::map<std::string, T>: JSON object (Record<string, T>).
//   7. ByEnum<E, T>: JSON object keyed by every enumerator of E in enum order (Record<E, T>).
//   8. std::variant<Alternatives...>:
//        - VALUE (write-only): Serializer, scalar, or nested variant -> written by its own rule.
//        - ENUM: lower_enum_name.
//        - EMPTY: kind_name<T>().
//        - LIST: JSON array (at most one per variant).
//        - STRUCT: {"kind": kind_name<T>(), ...members}.
//   9. Any other reflectable struct: JSON object of its members in declaration order (export interface).
//  10. Anything else fails to compile.

namespace tt::tt_fabric::visualizer {

// The JSON the serializer writes: an object keeps its keys in the order they were written.
using SerializedJson = nlohmann::ordered_json;

// Wire-only extension point for types the generic rules don't handle directly.
// A specialization provides:
//   using Wire = ...;
//   static Wire to_wire(const T&);
//   static T from_wire(const Wire&);  // required only for types read back with read_json
template <typename T>
struct Serializer;

// Customization point for the top-level TypeScript declaration name (`export interface` / `export type`) emitted for
// T. Specialize with `static constexpr std::string_view value = "...";` when a nested or generic type's reflected short
// name would be ambiguous or collide in the flat .d.ts namespace.
template <typename T>
struct TsName;

namespace detail {

template <typename E>
consteval bool has_dense_enumerators() {
    if constexpr (!std::is_enum_v<E>) {
        return false;
    } else {
        for (size_t index = 0; index < enchantum::count<E>; ++index) {
            if (enchantum::values<E>[index] != static_cast<E>(index)) {
                return false;
            }
        }
        return true;
    }
}

}  // namespace detail

// A T for each enumerator of dense enum E, serialized as {"<lower_enum_name>": T, ...} in E's order.
template <typename E, typename T>
    requires(std::is_enum_v<E> && detail::has_dense_enumerators<E>())
struct ByEnum {
    using enum_type = E;
    using value_type = T;
    std::array<T, enchantum::count<E>> entries{};

    T& get(E key) { return entries.at(static_cast<size_t>(key)); }
    const T& get(E key) const { return entries.at(static_cast<size_t>(key)); }

    bool operator==(const ByEnum&) const = default;
};

// Accumulates named TypeScript declarations (`export interface` / `export type`) in first-reached order.
class TsContext {
public:
    struct Definition {
        std::string name;
        const void* identity = nullptr;
        std::string declaration;
    };

    // Returns true the first time `name` is reserved (so the caller should define it); fails if another C++ type
    // already claimed the same name.
    bool reserve(std::string_view name, const void* identity) {
        const auto found = std::ranges::find(definitions_, name, &Definition::name);
        if (found == definitions_.end()) {
            definitions_.push_back({.name = std::string(name), .identity = identity, .declaration = {}});
            return true;
        }
        TT_FATAL(
            found->identity == identity,
            "Fabric visualizer emit_ts: two types are both named {}: rename one, since each definition is one type",
            name);
        return false;
    }

    void define(std::string_view name, std::string declaration) {
        const auto found = std::ranges::find(definitions_, name, &Definition::name);
        TT_FATAL(found != definitions_.end(), "Fabric visualizer emit_ts: {} isn't reserved", name);
        found->declaration = std::move(declaration);
    }

    std::string format_declarations(std::string_view extra_declaration = "") const {
        std::vector<std::string_view> blocks;
        blocks.reserve(definitions_.size() + (extra_declaration.empty() ? 0 : 1));
        for (const Definition& def : definitions_) {
            blocks.push_back(def.declaration);
        }
        if (!extra_declaration.empty()) {
            blocks.push_back(extra_declaration);
        }
        return blocks.empty() ? std::string() : fmt::format("{}\n", fmt::join(blocks, "\n\n"));
    }

private:
    std::vector<Definition> definitions_;
};

template <typename T>
SerializedJson write_json(const T& value);

template <typename T>
T read_json(const SerializedJson& value, std::string_view context = "");

template <typename T>
std::string emit_ts_type(TsContext& ctx);

namespace detail {

// ============ Type traits & naming ============

template <typename T>
concept has_wire = requires(const T& value) {
    typename Serializer<T>::Wire;
    { Serializer<T>::to_wire(value) } -> std::same_as<typename Serializer<T>::Wire>;
};

template <typename T>
concept has_wire_reader = requires(const typename Serializer<T>::Wire& wire) {
    { Serializer<T>::from_wire(wire) } -> std::same_as<T>;
};

template <typename T>
concept is_text = std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view>;

// Integers, including bool and uint8_t. No floats.
template <typename T>
concept is_integer = std::is_integral_v<T>;

template <typename T>
inline constexpr bool is_string_map_v = false;
template <typename V, typename Compare, typename Alloc>
inline constexpr bool is_string_map_v<std::map<std::string, V, Compare, Alloc>> = true;

template <typename T>
inline constexpr bool is_by_enum_v = false;
template <typename E, typename V>
inline constexpr bool is_by_enum_v<ByEnum<E, V>> = true;

template <typename T>
constexpr bool has_member_named(std::string_view name) {
    return []<std::size_t... Index>(std::string_view wanted, std::index_sequence<Index...>) {
        return ((reflect::member_name<Index, T>() == wanted) || ...);
    }(name, std::make_index_sequence<reflect::size<T>()>{});
}

template <typename T>
struct TemplateArguments {
    using type = std::tuple<>;
};
template <template <typename...> typename Template, typename... Arguments>
struct TemplateArguments<Template<Arguments...>> {
    using type = std::tuple<Arguments...>;
};

inline std::string make_upper_camel_name(std::string_view name) {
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

template <typename T>
concept has_ts_name = requires {
    { TsName<T>::value } -> std::convertible_to<std::string_view>;
};

template <typename T>
inline constexpr char type_identity_tag = 0;

template <typename T>
std::string make_definition_name() {
    if constexpr (has_ts_name<T>) {
        return std::string(TsName<T>::value);
    } else {
        std::string name = make_upper_camel_name(reflect::type_name<T>());
        using Arguments = typename TemplateArguments<T>::type;
        [&]<typename... Argument>(std::type_identity<std::tuple<Argument...>>) {
            bool first = true;
            ((name += (std::exchange(first, false) ? "Of" : "And") + make_definition_name<Argument>()), ...);
        }(std::type_identity<Arguments>{});
        return name;
    }
}

// ============ Strict JSON read helpers ============

inline std::string child_path(const std::string& path, std::string_view key) { return path + "/" + std::string(key); }

inline std::string describe_json_value(const SerializedJson& value) {
    constexpr size_t k_max_length = 80;
    std::string text = value.dump();
    if (text.size() > k_max_length) {
        text.resize(k_max_length);
        text += "...";
    }
    return text;
}

template <typename... Args>
[[noreturn]] void fail_read(
    std::string_view context, std::string_view path, fmt::format_string<Args...> problem, Args&&... args) {
    const std::string_view prefix = context.empty() ? "JSON" : context;
    const std::string_view where = path.empty() ? "the top level" : path;
    TT_THROW("{}: {} {}", prefix, where, fmt::format(problem, std::forward<Args>(args)...));
}

inline void require_type(
    bool ok, const SerializedJson& value, std::string_view type_name, std::string_view context, std::string_view path) {
    if (!ok) {
        fail_read(context, path, "is {}, not {}", describe_json_value(value), type_name);
    }
}

inline const SerializedJson& require_key(
    const SerializedJson& object, std::string_view key, std::string_view context, const std::string& path) {
    const auto it = object.find(std::string(key));
    if (it == object.end()) {
        fail_read(context, child_path(path, key), "is missing");
    }
    return *it;
}

template <typename T>
T read_integer(const SerializedJson& value, std::string_view context, std::string_view path) {
    static_assert(sizeof(T) <= sizeof(uint64_t), "read_integer supports up to 64-bit integers");
    if constexpr (std::is_same_v<T, bool>) {
        require_type(value.is_boolean(), value, "a boolean", context, path);
        return value.get<bool>();
    } else if constexpr (std::is_unsigned_v<T>) {
        const bool ok = value.is_number_unsigned() || (value.is_number_integer() && value.get<int64_t>() >= 0);
        require_type(ok, value, "an unsigned integer", context, path);
        const uint64_t n = value.get<uint64_t>();
        if (n > std::numeric_limits<T>::max()) {
            fail_read(context, path, "is {}, which doesn't fit {} bits", n, sizeof(T) * 8);
        }
        return static_cast<T>(n);
    } else {
        require_type(value.is_number_integer(), value, "an integer", context, path);
        constexpr size_t bits = sizeof(T) * 8;
        if (value.is_number_unsigned() && value.get<uint64_t>() > uint64_t{std::numeric_limits<int64_t>::max()}) {
            fail_read(context, path, "is {}, which doesn't fit {} signed bits", value.get<uint64_t>(), bits);
        }
        const int64_t n = value.get<int64_t>();
        if (n < std::numeric_limits<T>::min() || n > std::numeric_limits<T>::max()) {
            fail_read(context, path, "is {}, which doesn't fit {} signed bits", n, bits);
        }
        return static_cast<T>(n);
    }
}

template <typename T>
T read_json_at(const SerializedJson& value, std::string_view context, const std::string& path);

template <typename T>
T read_struct_members_at(
    const SerializedJson& value,
    std::initializer_list<std::string_view> extra_keys,
    std::string_view context,
    const std::string& path) {
    static_assert(is_reflectable_struct<T>, "read_struct_members reads a reflectable struct");
    require_type(value.is_object(), value, "an object", context, path);
    T out{};
    reflect::for_each(
        [&](auto index) {
            using Member = member_type_t<index, T>;
            const std::string_view name = reflect::member_name<index>(out);
            const SerializedJson& member = require_key(value, name, context, path);
            reflect::get<index>(out) = read_json_at<Member>(member, context, child_path(path, name));
        },
        out);
    if (value.size() > reflect::size<T>()) {
        std::vector<std::string> unexpected;
        for (const auto& item : value.items()) {
            const std::string_view key = item.key();
            const bool is_extra = std::ranges::find(extra_keys, key) != extra_keys.end();
            if (!is_extra && !has_member_named<T>(key)) {
                unexpected.push_back(child_path(path, key));
            }
        }
        if (!unexpected.empty()) {
            fail_read(context, path, "has keys this reader doesn't read: {}", fmt::join(unexpected, ", "));
        }
    }
    return out;
}

// ============ The rule table ============

enum class SerializeRule : uint8_t {
    SERIALIZER,  // 1
    TEXT,        // 2
    INTEGER,     // 2 (bool included)
    ENUM,        // 3
    OPTIONAL,    // 4
    VECTOR,      // 5
    STD_ARRAY,   // 5
    STRING_MAP,  // 6
    BY_ENUM,     // 7
    VARIANT,     // 8
    STRUCT,      // 9
    NONE,        // 10
};

template <typename T>
consteval SerializeRule find_serialize_rule() {
    if constexpr (has_wire<T>) {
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
    } else if constexpr (is_string_map_v<T>) {
        return SerializeRule::STRING_MAP;
    } else if constexpr (is_by_enum_v<T>) {
        return SerializeRule::BY_ENUM;
    } else if constexpr (ttsl::is_specialization_v<T, std::variant>) {
        return SerializeRule::VARIANT;
    } else if constexpr (is_reflectable_struct<T>) {
        return SerializeRule::STRUCT;
    } else {
        return SerializeRule::NONE;
    }
}

template <typename T, SerializeRule = find_serialize_rule<T>()>
struct Rule;

// Rule 1: Wire-only Serializer<T>.
template <typename T>
struct Rule<T, SerializeRule::SERIALIZER> {
    using Wire = typename Serializer<T>::Wire;

    static SerializedJson write(const T& value) { return write_json(Serializer<T>::to_wire(value)); }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        static_assert(
            has_wire_reader<T>, "This type's Serializer has no from_wire(const Wire&), so it can't be read back");
        const Wire wire = read_json_at<Wire>(value, context, path);
        try {
            return Serializer<T>::from_wire(wire);
        } catch (const std::exception& error) {
            fail_read(context, path, "{}", error.what());
        }
    }

    static std::string emit_ts(TsContext& ctx) { return emit_ts_type<Wire>(ctx); }
};

// Rule 2: text.
template <typename T>
struct Rule<T, SerializeRule::TEXT> {
    static SerializedJson write(const T& value) { return SerializedJson(std::string(value)); }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        static_assert(
            !std::is_same_v<T, std::string_view>,
            "A std::string_view member can't be read back, since nothing owns its text: hold a std::string");
        require_type(value.is_string(), value, "a string", context, path);
        return value.get<std::string>();
    }

    static std::string emit_ts(TsContext& /*ctx*/) { return "string"; }
};

// Rule 2: integer or bool.
template <typename T>
struct Rule<T, SerializeRule::INTEGER> {
    static SerializedJson write(const T& value) { return SerializedJson(value); }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        return read_integer<T>(value, context, path);
    }

    static std::string emit_ts(TsContext& /*ctx*/) { return std::is_same_v<T, bool> ? "boolean" : "number"; }
};

// Rule 3: enum as lower_enum_name.
template <typename T>
struct Rule<T, SerializeRule::ENUM> {
    static_assert(
        enchantum::count<T> > 0,
        "Enchantum finds no enumerator of this enum, so it would be written only as numbers: give it a Serializer that "
        "names its values");

    static SerializedJson write(const T& value) { return lower_enum_name(value); }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        require_type(value.is_string(), value, "a string", context, path);
        const std::string name = value.get<std::string>();
        const std::optional<T> parsed = parse_lower_enum_name<T>(name);
        if (!parsed.has_value()) {
            fail_read(context, path, "is \"{}\", which names no {}", name, enchantum::type_name<T>);
        }
        return *parsed;
    }

    static std::string emit_ts(TsContext& ctx) {
        const std::string name = make_definition_name<T>();
        if (ctx.reserve(name, &type_identity_tag<T>)) {
            std::vector<std::string> literals;
            literals.reserve(enchantum::count<T>);
            for (const T value : enchantum::values<T>) {
                literals.push_back(fmt::format("\"{}\"", lower_enum_name(value)));
            }
            ctx.define(name, fmt::format("export type {} = {};", name, fmt::join(literals, " | ")));
        }
        return name;
    }
};

// Rule 4: std::optional<T>.
template <typename T>
struct Rule<T, SerializeRule::OPTIONAL> {
    using Value = typename T::value_type;

    static SerializedJson write(const T& value) {
        return value.has_value() ? write_json(*value) : SerializedJson(nullptr);
    }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        return value.is_null() ? T{} : T(read_json_at<Value>(value, context, path));
    }

    static std::string emit_ts(TsContext& ctx) { return emit_ts_type<Value>(ctx) + " | null"; }
};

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

inline std::string emit_ts_array(const std::string& element_type) {
    return element_type.find(" | ") == std::string::npos ? element_type + "[]" : "(" + element_type + ")[]";
}

// Rule 5: std::vector<T>.
template <typename T>
struct Rule<T, SerializeRule::VECTOR> {
    using Element = typename T::value_type;

    static SerializedJson write(const T& value) { return write_elements(value); }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        require_type(value.is_array(), value, "an array", context, path);
        T out;
        out.reserve(value.size());
        for (size_t index = 0; index < value.size(); ++index) {
            out.push_back(read_json_at<Element>(value[index], context, child_path(path, std::to_string(index))));
        }
        return out;
    }

    static std::string emit_ts(TsContext& ctx) { return emit_ts_array(emit_ts_type<Element>(ctx)); }
};

// Rule 5: std::array<T, N>.
template <typename T>
struct Rule<T, SerializeRule::STD_ARRAY> {
    using Element = typename T::value_type;

    static SerializedJson write(const T& value) { return write_elements(value); }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        require_type(value.is_array(), value, "an array", context, path);
        T out{};
        if (value.size() != out.size()) {
            fail_read(context, path, "holds {} elements, not {}", value.size(), out.size());
        }
        for (size_t index = 0; index < out.size(); ++index) {
            out[index] = read_json_at<Element>(value[index], context, child_path(path, std::to_string(index)));
        }
        return out;
    }

    static std::string emit_ts(TsContext& ctx) { return emit_ts_array(emit_ts_type<Element>(ctx)); }
};

// Rule 6: std::map<std::string, V>.
template <typename T>
struct Rule<T, SerializeRule::STRING_MAP> {
    using Value = typename T::mapped_type;

    static SerializedJson write(const T& value) {
        SerializedJson out = SerializedJson::object();
        for (const auto& [key, entry] : value) {
            out[key] = write_json(entry);
        }
        return out;
    }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        require_type(value.is_object(), value, "an object", context, path);
        T out;
        for (const auto& item : value.items()) {
            out.emplace(item.key(), read_json_at<Value>(item.value(), context, child_path(path, item.key())));
        }
        return out;
    }

    static std::string emit_ts(TsContext& ctx) { return fmt::format("Record<string, {}>", emit_ts_type<Value>(ctx)); }
};

// Rule 7: ByEnum<E, V>.
template <typename T>
struct Rule<T, SerializeRule::BY_ENUM> {
    using Enum = typename T::enum_type;
    using Value = typename T::value_type;

    static SerializedJson write(const T& value) {
        SerializedJson out = SerializedJson::object();
        for (const Enum key : enchantum::values<Enum>) {
            out[lower_enum_name(key)] = write_json(value.get(key));
        }
        return out;
    }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        require_type(value.is_object(), value, "an object", context, path);
        T out{};
        for (const Enum key : enchantum::values<Enum>) {
            const std::string name = lower_enum_name(key);
            const SerializedJson& member = require_key(value, name, context, path);
            out.get(key) = read_json_at<Value>(member, context, child_path(path, name));
        }
        if (value.size() != enchantum::count<Enum>) {
            std::vector<std::string> unexpected;
            for (const auto& item : value.items()) {
                const bool known = std::ranges::any_of(
                    enchantum::values<Enum>, [&](Enum e) { return lower_enum_name(e) == item.key(); });
                if (!known) {
                    unexpected.push_back(child_path(path, item.key()));
                }
            }
            fail_read(context, path, "has keys this reader doesn't read: {}", fmt::join(unexpected, ", "));
        }
        return out;
    }

    static std::string emit_ts(TsContext& ctx) {
        return fmt::format("Record<{}, {}>", emit_ts_type<Enum>(ctx), emit_ts_type<Value>(ctx));
    }
};

// ============ Rule 8: std::variant ============

enum class AlternativeRule : uint8_t {
    VALUE,   // Serializer, scalar, or nested variant (write-only)
    ENUM,    // lower_enum_name
    EMPTY,   // kind_name
    LIST,    // JSON array (at most one per variant)
    STRUCT,  // {"kind": kind_name, ...members}
};

template <typename Alternative>
consteval AlternativeRule find_alternative_rule() {
    if constexpr (
        has_wire<Alternative> || is_text<Alternative> || is_integer<Alternative> ||
        ttsl::is_specialization_v<Alternative, std::variant>) {
        return AlternativeRule::VALUE;
    } else if constexpr (std::is_enum_v<Alternative>) {
        return AlternativeRule::ENUM;
    } else if constexpr (std::is_empty_v<Alternative>) {
        return AlternativeRule::EMPTY;
    } else if constexpr (ttsl::is_specialization_v<Alternative, std::vector> || is_std_array_v<Alternative>) {
        return AlternativeRule::LIST;
    } else {
        return AlternativeRule::STRUCT;
    }
}

template <typename Alternative, AlternativeRule = find_alternative_rule<Alternative>()>
struct AlternativeWriter;

template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::VALUE> {
    static constexpr bool is_named = false;
    static SerializedJson write(const Alternative& value) { return write_json(value); }
    static std::string emit_ts(TsContext& ctx) { return emit_ts_type<Alternative>(ctx); }
};

template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::ENUM> {
    static constexpr bool is_named = true;
    static SerializedJson write(const Alternative& value) { return lower_enum_name(value); }
    static std::string emit_ts(TsContext& ctx) { return emit_ts_type<Alternative>(ctx); }
    static std::optional<Alternative> parse_name(std::string_view name) {
        return parse_lower_enum_name<Alternative>(name);
    }
};

template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::EMPTY> {
    static constexpr bool is_named = true;
    static SerializedJson write(const Alternative& /*value*/) { return kind_name<Alternative>(); }
    static std::string emit_ts(TsContext& /*ctx*/) { return fmt::format("\"{}\"", kind_name<Alternative>()); }
    static std::optional<Alternative> parse_name(std::string_view name) {
        return name == kind_name<Alternative>() ? std::optional<Alternative>(Alternative{}) : std::nullopt;
    }
};

template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::LIST> {
    static constexpr bool is_named = false;
    static SerializedJson write(const Alternative& value) { return write_json(value); }
    static std::string emit_ts(TsContext& ctx) { return emit_ts_type<Alternative>(ctx); }
};

template <typename Alternative>
struct AlternativeWriter<Alternative, AlternativeRule::STRUCT> {
    static_assert(
        is_reflectable_struct<Alternative>,
        "A variant alternative must be a scalar, Serializer, enum, empty struct, list, or reflectable struct");
    static_assert(
        !has_member_named<Alternative>("kind"),
        "A variant alternative written as {\"kind\": ..., ...members} can't have a member named kind: rename the "
        "member");

    static constexpr bool is_named = false;

    static SerializedJson write(const Alternative& value) {
        SerializedJson out;
        out["kind"] = kind_name<Alternative>();
        out.update(make_struct_members_json(value, [](const auto& member) { return write_json(member); }));
        return out;
    }

    static std::string emit_ts(TsContext& ctx) {
        std::vector<std::string> fields;
        fields.push_back(fmt::format("kind: \"{}\";", kind_name<Alternative>()));
        [&]<std::size_t... Index>(std::index_sequence<Index...>) {
            ((fields.push_back(fmt::format(
                 "{}: {};",
                 reflect::member_name<Index, Alternative>(),
                 emit_ts_type<member_type_t<Index, Alternative>>(ctx)))),
             ...);
        }(std::make_index_sequence<reflect::size<Alternative>()>{});
        return fmt::format("{{ {} }}", fmt::join(fields, " "));
    }

    static Alternative read_members(const SerializedJson& value, std::string_view context, const std::string& path) {
        return read_struct_members_at<Alternative>(value, {"kind"}, context, path);
    }
};

template <typename Alternative>
std::string name_alternative() {
    if constexpr (find_alternative_rule<Alternative>() == AlternativeRule::LIST) {
        return "a list";
    } else {
        return std::string(reflect::type_name<Alternative>());
    }
}

template <typename... Alternatives>
std::string name_alternatives() {
    std::string names;
    ((names += (names.empty() ? "" : " or ") + name_alternative<Alternatives>()), ...);
    return names;
}

template <typename... Alternatives>
std::variant<Alternatives...> read_named_alternative(
    const SerializedJson& value, std::string_view context, const std::string& path) {
    using Variant = std::variant<Alternatives...>;
    require_type(value.is_string(), value, "a string", context, path);
    const std::string name = value.get<std::string>();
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
        fail_read(context, path, "is \"{}\", which names no {}", name, name_alternatives<Alternatives...>());
    }
    if (num_found > 1) {
        fail_read(
            context, path, "is \"{}\", which more than one of {} name", name, name_alternatives<Alternatives...>());
    }
    return std::move(*found);
}

template <typename... Alternatives>
std::variant<Alternatives...> read_struct_alternative(
    const SerializedJson& value, std::string_view context, const std::string& path) {
    using Variant = std::variant<Alternatives...>;
    require_type(value.is_object(), value, "an object", context, path);
    const SerializedJson& kind_json = require_key(value, "kind", context, path);
    const std::string kind_path = child_path(path, "kind");
    require_type(kind_json.is_string(), kind_json, "a string", context, kind_path);
    const std::string kind_text = kind_json.get<std::string>();
    std::optional<Variant> found;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (find_alternative_rule<Alternative>() == AlternativeRule::STRUCT) {
            if (!found.has_value() && kind_text == kind_name<Alternative>()) {
                found.emplace(
                    std::in_place_type<Alternative>,
                    AlternativeWriter<Alternative>::read_members(value, context, path));
            }
        }
    };
    (try_alternative(std::type_identity<Alternatives>{}), ...);
    if (!found.has_value()) {
        fail_read(context, kind_path, "is \"{}\", which names no {}", kind_text, name_alternatives<Alternatives...>());
    }
    return std::move(*found);
}

template <typename... Alternatives>
std::variant<Alternatives...> read_list_alternative(
    const SerializedJson& value, std::string_view context, const std::string& path) {
    std::optional<std::variant<Alternatives...>> found;
    const auto try_alternative = [&]<typename Alternative>(std::type_identity<Alternative>) {
        if constexpr (find_alternative_rule<Alternative>() == AlternativeRule::LIST) {
            found.emplace(std::in_place_type<Alternative>, read_json_at<Alternative>(value, context, path));
        }
    };
    (try_alternative(std::type_identity<Alternatives>{}), ...);
    return std::move(*found);
}

template <typename... Alternatives>
struct Rule<std::variant<Alternatives...>, SerializeRule::VARIANT> {
    using Variant = std::variant<Alternatives...>;

    static constexpr size_t k_num_lists =
        (size_t{0} + ... + (find_alternative_rule<Alternatives>() == AlternativeRule::LIST ? 1 : 0));
    static_assert(
        k_num_lists <= 1, "A variant can hold at most one list alternative: an array doesn't say which list it is");

    static SerializedJson write(const Variant& value) {
        return std::visit(
            []<typename Alternative>(const Alternative& alternative) {
                return AlternativeWriter<Alternative>::write(alternative);
            },
            value);
    }

    static Variant read(const SerializedJson& value, std::string_view context, const std::string& path) {
        static_assert(
            ((find_alternative_rule<Alternatives>() != AlternativeRule::VALUE) && ...),
            "A variant with an untagged scalar/Serializer/nested-variant alternative is write-only: wrap it in a "
            "struct alternative to round-trip");
        constexpr bool has_named = (AlternativeWriter<Alternatives>::is_named || ...);
        constexpr bool has_struct = ((find_alternative_rule<Alternatives>() == AlternativeRule::STRUCT) || ...);
        if constexpr (k_num_lists == 1) {
            if (value.is_array()) {
                return read_list_alternative<Alternatives...>(value, context, path);
            }
        }
        if constexpr (has_named && has_struct) {
            if (value.is_string()) {
                return read_named_alternative<Alternatives...>(value, context, path);
            }
            return read_struct_alternative<Alternatives...>(value, context, path);
        } else if constexpr (has_named) {
            return read_named_alternative<Alternatives...>(value, context, path);
        } else if constexpr (has_struct) {
            return read_struct_alternative<Alternatives...>(value, context, path);
        } else {
            return read_list_alternative<Alternatives...>(value, context, path);
        }
    }

    static std::string emit_ts(TsContext& ctx) {
        std::vector<std::string> parts{AlternativeWriter<Alternatives>::emit_ts(ctx)...};
        return fmt::format("{}", fmt::join(parts, " | "));
    }
};

// ============ Rule 9: any other reflectable struct ============

template <typename T>
struct Rule<T, SerializeRule::STRUCT> {
    static SerializedJson write(const T& value) {
        return make_struct_members_json(value, [](const auto& member) { return write_json(member); });
    }

    static T read(const SerializedJson& value, std::string_view context, const std::string& path) {
        return read_struct_members_at<T>(value, {}, context, path);
    }

    static std::string emit_ts(TsContext& ctx) {
        const std::string name = make_definition_name<T>();
        if (ctx.reserve(name, &type_identity_tag<T>)) {
            std::vector<std::string> lines;
            [&]<std::size_t... Index>(std::index_sequence<Index...>) {
                ((lines.push_back(fmt::format(
                     "{}: {};", reflect::member_name<Index, T>(), emit_ts_type<member_type_t<Index, T>>(ctx)))),
                 ...);
            }(std::make_index_sequence<reflect::size<T>()>{});
            const std::string body =
                lines.empty() ? std::string("{}") : fmt::format("{{\n    {}\n}}", fmt::join(lines, "\n    "));
            ctx.define(name, fmt::format("export interface {} {}", name, body));
        }
        return name;
    }
};

// Rule 10: no rule covers the type.
template <typename T>
struct Rule<T, SerializeRule::NONE> {
    static SerializedJson write(const T& /*value*/) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "The serializer can't write this type (it is in the instantiation context below): give it a Serializer, "
            "or change the member to a type the serializer knows");
        return nullptr;
    }

    static T read(const SerializedJson& /*value*/, std::string_view /*context*/, const std::string& /*path*/) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "The reader can't read this type (it is in the instantiation context below): give it a Serializer with "
            "from_wire, or change the member to a type the reader knows");
        return T{};
    }

    static std::string emit_ts(TsContext& /*ctx*/) {
        static_assert(
            ttsl::concepts::always_false_v<T>,
            "emit_ts can't describe this type (it is in the instantiation context below): give it a Serializer, or "
            "change the member to a type the serializer knows");
        return {};
    }
};

template <typename T>
T read_json_at(const SerializedJson& value, std::string_view context, const std::string& path) {
    return Rule<std::remove_cvref_t<T>>::read(value, context, path);
}

}  // namespace detail

template <typename T>
concept has_serialize_rule = detail::find_serialize_rule<T>() != detail::SerializeRule::NONE;

template <typename T>
SerializedJson write_json(const T& value) {
    return detail::Rule<std::remove_cvref_t<T>>::write(value);
}

template <typename T>
T read_json(const SerializedJson& value, std::string_view context) {
    return detail::read_json_at<T>(value, context, "");
}

// Reads a struct's members out of an object that also holds `extra_keys` verified separately by the caller.
template <typename T>
T read_struct_members(
    const SerializedJson& object,
    std::initializer_list<std::string_view> extra_keys = {},
    std::string_view context = "") {
    return detail::read_struct_members_at<T>(object, extra_keys, context, "");
}

// Asserts that `object` is a JSON object containing `key` equal to `expected`.
inline void require_exact_key(
    const SerializedJson& object, std::string_view key, const SerializedJson& expected, std::string_view context = "") {
    detail::require_type(object.is_object(), object, "an object", context, "");
    const SerializedJson& actual = detail::require_key(object, key, context, "");
    if (actual != expected) {
        detail::fail_read(
            context,
            "/" + std::string(key),
            "is {}, not {}",
            detail::describe_json_value(actual),
            detail::describe_json_value(expected));
    }
}

template <typename T>
std::string emit_ts_type(TsContext& ctx) {
    return detail::Rule<std::remove_cvref_t<T>>::emit_ts(ctx);
}

template <typename T>
std::string emit_ts(std::string_view root_name) {
    TsContext ctx;
    const std::string root = emit_ts_type<std::remove_cvref_t<T>>(ctx);
    const std::string alias = root == root_name ? std::string() : fmt::format("export type {} = {};", root_name, root);
    return ctx.format_declarations(alias);
}

}  // namespace tt::tt_fabric::visualizer
