// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The manifest's FIELDS.md, rendered from the source tables and the unrecorded lists. No device.

#include <gtest/gtest.h>
#include <fmt/format.h>
#include <tt_stl/overloaded.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/llrt/rtoptions.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

constexpr const char* k_write_docs_env = "TT_METAL_FABRIC_MANIFEST_WRITE_DOCS";

std::string cell(std::string_view text) {
    std::string out;
    for (const char c : text) {
        if (c == '|') {
            out += '\\';
        }
        out += c;
    }
    return out;
}

std::string source_text(const manifest::Source& source) {
    return std::visit(
        ttsl::overloaded{
            [](const manifest::CompileTimeArg& arg) {
                if (!arg.emitted_when.has_value()) {
                    return fmt::format("`{}`", arg.name);
                }
                return fmt::format("`{}` (when `{}` is nonzero)", arg.name, *arg.emitted_when);
            },
            [](const manifest::RuntimeArg& arg) { return fmt::format("runtime argument `{}`", arg.name); },
        },
        source);
}

// When the kernel writes a region with a gate: while the gate's value is nonzero. Empty for a region without one.
std::string gate_text(const std::optional<std::string_view>& gate) {
    return gate.has_value() ? fmt::format("`{}` is nonzero", *gate) : std::string();
}

// The type a typed fields member's value is read as: an L1 region's registered type, a stream register's with its
// role, or a configuration enum's name.
template <typename Member>
std::string member_type_text(const manifest::MemberSource& source) {
    constexpr manifest::MemberKind kind = manifest::member_kind<Member>();
    const std::string_view type = manifest::member_value_type_name<Member>();
    switch (kind) {
        case manifest::MemberKind::L1:
            return source.num_elements == 1 ? fmt::format("`{}`", type)
                                            : fmt::format("`{}` × {}", type, source.num_elements);
        case manifest::MemberKind::STREAM_REG:
            return fmt::format(
                "`{}` as `{}`",
                type,
                std::visit([](auto role) { return visualizer::lower_enum_name(role); }, *source.role));
        case manifest::MemberKind::ENUM: return fmt::format("`{}`", type);
        default: return std::string();
    }
}

// A source table's heading: its owner in words, e.g. "Sender channel fields".
std::string fields_title(manifest::FieldsOwner owner) {
    std::string title = visualizer::lower_enum_name(owner);
    std::ranges::replace(title, '_', ' ');
    title.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(title.front())));
    return title + " fields";
}

// A typed fields struct's members, from its source table.
template <typename Fields>
std::string sourced_fields_table() {
    using Table = manifest::SourceTable<Fields>;
    std::string out = fmt::format(
        "### {}\n\nEach `erisc<r>` of the `field_sets` block that `{}` names.\n\n",
        fields_title(Table::owner),
        Table::fields_path);
    out += "| Key | Kind | Type | Category | Fed as | Written when |\n";
    out += "| --- | --- | --- | --- | --- | --- |\n";
    manifest::for_each_sourced_member<Fields>(
        [&]<typename Member>(const manifest::MemberSource& source, std::type_identity<Member>) {
            out += fmt::format(
                "| `{}` | {} | {} | {} | {} | {} |\n",
                source.member.value,
                visualizer::lower_enum_name(manifest::member_kind<Member>()),
                member_type_text<Member>(source),
                visualizer::lower_enum_name(source.category.value),
                source_text(source.source),
                gate_text(source.active_when));
        });
    return out;
}

std::string render_fields() {
    std::string out;
    manifest::for_each_source_table([&]<typename Fields>(std::type_identity<Fields>) {
        if (!out.empty()) {
            out += "\n";
        }
        out += sourced_fields_table<Fields>();
    });
    return out;
}

std::string unrecorded_table(std::string_view heading, std::span<const manifest::Unrecorded> entries) {
    std::string out = fmt::format("| {} | Reason |\n| --- | --- |\n", heading);
    for (const auto& entry : entries) {
        out += fmt::format("| `{}` | {} |\n", entry.name, cell(entry.reason));
    }
    return out;
}

std::string render_unrecorded() {
    return unrecorded_table("Compile-time argument", manifest::k_unrecorded_compile_time_args) + "\n" +
           unrecorded_table("Define", manifest::k_unrecorded_defines) + "\n" +
           unrecorded_table("Runtime argument", manifest::k_unrecorded_runtime_args);
}

std::string render_fields_doc() {
    return "# Fabric manifest fields\n\n"
           "Every field the manifest records, with the compile-time argument or runtime argument that feeds "
           "it, and the compile-time arguments, defines and runtime arguments it leaves out. "
           "[FIELD_TABLES.md](FIELD_TABLES.md) explains the source tables, and "
           "[FORMAT.md](FORMAT.md) where fields sit in the manifest.\n\n"
           "## Fields\n\n" +
           render_fields() +
           "\n## Arguments the manifest leaves out\n\n"
           "The compile-time arguments, defines and runtime arguments the router kernel is fed that the manifest does "
           "not "
           "record, each with the reason. Runtime arguments are named by the label parse_runtime_args gives each "
           "word.\n\n" +
           render_unrecorded();
}

std::filesystem::path fields_doc_path() {
    const tt::llrt::RunTimeOptions rtoptions;
    return std::filesystem::path(rtoptions.get_root_dir()) / "tt_metal/fabric/debug/visualizer/manifest/docs/FIELDS.md";
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

}  // namespace

// FIELDS.md matches the source tables and the unrecorded lists. With TT_METAL_FABRIC_MANIFEST_WRITE_DOCS set, the test
// writes it to that path instead.
TEST(ManifestDocs, UpToDate) {
    const std::string doc = render_fields_doc();
    if (const char* out = std::getenv(k_write_docs_env)) {
        std::ofstream(out) << doc;
        GTEST_SKIP() << "Wrote " << out;
    }

    const auto path = fields_doc_path();
    const auto message = fmt::format(
        "Fabric manifest: {} is out of date. Rerun with {}={} to regenerate it.",
        path.string(),
        k_write_docs_env,
        path.string());
    ASSERT_TRUE(std::filesystem::exists(path)) << message;
    EXPECT_EQ(read_file(path), doc) << message;
}

}  // namespace tt::tt_fabric::fabric_router_tests
