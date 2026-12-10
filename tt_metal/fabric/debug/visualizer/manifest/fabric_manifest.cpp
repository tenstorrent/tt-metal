// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_time.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_validate.hpp"
#include "tt_metal/llrt/rtoptions.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <unistd.h>

namespace tt::tt_fabric {

namespace {

using json = nlohmann::ordered_json;

// ============ Field categories ============

// The category of every fields member, keyed by its table's owner (lower_enum_name) and then by member. A member's
// category is the same wherever it's written, so it's written once here rather than in every fields block.
json make_field_categories_json() {
    json out = json::object();
    manifest::for_each_source_table([&]<typename Fields>(std::type_identity<Fields>) {
        json& members = out[visualizer::lower_enum_name(manifest::SourceTable<Fields>::owner)] = json::object();
        for (const manifest::MemberSource& source : manifest::SourceTable<Fields>::sources) {
            members[std::string(source.member.value)] = visualizer::lower_enum_name(source.category.value);
        }
    });
    return out;
}

// A new fabric run id: the UTC time to the second, then 8 random hex digits, such as "20261105T221500Z-1a2b3c4d". It
// sorts by time, and the digits tell apart runs started in the same second.
std::string make_fabric_run_id() {
    std::random_device random_device;
    return fmt::format(
        "{}-{:08x}", visualizer::get_utc_now_compact(), std::uniform_int_distribution<uint32_t>()(random_device));
}

// The run id every rank of this fabric writes: rank 0 makes it and broadcasts it, so a run's files on every host share
// one id. The current world is this fabric's ranks: a job tt-run splits into sub-contexts has a fabric, and so a run,
// per sub-context.
std::string share_fabric_run_id() {
    constexpr size_t k_run_id_length = std::string_view("20261105T221500Z-1a2b3c4d").size();
    const auto& world = tt_metal::distributed::multihost::DistributedContext::get_current_world();
    std::array<char, k_run_id_length> run_id{};
    if (*world->rank() == 0) {
        const std::string made = make_fabric_run_id();
        TT_FATAL(made.size() == run_id.size(), "Fabric manifest: run id {} isn't {} characters", made, run_id.size());
        std::ranges::copy(made, run_id.begin());
    }
    world->broadcast(
        ttsl::as_writable_bytes(ttsl::Span<char>{run_id.data(), run_id.size()}),
        tt_metal::distributed::multihost::Rank{0});
    return std::string(run_id.begin(), run_id.end());
}

// Writes the manifest to a temporary name and renames it into place, so a reader never sees a partial manifest.
void serialize_fabric_manifest_to_file(
    const ControlPlane& control_plane, const std::string& run_id, const std::filesystem::path& output_file_path) {
    const manifest::FabricManifestContext manifest_context =
        manifest::get_fabric_manifest_context(control_plane.get_fabric_context());
    const json manifest_json = make_manifest_json(manifest::describe_manifest(manifest_context, run_id));

    std::filesystem::create_directories(output_file_path.parent_path());
    const std::filesystem::path temporary_path =
        output_file_path.string() + ".tmp." + std::to_string(static_cast<uint64_t>(::getpid()));
    try {
        std::ofstream out_file;
        out_file.exceptions(std::ios::badbit | std::ios::failbit);
        out_file.open(temporary_path);
        // dump() doesn't use indentation, as opposed to dump(2), and saves lots of space in the file
        out_file << manifest_json.dump() << '\n';
        out_file.close();
        std::filesystem::rename(temporary_path, output_file_path);
    } catch (...) {
        std::error_code remove_error;
        std::filesystem::remove(temporary_path, remove_error);
        throw;
    }

    log_debug(tt::LogFabric, "Serialized fabric manifest to file: {}", output_file_path.string());
}

}  // namespace

json make_manifest_json(const manifest::ManifestFacts& facts) {
    json facts_json = visualizer::write_json(facts);

    json out = visualizer::write_json(manifest::ManifestHeader{});
    out["field_categories"] = make_field_categories_json();

    // Add all the members of the facts to the output JSON
    for (const auto& member : facts_json.items()) {
        out[member.key()] = std::move(member.value());
    }
    return out;
}

manifest::ManifestFacts parse_manifest_json(const json& manifest_json) {
    using manifest::ManifestHeader;
    const ManifestHeader header;
    constexpr std::string_view k_kind_key = visualizer::get_member_name<&ManifestHeader::file_kind>();
    constexpr std::string_view k_version_key = visualizer::get_member_name<&ManifestHeader::manifest_version>();
    // The kind first, so another kind of file fails as that rather than on its version.
    visualizer::require_exact_key(manifest_json, k_kind_key, header.file_kind, "Fabric manifest");
    visualizer::require_exact_key(manifest_json, k_version_key, header.manifest_version, "Fabric manifest");
    visualizer::require_exact_key(manifest_json, "field_categories", make_field_categories_json(), "Fabric manifest");
    const manifest::ManifestFacts parsed = visualizer::read_struct_members<manifest::ManifestFacts>(
        manifest_json, {k_kind_key, k_version_key, "field_categories"}, "Fabric manifest");
    const visualizer::BuildIdentity expected_build = visualizer::get_build_identity();
    if (parsed.run.build != expected_build) {
        TT_THROW(
            "Fabric manifest: /run/build does not match this build (manifest git_sha=\"{}\", this build=\"{}\")",
            parsed.run.build.git_sha,
            expected_build.git_sha);
    }
    // What was read must also keep the rules the manifest sets for itself (fabric_manifest_validate.hpp).
    const auto violations = manifest::validate_manifest(parsed);
    if (!violations.empty()) {
        std::string problems;
        for (const auto& violation : violations) {
            problems += fmt::format(
                "{}Fabric manifest: {} {}", problems.empty() ? "" : "\n", violation.path, violation.message);
        }
        TT_THROW("{}", problems);
    }
    return parsed;
}

void write_fabric_manifest(const ControlPlane& control_plane, const tt::llrt::RunTimeOptions& rtoptions) {
    // Create and share a run id for this fabric run to all ranks in the world
    const std::string run_id = share_fabric_run_id();
    // Manifest file is named by the rank in the whole job so that every rank has a distinct file
    const auto world = tt_metal::distributed::multihost::DistributedContext::get_world_context();
    const std::filesystem::path manifest_path =
        visualizer::make_run_directory(rtoptions.get_logs_dir(), run_id) /
        visualizer::make_manifest_file_name(
            static_cast<uint32_t>(*world->rank()), static_cast<uint32_t>(*world->size()));
    try {
        serialize_fabric_manifest_to_file(control_plane, run_id, manifest_path);
    } catch (const std::exception& e) {
        TT_THROW(
            "Failed to write fabric manifest {} (unset TT_METAL_FABRIC_GENERATE_MANIFEST to skip): {}",
            manifest_path.string(),
            e.what());
    }
    log_info(tt::LogFabric, "Wrote fabric manifest {}", manifest_path.string());
}

}  // namespace tt::tt_fabric
