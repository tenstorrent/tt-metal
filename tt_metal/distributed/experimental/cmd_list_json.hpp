// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// EXPERIMENTAL: helpers for the one JSON file that command lists and kernel-binary uploads are serialized to. Each
// writer owns one top-level key of the file.

#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/context/metal_env_impl.hpp"

namespace tt::tt_metal::experimental {

// TT_METAL_CMD_LIST_JSON names the file; a relative name is relative to the root directory. Defaults to cmd_list.json.
inline std::filesystem::path cmd_list_json_path(distributed::MeshDevice& mesh_device) {
    const char* name = std::getenv("TT_METAL_CMD_LIST_JSON");
    return std::filesystem::path(mesh_device.impl().metal_env().get_rtoptions().get_root_dir()) /
           ((name != nullptr && *name != '\0') ? name : "cmd_list.json");
}

// Sets `key` in the JSON file at `path` to `value` and keeps the file's other keys. Starts from an empty object if the
// file does not exist or does not hold a JSON object.
inline void write_cmd_list_json_key(const std::filesystem::path& path, const std::string& key, nlohmann::json value) {
    nlohmann::json root = nlohmann::json::object();
    if (std::ifstream in(path); in.good()) {
        auto existing = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
        if (existing.is_object()) {
            root = std::move(existing);
        }
    }
    root[key] = std::move(value);
    std::ofstream out(path);
    TT_FATAL(out.good(), "Failed to open {} for writing", path.string());
    out << root.dump(2) << "\n";
}

// The value of `key` in the JSON file at `path`.
inline nlohmann::json read_cmd_list_json_key(const std::filesystem::path& path, const std::string& key) {
    std::ifstream in(path);
    TT_FATAL(in.good(), "Failed to open {} for reading", path.string());
    const nlohmann::json root = nlohmann::json::parse(in);
    TT_FATAL(root.contains(key), "{} has no \"{}\" key", path.string(), key);
    return root.at(key);
}

}  // namespace tt::tt_metal::experimental
