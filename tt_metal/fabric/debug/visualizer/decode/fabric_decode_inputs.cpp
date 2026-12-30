// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_inputs.hpp"

#include <filesystem>
#include <utility>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"

namespace tt::tt_fabric::decode {

namespace {

// Fails unless `capture` was taken from `manifest`.
void check_capture_is_from_manifest(const capture::ManifestFile& manifest, const capture::LoadedCapture& capture) {
    const capture::ManifestIdentity& captured_from = capture.get_record().manifest;
    TT_FATAL(
        captured_from.blake3 == manifest.digest.blake3,
        "Fabric decode: the capture was taken from a manifest with BLAKE3 {} (\"{}\"), but {} has BLAKE3 {}; decode "
        "needs the manifest the capture read",
        captured_from.blake3,
        captured_from.file,
        manifest.path.string(),
        manifest.digest.blake3);
}

}  // namespace

DecodeInputs load_decode_inputs(const DecodeRequest& request) {
    // Read the capture record, and the manifest the request gives, else the one the record names. The record names it
    // by its file name in the run's folder, which the record is in.
    capture::LoadedCapture capture = capture::load_capture(request.capture_record_path);
    std::filesystem::path manifest_path;
    if (request.manifest_path.has_value()) {
        manifest_path = *request.manifest_path;
    } else {
        const std::string& manifest_file = capture.get_record().manifest.file;
        TT_FATAL(
            visualizer::is_single_path_component(manifest_file),
            "Fabric decode: the capture record {} names its manifest \"{}\", which isn't a file name",
            request.capture_record_path.string(),
            manifest_file);
        manifest_path = visualizer::get_run_directory_of_capture_record(request.capture_record_path) / manifest_file;
        TT_FATAL(
            std::filesystem::exists(manifest_path),
            "Fabric decode: {} was captured from {}, which isn't there; give the manifest with --manifest",
            request.capture_record_path.string(),
            manifest_path.string());
    }
    capture::ManifestFile manifest = capture::read_manifest_file(manifest_path);

    // Validate that the capture was taken from the manifest
    check_capture_is_from_manifest(manifest, capture);

    return DecodeInputs{.manifest = std::move(manifest), .capture = std::move(capture)};
}

}  // namespace tt::tt_fabric::decode
