// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_targets.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_time.hpp"

namespace tt::tt_fabric::capture {

namespace {

// Whether the record has any recorded problem: a missing/mismatched chip, a non-FOUND core location (including
// CORE_MISMATCH), or any failed read.
bool has_recorded_problems(const CaptureRecord& record) {
    const auto is_failed = [](const ReadRecord& read) { return read.error.has_value(); };
    const auto has_failed_read = [&](const RouterRecord& router) {
        const auto has_failed_round = [&](const RoundRecord& round) {
            return std::ranges::any_of(round.reads, is_failed);
        };
        return std::ranges::any_of(router.reads, is_failed) || std::ranges::any_of(router.rounds, has_failed_round);
    };
    return std::ranges::any_of(record.chips, [&](const ChipRecord& chip) {
        return chip.location != ChipLocation::FOUND ||
               std::ranges::any_of(chip.routers, [&](const RouterRecord& router) {
                   return router.target.location != CoreLocation::FOUND || has_failed_read(router);
               });
    });
}

}  // namespace

CaptureResult capture_rank(
    const CaptureRequest& request, DeviceReader& reader, const ClusterFacts& facts, CaptureClock& clock) {
    const std::string started_at = visualizer::get_utc_now_iso8601();

    // 1. The manifest: what to read, and which run it's from.
    CapturePlan plan;
    ManifestIdentity identity;
    {
        const ManifestFile manifest = read_manifest_file(request.manifest_path);
        plan = collect_capture_plan(manifest.facts);
        identity = collect_manifest_identity(manifest);
    }  // Let go of the manifest file as its large and we have taken what we need from it.
    const std::filesystem::path run_directory = request.manifest_path.parent_path();
    TT_FATAL(
        run_directory.filename() == identity.run_id,
        "Fabric capture: {} is from run {}, but isn't in that run's folder; capture writes into the run's folder, so "
        "give "
        "it the manifest where fabric init wrote it",
        request.manifest_path.string(),
        identity.run_id);

    // 2. Where each planned chip and router is on the actual cluster.
    const std::vector<ChipTarget> targets = resolve_capture_targets(plan, facts);

    // 3. The capture's files, refused before any device is read if either is already there.
    const CaptureFilePaths paths =
        make_capture_file_paths(run_directory, request.capture_id, identity.mpi_rank, identity.world_size);

    // 4. The rounds first: every router read, its multi-sampled regions and core registers, a few rounds apart, before
    // any core's full read.
    const auto rounds = collect_rounds(plan, targets, reader, clock, request.round_options);

    // 5. Each router in turn: read its core in full, write its rounds' and full read's bytes to the .bin, and keep only
    // its record.
    CaptureBinWriter bin(paths.bin_path);
    std::vector<ChipRecord> chips;
    chips.reserve(targets.size());
    for (size_t chip_index = 0; chip_index < targets.size(); ++chip_index) {
        const ChipTarget& chip = targets[chip_index];
        ChipRecord chip_record{
            .path = chip.path, .asic_id = chip.asic_id, .reader_chip_id = chip.chip, .location = chip.location};
        chip_record.routers.reserve(chip.routers.size());
        for (size_t router_index = 0; router_index < chip.routers.size(); ++router_index) {
            const RouterTarget& router = chip.routers[router_index];
            RouterRecord router_record{.target = router};
            if (router.is_read()) {
                // The core's bytes are only in memory until append_router has written them.
                const CapturedCore core = read_router_core(plan, *chip.chip, router, reader, clock);
                router_record = bin.append_router(router, rounds[chip_index][router_index], core);
            }
            chip_record.routers.push_back(std::move(router_record));
        }
        chips.push_back(std::move(chip_record));
    }

    // 6. The .bin is complete: move it into place, then write the record that describes it, last.
    visualizer::FileDigest finished_bin = bin.finish();
    const CaptureRecord record{
        .manifest = std::move(identity),
        .capture =
            CaptureMetadata{
                .capture_id = request.capture_id,
                .git_sha = request.capture_git_sha,
                .cluster_id = facts.cluster_id,
                .started_at = started_at,
                .finished_at = visualizer::get_utc_now_iso8601(),
                .rounds = request.round_options,
                .discovery_skipped_cores = facts.skipped_cores,
            },
        .bin = std::move(finished_bin),
        .chips = std::move(chips),
    };
    write_capture_record(paths.record_path, record);

    return CaptureResult{
        .paths = paths,
        .outcome = has_recorded_problems(record) ? CaptureOutcome::PROBLEMS_RECORDED : CaptureOutcome::COMPLETE,
    };
}

}  // namespace tt::tt_fabric::capture
