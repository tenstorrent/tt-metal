// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/mesh_workload_runtime_args.hpp>
#include <tt-metalium/experimental/program_preparation.hpp>
#include <fmt/ranges.h>
#include <tt_stl/fmt.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <cstdint>
#include "impl/buffers/buffer_impl.hpp"
#include <tt_metal/impl/program/program_command_sequence.hpp>
#include "distributed/mesh_command_queue_base.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "tt_metal/impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <atomic>

#include <tt_stl/assert.hpp>
#include <tt_stl/small_vector.hpp>
#include "tt-metalium/memory/buffer/buffer.hpp"
#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include "tt-metalium/workload/legacy/kernel_types.hpp"
#include "tt-metalium/vocabulary/mesh_coord.hpp"
#include "tt-metalium/mesh/mesh_device.hpp"
#include "mesh_workload_impl.hpp"
#include "program/program_device_map.hpp"
#include "program/program_impl.hpp"
#include "tt-metalium/workload/program.hpp"
#include "tt_metal/impl/program/program_impl.hpp"
#include "impl/buffers/semaphore.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/lightmetal/host_api_capture_helpers.hpp"
#include "impl/program/slow_dispatch.hpp"
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "llrt/tt_cluster.hpp"
#include "tt-metalium/mesh/sub_device_types.hpp"
#include "tt_metal/impl/dispatch/device_command.hpp"

#include <tt-umd/types/core_coordinates.hpp>
#include <impl/dispatch/dispatch_core_manager.hpp>
#include <impl/dispatch/dispatch_mem_map.hpp>

namespace tt::tt_metal {
class IDevice;
class Kernel;
enum class HalProgrammableCoreType;
}  // namespace tt::tt_metal

namespace {
uint64_t get_next_counter() {
    static std::atomic<uint64_t> workload_counter = 0;
    return workload_counter++;
}
}  // namespace

namespace tt::tt_metal::distributed {

namespace {

// Returns an intersecting range from `programs` if it exists, otherwise returns std::nullopt.
std::optional<MeshCoordinateRange> find_intersection(
    const std::unordered_map<MeshCoordinateRange, Program>& programs, const MeshCoordinateRange& range) {
    for (const auto& [program_range, _] : programs) {
        if (program_range.intersects(range)) {
            return program_range;
        }
    }
    return std::nullopt;
}

}  // namespace

MeshWorkloadImpl::MeshWorkloadImpl() : id(get_next_counter()) {}

MeshWorkloadImpl::~MeshWorkloadImpl() = default;

MeshWorkloadImpl::FinalizedMetadata& MeshWorkloadImpl::get_finalized_metadata() {
    TT_ASSERT(finalized_metadata_.has_value());
    return *finalized_metadata_;
}

void MeshWorkloadImpl::set_finalized(uint32_t max_program_kernels_sizeB, int mesh_device_id) {
    TT_ASSERT(!is_finalized());
    FinalizedMetadata metadata{
        .max_program_kernels_sizeB = max_program_kernels_sizeB, .mesh_device_id = mesh_device_id};
    for (auto& [device_range, program] : programs_) {
        auto& program_impl = program.impl();
        metadata.num_program_devices += device_range.shape().mesh_size();
        metadata.runs_on_noc_multicast_only_cores |= program_impl.runs_on_noc_multicast_only_cores();

        const auto& program_config_sizes = program_impl.get_program_config_sizes();
        if (metadata.program_config_sizes.empty()) {
            metadata.program_config_sizes = program_config_sizes;
        } else {
            TT_FATAL(
                metadata.program_config_sizes.size() == program_config_sizes.size(),
                "Expected config sizes to be identical across all programs in a MeshWorkload.");
            for (size_t i = 0; i < metadata.program_config_sizes.size(); i++) {
                TT_FATAL(
                    metadata.program_config_sizes[i] == program_config_sizes[i],
                    "Expected config sizes to be identical across all programs in a MeshWorkload.");
            }
        }

        if (!program_impl.get_per_core_cross_node_dfbs().empty()) {
            metadata.cross_node_program_ids.push_back(program_impl.get_id());
        }
    }
    finalized_metadata_ = std::move(metadata);
    // Drop sub-device lookups made before the programs were final.
    sub_device_ids_by_mesh_and_manager_.clear();
}

void MeshWorkloadImpl::add_program(const MeshCoordinateRange& device_range, Program&& program) {
    TT_FATAL(!is_finalized(), "Cannot add programs to a MeshWorkload after it has been finalized.");
    auto potential_intersection = find_intersection(programs_, device_range);
    TT_FATAL(
        !potential_intersection,
        "Program range {} overlaps with the previously added range {}",
        device_range,
        *potential_intersection);
    programs_[device_range] = std::move(program);
}

namespace {
// Whether `per_device` holds the per-device args of `program`: set for it, and, for a program whose program-level
// sets drop per-device values (one created from a ProgramSpec), not taken over by another workload entry since (the
// program moved away and back), which would have taken the drops recorded meanwhile.
bool holds_program(const PerDeviceRuntimeArgs& per_device, const Program& program) {
    const auto& program_impl = program.impl();
    if (per_device.program_id != program_impl.get_id()) {
        return false;
    }
    return !program_impl.created_from_spec() || per_device.owner == program_impl.per_device_run_arg_drops().owner;
}
std::atomic<uint64_t> next_per_device_owner{1};
}  // namespace

uint32_t coordinate_index_in_range(const MeshCoordinateRange& range, const MeshCoordinate& coord) {
    TT_FATAL(range.contains(coord), "Coordinate {} is not in range {}", coord, range);
    const auto shape = range.shape();
    uint32_t index = 0;
    for (size_t dim = 0; dim < coord.dims(); ++dim) {
        index = index * shape[dim] + (coord[dim] - range.start_coord()[dim]);
    }
    return index;
}

std::vector<ResolvedPerDeviceRuntimeArgsField> resolve_per_device_runtime_args(
    const PerDeviceRuntimeArgs& per_device_args, const ProgramCommandSequence& sequence) {
    std::vector<ResolvedPerDeviceRuntimeArgsField> resolved;
    resolved.reserve(per_device_args.fields.size());
    for (const auto& field : per_device_args.fields) {
        if (field->core.has_value()) {
            const auto it =
                sequence.unique_rta_locations.find(unique_rta_slot_key(field->kernel, field->core->x, field->core->y));
            TT_FATAL(
                it != sequence.unique_rta_locations.end(),
                "Per-device runtime args: kernel {} has no runtime args on core {} in the program's commands (set the "
                "program's runtime args there before its first enqueue)",
                field->kernel,
                *field->core);
            resolved.push_back({it->second + field->first_word, field.get()});
        } else {
            const auto it = sequence.common_rta_locations.find(field->kernel);
            TT_FATAL(
                it != sequence.common_rta_locations.end() && !it->second.empty(),
                "Per-device runtime args: kernel {} has no common runtime args in the program's commands",
                field->kernel);
            for (uint32_t* location : it->second) {
                resolved.push_back({location + field->first_word, field.get()});
            }
        }
    }
    return resolved;
}

const std::vector<ResolvedPerDeviceRuntimeArgsField>& resolve_per_device_runtime_args_cached(
    const PerDeviceRuntimeArgs& per_device_args, const ProgramCommandSequence& sequence) {
    auto& cache = per_device_args.resolved_cache;
    if (cache.assembly_id != sequence.assembly_id || cache.generation != per_device_args.generation ||
        cache.assembly_id == 0) {
        cache.resolved = resolve_per_device_runtime_args(per_device_args, sequence);
        cache.assembly_id = sequence.assembly_id;
        cache.generation = per_device_args.generation;
    }
    return cache.resolved;
}

std::shared_ptr<const PerDeviceRuntimeArgs> snapshot_per_device_runtime_args(
    const PerDeviceRuntimeArgs& per_device_args) {
    auto snapshot = std::make_shared<PerDeviceRuntimeArgs>();
    snapshot->program_id = per_device_args.program_id;
    snapshot->fields.reserve(per_device_args.fields.size());
    for (const auto& field : per_device_args.fields) {
        snapshot->fields.push_back(std::make_unique<PerDeviceRuntimeArgsField>(field->values_only()));
    }
    return snapshot;
}

void per_device_runtime_args_patches(
    const std::vector<ResolvedPerDeviceRuntimeArgsField>& resolved,
    uint32_t coord_index,
    std::vector<RtaPatch>& patches,
    bool committed) {
    patches.clear();
    patches.reserve(resolved.size());
    for (const auto& [location, field] : resolved) {
        const auto& values = committed ? field->committed_values : field->values;
        const bool present = (committed ? field->committed_present : field->present)[coord_index] != 0;
        patches.push_back(
            {location,
             present ? values.data() + static_cast<size_t>(coord_index) * field->num_words : location,
             field->num_words});
    }
}

namespace {
void validate_per_device_runtime_args_mode() {
    TT_FATAL(
        !LightMetalCaptureContext::get().is_tracing(),
        "Per-device runtime args are not supported during light-metal capture");
}
}  // namespace

namespace {
// The kernel's runtime args words on `core` (its common args when nullopt) that a per-device field may cover.
uint32_t per_device_runtime_args_words(
    Kernel& kernel, KernelHandle kernel_handle, const std::optional<CoreCoord>& core) {
    if (core.has_value()) {
        TT_FATAL(
            kernel.is_on_logical_core(*core),
            "Per-device runtime args: kernel {} is not placed on core {}",
            kernel_handle,
            *core);
        return static_cast<uint32_t>(kernel.logical_runtime_arg_count(*core));
    }
    const auto& common = kernel.common_runtime_args();
    return common.size() > kernel.watcher_count_word_offset()
               ? static_cast<uint32_t>(common.size() - kernel.watcher_count_word_offset())
               : 0;
}

void check_per_device_field_bounds(
    uint32_t logical_words,
    KernelHandle kernel_handle,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words) {
    TT_FATAL(num_words > 0, "Per-device runtime args: a field needs at least one word");
    TT_FATAL(
        first_word <= logical_words && num_words <= logical_words - first_word,
        "Per-device runtime args: words [{}, {}) of kernel {}{} lie outside its {} runtime args (set the program's "
        "runtime args first)",
        first_word,
        first_word + num_words,
        kernel_handle,
        core.has_value() ? fmt::format(" on core {}", *core) : std::string(" common"),
        logical_words);
}

// The field at `first_word` of its slot, or null when there is none; fails on another length or an overlap with a
// neighbouring field. A hash lookup and a binary search over the slot's fields.
PerDeviceRuntimeArgsField* find_per_device_field(
    const PerDeviceRuntimeArgs& per_device,
    KernelHandle kernel_handle,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words) {
    const auto slot_it = per_device.fields_by_slot.find({kernel_handle, core});
    if (slot_it == per_device.fields_by_slot.end()) {
        return nullptr;
    }
    const auto& slot = slot_it->second;
    const auto it = std::lower_bound(slot.begin(), slot.end(), first_word, [](const auto* field, uint32_t word) {
        return field->first_word < word;
    });
    auto check_disjoint = [&](const PerDeviceRuntimeArgsField& field) {
        TT_FATAL(
            first_word + num_words <= field.first_word || field.first_word + field.num_words <= first_word,
            "Per-device runtime args: words [{}, {}) of kernel {} overlap the field at words [{}, {})",
            first_word,
            first_word + num_words,
            kernel_handle,
            field.first_word,
            field.first_word + field.num_words);
    };
    if (it != slot.end()) {
        if ((*it)->first_word == first_word) {
            TT_FATAL(
                (*it)->num_words == num_words,
                "Per-device runtime args: the field at word {} of kernel {} has {} words, not {}",
                first_word,
                kernel_handle,
                (*it)->num_words,
                num_words);
            return *it;
        }
        check_disjoint(**it);
    }
    if (it != slot.begin()) {
        check_disjoint(**std::prev(it));
    }
    return nullptr;
}
}  // namespace

std::pair<Program*, PerDeviceRuntimeArgs*> MeshWorkloadImpl::per_device_target(
    const MeshCoordinateRange& program_range, bool metal2) {
    validate_per_device_runtime_args_mode();
    const auto program_it = programs_.find(program_range);
    TT_FATAL(
        program_it != programs_.end(),
        "Per-device runtime args: the MeshWorkload has no program on range {}",
        program_range);
    auto& program = program_it->second;
    const bool is_metal2 = program.impl().has_metal2_registry() || program.impl().created_from_spec();
    TT_FATAL(
        is_metal2 == metal2,
        "{}",
        metal2 ? "MeshWorkload::update_program_run_args_for_device requires a Metal 2.0 (ProgramSpec) program"
               : "Metal 2.0 (ProgramSpec) programs set per-device values of named run args with "
                 "MeshWorkload::update_program_run_args_for_device");
    TT_FATAL(
        !program_range.wraparound_shape().has_value(),
        "Per-device runtime args are not supported for wraparound program ranges ({})",
        program_range);
    const auto per_device_it = per_device_runtime_args_.find(program_range);
    if (per_device_it == per_device_runtime_args_.end() || per_device_it->second.fields.empty()) {
        return {&program, nullptr};
    }
    TT_FATAL(
        holds_program(per_device_it->second, program),
        "Per-device runtime args of range {} were set for another program, or the program was moved to another "
        "workload that set per-device args of it",
        program_range);
    return {&program, &per_device_it->second};
}

PerDeviceRuntimeArgsField* MeshWorkloadImpl::find_per_device_runtime_args_field(
    const MeshCoordinateRange& program_range,
    KernelHandle kernel_handle,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words,
    bool metal2) {
    const auto [program, per_device] = per_device_target(program_range, metal2);
    TT_FATAL(num_words > 0, "Per-device runtime args: a field needs at least one word");
    const auto kernel = program->impl().get_kernel(kernel_handle);
    TT_FATAL(
        kernel != nullptr,
        "Per-device runtime args: the program on range {} has no kernel {}",
        program_range,
        kernel_handle);
    check_per_device_field_bounds(
        per_device_runtime_args_words(*kernel, kernel_handle, core), kernel_handle, core, first_word, num_words);
    return per_device != nullptr ? find_per_device_field(*per_device, kernel_handle, core, first_word, num_words)
                                 : nullptr;
}

PerDeviceRuntimeArgsField& MeshWorkloadImpl::add_per_device_runtime_args_field(
    Program& program,
    const MeshCoordinateRange& program_range,
    KernelHandle kernel_handle,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words,
    bool metal2) {
    auto& per_device = per_device_runtime_args_[program_range];
    if (per_device.fields.empty()) {
        per_device.program_id = program.impl().get_id();
        per_device.owner = next_per_device_owner.fetch_add(1, std::memory_order_relaxed);
        program.impl().reset_per_device_run_arg_drops(per_device.owner);
    }
    const size_t num_coords = program_range.shape().mesh_size();
    auto field = std::make_unique<PerDeviceRuntimeArgsField>();
    field->kernel = kernel_handle;
    field->core = core;
    field->first_word = first_word;
    field->num_words = num_words;
    field->values.assign(num_coords * num_words, 0);
    field->present.assign(num_coords, 0);
    field->dirty = true;
    if (metal2) {
        // A program-level set or update of this arg now drops its per-device values.
        program.impl().track_per_device_run_arg({kernel_handle, core, first_word});
    }
    auto& slot = per_device.fields_by_slot[{kernel_handle, core}];
    slot.insert(
        std::lower_bound(
            slot.begin(),
            slot.end(),
            first_word,
            [](const auto* existing, uint32_t word) { return existing->first_word < word; }),
        field.get());
    per_device.fields.push_back(std::move(field));
    per_device.generation++;
    per_device.dirty = true;
    return *per_device.fields.back();
}

PerDeviceRuntimeArgsField& MeshWorkloadImpl::per_device_runtime_args_field(
    const MeshCoordinateRange& program_range,
    KernelHandle kernel_handle,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words,
    bool metal2) {
    if (auto* existing =
            find_per_device_runtime_args_field(program_range, kernel_handle, core, first_word, num_words, metal2)) {
        return *existing;
    }
    return add_per_device_runtime_args_field(
        programs_.at(program_range), program_range, kernel_handle, core, first_word, num_words, metal2);
}

void MeshWorkloadImpl::set_per_device_runtime_args(
    const MeshCoordinateRange& program_range,
    const MeshCoordinate& device,
    KernelHandle kernel,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    ttsl::Span<const uint32_t> values) {
    TT_FATAL(
        program_range.contains(device), "Per-device runtime args: device {} is not in range {}", device, program_range);
    auto& field =
        per_device_runtime_args_field(program_range, kernel, core, first_word, static_cast<uint32_t>(values.size()));
    const uint32_t index = coordinate_index_in_range(program_range, device);
    std::copy(values.begin(), values.end(), field.values.begin() + static_cast<size_t>(index) * field.num_words);
    field.present[index] = 1;
    field.dirty = true;
    per_device_runtime_args_.at(program_range).dirty = true;
}

void MeshWorkloadImpl::set_per_device_runtime_args(
    const MeshCoordinateRange& program_range,
    KernelHandle kernel,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words,
    ttsl::Span<const uint32_t> values_in_range_order) {
    TT_FATAL(
        values_in_range_order.size() == program_range.shape().mesh_size() * num_words,
        "Per-device runtime args: expected {} values ({} devices x {} words), got {}",
        program_range.shape().mesh_size() * num_words,
        program_range.shape().mesh_size(),
        num_words,
        values_in_range_order.size());
    auto& field = per_device_runtime_args_field(program_range, kernel, core, first_word, num_words);
    std::copy(values_in_range_order.begin(), values_in_range_order.end(), field.values.begin());
    std::fill(field.present.begin(), field.present.end(), 1);
    field.dirty = true;
    per_device_runtime_args_.at(program_range).dirty = true;
}

void MeshWorkloadImpl::set_device_specific_runtime_args(
    const MeshCoordinateRange& program_range, const DeviceSpecificRuntimeArgs& run) {
    auto* field = find_per_device_runtime_args_field(
        program_range, run.kernel, run.core, run.first_word, run.num_words, /*metal2=*/true);
    if (field == nullptr) {
        // Untracked: no run arg covers these words, so a program-level update of the run args never drops them alone.
        field = &add_per_device_runtime_args_field(
            programs_.at(program_range),
            program_range,
            run.kernel,
            run.core,
            run.first_word,
            run.num_words,
            /*metal2=*/false);
    }
    std::ranges::copy(run.values_in_range_order, field->values.begin());
    std::ranges::fill(field->present, 1);
    field->dirty = true;
    per_device_runtime_args_.at(program_range).dirty = true;
}

void MeshWorkloadImpl::clear_per_device_runtime_args(
    const MeshCoordinateRange& program_range,
    const MeshCoordinate& device,
    KernelHandle kernel,
    const std::optional<CoreCoord>& core,
    uint32_t first_word) {
    TT_FATAL(
        program_range.contains(device), "Per-device runtime args: device {} is not in range {}", device, program_range);
    auto it = per_device_runtime_args_.find(program_range);
    if (it == per_device_runtime_args_.end()) {
        return;
    }
    const auto slot_it = it->second.fields_by_slot.find({kernel, core});
    if (slot_it == it->second.fields_by_slot.end()) {
        return;
    }
    const auto& slot = slot_it->second;
    const auto field_it = std::lower_bound(slot.begin(), slot.end(), first_word, [](const auto* field, uint32_t word) {
        return field->first_word < word;
    });
    if (field_it != slot.end() && (*field_it)->first_word == first_word) {
        (*field_it)->present[coordinate_index_in_range(program_range, device)] = 0;
        (*field_it)->dirty = true;
        it->second.dirty = true;
    }
}

void MeshWorkloadImpl::apply_run_arg_drops(
    const MeshCoordinateRange& program_range, PerDeviceRuntimeArgs& per_device, Program& program) {
    auto& drops = program.impl().per_device_run_arg_drops();
    if (!drops.any_pending()) {
        return;
    }
    for (auto& field : per_device.fields) {
        if (drops.drop_all || drops.pending.contains({field->kernel, field->core, field->first_word})) {
            std::fill(field->present.begin(), field->present.end(), 0);
            field->dirty = true;
            per_device.dirty = true;
        }
    }
    drops.drop_all = false;
    drops.pending.clear();
    const auto runs = device_specific_runtime_args_.find(program_range);
    if (runs == device_specific_runtime_args_.end()) {
        return;
    }
    for (const auto& run : runs->second) {
        set_device_specific_runtime_args(program_range, run);
    }
}

namespace {
// Whether the field's effective values (which devices have one, and theirs) equal its last commit.
bool equals_committed(const PerDeviceRuntimeArgsField& field) {
    if (field.present != field.committed_present) {
        return false;
    }
    for (size_t index = 0; index < field.present.size(); index++) {
        if (field.present[index] != 0 && !std::equal(
                                             field.values.begin() + index * field.num_words,
                                             field.values.begin() + (index + 1) * field.num_words,
                                             field.committed_values.begin() + index * field.num_words)) {
            return false;
        }
    }
    return true;
}

// Commits `field`'s values, writing only the devices whose words changed: threads that read the committed values (the
// dispatch workers) keep the cache lines of the others.
void commit_changed_devices(PerDeviceRuntimeArgsField& field) {
    if (field.committed_values.size() != field.values.size() ||
        field.committed_present.size() != field.present.size()) {
        field.committed_values = field.values;
        field.committed_present = field.present;
        return;
    }
    for (size_t index = 0; index < field.present.size(); index++) {
        if (field.committed_present[index] != field.present[index]) {
            field.committed_present[index] = field.present[index];
        }
        const auto values = field.values.begin() + index * field.num_words;
        const auto committed = field.committed_values.begin() + index * field.num_words;
        if (!std::equal(values, values + field.num_words, committed)) {
            std::copy_n(values, field.num_words, committed);
        }
    }
}
}  // namespace

void MeshWorkloadImpl::apply_per_device_run_arg_drops(const MeshCoordinateRange& program_range) {
    const auto it = per_device_runtime_args_.find(program_range);
    const auto program_it = programs_.find(program_range);
    if (it != per_device_runtime_args_.end() && program_it != programs_.end() &&
        holds_program(it->second, program_it->second)) {
        apply_run_arg_drops(program_range, it->second, program_it->second);
    }
}

void MeshWorkloadImpl::set_per_device_named_runtime_args(
    const MeshCoordinateRange& program_range,
    const MeshCoordinate& device,
    ttsl::Span<const NamedArgWords> args,
    ttsl::Span<const uint32_t> words) {
    TT_FATAL(
        program_range.contains(device), "Per-device runtime args: device {} is not in range {}", device, program_range);
    if (args.empty()) {
        return;
    }
    auto [program, per_device] = per_device_target(program_range, /*metal2=*/true);
    // All or nothing: check every arg before anything changes (no entry, ownership or drops yet). The fields found
    // are kept for the set below (null: added there); fields are neither added nor removed in between.
    const auto& program_impl = program->impl();
    std::optional<KernelHandle> kernel_handle;
    std::shared_ptr<Kernel> kernel;
    uint32_t common_words = 0;
    ttsl::SmallVector<PerDeviceRuntimeArgsField*, 8> fields;
    fields.reserve(args.size());
    for (const auto& arg : args) {
        TT_FATAL(arg.offset + arg.num_words <= words.size(), "Per-device runtime args: arg words out of range");
        if (kernel_handle != arg.kernel) {
            kernel = program_impl.get_kernel(arg.kernel);
            TT_FATAL(
                kernel != nullptr,
                "Per-device runtime args: the program on range {} has no kernel {}",
                program_range,
                arg.kernel);
            kernel_handle = arg.kernel;
            common_words = per_device_runtime_args_words(*kernel, arg.kernel, std::nullopt);
        }
        check_per_device_field_bounds(
            arg.core.has_value() ? per_device_runtime_args_words(*kernel, arg.kernel, arg.core) : common_words,
            arg.kernel,
            arg.core,
            arg.first_word,
            arg.num_words);
        fields.push_back(
            per_device != nullptr
                ? find_per_device_field(*per_device, arg.kernel, arg.core, arg.first_word, arg.num_words)
                : nullptr);
    }
    // Drops recorded by earlier program-level sets / updates apply before these values, never to them.
    if (per_device != nullptr) {
        apply_run_arg_drops(program_range, *per_device, *program);
    }
    const uint32_t index = coordinate_index_in_range(program_range, device);
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& arg = args[i];
        PerDeviceRuntimeArgsField* field = fields[i];
        if (field == nullptr && per_device != nullptr) {
            // Added by an earlier arg of this call (the same arg listed twice), or not there yet.
            field = find_per_device_field(*per_device, arg.kernel, arg.core, arg.first_word, arg.num_words);
        }
        if (field == nullptr) {
            field = &add_per_device_runtime_args_field(
                *program, program_range, arg.kernel, arg.core, arg.first_word, arg.num_words, /*metal2=*/true);
            per_device = &per_device_runtime_args_.at(program_range);
        }
        std::copy_n(
            words.begin() + arg.offset,
            arg.num_words,
            field->values.begin() + static_cast<size_t>(index) * field->num_words);
        field->present[index] = 1;
        field->dirty = true;
    }
    per_device->dirty = true;
}

const PerDeviceRuntimeArgs* MeshWorkloadImpl::per_device_runtime_args(
    const MeshCoordinateRange& program_range, bool commit_changed_devices_only) {
    if (per_device_runtime_args_.empty()) {
        return nullptr;
    }
    const auto it = per_device_runtime_args_.find(program_range);
    if (it == per_device_runtime_args_.end()) {
        return nullptr;
    }
    validate_per_device_runtime_args_mode();
    const auto program_it = programs_.find(program_range);
    TT_FATAL(
        program_it != programs_.end() && holds_program(it->second, program_it->second),
        "Per-device runtime args of range {} were set for a program that is no longer there (the program was replaced "
        "or moved out of the MeshWorkload, or moved to another workload that set per-device args of it)",
        program_range);
    auto& per_device = it->second;
    auto& program = program_it->second;
    apply_run_arg_drops(program_range, per_device, program);
    if (!per_device.dirty) {
        return &per_device;
    }
    per_device.dirty = false;
    // Fields no device has a value of only cost patching work: remove them (the program stops tracking them, and the
    // next per-device set of the arg adds the field again).
    const auto unused = std::remove_if(per_device.fields.begin(), per_device.fields.end(), [&](const auto& field) {
        if (!field->dirty ||
            std::find(field->present.begin(), field->present.end(), uint8_t{1}) != field->present.end()) {
            return false;
        }
        program.impl().untrack_per_device_run_arg({field->kernel, field->core, field->first_word});
        // Drop the field from the index now: remove_if may destroy it once this returns.
        const auto slot_it = per_device.fields_by_slot.find({field->kernel, field->core});
        TT_ASSERT(slot_it != per_device.fields_by_slot.end(), "Per-device runtime args index out of sync");
        std::erase(slot_it->second, field.get());
        if (slot_it->second.empty()) {
            per_device.fields_by_slot.erase(slot_it);
        }
        return true;
    });
    if (unused != per_device.fields.end()) {
        per_device.fields.erase(unused, per_device.fields.end());
        per_device.generation++;
    }
    if (per_device.fields.empty()) {
        // Nothing per device is left: the range enqueues as a plain program again, and the program at it may be
        // replaced. The entry's caches go with it.
        per_device_runtime_args_.erase(it);
        return nullptr;
    }
    // Commit: a new values version only when the effective values differ from the last commit, so setting the same
    // values again keeps every cached per-device command image. Only fields set or dropped since then are compared.
    bool changed = false;
    for (auto& field : per_device.fields) {
        if (!field->dirty) {
            continue;
        }
        field->dirty = false;
        if (equals_committed(*field)) {
            continue;
        }
        if (commit_changed_devices_only) {
            commit_changed_devices(*field);
        } else {
            field->committed_values = field->values;
            field->committed_present = field->present;
        }
        changed = true;
    }
    if (changed) {
        per_device.values_version++;
    }
    return &per_device;
}

namespace {
bool uses_fd_program_configs(MetalEnvImpl& env) { return env.get_rtoptions().get_fast_dispatch(); }
}  // namespace

void MeshWorkloadImpl::compile_program(const MeshCoordinateRange& device_range, MeshDevice* mesh_device) {
    auto& program = programs_.at(device_range);
    program.impl().compile_and_allocate(mesh_device, false);
}

void MeshWorkloadImpl::queue_builds(MeshDevice* mesh_device) {
    for (auto& [device_range, program] : programs_) {
        program.impl().queue_builds(mesh_device);
    }
}

void MeshWorkloadImpl::compile(MeshDevice* mesh_device) {
    if (is_finalized()) {
        const int finalized_mesh_device_id = get_finalized_metadata().mesh_device_id;
        TT_FATAL(
            finalized_mesh_device_id == mesh_device->id(),
            "MeshWorkload was finalized for MeshDevice {} and cannot be compiled for MeshDevice {}. Reusing "
            "MeshWorkloads across MeshDevices is currently not supported.",
            finalized_mesh_device_id,
            mesh_device->id());
    }
    // Multi-Step Compile:
    // 1. Compile Kernel Binaries
    // 2. Allocate and Validate CBs
    // 3. Finalize: Compute relative offsets for all data structures in L1
    // 4. In fast dispatch, check the kernel-config block fits the KERNEL_CONFIG window
    // This runs on every enqueue, not just the first. Once the workload has been finalized its
    // programs are already compiled and laid out, so compile_program is a flag check per program;
    // handing those to the thread pool costs a worker wake-up and a join for no work. Only the
    // first compile of a multi-program workload does enough to be worth parallelizing.
    if (programs_.size() == 1 || this->is_finalized()) {
        // Compile from main thread for homogeneous workloads
        for (auto& [device_range, _] : programs_) {
            this->compile_program(device_range, mesh_device);
        }
    } else {
        for (auto& [device_range, _] : programs_) {
            // Multi-Threaded Compile: Useful for heterogeneous MeshWorkloads
            mesh_device->enqueue_to_thread_pool(
                [device_range, mesh_device, this]() { this->compile_program(device_range, mesh_device); });
        }
        mesh_device->wait_for_thread_pool();
    }
    if (uses_fd_program_configs(mesh_device->impl().metal_env())) {
        finalize_offsets(mesh_device);
    } else {
        // Slow dispatch lays out and launches each program on its own and finds its kernels by their own handles, so
        // the workload-wide layout, which tags each program's kernel groups with its device range, is fast dispatch's.
        fits_kernel_config_window_ = true;
        for (auto& [_, program] : programs_) {
            program.impl().finalize_offsets(mesh_device);
            fits_kernel_config_window_ &= tt::tt_metal::detail::ProgramImpl::fits_kernel_config_window(
                mesh_device->impl().get_context_id(), mesh_device, program.impl());
        }
    }
    for (auto& [device_range, program] : programs_) {
        if (!device_specific_runtime_args_.contains(device_range)) {
            install_device_specific_runtime_args(device_range, program, *mesh_device);
        }
    }
    // Fast dispatch runs the whole block from the KERNEL_CONFIG window; slow dispatch checks the block at launch, where
    // it knows whether the Tensix binaries run from a kernel config buffer. Checked on every compile, not only the
    // first, so that a finalized workload that does not fit keeps failing, and against the mode now rather than at
    // finalize, since DispatchContext switches it at runtime. A workload that fits costs one bool test.
    if (!fits_kernel_config_window_ && uses_fd_program_configs(mesh_device->impl().metal_env())) {
        throw_kernel_config_window_overflow(mesh_device);
    }
}

void MeshWorkloadImpl::install_device_specific_runtime_args(
    const MeshCoordinateRange& program_range, Program& program, MeshDevice& mesh_device) {
    auto runs = program.impl().device_specific_runtime_args(program_range);
    TT_FATAL(
        runs.empty() || ArePerDeviceRuntimeArgsSupported(mesh_device, program_range),
        "The Program on range {} has runtime args that differ per device (for example fabric connection args). This "
        "range does not support per-device runtime args (a wraparound range, light-metal capture or an emulator). "
        "Hint: give each device its own Program (a 1x1 range)",
        program_range);
    for (const auto& run : runs) {
        set_device_specific_runtime_args(program_range, run);
    }
    device_specific_runtime_args_.emplace(program_range, std::move(runs));
}

void MeshWorkloadImpl::load_binaries(MeshCommandQueue& mesh_cq) {
    // Load binaries for all programs to their respective devices in
    // the Mesh. Only done when the MeshWorkload is enqueued for the first
    // time.
    auto* mesh_device = mesh_cq.device();
    if (!program_binary_status_.empty()) {
        TT_FATAL(
            program_binary_status_.contains(mesh_device->id()),
            "Reusing MeshWorkloads across MeshDevices is currently not supported.");
        TT_FATAL(
            program_binary_status_.at(mesh_device->id()) == ProgramBinaryStatus::Committed,
            "Expected Program Binaries to be committed to DRAM.");
    } else {
        // Allocate kernel binary buffers of max size across all devices, to ensure we have lock step allocation.
        uint32_t max_kernel_bin_buf_size = 0;
        for (auto& [device_range, program] : programs_) {
            uint32_t curr_kernel_bin_size =
                program.impl().get_program_transfer_info().binary_data.size() * sizeof(uint32_t);
            max_kernel_bin_buf_size = std::max(max_kernel_bin_buf_size, curr_kernel_bin_size);
        }
        // In production cases, max_kernel_bin_buf_size will always be non-zero (programs have kernels). This check is
        // primarily for test workloads, where a program may not have an attached kernel.
        if (max_kernel_bin_buf_size) {
            // We can't load while capturing a trace, it needs to already be in program cache.
            const bool is_capturing_trace = mesh_cq.trace_id().has_value();
            TT_FATAL(
                !is_capturing_trace,
                "Cannot load new binaries during trace capture."
                "This program is not yet in program cache. Warm up before capturing a trace."
                "See the operation's hash signature for arguments that must match.");
            // Allocate a MeshBuffer for kernel binaries on each device. This buffer is replicated along the MeshDevice
            // and matches the max kernel binary size across programs.
            DeviceLocalBufferConfig device_local_kernel_bin_buf_config = {
                .page_size = HostMemDeviceCommand::PROGRAM_PAGE_SIZE,
                .buffer_type = BufferType::DRAM,
                .bottom_up = false,
            };
            ReplicatedBufferConfig global_kernel_bin_buf_config = {
                .size = max_kernel_bin_buf_size,
            };
            // Cache hits normally reuse an initialized workload, but initialization is lazy: a cached workload whose
            // first enqueue did not reach this point can still allocate its kernel binary buffer on a later hit. Tag
            // the allocation at its source so program-cache filtering does not depend on which dispatch path got here.
            // Preserve the richer op-specific context installed by TTNN on the normal cache-miss path.
            std::optional<AllocationContextGuard> program_cache_context;
            if (!current_allocation_context().starts_with(kProgramCacheAllocationContextPrefix)) {
                program_cache_context.emplace(std::string(kProgramCacheAllocationContextPrefix) + " kernel binaries");
            }
            kernel_bin_buf_ =
                MeshBuffer::create(global_kernel_bin_buf_config, device_local_kernel_bin_buf_config, mesh_device);
            MeshCommandQueueBase::ScopedProgramBinaryUpload program_binary_upload;
            // Dispatch reads only a kernel binary view's address and page layout, the same on every device, so build
            // the views on any local device. Allocating kernel_bin_buf_ above already required one.
            Device* view_device = mesh_device->impl().get_devices().front();
            // Iterate over the sub-grids and EnqueueWriteMeshBuffer to each sub-grid that runs an individual program
            for (auto& [device_range, program] : this->programs_) {
                std::size_t kernel_bin_size =
                    program.impl().get_program_transfer_info().binary_data.size() * sizeof(uint32_t);
                global_kernel_bin_buf_config.size = kernel_bin_size;
                auto kernel_bin_buf_view = MeshBuffer::create(
                    global_kernel_bin_buf_config,
                    device_local_kernel_bin_buf_config,
                    mesh_device,
                    kernel_bin_buf_->address());

                mesh_cq.enqueue_write_shard_to_sub_grid(
                    *kernel_bin_buf_view,
                    program.impl().get_program_transfer_info().binary_data.data(),
                    device_range,
                    false);

                std::shared_ptr<Buffer> buffer_view = BufferImpl::create(
                    view_device,
                    kernel_bin_buf_->address(),
                    kernel_bin_size,
                    HostMemDeviceCommand::PROGRAM_PAGE_SIZE,
                    BufferType::DRAM,
                    std::nullopt,
                    false);
                program.impl().set_kernels_bin_buffer(*mesh_device, buffer_view);
            }
        }
        set_program_binary_status(mesh_device->id(), ProgramBinaryStatus::InFlight);
    }
}

std::shared_ptr<MeshBuffer> MeshWorkloadImpl::prepare_for_command_list(MeshCommandQueue& mesh_cq) {
    auto* mesh_device = mesh_cq.device();
    TT_FATAL(mesh_device != nullptr, "Cannot prepare a MeshWorkload using a command queue without a MeshDevice");
    TT_FATAL(!programs_.empty(), "Cannot prepare an empty MeshWorkload for a command list");

    for (const auto& [device_range, program] : programs_) {
        TT_FATAL(
            program.impl().created_from_spec(),
            "Command lists only support Metal 2.0 programs; program {} on mesh range {} was not created from a "
            "ProgramSpec",
            program.impl().get_id(),
            device_range);
    }

    compile(mesh_device);
    check_circular_buffers_bound();
    // Before any binaries are written, as when enqueued.
    check_single_sub_device(mesh_device);

    const ProgramBinaryStatus binary_status = get_program_binary_status(mesh_device->id());
    TT_FATAL(
        binary_status != ProgramBinaryStatus::InFlight,
        "Cannot prepare MeshWorkload {} for a command list while its kernel binaries are in flight",
        id);

    if (binary_status == ProgramBinaryStatus::NotSent) {
        load_binaries(mesh_cq);
        mesh_cq.finish();
        set_program_binary_status(mesh_device->id(), ProgramBinaryStatus::Committed);
    }

    generate_dispatch_commands(mesh_cq);
    return kernel_bin_buf_;
}

ProgramBinaryStatus MeshWorkloadImpl::get_program_binary_status(std::size_t mesh_id) const {
    if (program_binary_status_.contains(mesh_id)) {
        return program_binary_status_.at(mesh_id);
    }
    return ProgramBinaryStatus::NotSent;
}

void MeshWorkloadImpl::set_program_binary_status(std::size_t mesh_id, ProgramBinaryStatus status) {
    program_binary_status_[mesh_id] = status;
}

void MeshWorkloadImpl::generate_dispatch_commands(MeshCommandQueue& mesh_cq) {
    // Generate Dispatch Commands for each Program in the MeshWorkload.
    // These commands will be updated based on MeshDevice state when the
    // workload is enqueued.
    auto* mesh_device = mesh_cq.device();
    uint32_t prefetcher_cache_sizeB = mesh_device->impl().metal_context().dispatch_mem_map().ringbuffer_size();

    const uint32_t max_program_kernels_sizeB = get_finalized_metadata().max_program_kernels_sizeB;
    bool use_prefetcher_cache = max_program_kernels_sizeB and max_program_kernels_sizeB <= prefetcher_cache_sizeB;
    for (auto& [device_range, program] : programs_) {
        program.impl().generate_dispatch_commands(mesh_device, use_prefetcher_cache);
    }
    this->use_prefetcher_cache_ = use_prefetcher_cache;
}

bool MeshWorkloadImpl::runs_on_noc_multicast_only_cores() {
    return get_finalized_metadata().runs_on_noc_multicast_only_cores;
}

// kernels_ is sized to the programmable-core-type count by finalize_offsets, which reaches this
// method only through the getter it hands to finalize_program_offsets. Any new caller that runs
// before finalize_offsets sees an empty vector and throws from at().
std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& MeshWorkloadImpl::get_kernels(
    uint32_t programmable_core_type_index) {
    if (kernels_.at(programmable_core_type_index).empty()) {
        uint32_t device_range_idx = 0;
        for (auto& [device_range, program] : programs_) {
            const uint32_t device_range_handle = (device_range_idx++) << 16;
            for (const auto& kernel : program.impl().get_kernels(programmable_core_type_index)) {
                KernelHandle handle = (device_range_handle | kernel.first);
                kernels_.at(programmable_core_type_index).insert({handle, kernel.second});
            }
        }
    }
    return kernels_.at(programmable_core_type_index);
}

// Same sizing guarantee, and the same failure mode for a premature caller, as get_kernels above.
std::vector<std::shared_ptr<KernelGroup>>& MeshWorkloadImpl::get_kernel_groups(uint32_t programmable_core_type_index) {
    if (kernel_groups_.at(programmable_core_type_index).empty()) {
        uint32_t device_range_idx = 0;
        for (auto& [device_range, program] : programs_) {
            const uint32_t device_range_handle = (device_range_idx++) << 16;
            for (auto& kg : program.impl().get_kernel_groups(programmable_core_type_index)) {
                for (auto& kernel_id : kg->kernel_ids) {
                    kernel_id |= device_range_handle;
                }
                kernel_groups_.at(programmable_core_type_index).push_back(kg);
            }
        }
    }
    return kernel_groups_.at(programmable_core_type_index);
}

std::vector<Semaphore>& MeshWorkloadImpl::semaphores() {
    // Get all semaphores across all programs in the MeshWorkload
    if (semaphores_.empty()) {
        for (auto& [device_range, program] : programs_) {
            semaphores_.insert(
                semaphores_.end(), program.impl().semaphores().begin(), program.impl().semaphores().end());
        }
    }
    return semaphores_;
}

const std::vector<uint32_t>& MeshWorkloadImpl::get_program_config_sizes() {
    return get_finalized_metadata().program_config_sizes;
}

const std::vector<uint64_t>& MeshWorkloadImpl::get_cross_node_program_ids() {
    return get_finalized_metadata().cross_node_program_ids;
}

const std::unordered_set<SubDeviceId>& MeshWorkloadImpl::determine_sub_device_ids(MeshDevice* mesh_device) {
    auto& sub_device_ids_by_manager = sub_device_ids_by_mesh_and_manager_[mesh_device->id()];
    const auto manager_id = *mesh_device->get_active_sub_device_manager_id();
    // Programs and kernels can still be added until the workload is finalized, so only then is the cache used.
    if (is_finalized()) {
        if (const auto found = sub_device_ids_by_manager.find(manager_id); found != sub_device_ids_by_manager.end()) {
            return found->second;
        }
    }
    // Derive all programs before caching, so a refusal leaves no entry.
    std::unordered_set<SubDeviceId> sub_device_ids;
    for (auto& [device_range, program] : programs_) {
        const auto& sub_devices_for_program = program.impl().determine_sub_device_ids(mesh_device);
        sub_device_ids.insert(sub_devices_for_program.begin(), sub_devices_for_program.end());
    }
    return sub_device_ids_by_manager.insert_or_assign(manager_id, std::move(sub_device_ids)).first->second;
}

void MeshWorkloadImpl::check_single_sub_device(MeshDevice* mesh_device) {
    TT_FATAL(
        determine_sub_device_ids(mesh_device).size() == 1,
        "Programs must be executed on a single sub-device, but this workload is on {}",
        [&] {  // evaluated only on failure
            std::vector<std::string> sub_devices;
            for (size_t i = 0; i < mesh_device->num_sub_devices(); ++i) {
                std::vector<std::string> programs;
                for (auto& [device_range, program] : programs_) {
                    const std::string placed =
                        program.impl().describe_on_sub_device(mesh_device, SubDeviceId{static_cast<unsigned char>(i)});
                    if (!placed.empty()) {
                        programs.push_back(fmt::format("program {}: {}", program.impl().get_id(), placed));
                    }
                }
                if (!programs.empty()) {
                    sub_devices.push_back(fmt::format("sub-device {} ({})", i, fmt::join(programs, "; ")));
                }
            }
            return sub_devices.empty() ? std::string("none") : fmt::format("{}", fmt::join(sub_devices, " and "));
        }());
}

ProgramCommandSequence& MeshWorkloadImpl::get_dispatch_cmds_for_program(Program& program, uint64_t command_hash) {
    // Get the dispatch commands associated with this program
    return program.impl().get_cached_program_command_sequences().at(command_hash);
}

// The functions below are for testing purposes only
void MeshWorkloadImpl::set_last_used_command_queue_for_testing(MeshCommandQueue* mesh_cq) {
    last_used_command_queue_ = mesh_cq;
}

MeshCommandQueue* MeshWorkloadImpl::get_last_used_command_queue() const { return last_used_command_queue_; }

ProgramConfig& MeshWorkloadImpl::get_program_config(uint32_t index, bool using_fast_dispatch) {
    TT_FATAL(!programs_.empty(), "Program Configs can only be queried if a MeshWorkload is populated.");
    const bool requires_finalized_config = using_fast_dispatch && !is_service_workload_.value_or(false);
    TT_FATAL(
        !requires_finalized_config || is_finalized(),
        "Program Configs on a fast-dispatch MeshWorkload can only be queried after finalization.");
    return programs_.begin()->second.impl().get_program_config(index);
}

uint32_t MeshWorkloadImpl::get_sem_base_addr(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord /*logical_core*/, CoreType core_type) {
    HalProgrammableCoreType programmable_core_type =
        ::tt::tt_metal::hal_programmable_core_type_from_core_type(core_type);
    uint32_t base_addr = program_dispatch::program_base_addr_on_core(*this, mesh_device.get(), programmable_core_type);
    auto& env = mesh_device->impl().metal_env();
    return base_addr +
           get_program_config(
               env.get_hal().get_programmable_core_type_index(programmable_core_type), uses_fd_program_configs(env))
               .sem_offset;
}

uint32_t MeshWorkloadImpl::get_sem_size(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type) {
    uint32_t sem_size = 0;
    uint32_t program_idx = 0;
    for (auto& [device_range, program] : programs_) {
        if (program_idx) {
            TT_ASSERT(sem_size == program.impl().get_sem_size(mesh_device.get(), logical_core, core_type));
        } else {
            sem_size = program.impl().get_sem_size(mesh_device.get(), logical_core, core_type);
        }
        program_idx++;
    }
    return sem_size;
}

uint32_t MeshWorkloadImpl::get_cb_base_addr(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord /*logical_core*/, CoreType core_type) {
    HalProgrammableCoreType programmable_core_type =
        ::tt::tt_metal::hal_programmable_core_type_from_core_type(core_type);
    uint32_t base_addr = program_dispatch::program_base_addr_on_core(*this, mesh_device.get(), programmable_core_type);
    auto& env = mesh_device->impl().metal_env();
    return base_addr +
           get_program_config(
               env.get_hal().get_programmable_core_type_index(programmable_core_type), uses_fd_program_configs(env))
               .cb_offset;
}

uint32_t MeshWorkloadImpl::get_cb_size(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type) {
    uint32_t cb_size = 0;
    uint32_t program_idx = 0;
    for (auto& [device_range, program] : programs_) {
        if (program_idx) {
            TT_ASSERT(cb_size == program.impl().get_cb_size(mesh_device.get(), logical_core, core_type));
        } else {
            cb_size = program.impl().get_cb_size(mesh_device.get(), logical_core, core_type);
        }
        program_idx++;
    }
    return cb_size;
}

void MeshWorkloadImpl::finalize_offsets(MeshDevice* mesh_device) {
    if (is_finalized()) {
        return;
    }

    // Sizing the kernel tables is what makes get_kernels / get_kernel_groups indexable, and the
    // getters built below are their only callers. Keep that ordering if this function is reworked.
    const uint32_t num_core_types = mesh_device->impl().metal_env().get_hal().get_programmable_core_type_count();
    kernel_groups_.resize(num_core_types);
    kernels_.resize(num_core_types);

    tt::tt_metal::detail::KernelsGetter kernels_getter =
        [this](uint32_t index) -> std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& {
        return this->get_kernels(index);
    };

    tt::tt_metal::detail::KernelGroupsGetter kernel_groups_getter =
        [this](uint32_t index) -> std::vector<std::shared_ptr<KernelGroup>>& { return this->get_kernel_groups(index); };

    tt::tt_metal::detail::SemaphoresGetter semaphores_getter = [this]() -> const std::vector<Semaphore>& {
        return this->semaphores();
    };

    std::vector<tt::tt_metal::detail::ProgramImpl*> program_impls;
    program_impls.reserve(programs_.size());
    for (auto& [_, program] : programs_) {
        program_impls.push_back(&program.impl());
    }
    ttsl::Span<tt::tt_metal::detail::ProgramImpl*> programs(program_impls.data(), program_impls.size());

    const uint32_t max_program_kernels_sizeB = tt::tt_metal::detail::ProgramImpl::finalize_program_offsets(
        mesh_device->impl().get_context_id(),
        mesh_device,
        kernels_getter,
        kernel_groups_getter,
        semaphores_getter,
        programs);
    // The programs share one layout, so any of them holds its sizes.
    fits_kernel_config_window_ =
        programs.empty() || tt::tt_metal::detail::ProgramImpl::fits_kernel_config_window(
                                mesh_device->impl().get_context_id(), mesh_device, *programs[0]);

    set_finalized(max_program_kernels_sizeB, mesh_device->id());
}

void MeshWorkloadImpl::check_circular_buffers_bound() {
    for (auto& [_, program] : programs_) {
        program.impl().check_circular_buffers_bound();
    }
}

void MeshWorkloadImpl::throw_kernel_config_window_overflow(MeshDevice* mesh_device) {
    // finalize_offsets records an empty workload as fitting, so callers that checked the block does not fit have
    // programs.
    TT_ASSERT(!programs_.empty(), "An empty MeshWorkload fits the KERNEL_CONFIG window");
    if (!is_finalized()) {
        // Slow dispatch laid out each program on its own (see compile).
        for (auto& [_, program] : programs_) {
            program.impl().check_kernel_config_fits(mesh_device, /*kernel_config_buffer=*/nullptr);
        }
        TT_THROW("throw_kernel_config_window_overflow called for a MeshWorkload that fits the KERNEL_CONFIG window");
    }
    tt::tt_metal::detail::KernelsGetter kernels_getter =
        [this](uint32_t index) -> std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& {
        return this->get_kernels(index);
    };
    tt::tt_metal::detail::KernelGroupsGetter kernel_groups_getter =
        [this](uint32_t index) -> std::vector<std::shared_ptr<KernelGroup>>& { return this->get_kernel_groups(index); };
    // The programs share one layout, so any of them holds its sizes.
    tt::tt_metal::detail::ProgramImpl::check_kernel_config_fits(
        mesh_device->impl().get_context_id(),
        mesh_device,
        kernels_getter,
        kernel_groups_getter,
        programs_.begin()->second.impl(),
        /*kernel_config_buffer=*/nullptr);
    TT_THROW("throw_kernel_config_window_overflow called for a MeshWorkload that fits the KERNEL_CONFIG window");
}

// MeshWorkload PIMPL Implementation

MeshWorkload::MeshWorkload() : pimpl_(std::make_unique<MeshWorkloadImpl>()) {}
MeshWorkload::~MeshWorkload() = default;
MeshWorkload::MeshWorkload(MeshWorkload&& other) noexcept = default;
MeshWorkload& MeshWorkload::operator=(MeshWorkload&& other) noexcept = default;

void MeshWorkload::add_program(const MeshCoordinateRange& device_range, Program&& program) {
    pimpl_->add_program(device_range, std::move(program));
}

std::unordered_map<MeshCoordinateRange, Program>& MeshWorkload::get_programs() { return pimpl_->get_programs(); }

void SetRuntimeArgsPerDevice(
    MeshWorkload& mesh_workload,
    const MeshCoordinateRange& program_range,
    KernelHandle kernel,
    const std::optional<CoreCoord>& core,
    uint32_t first_word,
    uint32_t num_words,
    ttsl::Span<const uint32_t> values_in_range_order) {
    mesh_workload.impl().set_per_device_runtime_args(
        program_range, kernel, core, first_word, num_words, values_in_range_order);
}

bool ArePerDeviceRuntimeArgsSupported(MeshDevice& mesh_device, const MeshCoordinateRange& program_range) {
    // An emulated chip in slow dispatch launches one program per device itself; in fast dispatch it runs metal's
    // per-device runtime-arg commands like silicon.
    const auto& cluster = mesh_device.impl().metal_env().get_cluster();
    return !program_range.wraparound_shape().has_value() && !LightMetalCaptureContext::get().is_tracing() &&
           (cluster.get_target_device_type() != tt::TargetDevice::Emule || cluster.runs_dispatch_firmware());
}

const std::unordered_map<MeshCoordinateRange, Program>& MeshWorkload::get_programs() const {
    return pimpl_->get_programs();
}

// For testing purposes only
void MeshWorkload::set_last_used_command_queue_for_testing(MeshCommandQueue* mesh_cq) {
    pimpl_->set_last_used_command_queue_for_testing(mesh_cq);
}

MeshCommandQueue* MeshWorkload::get_last_used_command_queue() const { return pimpl_->get_last_used_command_queue(); }

uint32_t MeshWorkload::get_sem_base_addr(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type) {
    return pimpl_->get_sem_base_addr(mesh_device, logical_core, core_type);
}

uint32_t MeshWorkload::get_sem_size(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type) {
    return pimpl_->get_sem_size(mesh_device, logical_core, core_type);
}

uint32_t MeshWorkload::get_cb_base_addr(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type) {
    return pimpl_->get_cb_base_addr(mesh_device, logical_core, core_type);
}

uint32_t MeshWorkload::get_cb_size(
    std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type) {
    return pimpl_->get_cb_size(mesh_device, logical_core, core_type);
}

}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental::program_preparation {

void prepare(distributed::MeshDevice& mesh_device, distributed::MeshWorkload& workload) {
    // EnqueueMeshWorkload is a no-op on a MeshDevice without local devices, so there is nothing to prepare.
    TT_FATAL(!mesh_device.get_device_ids().empty(), "Cannot prepare a MeshWorkload for an inactive MeshDevice");
    // Checked before compile(), which finalizes the workload; a finalized workload rejects add_program(), so a later
    // check would leave the caller unable to fix the workload and retry.
    TT_FATAL(!workload.get_programs().empty(), "Cannot prepare a MeshWorkload that has no programs");
    // A dry run queues the workload's kernel builds and prepares nothing (internal/dry_run.hpp).
    if (internal::dry_run::active(mesh_device)) {
        workload.impl().queue_builds(&mesh_device);
        return;
    }
    workload.impl().compile(&mesh_device);
    // In slow dispatch too, which compile() leaves to launch: a prepared workload runs from the window.
    if (!workload.impl().fits_kernel_config_window()) {
        workload.impl().throw_kernel_config_window_overflow(&mesh_device);
    }
}

void compile(distributed::MeshDevice& mesh_device, distributed::MeshWorkload& workload) {
    TT_FATAL(!mesh_device.get_device_ids().empty(), "Cannot compile a MeshWorkload for an inactive MeshDevice");
    TT_FATAL(!workload.get_programs().empty(), "Cannot compile a MeshWorkload that has no programs");
    if (distributed::uses_fd_program_configs(mesh_device.impl().metal_env())) {
        workload.impl().compile(&mesh_device);
        return;
    }
    // Slow dispatch launches each program on its own (slow_dispatch::LaunchProgramAsync), compiling and laying it out
    // on the first device it runs on and reusing that on the others. Do the same on the first local device.
    for (auto& [device_range, program] : workload.get_programs()) {
        for (const auto& coord : device_range) {
            if (mesh_device.is_local(coord)) {
                mesh_device.enqueue_to_thread_pool(
                    [device = mesh_device.impl().get_device(coord), program = &program]() {
                        slow_dispatch::PrepareProgram(*device, *program);
                    });
                break;
            }
        }
    }
    mesh_device.wait_for_thread_pool();
}

}  // namespace tt::tt_metal::experimental::program_preparation

namespace tt::tt_metal::experimental {

namespace {

// One device's named run args resolved to runtime-arg words: an entry per arg, its words in one buffer.
struct ResolvedNamedArgs {
    std::vector<distributed::MeshWorkloadImpl::NamedArgWords> args;
    std::vector<uint32_t> words;
};

ResolvedNamedArgs resolve_named_args(const Program& program, const ProgramRunArgs& args) {
    const auto& program_impl = program.impl();
    TT_FATAL(
        program_impl.created_from_spec() || program_impl.has_metal2_registry(),
        "MeshWorkload::update_program_run_args_for_device requires a Metal 2.0 (ProgramSpec) program; legacy "
        "programs use distributed::SetRuntimeArgsPerDevice");
    TT_FATAL(
        args.tensor_args.empty() && args.dfb_run_overrides.empty() && args.advanced_options.sram_arena_args.empty() &&
            args.advanced_options.prefetcher_pipe_args.empty() && args.advanced_options.mesh_socket_args.empty() &&
            args.advanced_options.host_device_socket_args.empty(),
        "Per-device run args hold named kernel run args only (no tensor args, DFB overrides or advanced program "
        "args)");
    ResolvedNamedArgs out;
    auto add = [&](KernelHandle kernel, const std::optional<CoreCoord>& core, uint32_t slot, auto&& fill, size_t n) {
        const auto offset = static_cast<uint32_t>(out.words.size());
        fill(out.words);
        out.args.push_back({kernel, core, slot, offset, static_cast<uint32_t>(n)});
    };
    for (const auto& kernel_args : args.kernel_run_args) {
        const std::string& kernel_name = kernel_args.kernel.get();
        TT_FATAL(
            kernel_args.advanced_options.runtime_varargs.empty() &&
                kernel_args.advanced_options.common_runtime_varargs.empty(),
            "Per-device run args of kernel '{}': varargs cannot be set per device",
            kernel_name);
        const KernelHandle kernel = program_impl.get_kernel_handle(kernel_name);
        const auto* schema = program_impl.get_kernel_rta_schema(kernel_name);
        TT_FATAL(schema != nullptr, "Kernel '{}' has no runtime argument schema", kernel_name);
        auto slot_of = [&](const auto& slots, const std::string& name, const char* what) {
            const auto it = slots.find(name);
            TT_FATAL(it != slots.end(), "{} '{}' is not declared by kernel '{}'", what, name, kernel_name);
            return static_cast<uint32_t>(it->second);
        };
        auto array_slot_of = [&](const auto& slots, const std::string& name, const ArrayArgValue& value) {
            const auto it = slots.find(name);
            TT_FATAL(it != slots.end(), "Array argument '{}' is not declared by kernel '{}'", name, kernel_name);
            TT_FATAL(
                value.size() == it->second.size,
                "Array argument '{}' of kernel '{}' has {} values, not {}",
                name,
                kernel_name,
                value.size(),
                it->second.size);
            return static_cast<uint32_t>(it->second.first_slot);
        };
        auto scalar = [](const ArgValue& value) {
            return [&value](std::vector<uint32_t>& words) { words.push_back(value.to_uint32()); };
        };
        auto array = [](const ArrayArgValue& value) {
            return [&value](std::vector<uint32_t>& words) {
                for (size_t i = 0; i < value.size(); ++i) {
                    words.push_back(value[i].to_uint32());
                }
            };
        };
        for (const auto& [name, per_node] : kernel_args.runtime_arg_values) {
            const uint32_t slot = slot_of(schema->runtime_arg_name_to_slot, name, "Runtime argument");
            for (const auto& [node, value] : per_node) {
                add(kernel, node, slot, scalar(value), 1);
            }
        }
        for (const auto& [name, per_node] : kernel_args.runtime_array_arg_values) {
            for (const auto& [node, value] : per_node) {
                add(kernel,
                    node,
                    array_slot_of(schema->runtime_array_arg_slots, name, value),
                    array(value),
                    value.size());
            }
        }
        for (const auto& [name, value] : kernel_args.common_runtime_arg_values) {
            add(kernel,
                std::nullopt,
                slot_of(schema->common_runtime_arg_name_to_slot, name, "Common runtime argument"),
                scalar(value),
                1);
        }
        for (const auto& [name, value] : kernel_args.common_runtime_array_arg_values) {
            add(kernel,
                std::nullopt,
                array_slot_of(schema->common_runtime_array_arg_slots, name, value),
                array(value),
                value.size());
        }
    }
    return out;
}

const Program& program_at(
    distributed::MeshWorkload& workload,
    const distributed::MeshCoordinateRange& range,
    const distributed::MeshCoordinate& device) {
    TT_FATAL(range.contains(device), "Per-device run args: device {} is not in range {}", device, range);
    const auto& programs = workload.get_programs();
    const auto it = programs.find(range);
    TT_FATAL(it != programs.end(), "Per-device run args: the MeshWorkload has no program on range {}", range);
    return it->second;
}

}  // namespace

}  // namespace tt::tt_metal::experimental

namespace tt::tt_metal::distributed {

void MeshWorkload::update_program_run_args_for_device(
    const MeshCoordinateRange& program_range, const MeshCoordinate& device, const ProgramRunArgs& values) {
    const auto resolved =
        experimental::resolve_named_args(experimental::program_at(*this, program_range, device), values);
    impl().set_per_device_named_runtime_args(program_range, device, resolved.args, resolved.words);
}

}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental {

void SetRuntimeArgsForDevice(
    distributed::MeshWorkload& mesh_workload,
    const distributed::MeshCoordinateRange& program_range,
    const distributed::MeshCoordinate& device,
    KernelHandle kernel,
    const CoreCoord& core,
    uint32_t first_word,
    ttsl::Span<const uint32_t> values) {
    mesh_workload.impl().set_per_device_runtime_args(program_range, device, kernel, core, first_word, values);
}

void SetCommonRuntimeArgsForDevice(
    distributed::MeshWorkload& mesh_workload,
    const distributed::MeshCoordinateRange& program_range,
    const distributed::MeshCoordinate& device,
    KernelHandle kernel,
    uint32_t first_word,
    ttsl::Span<const uint32_t> values) {
    mesh_workload.impl().set_per_device_runtime_args(program_range, device, kernel, std::nullopt, first_word, values);
}

void UnsetRuntimeArgsForDevice(
    distributed::MeshWorkload& mesh_workload,
    const distributed::MeshCoordinateRange& program_range,
    const distributed::MeshCoordinate& device,
    KernelHandle kernel,
    const std::optional<CoreCoord>& core,
    uint32_t first_word) {
    mesh_workload.impl().clear_per_device_runtime_args(program_range, device, kernel, core, first_word);
}

}  // namespace tt::tt_metal::experimental
