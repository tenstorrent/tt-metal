// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tt-metalium/execution/command_list.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt_stl/optional_reference.hpp>

#include "ttnn/command_list_params.hpp"
#include "ttnn/common/guard.hpp"
#include "ttnn/common/queue_id.hpp"

namespace ttnn::device_operation::detail {
struct CmdListProgramBindings;
}  // namespace ttnn::device_operation::detail

namespace ttnn::command_list {

class CommandList;

namespace detail {

// One encoding of a scalar TTNN param, written to the kernel arguments recorded under its Metal name.
struct CmdListMetalScalar {
    std::string metal_cmd_list_param_name;  // "<TTNN param>/<factory type>/<program number>/<Metal param>"
    CmdListEncodeFn encode;
    bool has_runtime = false;
    bool has_common_runtime = false;
};

// What TTNN update_args writes for one TTNN param: its tensor, each of its encodings, or its pipes.
struct CmdListParamLayout {
    bool is_tensor = false;
    std::vector<CmdListMetalScalar> metal_scalars;
    // For a PrefetcherPipeList param, one entry per element: whether it feeds a Metal param, "<TTNN param>/<index>".
    std::vector<bool> pipe_bound;
};

using CmdListLayout = std::unordered_map<std::string, CmdListParamLayout>;

// What the recorded ops' factories allocated for themselves (tensors, GlobalSemaphores), shared with their program
// cache entries.
using CmdListOpOwnedResources = std::vector<std::shared_ptr<const void>>;

}  // namespace detail

// Records TTNN device operations into a command list instead of launching them.
// Only Metal 2.0 (ProgramSpec) programs can be recorded. Nothing needs to run before recording: recording compiles
// each workload and uploads its kernel binaries.
// Any error while recording invalidates the recording: call clear() and record again.
class CommandListBuilder {
public:
    // Acquires Metal's builder reservation: one builder per MeshDevice. Destruction releases it.
    explicit CommandListBuilder(tt::tt_metal::distributed::MeshDevice& mesh_device);
    ~CommandListBuilder();

    CommandListBuilder(const CommandListBuilder&) = delete;
    CommandListBuilder& operator=(const CommandListBuilder&) = delete;
    // `other` must not be recording: the recording thread holds a pointer to it.
    CommandListBuilder(CommandListBuilder&& other) noexcept;
    CommandListBuilder& operator=(CommandListBuilder&&) = delete;

    // Device operations launched on the calling thread are recorded instead of enqueued until end_recording().
    // One recording builder per thread; one recording thread per builder.
    void begin_recording();
    void end_recording();
    bool is_recording() const;

    // begin_recording(), with end_recording() when the returned guard goes out of scope. Leaving the scope by
    // exception calls mark_failed().
    [[nodiscard]] ScopeGuard record_scope();

    // Marks the recording invalid after an error while recording, which can leave part of an operation recorded, such
    // as the first steps of a composite op. begin_recording() and build() then throw until clear().
    void mark_failed();

    // Builds an independent command list bound to cq_id. Defaults to the calling thread's current command queue.
    // Repeatable; built lists outlive the builder.
    CommandList build(std::optional<QueueId> cq_id = std::nullopt) const;

    // Drops everything recorded so far, and the mark_failed() mark. Not allowed while recording.
    void clear();

    tt::tt_metal::distributed::MeshDevice& device() const;

    // Adds one workload to the recording. binary_upload_cq_id is the command queue that writes its kernel binaries to
    // the device. Also records as TTNN command-list parameters the pushed binds that match `programs`: the
    // workload's programs with their stored CmdListBindings. Built lists keep `op_owned_resources` alive. Commits
    // nothing if the workload cannot be recorded.
    void record(
        QueueId binary_upload_cq_id,
        tt::tt_metal::distributed::MeshWorkload& workload,
        std::span<const device_operation::detail::CmdListProgramBindings> programs,
        std::span<const std::shared_ptr<const void>> op_owned_resources);

    // Adds one Tensor prefetcher request to the recording; see tt::tt_metal::experimental::AddTensorPrefetcherRequest.
    void add_tensor_prefetcher_request(
        const PrefetcherPipeRefList& prefetcher_pipes,
        ttsl::optional_reference<const tt::tt_metal::distributed::MeshCoordinateRangeSet> device_subset,
        const std::vector<tt::tt_metal::experimental::TensorPrefetcherInput>& input_tensors);

    // The TTNN command-list parameter binds of the op calls in progress while recording, for push_cmd_list_binds and
    // pop_cmd_list_binds. Scopes nest; pop_binds(true) warns if a bind of the popped scope reached no recorded
    // program.
    void push_binds(std::string op_name, std::vector<CmdListBind> binds);
    void pop_binds(bool warn);
    bool has_binds() const;

private:
    struct ActiveBind {
        CmdListBind bind;
        bool claimed = false;
    };

    struct BindScope {
        std::string op_name;
        std::size_t start;  // index into binds_ where the scope starts
    };

    tt::tt_metal::CommandListBuilder metal_builder_;
    bool recording_ = false;
    bool failed_ = false;
    std::vector<BindScope> bind_scopes_;
    std::vector<ActiveBind> binds_;  // the binds of every scope in bind_scopes_, in push order
    detail::CmdListLayout layout_;
    // A set, so an op recorded many times on cache hits is held once.
    std::unordered_set<std::shared_ptr<const void>> op_owned_resources_;
    // Numbers each recorded program in its Metal names, so two programs never share an encoding.
    std::size_t recorded_programs_ = 0;
};

// A replayable command list in device DRAM, bound to the command queue it was built for.
// Lists record raw device addresses, not tensors. Until it is destroyed, the list keeps alive only the tensors and
// GlobalSemaphores an op's program factory allocated and cached with its program. Replay reads and writes the addresses
// of every other tensor the recorded ops used whether or not it is still allocated; what lives there is the caller's
// responsibility. That includes intermediates an op frees while recording, such as the tensor between the two pads
// ttnn::pad records for a height-sharded input padded in both width and height.
class CommandList {
public:
    CommandList(CommandList&&) noexcept = default;
    CommandList& operator=(CommandList&&) noexcept = default;
    ~CommandList();

    // Replays on the bound command queue. When check_memory_hazards is true, validates all recorded memory hazards
    // (DRAM/L1/L1_SMALL tensors, CrossNodeDFB buffers, static CB/DFB/scratchpad regions, service cores, and
    // PrefetcherPipe liveness) before enqueueing.
    void enqueue(bool blocking = true, bool check_memory_hazards = false);

    // Sets the values later replays use for the named TTNN command-list parameters. Unknown names, kind mismatches, and
    // values an encoding rejects throw before anything is written. blocking waits for the write to finish.
    void update_args(const std::unordered_map<std::string, CmdListValue>& values, bool blocking = false);

    tt::tt_metal::distributed::MeshDevice& device() const;
    tt::tt_metal::distributed::MeshCommandQueue& command_queue() const;

private:
    friend class CommandListBuilder;
    CommandList(
        tt::tt_metal::CommandList metal_list,
        detail::CmdListLayout layout,
        detail::CmdListOpOwnedResources op_owned_resources);

    tt::tt_metal::CommandList metal_list_;
    detail::CmdListLayout layout_;
    // Declared after metal_list_ so move-assignment drains the old list's replays before releasing its tensors.
    detail::CmdListOpOwnedResources op_owned_resources_;
};

// Adds a Tensor prefetcher request to the TTNN CommandListBuilder recording on the calling thread instead of sending
// it. Every replay re-sends it.
void record_tensor_prefetcher_request(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const PrefetcherPipeRefList& prefetcher_pipes,
    ttsl::optional_reference<const tt::tt_metal::distributed::MeshCoordinateRangeSet> device_subset,
    const std::vector<tt::tt_metal::experimental::TensorPrefetcherInput>& input_tensors);

}  // namespace ttnn::command_list
