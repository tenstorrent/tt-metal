// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/workload/utils/arg_value.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/workload/utils/table.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/optional_reference.hpp>
#include <tt_stl/strong_type.hpp>

// Experimental and subject to change: this header carries no API-stability guarantee.

namespace tt::tt_metal::experimental {

using distributed::MeshCommandQueue;
using distributed::MeshDevice;
using distributed::MeshWorkload;

class CommandList;
namespace detail {
class CommandListBuilderImpl;
}

// Command list parameter names are distinct types from Program parameter names so one cannot be passed for the other.
using CmdListTensorArgName = ttsl::StrongType<std::string, struct CmdListTensorArgNameTag>;
using CmdListRuntimeArgName = ttsl::StrongType<std::string, struct CmdListRuntimeArgNameTag>;
using CmdListCommonRuntimeArgName = ttsl::StrongType<std::string, struct CmdListCommonRuntimeArgNameTag>;

/**
 * @brief Links a command list tensor parameter to a TensorParameter of a recorded program.
 */
struct CmdListTensorArgInfo {
    // Program in the workload passed to CommandListBuilder::add(). Only needs to outlive that call.
    std::reference_wrapper<const Program> program;
    // TensorParameter of program whose bindings are patched.
    TensorParamName param_name;
};

/**
 * @brief Links a command list runtime parameter to a named runtime argument on a set of nodes.
 */
struct CmdListRuntimeArgInfo {
    // Program in the workload passed to CommandListBuilder::add(). Only needs to outlive that call.
    std::reference_wrapper<const Program> program;
    KernelSpecName kernel_name;
    std::string arg_name;
    // Nodes whose copy of the argument is patched. Must not be empty.
    std::vector<NodeCoord> nodes;
};

/**
 * @brief Links a command list common runtime parameter to a named common runtime argument.
 */
struct CmdListCommonRuntimeArgInfo {
    // Program in the workload passed to CommandListBuilder::add(). Only needs to outlive that call.
    std::reference_wrapper<const Program> program;
    KernelSpecName kernel_name;
    std::string arg_name;
};

/**
 * @brief Maps command list parameter names to fields of the programs in one recorded workload.
 * A name may map to several fields, which are all patched with the same value.
 */
struct CmdListParameters {
    Table<CmdListTensorArgName, std::vector<CmdListTensorArgInfo>> tensor_parameters;
    Table<CmdListRuntimeArgName, std::vector<CmdListRuntimeArgInfo>> runtime_parameters;
    Table<CmdListCommonRuntimeArgName, std::vector<CmdListCommonRuntimeArgInfo>> common_runtime_parameters;
};

/**
 * @brief New values for command list parameters, applied by CommandList::update_args().
 */
struct CmdListArgPatch {
    Table<CmdListTensorArgName, ProgramRunArgs::TensorArgument> tensor_args;
    Table<CmdListRuntimeArgName, ArgValue> runtime_args;
    Table<CmdListCommonRuntimeArgName, ArgValue> common_runtime_args;
};

/**
 * @brief Records MeshWorkloads for later replay.
 * Only one active builder may exist per MeshDevice.
 */
class CommandListBuilder {
public:
    /**
     * @brief Captures the active sub-device manager.
     * add() and build() require that manager to be active.
     *
     * @param device    Mesh device to record workloads on.
     */
    explicit CommandListBuilder(MeshDevice& device);

    CommandListBuilder(const CommandListBuilder&) = delete;
    CommandListBuilder& operator=(const CommandListBuilder&) = delete;
    CommandListBuilder(CommandListBuilder&&) noexcept;
    CommandListBuilder& operator=(CommandListBuilder&&) noexcept;
    ~CommandListBuilder();

    /**
     * @brief Records one workload without launching it.
     * Compiles the workload and uploads any required kernel binaries.
     *
     * @param binary_upload_cq  Command queue of device() that writes the kernel binaries to the device. Waits for the
     *                          upload to finish.
     * @param workload          Workload to record.
     * @param parameters        Fields of @p workload that built command lists can patch with
     *                          CommandList::update_args().
     */
    void add(MeshCommandQueue& binary_upload_cq, MeshWorkload& workload, const CmdListParameters& parameters = {});

    /**
     * @brief Records one Tensor prefetcher request without sending it.
     * Takes the same arguments and has the same preconditions as QueueTensorPrefetcherRequest(), and serializes the
     * request now. Every EnqueueCommandList() of a built list re-queues the recorded requests, in the order they were
     * recorded, before it enqueues the list's workloads.
     *
     * A list replays only these requests. WaitForCqOnTensorPrefetcher() cannot be recorded: it takes effect when
     * called, so data the requests read, including a group selector's mask, must be written and fenced before the
     * replay.
     *
     * Built lists can be replayed only while the Tensor prefetcher that was active here is still running. Keep the
     * tensors and pipes alive until it stops.
     *
     * @param prefetcher_pipes  See QueueTensorPrefetcherRequest().
     * @param device_subset     See QueueTensorPrefetcherRequest().
     * @param input_tensors     See QueueTensorPrefetcherRequest().
     */
    void add_tensor_prefetcher_request(
        const std::vector<std::reference_wrapper<const PrefetcherPipe>>& prefetcher_pipes,
        ttsl::optional_reference<const distributed::MeshCoordinateRangeSet> device_subset,
        const std::vector<TensorPrefetcherInput>& input_tensors);

    /**
     * @brief Builds an independent command list bound to @p cq.
     * User allocations are not retained. Replay uses the raw device addresses encoded in the recorded commands.
     * Parameters start with the values recorded by add().
     *
     * @param cq    Command queue the resulting list is bound to.
     * @return Move-only handle to the recorded command list.
     */
    CommandList build(MeshCommandQueue& cq) const;

    /**
     * @brief Mesh device this builder records on.
     */
    MeshDevice& device() const;

    /**
     * @brief Clears all recorded workloads and Tensor prefetcher requests.
     */
    void clear();

    /**
     * @brief Releases the active-builder reservation and invalidates the builder.
     * Repeated calls have no effect.
     */
    void deallocate();

private:
    std::unique_ptr<detail::CommandListBuilderImpl> impl_;
};

/**
 * @brief Move-only handle to a replayable command list stored in device DRAM.
 * Destruction releases its device resources.
 */
class CommandList {
public:
    CommandList(const CommandList&) = delete;
    CommandList& operator=(const CommandList&) = delete;
    CommandList(CommandList&&) noexcept;
    // EXPERIMENTAL: creates a command list whose Impl is loaded from the JSON file dump_json() writes, without a
    // command buffer or retained kernel-binary buffers.
    explicit CommandList(MeshDevice& mesh_device);
    CommandList& operator=(CommandList&&) noexcept;
    ~CommandList();

    /**
     * @brief Mesh device this command list was built for.
     */
    MeshDevice& device() const;

    /**
     * @brief Command-queue id this list is bound to.
     */
    uint8_t cq_id() const;

    /**
     * @brief EXPERIMENTAL: dumps the command list's state, except its MeshDevice, command buffer and retained
     * kernel-binary buffers, to the JSON file named by TT_METAL_CMD_LIST_JSON (default cmd_list.json in the root
     * directory). The command-list builder writes the command buffer's contents to the same file.
     */
    void dump_json() const;

    /**
     * @brief EXPERIMENTAL: replaces the command list's command buffer with a new one, created and filled from the
     * "command_buffer" key of the JSON file the command-list builder writes, and counts the new one against the trace
     * region instead of the old one.
     */
    void set_command_buffer();

    /**
     * @brief EXPERIMENTAL: replaces the command list's retained kernel-binary buffers with a new one, created and
     * filled from the "kernel_binary" key of the JSON file that loading a workload's binaries writes. Fails if the new
     * buffer is not at the recorded address.
     */
    void set_retained_binary_buffers();

    /**
     * @brief Patches parameters for all later replays.
     * The patch is ordered on the bound command queue: replays enqueued before this call use the old values,
     * and replays enqueued after this call use the new ones. Every name and tensor is validated before anything
     * is written. Tensor arguments record raw device addresses; the tensors are not retained.
     *
     * @param patch     New parameter values.
     * @param blocking  If true, waits until the patch has been written.
     */
    void update_args(const CmdListArgPatch& patch, bool blocking = false);

    /**
     * @brief Releases device resources and invalidates the handle.
     * Repeated calls have no effect.
     */
    void deallocate();

private:
    friend class detail::CommandListBuilderImpl;
    friend void EnqueueCommandList(
        MeshCommandQueue& cq, CommandList& command_list, bool blocking, bool check_dram_overlap);

    /**
     * @brief Replays on the command queue used by build().
     * Use EnqueueCommandList() to replay a command list.
     * The recorded sub-device manager must be active.
     *
     * @param blocking              If true, waits for completion.
     * @param check_dram_overlap    If true, checks recorded tensor ranges against live DRAM allocations before
     *                              enqueueing. See EnqueueCommandList().
     */
    void replay(bool blocking, bool check_dram_overlap) const;

    class Impl;
    explicit CommandList(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Replays @p command_list on @p cq.
 * @p cq must match the device and queue used to build the list.
 *
 * A tensor range is the DRAM footprint of a tensor bound to a recorded program, recorded when
 * Program::set_program_run_args() or Program::update_program_run_args() binds it, or when CommandList::update_args()
 * patches it.
 *
 * @param cq                    Command queue to replay on.
 * @param command_list          Command list to replay.
 * @param blocking              If true, waits for completion.
 * @param check_dram_overlap    If true, checks every tensor range against live DRAM allocations before enqueueing:
 *                              - A free range passes.
 *                              - A range exactly filled by one allocation, with the same address and size, passes,
 *                                and replay reads or overwrites that allocation. A warning is logged unless it is the
 *                                bound tensor's own allocation, so a tensor that does not own its allocation, such as
 *                                a view, always warns.
 *                              - Any other overlap fails and nothing is enqueued. This includes a view of part of an
 *                                allocation.
 *
 *                              Use the check while developing and leave it off in production, where it would scan
 *                              every live DRAM allocation on each replay. DRAM placement is deterministic, so once the
 *                              check passes, turning it off adds no overlaps, as long as allocations and frees happen
 *                              in the same order under the same build, device configuration, and debug features
 *                              (watcher and DPRINT change kernel binary sizes).
 */
void EnqueueCommandList(
    MeshCommandQueue& cq, CommandList& command_list, bool blocking, bool check_dram_overlap = false);

}  // namespace tt::tt_metal::experimental
