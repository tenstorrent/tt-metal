// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "ttnn/kernel_lib/mcast/mcast_protocol.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/semaphore_spec.hpp>

namespace ttnn::kernel_lib::host {

class McastImpl;

// =============================================================================
// Usage examples
//
// The examples assume that device, descriptor, noc, and the shown cores and core sets already exist, and
// that kernel is a placed KernelDescriptor with its operation-specific compile-time and runtime arguments.
//
// Create one independent multicast per row, with the first core in each row as its fixed sender.
//
// Mcast mcast(
//     device,
//     McastConfig{.noc = noc},
//     receivers,
//     receiver_row_size,
//     McastFixedSenderConfig{},
//     McastCoreOrder::RowMajor);
// const std::array kernels{std::ref(kernel)};
// mcast.attach(descriptor, "input_mcast", kernels, 0);
// const uint32_t next_semaphore_id = mcast.next_semaphore_id();
// descriptor.kernels.push_back(std::move(kernel));
//
// Rotate through a separate sender grid for one rectangular receiver group.
//
// Mcast mcast(
//     device,
//     McastConfig{.noc = noc},
//     receivers,
//     receivers.num_cores(),
//     McastRotatingSenderConfig{.sender_cores = sender_grid, .sender_order = McastCoreOrder::RowMajor});
// const std::array kernels{std::ref(kernel)};
// mcast.attach(descriptor, "input_mcast", kernels, 0);
// descriptor.kernels.push_back(std::move(kernel));
//
// These examples use ProgramDescriptor. Mcast also supports ProgramSpec attachment and direct Program
// construction. For a direct Program, build each kernel's per-core operation runtime arguments first, then
// attach before CreateKernel; attach appends the multicast arguments to the configuration and to every core:
//
// std::vector<std::pair<CoreCoord, std::vector<uint32_t>>> sender_args = {{core, {/* operation arguments */}}};
// mcast.attach(program, sender_cores, sender_config, "input_mcast", sender_args);
// const auto sender = CreateKernel(program, source, sender_cores, sender_config);
// for (const auto& [core, args] : sender_args) {
//     SetRuntimeArgs(program, sender, core, args);
// }
// =============================================================================

// ProgramDescriptor mode: attach an absent channel to one KernelDescriptor.
void attach_absent_mcast(tt::tt_metal::KernelDescriptor& kernel, std::string_view prefix);

// ProgramSpec mode: attach an absent channel to the named target kernels.
void attach_absent_mcast(
    tt::tt_metal::ProgramSpec& spec, std::string_view prefix, std::span<const tt::tt_metal::KernelSpecName> targets);

// Direct-Program mode: attach an absent channel to one kernel configuration.
void attach_absent_mcast(tt::tt_metal::DataMovementConfig& config, std::string_view prefix);

// Low-level direct-Program mode: append the absent channel's compile-time tag. Prefer attach_absent_mcast().
template <typename Args>
void append_absent_mcast_compile_time_args_to(Args& destination) {
    destination.push_back(dataflow_kernel_lib::mcast_wire::ABSENT);
}

enum class McastCoreOrder { RowMajor, ColumnMajor };
enum class McastSenderPlacement { Uniform, Staggered };

struct McastConfig {
    tt::tt_metal::NOC noc = tt::tt_metal::NOC::NOC_0;
    bool handshake = true;
    // nullopt means all receivers send the ready signal; an empty set means none do.
    // The current sender never sends the ready signal to itself. Chain forwarding requires
    // all receivers and therefore accepts only nullopt or the full receiver set.
    std::optional<tt::tt_metal::CoreRangeSet> handshake_cores = std::nullopt;
    dataflow_kernel_lib::DataReadySignal data_ready = dataflow_kernel_lib::DataReadySignal::Flag;
    dataflow_kernel_lib::TransferMode irregular_receiver_set_mode = dataflow_kernel_lib::TransferMode::Multicast;
    // ProgramDescriptor only: bind a rotating Flag channel's signal source to this existing semaphore instead of
    // allocating one, so channels whose senders run on the same cores and RISC share one immutable VALID cell.
    // Usually another channel's signal_source_semaphore_id(); it must cover this channel's sender cores.
    std::optional<uint32_t> signal_source_semaphore_id = std::nullopt;
};

// One in-group sender per receiver group, optionally staggered across groups.
struct McastFixedSenderConfig {
    // Uniform requires an in-group index. Staggered wraps index + group number.
    uint32_t sender_index = 0;
    McastSenderPlacement placement = McastSenderPlacement::Uniform;
};

// Multiple senders take turns, using the receiver group or a separate sender grid.
struct McastRotatingSenderConfig {
    // Defaults to the receiver group; a separate grid is partitioned across groups.
    std::optional<tt::tt_metal::CoreRangeSet> sender_cores;
    std::optional<McastCoreOrder> sender_order;  // Defaults to receiver order.
};

// One explicitly chosen sender per group, which may be outside its receivers.
struct McastExplicitFixedSenderConfig {
    std::vector<tt::tt_metal::CoreCoord> senders_per_group;
};

using McastSenderConfig =
    std::variant<McastFixedSenderConfig, McastExplicitFixedSenderConfig, McastRotatingSenderConfig>;

// Partitions the ordered receiver cores into equal consecutive groups and
// owns the resulting multicast lowering snapshot.
class Mcast {
public:
    Mcast(
        const tt::tt_metal::distributed::MeshDevice& device,
        const McastConfig& config,
        const tt::tt_metal::CoreRangeSet& receivers,
        uint32_t receiver_group_size,
        const McastSenderConfig& sender_config = McastFixedSenderConfig{},
        McastCoreOrder receiver_order = McastCoreOrder::RowMajor);
    ~Mcast();  // NOLINT(performance-trivially-destructible): McastImpl is incomplete here.

    Mcast(const Mcast&);
    Mcast& operator=(const Mcast&);
    Mcast(Mcast&&) noexcept;
    Mcast& operator=(Mcast&&) noexcept;

    // ProgramDescriptor adapter: allocates descriptor semaphores and appends positional
    // arguments plus named offsets to each target KernelDescriptor. `observers` are kernels that only read the
    // channel's flag (McastArgs::observe_signal()): they get its semaphores but no pipe roles, so any NoC.
    void attach(
        tt::tt_metal::ProgramDescriptor& descriptor,
        std::string_view prefix,
        std::span<const std::reference_wrapper<tt::tt_metal::KernelDescriptor>> kernels,
        uint32_t first_semaphore_id,
        std::span<const std::reference_wrapper<tt::tt_metal::KernelDescriptor>> observers = {}) const;
    // Valid only after a successful ProgramDescriptor attachment.
    uint32_t next_semaphore_id() const;
    // After a ProgramDescriptor attachment: the semaphore bound as this channel's signal source, if it has one.
    std::optional<uint32_t> signal_source_semaphore_id() const;

    // Metal 2.0 adapter: adds named semaphore bindings and named compile-time/runtime
    // arguments to ProgramSpec and ProgramRunArgs.
    void attach(
        tt::tt_metal::ProgramSpec& spec,
        tt::tt_metal::ProgramRunArgs& args,
        std::string_view prefix,
        std::span<const tt::tt_metal::KernelSpecName> kernels) const;

    // Direct-Program adapter for one kernel placed on `cores`: binds this Mcast to `program` on first use,
    // creating its semaphores; every later attachment must use the same Program. Every core's operation runtime
    // arguments must already be in `runtime_args`, with the same count on every core. Appends compile-time
    // arguments to `config`, adds the `<prefix>_ct_offset` and `<prefix>_rt_offset` named arguments, and appends
    // the multicast runtime arguments to every placed core, adding entries for cores without operation arguments.
    // Attaching several channels to one kernel in turn places each channel after the previous one.
    void attach(
        tt::tt_metal::Program& program,
        const tt::tt_metal::CoreRangeSet& cores,
        tt::tt_metal::DataMovementConfig& config,
        std::string_view prefix,
        std::vector<std::pair<tt::tt_metal::CoreCoord, std::vector<uint32_t>>>& runtime_args);

    // Topology queries used to place kernels and other program resources.
    const tt::tt_metal::CoreRangeSet& participating_cores() const;
    tt::tt_metal::CoreRangeSet sender_only_cores() const;

private:
    std::unique_ptr<McastImpl> impl_;
};

}  // namespace ttnn::kernel_lib::host
