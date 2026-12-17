// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Attaches multicast semaphores and kernel arguments to ProgramDescriptor/KernelDescriptor objects.
// Also appends arguments for Program-bound channels and marks absent descriptor channels.

#include "ttnn/kernel_lib/mcast/host/mcast_impl.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <tt_stl/assert.hpp>
#include <tt_stl/overloaded.hpp>

namespace ttnn::kernel_lib::host {
using namespace tt::tt_metal;
using dataflow_kernel_lib::TransferMode;
namespace wire = dataflow_kernel_lib::mcast_wire;

namespace {

NOC kernel_noc(const KernelDescriptor& kernel, tt::ARCH arch) {
    return std::visit(
        ttsl::overloaded{
            [arch](const ReaderConfigDescriptor&) { return tt::tt_metal::detail::preferred_noc_for_dram_read(arch); },
            [arch](const WriterConfigDescriptor&) { return tt::tt_metal::detail::preferred_noc_for_dram_write(arch); },
            [](const DataMovementConfigDescriptor& config) { return config.noc; },
            [](const ComputeConfigDescriptor&) -> NOC {
                TT_THROW("Multicast attachment requires a data-movement kernel");
            }},
        kernel.config);
}

void append_offsets(KernelDescriptor& kernel, std::string_view prefix, uint32_t ct_offset, uint32_t rt_offset) {
    TT_FATAL(!prefix.empty(), "Multicast attachment requires a nonempty prefix");
    const auto ct_name = std::string(prefix) + "_ct_offset";
    const auto rt_name = std::string(prefix) + "_rt_offset";
    for (const auto& [name, value] : kernel.named_compile_time_args) {
        TT_FATAL(name != ct_name && name != rt_name, "Multicast attachment prefix is already in use");
    }
    TT_FATAL(kernel.compile_time_args.size() <= std::numeric_limits<uint32_t>::max(), "Multicast CT offset overflow");
    kernel.named_compile_time_args.emplace_back(ct_name, ct_offset);
    kernel.named_compile_time_args.emplace_back(rt_name, rt_offset);
}

}  // namespace

void McastImpl::attach(
    ProgramDescriptor& descriptor,
    std::string_view prefix,
    std::span<const std::reference_wrapper<KernelDescriptor>> targets,
    uint32_t first_semaphore_id,
    std::span<const std::reference_wrapper<KernelDescriptor>> observers) const {
    prepare_arguments_();
    require_unbound_();
    TT_FATAL(!targets.empty(), "Multicast attachment requires at least one kernel");

    // Validate staged copies so a failure preserves both caller resources and kernels.
    auto semaphores = descriptor.semaphores;
    std::array<uint32_t, 3> ids{UNUSED_SEM_ID, UNUSED_SEM_ID, UNUSED_SEM_ID};
    const auto count = required_semaphores_();
    const bool shared_source = cfg_.signal_source_semaphore_id.has_value();
    TT_FATAL(
        !shared_source || (count == 3 && wire::transfer_mode(layout_.flags) == TransferMode::Multicast),
        "Mcast: signal_source_semaphore_id requires a rotating hardware-multicast Flag channel");
    // A shared signal source occupies the last positional role and is not allocated here.
    const uint32_t allocated = shared_source ? count - 1 : count;
    if (shared_source) {
        ids[wire::SIGNAL_SOURCE] = *cfg_.signal_source_semaphore_id;
        const auto bound = std::find_if(semaphores.begin(), semaphores.end(), [&](const auto& sem) {
            return sem.core_type == tt::CoreType::WORKER && sem.id == ids[wire::SIGNAL_SOURCE];
        });
        TT_FATAL(bound != semaphores.end(), "Mcast: the shared signal-source semaphore does not exist");
        for (const auto& group : groups_) {
            for (const auto& sender : group.senders_) {
                TT_FATAL(
                    bound->core_ranges.contains(sender),
                    "Mcast: the shared signal-source semaphore must exist on sender core {}",
                    sender);
            }
        }
    }
    TT_FATAL(
        first_semaphore_id <= std::numeric_limits<uint32_t>::max() - allocated,
        "Multicast semaphore ID range overflows");
    for (uint32_t role = 0; role < allocated; ++role) {
        ids[role] = first_semaphore_id + role;
        const bool collision = std::any_of(semaphores.begin(), semaphores.end(), [&](const auto& sem) {
            return sem.core_type == tt::CoreType::WORKER && sem.id == ids[role] &&
                   sem.core_ranges.intersects(participating_);
        });
        TT_FATAL(!collision, "Multicast semaphore ID collides with an existing resource");
        semaphores.push_back({.id = ids[role], .core_ranges = participating_, .initial_value = 0});
    }
    const bool chain = wire::transfer_mode(layout_.flags) == TransferMode::ChainUnicast;
    // Observers read the flag in place (McastArgs::observe_signal()), so it must be one fixed sender's multicast Flag.
    TT_FATAL(
        observers.empty() ||
            (!chain && !cfg_.handshake && cfg_.data_ready == dataflow_kernel_lib::DataReadySignal::Flag &&
             std::none_of(groups_.begin(), groups_.end(), [](const auto& g) { return g.rotating(); })),
        "Multicast observers need a fixed-sender hardware-multicast Flag channel without a handshake");
    for (auto observer : observers) {
        TT_FATAL(
            participating_.contains(observer.get().core_ranges),
            "Multicast observer kernels must be placed on the channel's cores (its flag lives there)");
    }
    std::set<const KernelDescriptor*> selected;
    std::vector<KernelDescriptor> kernels;
    kernels.reserve(targets.size() + observers.size());
    std::vector<std::reference_wrapper<KernelDescriptor>> all(targets.begin(), targets.end());
    all.insert(all.end(), observers.begin(), observers.end());
    for (size_t k = 0; k < all.size(); ++k) {
        auto target = all[k];
        const bool observer = k >= targets.size();
        TT_FATAL(selected.insert(&target.get()).second, "Duplicate multicast attachment kernel");
        auto kernel = target.get();
        const auto noc = kernel_noc(kernel, prepared_arch_);
        auto metadata = argument_metadata_(&kernel.core_ranges);
        if (observer) {  // the flag's semaphore only: no pipe face, so no NoC constraint
            metadata.kernel.capabilities = 0;
            metadata.kernel.roles = 0;
        }
        const auto ct = compile_time_args_(ids, metadata);
        size_t rt_offset = 0;
        std::set<CoreCoord> runtime_cores;
        for (const auto& [core, args] : kernel.runtime_args) {
            TT_FATAL(kernel.core_ranges.contains(core), "Multicast runtime arguments target an unplaced core");
            TT_FATAL(runtime_cores.insert(core).second, "Duplicate per-core multicast runtime arguments");
            rt_offset = std::max(rt_offset, args.size());
        }
        TT_FATAL(rt_offset <= std::numeric_limits<uint32_t>::max(), "Multicast RT offset overflow");
        TT_FATAL(
            kernel.compile_time_args.size() <= std::numeric_limits<uint32_t>::max() - ct.size(),
            "Multicast CT offset overflow");
        append_offsets(
            kernel, prefix, static_cast<uint32_t>(kernel.compile_time_args.size()), static_cast<uint32_t>(rt_offset));
        // Check against original prefixes, before padding could hide an invalid binding.
        for (const auto& binding : kernel.buffer_bindings) {
            const auto entry = std::find_if(
                kernel.runtime_args.begin(),
                kernel.runtime_args.end(),
                [&](const KernelDescriptor::RuntimeArgs::value_type& item) { return item.first == binding.core; });
            TT_FATAL(
                entry != kernel.runtime_args.end() && binding.arg_idx < entry->second.size(),
                "Multicast attachment encountered an invalid buffer binding");
        }
        for (const auto& core : corerange_to_cores(kernel.core_ranges)) {
            if (const auto* group = group_for_core_(core)) {
                const bool sender =
                    std::find(group->senders_.begin(), group->senders_.end(), core) != group->senders_.end();
                TT_FATAL(
                    observer || !(sender || chain) || noc == cfg_.noc,
                    "Multicast sender/forwarder NoC differs from the configured multicast NoC");
            }
            auto entry = std::find_if(
                kernel.runtime_args.begin(),
                kernel.runtime_args.end(),
                [&](const KernelDescriptor::RuntimeArgs::value_type& item) { return item.first == core; });
            if (entry == kernel.runtime_args.end()) {
                kernel.runtime_args.emplace_back(core, std::vector<uint32_t>{});
                entry = std::prev(kernel.runtime_args.end());
            }
            const auto payload = runtime_args_(core, metadata);
            TT_FATAL(
                rt_offset <= std::numeric_limits<uint32_t>::max() - payload.size(),
                "Multicast runtime argument positions overflow");
            auto& args = entry->second;
            args.resize(rt_offset, 0);
            args.insert(args.end(), payload.begin(), payload.end());
        }
        kernel.compile_time_args.insert(kernel.compile_time_args.end(), ct.begin(), ct.end());
        kernels.push_back(std::move(kernel));
    }
    descriptor.semaphores = std::move(semaphores);
    for (size_t i = 0; i < all.size(); ++i) {
        all[i].get() = std::move(kernels[i]);
    }
    descriptor_next_semaphore_id_ = first_semaphore_id + allocated;
    descriptor_signal_source_id_ =
        ids[wire::SIGNAL_SOURCE] == UNUSED_SEM_ID || chain ? std::nullopt : std::optional(ids[wire::SIGNAL_SOURCE]);
}

std::optional<uint32_t> McastImpl::signal_source_semaphore_id() const {
    TT_FATAL(
        descriptor_next_semaphore_id_.has_value(),
        "signal_source_semaphore_id() requires a successful ProgramDescriptor attachment");
    return descriptor_signal_source_id_;
}

uint32_t McastImpl::next_semaphore_id() const {
    TT_FATAL(
        descriptor_next_semaphore_id_.has_value(),
        "next_semaphore_id() requires a successful ProgramDescriptor attachment");
    return *descriptor_next_semaphore_id_;
}

void attach_absent_mcast(KernelDescriptor& kernel, std::string_view prefix) {
    TT_FATAL(
        !std::holds_alternative<ComputeConfigDescriptor>(kernel.config),
        "Multicast attachment requires a data-movement kernel");
    auto staged = kernel;
    append_offsets(staged, prefix, static_cast<uint32_t>(staged.compile_time_args.size()), 0);
    staged.compile_time_args.push_back(dataflow_kernel_lib::mcast_wire::ABSENT);
    kernel = std::move(staged);
}

}  // namespace ttnn::kernel_lib::host
