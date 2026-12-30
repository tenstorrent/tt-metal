// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dispatch_query_manager.hpp"

#include <initializer_list>
#include <optional>

#include <tt_stl/assert.hpp>
#include "context/metal_env_accessor.hpp"
#include "core_descriptor.hpp"
#include "dispatch/dispatch_core_manager.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "impl/context/metal_context.hpp"
#include "jit_build/jit_device_config.hpp"
#include "llrt/hal.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <llrt/tt_cluster.hpp>

namespace {

tt_cxy_pair dispatch_core(
    tt::tt_metal::MetalEnv& env, tt::tt_metal::dispatch_core_manager& core_manager, uint8_t cq_id) {
    tt_cxy_pair dispatch_core = tt_cxy_pair(0, 0, 0);
    std::optional<tt_cxy_pair> first_dispatch_core = std::nullopt;
    auto& cluster = tt::tt_metal::MetalEnvAccessor(env).impl().get_cluster();
    for (tt::ChipId device_id : cluster.all_chip_ids()) {
        uint16_t channel = cluster.get_assigned_channel_for_device(device_id);
        if (cluster.get_associated_mmio_device(device_id) == device_id) {
            // Dispatch core is not allocated on this MMIO device or this is a TG system, skip it
            // On TG, local dispatch cores are allocated on MMIO devices, but are not used
            // since programs are not run on these devices. The placement of these cores is
            // irrelevant for the runtime layer, since these are not used. Hence, these are
            // skipped.
            if (not core_manager.is_dispatcher_core_allocated(device_id, channel, cq_id) or
                cluster.is_galaxy_cluster()) {
                continue;
            }
            dispatch_core = core_manager.dispatcher_core(device_id, channel, cq_id);
        } else {
            // Dispatch core is not allocated on this Non-MMIO device, skip it
            if (not core_manager.is_dispatcher_d_core_allocated(device_id, channel, cq_id)) {
                continue;
            }
            dispatch_core = core_manager.dispatcher_d_core(device_id, channel, cq_id);
        }
        if (not first_dispatch_core.has_value()) {
            first_dispatch_core = dispatch_core;
        } else {
            TT_FATAL(
                dispatch_core.x == first_dispatch_core.value().x and dispatch_core.y == first_dispatch_core.value().y,
                "Expected the Dispatch Cores to be consistent across physical devices");
        }
    }
    TT_FATAL(first_dispatch_core.has_value(), "Could not find the dispatch core for {}", cq_id);
    return dispatch_core;
}

std::vector<tt::tt_metal::CoreCoord> get_consistent_logical_cores(
    tt::tt_metal::MetalEnv& env, uint8_t num_hw_cqs, const tt::tt_metal::DispatchCoreConfig& dispatch_core_config) {
    auto user_chips = tt::tt_metal::MetalEnvAccessor(env).impl().get_cluster().user_exposed_chip_ids();
    std::vector<tt::tt_metal::CoreCoord> first_core_set;
    std::vector<tt::tt_metal::CoreCoord> current_cores;

    for (auto chip : user_chips) {
        current_cores = tt::get_logical_dispatch_cores(
            tt::tt_metal::MetalEnvAccessor(env).impl(), chip, num_hw_cqs, dispatch_core_config);
        if (!first_core_set.empty()) {
            TT_FATAL(first_core_set == current_cores, "Expected logical cores to match across user exposed devices");
        } else {
            first_core_set = current_cores;
        }
    }
    return current_cores;
}

std::vector<tt::tt_metal::CoreCoord> populate_all_logical_dispatch_cores(
    tt::tt_metal::MetalEnv& env, uint8_t num_hw_cqs, const tt::tt_metal::DispatchCoreConfig& dispatch_core_config) {
    return get_consistent_logical_cores(env, num_hw_cqs, dispatch_core_config);
}

tt::tt_metal::CommandQueueDispatchLayout generate_cq_dispatch_layout(
    tt::ARCH arch, uint8_t num_hw_cqs, const std::vector<tt::tt_metal::CoreCoord>& dispatch_core_pool) {
    if (arch != tt::ARCH::QUASAR) {
        return {.fd_kernels_on_same_core = false, .num_cqs_per_core = 1};
    }
    const std::vector<tt::tt_metal::CoreCoord> cq_dispatch_cores =
        tt::tt_metal::detail::get_quasar_dispatch_core_per_cq(arch, dispatch_core_pool, num_hw_cqs);

    // No dispatch cores means no CQ placement, however DispatchMemMap is still built so return the default
    // Quasar layout.
    if (cq_dispatch_cores.empty()) {
        return {.fd_kernels_on_same_core = true, .num_cqs_per_core = num_hw_cqs};
    }

    const bool all_cqs_on_one_core =
        std::all_of(cq_dispatch_cores.begin(), cq_dispatch_cores.end(), [&cq_dispatch_cores](const auto& core) {
            return core == cq_dispatch_cores.front();
        });
    if (all_cqs_on_one_core) {
        return {.fd_kernels_on_same_core = true, .num_cqs_per_core = num_hw_cqs};
    }

    // The only placement remaining is one CQ per dispatch core.
    return {.fd_kernels_on_same_core = true, .num_cqs_per_core = 1};
}

}  // namespace

namespace tt::tt_metal {

bool DispatchQueryManager::dispatch_s_enabled() const { return dispatch_s_enabled_; }

bool DispatchQueryManager::distributed_dispatcher() const { return distributed_dispatcher_; }

NOC DispatchQueryManager::go_signal_noc() const { return go_signal_noc_; }

bool DispatchQueryManager::fds_signalling_enabled() const { return fds_signalling_enabled_; }

void DispatchQueryManager::reset(DispatchCoreConfig& dispatch_core_config, uint8_t num_hw_cqs) {
    num_hw_cqs_ = num_hw_cqs;
    dispatch_core_config_ = dispatch_core_config;

    auto& env_impl = MetalEnvAccessor(env_).impl();
    const auto& cluster = env_impl.get_cluster();
    const auto& hal = env_impl.get_hal();
    const auto& rtoptions = env_impl.get_rtoptions();
    const tt::ARCH arch = cluster.arch();

    if (arch == tt::ARCH::QUASAR) {
        TT_FATAL(not cluster.all_chip_ids().empty(), "Cannot reset DispatchQueryManager with no devices");
        const ChipId device_id = *cluster.all_chip_ids().begin();
        resolved_dispatch_core_type_ = resolve_dispatch_core_type(env_impl, device_id, dispatch_core_config_);
        // WORKER (Tensix) and DISPATCH (DE) both co-locate dispatch_s; ETH 2CQ does not.
        dispatch_s_enabled_ =
            (num_hw_cqs == 1 or resolved_dispatch_core_type_ == CoreType::WORKER or
             resolved_dispatch_core_type_ == CoreType::DISPATCH);
        distributed_dispatcher_ = (num_hw_cqs == 1 and resolved_dispatch_core_type_ == CoreType::ETH);
    } else {
        // WH/BH: keep config-derived type/flags.
        resolved_dispatch_core_type_ = get_core_type_from_config(dispatch_core_config_);
        dispatch_s_enabled_ =
            (num_hw_cqs == 1 or dispatch_core_config_.get_dispatch_core_type() == DispatchCoreType::WORKER);
        distributed_dispatcher_ =
            (num_hw_cqs == 1 and dispatch_core_config_.get_dispatch_core_type() == DispatchCoreType::ETH);
    }

    go_signal_noc_ = (dispatch_s_enabled_ and arch != tt::ARCH::QUASAR) ? NOC::NOC_1 : NOC::NOC_0;
    // Populate dispatch cores first: the layout is derived from the cores this pool hands out per CQ.
    logical_dispatch_cores_on_user_chips_ =
        populate_all_logical_dispatch_cores(env_, num_hw_cqs_, dispatch_core_config_);
    cq_dispatch_layout_ = generate_cq_dispatch_layout(arch, num_hw_cqs, logical_dispatch_cores_on_user_chips_);
    // FDS go/completion is a Quasar DE path. The go wire is per dispatch engine, so FDS needs one CQ per dispatch
    // engine. TT_METAL_DISABLE_FDS keeps go/completion on the NOC, for simulators without the PLIC FDS needs; it is
    // temporary, until ttsim supports FDS.
    fds_signalling_enabled_ = resolved_dispatch_core_type_ == CoreType::DISPATCH && hal.supports_fds() &&
                              rtoptions.get_fast_dispatch() && cq_dispatch_layout_.num_cqs_per_core == 1 &&
                              !rtoptions.get_disable_fds();
    // FDS done lanes cover one die's workers. On a package of several dies one dispatch engine drives every die, so
    // go/completion stays on the NOC.
    if (fds_signalling_enabled_ &&
        get_noc_die_rows(cluster.get_soc_desc(*cluster.all_chip_ids().begin())).row_pitch != 0) {
        log_info(tt::LogMetal, "FDS is off on this Quasar package of several dies; go and completion use the NOC");
        fds_signalling_enabled_ = false;
    }
    // Reset the dispatch cores reported by the manager. Will be re-populated when the associated query is made
    dispatch_cores_ = {};
    dispatch_cores_ready_.store(false, std::memory_order_release);
}

const std::vector<tt::tt_metal::CoreCoord>& DispatchQueryManager::get_logical_dispatch_cores(uint32_t device_id) const {
    return tt::get_logical_dispatch_cores(MetalEnvAccessor(env_).impl(), device_id, num_hw_cqs_, dispatch_core_config_);
}

const std::vector<tt::tt_metal::CoreCoord>& DispatchQueryManager::get_logical_dispatch_cores_on_user_chips() const {
    return logical_dispatch_cores_on_user_chips_;
}

tt_cxy_pair DispatchQueryManager::get_dispatch_core(uint8_t cq_id) const {
    if (dispatch_cores_ready_.load(std::memory_order_acquire)) {
        return dispatch_cores_[cq_id];
    }
    std::scoped_lock<std::mutex> lock(modifier_mutex);
    if (dispatch_cores_.empty()) {
        for (auto cq = 0; cq < num_hw_cqs_; cq++) {
            // Populate when queried. Statically allocating at
            // the start of the process causes the dispatch core
            // order to change, which leads to lower performance
            // with ethernet dispatch.
            dispatch_cores_.push_back(dispatch_core(env_, core_manager_, cq));
        }
        if (cq_dispatch_layout_.fd_kernels_on_same_core) {
            // The shared, non-offset L1 regions and the per-CQ zoning in DispatchMemMap are only valid if these CQs
            // really do land on one physical core.
            for (uint8_t cq = 1; cq < cq_dispatch_layout_.num_cqs_per_core; cq++) {
                TT_FATAL(
                    dispatch_cores_[cq] == dispatch_cores_[0],
                    "CQs sharing a dispatch core diverged: CQ 0 resolved to chip {} ({}, {}), CQ {} resolved to "
                    "chip {} ({}, {})",
                    dispatch_cores_[0].chip,
                    dispatch_cores_[0].x,
                    dispatch_cores_[0].y,
                    cq,
                    dispatch_cores_[cq].chip,
                    dispatch_cores_[cq].x,
                    dispatch_cores_[cq].y);
            }
        }
        dispatch_cores_ready_.store(true, std::memory_order_release);
    }
    return dispatch_cores_[cq_id];
}

const CommandQueueDispatchLayout& DispatchQueryManager::cq_dispatch_layout() const { return cq_dispatch_layout_; }

DispatchQueryManager::DispatchQueryManager(
    MetalEnv& env, dispatch_core_manager& core_manager, DispatchCoreConfig& dispatch_core_config, uint8_t num_hw_cqs) :
    env_(env), core_manager_(core_manager) {
    this->reset(dispatch_core_config, num_hw_cqs);
}

}  // namespace tt::tt_metal
