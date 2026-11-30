// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/tensor_prefetcher_blackhole_sender.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/buffers/drisc_l1_arena.hpp"
#include "impl/buffers/tensor_prefetcher_layout.hpp"
#include "impl/buffers/tensor_prefetcher_request.hpp"
#include "impl/buffers/tensor_prefetcher_sender_backend.hpp"
#include "impl/buffers/tensor_prefetcher_transport.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/kernels/kernel.hpp"  // DramConfig + CreateKernel(DramConfig)
#include "llrt/hal.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/hw/inc/hostdev/socket.h"  // receiver_socket_md (for L1 layout sizing)

namespace tt::tt_metal::distributed {

namespace {

// Blackhole MPFE round-robin weights occupy the 3-bit field defined by
// GDDR_MC_MPFE_CFG_ROUNDROBIN_WEIGHT_MASK in the DRISC-only register map.
constexpr uint32_t kMaxMpfeWeight = 7;
constexpr std::string_view kBenchmarkMpfeEnvPrefix = "TT_METAL_BENCHMARK_TENSOR_PREFETCHER_";

uint32_t get_mpfe_port(const metal_SocDescriptor& soc_desc, const CoreCoord& sender_logical_core) {
    const CoreCoord sender_physical = soc_desc.get_physical_dram_core_from_logical(sender_logical_core);
    const tt::umd::CoreCoord sender_subchannel = soc_desc.translate_coord_to(
        tt::umd::CoreCoord(sender_physical.x, sender_physical.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED),
        tt::CoordSystem::LOGICAL);
    // MPFE P0 is tied off. Blackhole DRAM tiles D0..D2 (logical subchannels 0..2)
    // enter through the register-map ports P1..P3.
    return sender_subchannel.y + 1;
}

// Look up a Tensor Prefetcher benchmark environment variable by suffix.
const char* benchmark_mpfe_env(std::string_view suffix, std::string& name) {
    name = std::string(kBenchmarkMpfeEnvPrefix) + std::string(suffix);
    return std::getenv(name.c_str());
}

// Benchmark overrides and their telemetry are opt-in so stale individual weight
// variables cannot silently alter a normal caller's explicit configuration.
bool benchmark_mpfe_enabled() {
    std::string name;
    const char* value = benchmark_mpfe_env("ENABLE", name);
    if (value == nullptr) {
        return false;
    }
    TT_FATAL((value[0] == '0' || value[0] == '1') && value[1] == '\0', "{} must be 0 or 1, got '{}'", name, value);
    return value[0] == '1';
}

// Use the benchmark environment override when set, validating it as an MPFE weight.
uint32_t benchmark_mpfe_weight(std::string_view suffix, uint32_t fallback, bool benchmark_enabled) {
    if (!benchmark_enabled) {
        return fallback;
    }
    std::string name;
    const char* value = benchmark_mpfe_env(suffix, name);
    if (value == nullptr) {
        return fallback;
    }
    const uint32_t parsed = static_cast<uint32_t>(value[0] - '0');
    TT_FATAL(
        value[0] >= '0' && parsed <= kMaxMpfeWeight && value[1] == '\0',
        "{} must be one digit in [0, {}], got '{}'",
        name,
        kMaxMpfeWeight,
        value);
    if (parsed != fallback) {
        log_info(tt::LogMetal, "{}={} overrides configured value {}", name, parsed, fallback);
    }
    return parsed;
}

// Use the benchmark environment override when set, validating it as a boolean.
bool benchmark_mpfe_bool(std::string_view suffix, bool fallback, bool benchmark_enabled) {
    if (!benchmark_enabled) {
        return fallback;
    }
    std::string name;
    const char* value = benchmark_mpfe_env(suffix, name);
    if (value == nullptr) {
        return fallback;
    }
    TT_FATAL((value[0] == '0' || value[0] == '1') && value[1] == '\0', "{} must be 0 or 1, got '{}'", name, value);
    const bool parsed = value[0] == '1';
    if (parsed != fallback) {
        log_info(tt::LogMetal, "{}={} overrides configured value {}", name, parsed ? 1 : 0, fallback ? 1 : 0);
    }
    return parsed;
}

struct MpfeWeights {
    uint32_t free_sender;
    uint32_t noc1_sender;
    uint32_t ordinary;
};

struct MpfePolicy {
    MpfeWeights active;
    bool dynamic;
};

// Blackhole: two DRISC senders per bank, each fed by its own H2D socket.
class BlackholeSenderBackend final : public PrefetcherSenderBackend {
public:
    void resolve_config(const experimental::TensorPrefetcherConfig& config) override {
        benchmark_enabled_ = benchmark_mpfe_enabled();
        const experimental::BlackholeTensorPrefetcherConfig requested_config =
            config.blackhole.value_or(experimental::BlackholeTensorPrefetcherConfig{});
        const experimental::BlackholeTensorPrefetcherConfig effective_config{
            .free_sender_mpfe_weight = benchmark_mpfe_weight(
                "FREE_SENDER_WEIGHT", requested_config.free_sender_mpfe_weight, benchmark_enabled_),
            .noc1_sender_mpfe_weight = benchmark_mpfe_weight(
                "NOC1_SENDER_WEIGHT", requested_config.noc1_sender_mpfe_weight, benchmark_enabled_),
            .ordinary_mpfe_weight =
                benchmark_mpfe_weight("ORDINARY_WEIGHT", requested_config.ordinary_mpfe_weight, benchmark_enabled_),
            .dynamic_mpfe_weighting = benchmark_mpfe_bool(
                "DYNAMIC_MPFE_WEIGHTING", requested_config.dynamic_mpfe_weighting, benchmark_enabled_),
        };
        TT_FATAL(
            effective_config.free_sender_mpfe_weight <= kMaxMpfeWeight &&
                effective_config.noc1_sender_mpfe_weight <= kMaxMpfeWeight &&
                effective_config.ordinary_mpfe_weight <= kMaxMpfeWeight,
            "Tensor prefetcher MPFE weights must be in [0, {}], got {}/{}/{}",
            kMaxMpfeWeight,
            effective_config.free_sender_mpfe_weight,
            effective_config.noc1_sender_mpfe_weight,
            effective_config.ordinary_mpfe_weight);

        mpfe_policy_ = MpfePolicy{
            .active =
                {
                    .free_sender = effective_config.free_sender_mpfe_weight,
                    .noc1_sender = effective_config.noc1_sender_mpfe_weight,
                    .ordinary = effective_config.ordinary_mpfe_weight,
                },
            .dynamic = effective_config.dynamic_mpfe_weighting,
        };
        if (benchmark_enabled_) {
            log_info(
                tt::LogMetal,
                "TENSOR_PREFETCHER_MPFE_POLICY active={}/{}/{} dynamic={} source=benchmark_env",
                mpfe_policy_->active.free_sender,
                mpfe_policy_->active.noc1_sender,
                mpfe_policy_->active.ordinary,
                mpfe_policy_->dynamic ? 1 : 0);
        }
    }

    std::vector<uint32_t> sender_banks() const override { return {}; }

    uint32_t senders_per_bank() const override { return kSendersPerBank; }

    KernelRegionCarve carve(const MeshDevice& mesh_device) const override {
        const Hal& hal = mesh_device.impl().metal_env().get_hal();
        return carve_kernel_region(
            hal,
            mesh_device.impl().drisc_l1_arena(),
            "socket buffers",
            /*stage_ring_cap_bytes=*/std::nullopt,
            /*stage_ring_alignment_bytes=*/std::nullopt,
            [&hal](KernelRegionCarve& carve, uint32_t kernel_region_base) {
                const SocketBufferLayout layout = socket_buffer_layout(hal, kernel_region_base);
                carve.signal_slots_l1_addr = layout.signal_slots_l1_addr;
                carve.signal_slot_stride = layout.signal_slot_stride;
                carve.stage_ring_base = layout.stage_ring_base;
            });
    }

    PreparedSenders prepare_senders(
        MeshDevice& mesh_device,
        const std::vector<IDevice*>& devices,
        const std::vector<CoreCoord>& sender_logical_cores,
        const KernelRegionCarve& carve) const override {
        const SocketBufferLayout layout = socket_buffer_layout(
            mesh_device.impl().metal_env().get_hal(),
            static_cast<uint32_t>(mesh_device.impl().drisc_l1_arena().kernel_working_region_base()));
        std::unique_ptr<H2DSocketTransport> sockets = std::make_unique<H2DSocketTransport>(
            mesh_device, devices, sender_logical_cores, layout.socket_config_l1_addr, layout.socket_data_l1_addr);
        std::vector<std::unique_ptr<Program>> programs =
            build_programs(mesh_device, devices, sender_logical_cores, carve, layout, *sockets);
        zero_signal_slots(mesh_device, devices, sender_logical_cores, carve);
        H2DSocketTransport* const socket_transport = sockets.get();
        return PreparedSenders{
            .programs = std::move(programs), .transport = std::move(sockets), .sockets = socket_transport};
    }

    bool benchmark_enabled() const override { return benchmark_enabled_; }

    bool delivers_to_dram_receivers() const override { return false; }

    bool serves_op_signals() const override { return true; }

private:
    static constexpr const char* kKernelPath = "tt_metal/impl/buffers/kernels/tensor_prefetcher.cpp";
    static constexpr uint32_t kSendersPerBank = 2;
    // GDDR subchannels per bank the sender roles assume.
    static constexpr uint32_t kGddrSubchannelsPerBank = 3;

    // [signal slots | socket_config | socket_data FIFO | selector scratch], then the stage ring. Each DRAM core hosts
    // exactly one H2DSocket recv (for its own sender), so the layout is uniform across all DRAM cores. The MeshBuffer
    // L1 allocator can't reach DRAM-core L1, so the addresses go to the H2DSocket bypass ctor directly (see
    // h2d_socket_internal.hpp).
    struct SocketBufferLayout {
        uint32_t signal_slots_l1_addr = 0;
        uint32_t signal_slot_stride = 0;
        uint32_t socket_config_l1_addr = 0;
        uint32_t socket_data_l1_addr = 0;
        uint32_t selector_scratch_l1_addr = 0;
        uint32_t stage_ring_base = 0;
    };

    static SocketBufferLayout socket_buffer_layout(const Hal& hal, uint32_t kernel_region_base) {
        const uint32_t l1_alignment = hal.get_alignment(HalMemType::L1);
        const uint32_t pcie_alignment = hal.get_alignment(HalMemType::HOST);
        const uint32_t page_size = tt::align(kRequestPageBytes, pcie_alignment);
        const uint32_t socket_fifo_size = tt::align(page_size * kSocketFifoPages, pcie_alignment);
        const uint32_t socket_config_bytes = tt::align(sizeof(receiver_socket_md), pcie_alignment);
        const uint32_t socket_data_bytes = socket_fifo_size + pcie_alignment;
        SocketBufferLayout layout;
        // Signal slots at the front of the region: a uint32 counter per command queue, written by the
        // dispatcher for WaitForCqOnTensorPrefetcher, then one per op signal, incremented by device
        // kernels; the kernel's WAIT_SIGNAL handler polls them.
        layout.signal_slot_stride = l1_alignment;
        const uint32_t signal_slots_bytes = kNumSignalSlots * layout.signal_slot_stride;
        layout.signal_slots_l1_addr = tt::align(kernel_region_base, l1_alignment);
        layout.socket_config_l1_addr = tt::align(layout.signal_slots_l1_addr + signal_slots_bytes, pcie_alignment);
        layout.socket_data_l1_addr = tt::align(layout.socket_config_l1_addr + socket_config_bytes, pcie_alignment);
        // The selector scratch takes a NoC read from DRAM, which lands at the same offset within a
        // DRAM-alignment word as its source, and selector pages start DRAM-aligned.
        const uint32_t dram_alignment = hal.get_alignment(HalMemType::DRAM);
        layout.selector_scratch_l1_addr = tt::align(layout.socket_data_l1_addr + socket_data_bytes, dram_alignment);
        layout.stage_ring_base =
            tt::align(layout.selector_scratch_l1_addr + kTensorPrefetcherSelectorScratchBytes, l1_alignment);
        return layout;
    }

    std::vector<std::unique_ptr<Program>> build_programs(
        MeshDevice& mesh_device,
        const std::vector<IDevice*>& devices,
        const std::vector<CoreCoord>& sender_logical_cores,
        const KernelRegionCarve& carve,
        const SocketBufferLayout& layout,
        const H2DSocketTransport& sockets) const {
        const uint32_t socket_page_size = sockets.page_bytes();
        const uint32_t num_senders = static_cast<uint32_t>(sender_logical_cores.size());

        std::vector<std::unique_ptr<Program>> programs;
        for (uint32_t d = 0; d < devices.size(); ++d) {
            auto program = std::make_unique<Program>(CreateProgram(mesh_device));
            const auto& soc_desc = mesh_device.impl().metal_env().get_cluster().get_soc_desc(devices[d]->id());
            TT_FATAL(
                soc_desc.get_grid_size(tt::CoreType::DRAM).y == kGddrSubchannelsPerBank,
                "Tensor prefetcher expected {} GDDR subchannels per bank, found {}",
                kGddrSubchannelsPerBank,
                soc_desc.get_grid_size(tt::CoreType::DRAM).y);

            for (uint32_t s = 0; s < num_senders; ++s) {
                const CoreCoord sender_logical = sender_logical_cores[s];
                const uint32_t bank_id = static_cast<uint32_t>(sender_logical.x);
                const uint32_t bank_sender_base = kSendersPerBank * bank_id;
                const bool controls_ordinary_mpfe = mpfe_policy_.has_value() && s == bank_sender_base;
                uint32_t own_mpfe_port = 0;
                uint32_t ordinary_mpfe_port = 0;
                uint32_t own_active_mpfe_weight = 0;
                uint32_t ordinary_mpfe_weight = 0;
                bool dynamic_mpfe_weighting = false;
                if (mpfe_policy_.has_value()) {
                    const uint32_t free_sender_port = get_mpfe_port(soc_desc, sender_logical_cores[bank_sender_base]);
                    const uint32_t noc1_sender_port =
                        get_mpfe_port(soc_desc, sender_logical_cores[bank_sender_base + 1]);
                    own_mpfe_port = controls_ordinary_mpfe ? free_sender_port : noc1_sender_port;
                    own_active_mpfe_weight =
                        controls_ordinary_mpfe ? mpfe_policy_->active.free_sender : mpfe_policy_->active.noc1_sender;
                    ordinary_mpfe_weight = mpfe_policy_->active.ordinary;
                    dynamic_mpfe_weighting = mpfe_policy_->dynamic;
                    // Logical DRAM y=0 is the harvest-stable NOC0 worker-endpoint role, not raw
                    // hardware subchannel 0. get_mpfe_port resolves that role through this device's
                    // physical subchannel and maps hardware subchannels 0..2 to MPFE P1..P3.
                    ordinary_mpfe_port = get_mpfe_port(soc_desc, CoreCoord{bank_id, 0});
                }

                std::vector<uint32_t> compile_args = {
                    carve.stage_ring_base,
                    carve.stage_ring_size,
                    socket_page_size,
                    carve.signal_slots_l1_addr,
                    carve.signal_slot_stride,
                    static_cast<uint32_t>(controls_ordinary_mpfe),
                    own_active_mpfe_weight,
                    ordinary_mpfe_weight,
                    static_cast<uint32_t>(dynamic_mpfe_weighting),
                    static_cast<uint32_t>(mpfe_policy_.has_value()),
                    layout.selector_scratch_l1_addr,
                };

                // WATCHER_NOINLINE only takes effect in watcher builds: it lets the compiler outline the
                // FORCE_INLINE helpers there, without which the watcher's NoC checks inlined at every
                // call push this kernel past the DRISC firmware window. Other builds are unaffected.
                KernelHandle kernel_id = CreateKernel(
                    *program,
                    kKernelPath,
                    sender_logical,
                    DramConfig{
                        .noc = NOC::NOC_0, .compile_args = compile_args, .defines = {{"WATCHER_NOINLINE", "1"}}});

                const uint32_t socket_addr = sockets.config_buffer_address(d * num_senders + s);
                // The free sender passes the op signal counts it waits for on to the bank's NOC1-endpoint sender,
                // which no signal reaches (see the kernel's WAIT_SIGNAL handler), at coords DRAM harvesting may
                // move per device.
                uint32_t op_signal_forward_xy = 0;
                if (s == bank_sender_base) {
                    op_signal_forward_xy = pack_virtual_xy(devices[d]->virtual_core_from_logical_core(
                        sender_logical_cores[bank_sender_base + 1], CoreType::DRAM));
                }
                std::vector<uint32_t> rt_args = {
                    bank_id, socket_addr, own_mpfe_port, ordinary_mpfe_port, op_signal_forward_xy};
                SetRuntimeArgs(*program, kernel_id, sender_logical, rt_args);
            }

            programs.push_back(std::move(program));
        }
        return programs;
    }

    // Zero every sender's signal slots before its kernel starts. An op may signal as soon as Start
    // returns, possibly before the kernel runs its first instruction, and an increment that lands on
    // a zeroed slot is never lost; zeroing from the kernel could erase it.
    static void zero_signal_slots(
        const MeshDevice& mesh_device,
        const std::vector<IDevice*>& devices,
        const std::vector<CoreCoord>& sender_logical_cores,
        const KernelRegionCarve& carve) {
        const std::vector<std::byte> zero_slots(kNumSignalSlots * carve.signal_slot_stride, std::byte{0});
        for (IDevice* device : devices) {
            for (const CoreCoord& sender : sender_logical_cores) {
                write_dram_sender_l1(mesh_device, device, sender, carve.signal_slots_l1_addr, zero_slots);
            }
            mesh_device.impl().metal_env().get_cluster().l1_barrier(device->id());
        }
    }

    bool benchmark_enabled_ = false;
    std::optional<MpfePolicy> mpfe_policy_;
};

}  // namespace

std::unique_ptr<PrefetcherSenderBackend> make_blackhole_sender_backend() {
    return std::make_unique<BlackholeSenderBackend>();
}

}  // namespace tt::tt_metal::distributed
