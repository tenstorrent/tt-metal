// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/core_coordinates.hpp>

namespace tt::llrt {
class RunTimeOptions;
}  // namespace tt::llrt

namespace tt::umd {
class SocDescriptor;
}  // namespace tt::umd

namespace tt::tt_metal {

class Hal;
class MetalContext;

// The worker rows of each die of a Quasar package of several dies (QSR3.A2), in NOC coordinates: die d has rows
// [first_worker_row + d * row_pitch, + worker_rows). row_pitch is 0 on a single die.
struct NocDieRows {
    uint32_t first_worker_row = 0;
    uint32_t worker_rows = 0;
    uint32_t row_pitch = 0;
};

// Each run of contiguous Tensix rows (harvested rows included) is one die. TT_FATALs unless the runs have the same
// height at a uniform pitch.
NocDieRows get_noc_die_rows(const tt::umd::SocDescriptor& soc_desc);

// Device-specific configuration snapshot consumed by the JIT build system.
//
// Captures the hardware topology, dispatch layout, and memory parameters that
// influence kernel compilation. Instances are intended to be created once per
// device via `create_jit_device_config` and then treated as read-only; the
// build pipeline uses these values to produce compiler defines and to compute
// a cache key that uniquely identifies a build configuration.
struct JitDeviceConfig {
    const Hal* hal = nullptr;
    tt::ARCH arch = tt::ARCH::Invalid;

    size_t num_dram_banks = 0;
    size_t num_l1_banks = 0;
    CoreCoord pcie_core{0, 0};

    uint32_t harvesting_mask = 0;
    DispatchCoreType dispatch_core_type = DispatchCoreType::WORKER;
    // Effective dispatch placement (Quasar: DISPATCH vs WORKER from soc/env, not DispatchCoreConfig alone).
    tt::CoreType resolved_dispatch_core_type = tt::CoreType::WORKER;
    bool fds_signalling = false;
    DispatchCoreAxis dispatch_core_axis = DispatchCoreAxis::ROW;
    bool coordinate_virtualization_enabled = false;

    uint32_t dispatch_message_addr = 0;
    uint32_t max_dfbs = 0;
    uint8_t num_hw_cqs = 0;

    bool routing_fw_enabled = false;

    // Quasar with an ATT map: whether the interleaved L1 banks form one ascending selector run, which the address
    // generator's interleaved recipe assumes (quasar_att::worker_banks_form_selector_run). Where they do not, kernels
    // get TT_TA_ADDRGEN_INTERLEAVED_L1_SW and those transfers use software addresses. (DRAM banks always do: checked
    // per map at compile time.)
    bool l1_banks_form_selector_run = true;

    // Quasar package of several dies (QSR3.A2); all zero on a single die.
    NocDieRows noc_die_rows;

    // Pre-computed in the factory so that JitBuildEnv::init can consume it without
    // calling get_profiler_dram_bank_size_per_risc_bytes(), which has a side-effect
    // of mutating rtoptions (set_profiler_program_support_count). The build module
    // must only observe const RunTimeOptions; any mutation belongs in the factory or
    // in the profiler subsystem itself.
    uint32_t profiler_dram_bank_size_per_risc_bytes = 0;
};

// Construct a JitDeviceConfig by querying a live device through the MetalContext that owns it.
//
// All topology and memory parameters (bank counts, PCIe core location,
// harvesting mask, dispatch layout, etc.) are read from the cluster and SoC
// descriptor for the given `device_id`; nothing is inferred from static
// configuration files alone. Because of this, the device must be accessible at
// call time, and the context's dispatch state must be initialized.
//
// Not thread-safe: may update ctx.rtoptions() (profiler program support count).
JitDeviceConfig create_jit_device_config(ChipId device_id, uint8_t num_hw_cqs, MetalContext& ctx);

// enumerate_jit_device_configs walks `core_descriptor_path` YAML; `soc_descriptor_path` must be the
// matching SoC descriptor YAML used to derive base DRAM bank count (dram_views section).
void enumerate_jit_device_configs(
    tt::ARCH arch,
    const std::string& core_descriptor_path,
    const std::string& soc_descriptor_path,
    const std::function<void(const JitDeviceConfig&)>& callback);

// Iterate every JitDeviceConfig that is officially supported for ahead-of-time
// (offline) compilation, covering both firmware precompile and offline kernel
// compile. Resolves core/SoC descriptor paths under the rtoptions root and
// expands each (arch, core_descriptor, soc_descriptor) tuple via
// enumerate_jit_device_configs. The supported-products table itself is an
// implementation detail of jit_device_config.cpp.
void enumerate_offline_compile_device_configs(
    const tt::llrt::RunTimeOptions& rtoptions, const std::function<void(const JitDeviceConfig&)>& callback);

}  // namespace tt::tt_metal
