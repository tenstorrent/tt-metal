// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/discovery/hal.hpp>
#include "common/tt_backend_api_types.hpp"
#include <tt-umd/types/arch.hpp>
#include <cstdint>
#include <string>

#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/context/metal_context.hpp"

// NOLINTBEGIN(misc-unused-using-decls)
using tt::tt_metal::HalL1MemAddrType;
using tt::tt_metal::HalMemType;
using tt::tt_metal::HalProgrammableCoreType;
// NOLINTEND(misc-unused-using-decls)

namespace tt::tt_metal::hal {

tt::ARCH get_arch() { return tt::tt_metal::MetalContext::instance().hal().get_arch(); }

std::string get_arch_name() {
    auto arch_enum = tt::tt_metal::MetalContext::instance().hal().get_arch();
    return tt::get_string_lowercase(arch_enum);
}

uint32_t get_dram_alignment() { return tt::tt_metal::MetalContext::instance().hal().get_alignment(HalMemType::DRAM); }

uint32_t get_l1_alignment() { return tt::tt_metal::MetalContext::instance().hal().get_alignment(HalMemType::L1); }

uint32_t get_pcie_alignment() { return tt::tt_metal::MetalContext::instance().hal().get_alignment(HalMemType::HOST); }

uint32_t get_noc_max_burst_size_bytes() {
    return tt::tt_metal::MetalContext::instance().hal().get_noc_max_burst_size_bytes();
}

uint32_t get_erisc_l1_unreserved_base() {
    const auto& hal_ref = tt::tt_metal::MetalContext::instance().hal();
    return hal_ref.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
}

uint32_t get_erisc_l1_unreserved_size() {
    const auto& hal_ref = tt::tt_metal::MetalContext::instance().hal();
    return hal_ref.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
}

uint32_t get_max_worker_l1_unreserved_size() {
    const auto& hal_ref = tt::tt_metal::MetalContext::instance().hal();
    size_t l1_end = hal_ref.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
                    hal_ref.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    return l1_end - hal_ref.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::KERNEL_CONFIG);
}

uint32_t get_tensix_default_unreserved_base() {
    const auto& hal_ref = tt::tt_metal::MetalContext::instance().hal();
    return hal_ref.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
}

float get_eps() { return tt::tt_metal::MetalContext::instance().hal().get_eps(); }

float get_nan() { return tt::tt_metal::MetalContext::instance().hal().get_nan(); }

float get_inf() { return tt::tt_metal::MetalContext::instance().hal().get_inf(); }

uint32_t get_num_dataflow_buffers() { return tt::tt_metal::MetalContext::instance().hal().get_num_dataflow_buffers(); }

uint32_t get_arch_num_circular_buffers() { return get_num_dataflow_buffers(); }

}  // namespace tt::tt_metal::hal
