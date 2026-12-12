// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
// UMD: re-exports tt::ARCH (used in hal::get_arch return type).
#include <tt-umd/types/arch.hpp>

namespace tt::tt_metal::hal {

/**
 * @brief Uses the hardware abstraction layer to inform client of the architecture
 *
 * @return Architecture enum defined by UMD
 */
tt::ARCH get_arch();

/**
 * @brief Uses the hardware abstraction layer to inform client of the architecture name
 *
 * @return Name
 */
std::string get_arch_name();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific DRAM alignment.
 *
 * @return Alignment requirement in bytes
 */
uint32_t get_dram_alignment();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific L1 alignment.
 *
 * @return Alignment requirement in bytes
 */
uint32_t get_l1_alignment();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific PCIE alignment.
 *
 * @return Alignment requirement in bytes
 */
uint32_t get_pcie_alignment();

/**
 * @brief Uses the hardware abstraction layer to inform client of the architecture specific maximum
 * NoC burst size (NOC_MAX_BURST_SIZE from the architecture's noc_parameters.h).
 *
 * @return Maximum NoC burst size in bytes
 */
uint32_t get_noc_max_burst_size_bytes();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific address.
 * this address corresponds to the beginning of free space in the ERISC's L1 SRAM
 *
 * @return address
 */
uint32_t get_erisc_l1_unreserved_base();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific size.
 * this size corresponds to the total free space in the ERISC's L1 SRAM for host usage
 *
 * @return size in bytes
 */
uint32_t get_erisc_l1_unreserved_size();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific size.
 * This size corresponds to the maximum size of the L1 SRAM buffer that can be
 * used by the application, if the ringbuffer size is set to 0.
 *
 * @return size in bytes
 */
uint32_t get_max_worker_l1_unreserved_size();

/**
 * @brief Uses the hardware abstraction layer to inform client of architecture specific address.
 * This address is the lowest a Tensix worker's default layout leaves unreserved, past the firmware and the
 * default kernel config ring; fabric connection semaphores must sit at or above it.
 *
 * @return address
 */
uint32_t get_tensix_default_unreserved_base();

/**
 * @brief Uses the hardware abstraction layer to fetch the representable epsilon value.
 *
 * @return SFPU epsilon value
 */
float get_eps();

/**
 * @brief Uses the hardware abstraction layer to fetch the representable NaN value.
 *
 * @return SFPU NaN value
 */
float get_nan();

/**
 * @brief Uses the hardware abstraction layer to fetch the representable Infinity value.
 *
 * @return SFPU Infinity value
 */
float get_inf();

/**
 * @brief Uses the hardware abstraction layer to get the maximum number of dataflow buffers per core.
 *
 * @return Maximum number of dataflow buffers
 */
uint32_t get_num_dataflow_buffers();

/**
 * @brief Uses the hardware abstraction layer to get the maximum number of dataflow buffers per core.
 *
 * @deprecated Use get_num_dataflow_buffers(). This API will be removed after 2026-10-23.
 * @return Maximum number of dataflow buffers
 */
[[deprecated("Use get_num_dataflow_buffers(). This API will be removed after 2026-10-23.")]]
uint32_t get_arch_num_circular_buffers();

}  // namespace tt::tt_metal::hal
