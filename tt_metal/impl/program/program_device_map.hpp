// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-umd/types/core_coordinates.hpp>  // CoreType
#include <tt-metalium/vocabulary/hal_types.hpp>

namespace tt::tt_metal {

using transfer_info_cores = std::variant<CoreCoord, CoreRange>;

struct multicast_transfer_info {
    transfer_info_cores cores;
    uint32_t num_dests;
};

// The NOC multicast destinations of `ranges`. `device` maps logical to virtual cores: a Device, or a
// distributed::MeshDeviceImpl (instantiated for both in program_device_map.cpp).
template <class DeviceT>
std::vector<multicast_transfer_info> extract_dst_noc_multicast_info(
    const DeviceT& device, const std::vector<CoreRange>& ranges, CoreType core_type);
struct transfer_info {
    std::uint32_t dst_base_addr;
    std::vector<std::pair<transfer_info_cores, std::uint32_t>> dst_noc_info;  // noc_encoding, num_mcast_dests
    bool linked;
    std::vector<std::uint32_t> data;
};

struct kernel_bins_transfer_info {
    HalProgrammableCoreType core_type;
    HalProcessorClassType processor_class;
    std::vector<std::uint32_t> dst_base_addrs;  // BRISC, NCRISC, TRISC etc..
    std::vector<std::uint32_t> page_offsets;    // offsets into paged buffer in DRAM
    std::vector<std::uint32_t> lengths;         // WriteLinear lengths
    std::vector<std::uint32_t> processor_ids;   // processor ids that each span is targeted for, for binaries
};

struct ProgramTransferInfo {
    std::uint32_t num_active_cores{};
    std::vector<std::tuple<transfer_info_cores, std::uint32_t, kernel_bins_transfer_info>>
        kernel_bins;                         // noc_encoding, num_mcast_dests, transfer_info
    std::vector<std::uint32_t> binary_data;  // Holds binary data for all program kernels
};

}  // namespace tt::tt_metal
