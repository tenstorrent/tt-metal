// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <string>
#include <string_view>

#include "context.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "device_utils.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal::tools::mem_bench {

std::vector<uint32_t> read_cores(distributed::MeshDevice* device, const CoreRange& cores, uint32_t addr) {
    std::vector<uint32_t> data;
    data.reserve(cores.size());
    for (size_t xi = cores.start_coord.x; xi <= cores.end_coord.x; ++xi) {
        for (size_t yi = cores.start_coord.y; yi <= cores.end_coord.y; ++yi) {
            std::vector<uint32_t> single_data;
            slow_dispatch::ReadFromL1(*device, CoreCoord{xi, yi}, addr, sizeof(uint32_t), single_data);
            data.push_back(single_data[0]);
        }
    }
    return data;
}

std::optional<CoreRange> configure_kernels(
    distributed::MeshDevice* device,
    ProgramSpec& spec,
    const Context& context,
    uint32_t start_y,
    uint32_t num_kernels,
    bool is_writer,
    uint32_t pcie_size,
    uint32_t pcie_offset) {
    constexpr std::string_view k_PcieBenchKernel = "tt_metal/tools/mem_bench/kernels/mem_bench_kernel.cpp";
    const auto grid_size = device->logical_grid_size();
    const auto max_x = grid_size.x;
    uint32_t total_kernel_transfer = context.total_size;
    uint32_t kernel_transfer_size = context.page_size;

    if (!kernel_transfer_size) {
        kernel_transfer_size = total_kernel_transfer;
    } else if (!num_kernels) {
        return {};
    }

    // Number readers either less than one row
    // or a multiple of the rows
    CoreCoord start_coord{0, start_y};
    CoreCoord end_coord;
    if (num_kernels <= max_x) {
        end_coord.x = start_coord.x + num_kernels - 1;
        end_coord.y = start_coord.y;
    } else {
        const auto number_of_rows = num_kernels / max_x;
        const auto last_row_width = (num_kernels % max_x) ? num_kernels % max_x : max_x;
        end_coord.x = start_coord.x + last_row_width - 1;
        end_coord.y = number_of_rows - 1;
    }
    CoreRange core_range{start_coord, end_coord};

    // Unused args stay 0: the kernel skips the read path when my_rd_dst_addr is 0 and the write path when
    // pcie_wr_size is 0.
    KernelSpec::CompileTimeArgs compile_args = {
        {"my_rd_dst_addr", 0},
        {"pcie_rd_base", 0},
        {"pcie_rd_size", 0},
        {"pcie_rd_transfer_size", 0},
        {"my_bytes_rd_addr", context.device_address.rd_bytes},
        {"pcie_wr_base", 0},
        {"pcie_wr_size", 0},
        {"pcie_wr_transfer_size", 0},
        {"my_bytes_wr_addr", context.device_address.wr_bytes},
        {"my_total_work", total_kernel_transfer},
        {"my_cycles_addr", context.device_address.cycles},
    };
    if (is_writer) {
        compile_args["pcie_wr_base"] = pcie_offset;
        compile_args["pcie_wr_size"] = pcie_size;
        compile_args["pcie_wr_transfer_size"] = kernel_transfer_size;
    } else {
        compile_args["my_rd_dst_addr"] = context.device_address.unreserved;
        compile_args["pcie_rd_base"] = pcie_offset;
        compile_args["pcie_rd_size"] = pcie_size;
        compile_args["pcie_rd_transfer_size"] = kernel_transfer_size;
    }

    const std::string kernel_name = is_writer ? "mem_bench_writer" : "mem_bench_reader";
    spec.kernels.push_back(KernelSpec{
        .unique_id = KernelSpecName{kernel_name},
        .source = std::filesystem::path{k_PcieBenchKernel},
        .compile_time_args = std::move(compile_args),
        .hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_1,
                    .noc = NOC::NOC_0,
                }},
    });
    spec.work_units.push_back(WorkUnitSpec{
        .name = kernel_name,
        .kernels = {KernelSpecName{kernel_name}},
        .target_nodes = core_range,
    });

    return core_range;
}

}  // namespace tt::tt_metal::tools::mem_bench
