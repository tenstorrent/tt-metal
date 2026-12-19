// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include "jit_build/build.hpp"
#include "jit_build/build_env_manager.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "impl/kernels/kernel.hpp"
// Access to internal API: ProgramImpl::get_kernels, MeshDeviceImpl
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"

using namespace tt::tt_metal;

TEST_F(MeshDeviceFixture, TensixTestEquivalentDataMovementKernelsWithDifferentProcessors) {
    const std::string kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_4.cpp";

    for (const auto& mesh_device : this->devices_) {
        jit_build_cache_clear();

        DataMovementConfig config_riscv_0 = {.processor = DataMovementProcessor::RISCV_0};
        DataMovementConfig config_riscv_1 = {.processor = DataMovementProcessor::RISCV_1};

        Program program = CreateProgram(*mesh_device);
        KernelHandle kernel_handle_riscv_0 = CreateKernel(program, kernel_file, CoreCoord(0, 0), config_riscv_0);
        KernelHandle kernel_handle_riscv_1 = CreateKernel(program, kernel_file, CoreCoord(0, 0), config_riscv_1);
        program.impl().compile(mesh_device.get());

        const uint32_t tensix_core_type =
            MetalContext::instance().hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
        const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
        const int riscv_0_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(config_riscv_0.processor);
        const int riscv_1_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(config_riscv_1.processor);
        const JitBuildState& build_state_riscv_0 =
            mesh_device->impl().metal_context().build_env_manager().get_kernel_build_state(
                mesh_device->build_id(), tensix_core_type, dm_class_idx, riscv_0_id);
        const JitBuildState& build_state_riscv_1 =
            mesh_device->impl().metal_context().build_env_manager().get_kernel_build_state(
                mesh_device->build_id(), tensix_core_type, dm_class_idx, riscv_1_id);

        const auto& kernels = program.impl().get_kernels(static_cast<uint32_t>(HalProgrammableCoreType::TENSIX));
        const std::string full_kernel_name_riscv_0 = kernels.at(kernel_handle_riscv_0)->get_full_kernel_name();
        const std::string full_kernel_name_riscv_1 = kernels.at(kernel_handle_riscv_1)->get_full_kernel_name();

        const std::string elf_file_path_riscv_0 = build_state_riscv_0.get_target_out_path(full_kernel_name_riscv_0);
        const std::string elf_file_path_riscv_1 = build_state_riscv_1.get_target_out_path(full_kernel_name_riscv_1);

        EXPECT_TRUE(std::filesystem::exists(elf_file_path_riscv_0));
        EXPECT_TRUE(std::filesystem::exists(elf_file_path_riscv_1));
    }
}

TEST_F(MeshDeviceFixture, TensixTestDtypeInvariantDMSharesSingleElfAcrossDtypes) {
    // Minimal DM kernel that uses runtime CB page size (no get_tile_size / get_dataformat).
    const std::string kernel_src = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cb_id = 0;
    const uint32_t page_size = get_local_cb_interface(cb_id).fifo_page_size;
    cb_reserve_back(cb_id, 1);
    volatile uint32_t* ptr = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_id));
    ptr[0] = page_size;
    cb_push_back(cb_id, 1);
}
)";

    auto compile_with_dtype = [&](const std::shared_ptr<distributed::MeshDevice>& mesh_device,
                                  tt::DataFormat df,
                                  uint32_t page_size,
                                  bool dtype_invariant) {
        Program program = CreateProgram(*mesh_device);
        CircularBufferConfig cb_cfg(page_size * 2, {{0, df}});
        cb_cfg.set_page_size(0, page_size);
        CreateCircularBuffer(program, CoreCoord(0, 0), cb_cfg);

        DataMovementConfig dm_cfg{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .dtype_invariant = dtype_invariant,
        };
        KernelHandle kh = CreateKernelFromString(program, kernel_src, CoreCoord(0, 0), dm_cfg);
        program.impl().compile(mesh_device.get());

        const auto& kernels = program.impl().get_kernels(static_cast<uint32_t>(HalProgrammableCoreType::TENSIX));
        return kernels.at(kh)->get_full_kernel_name();
    };

    for (const auto& mesh_device : this->devices_) {
        jit_build_cache_clear();

        const uint32_t tensix_core_type =
            MetalContext::instance().hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
        const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
        const int riscv_0_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(DataMovementProcessor::RISCV_0);
        const JitBuildState& build_state =
            mesh_device->impl().metal_context().build_env_manager().get_kernel_build_state(
                mesh_device->build_id(), tensix_core_type, dm_class_idx, riscv_0_id);

        // 1. Opted-in dtype_invariant=true: single compile hash & ELF across BF16, FP32, INT32.
        const std::string name_bf16_inv = compile_with_dtype(mesh_device, tt::DataFormat::Float16_b, 2048, true);
        const std::string name_fp32_inv = compile_with_dtype(mesh_device, tt::DataFormat::Float32, 4096, true);
        const std::string name_int32_inv = compile_with_dtype(mesh_device, tt::DataFormat::Int32, 4096, true);

        EXPECT_EQ(name_bf16_inv, name_fp32_inv);
        EXPECT_EQ(name_bf16_inv, name_int32_inv);

        const std::filesystem::path elf_path_inv(build_state.get_target_out_path(name_bf16_inv));
        EXPECT_TRUE(std::filesystem::exists(elf_path_inv));
        // chlkc_descriptors.h must not be generated for dtype_invariant kernels.
        EXPECT_FALSE(std::filesystem::exists(elf_path_inv.parent_path().parent_path() / "chlkc_descriptors.h"));

        // 2. Legacy dtype_invariant=false: different dtypes produce distinct compile hashes,
        //    and neither collides with dtype_invariant=true (cache isolation).
        const std::string name_bf16_legacy = compile_with_dtype(mesh_device, tt::DataFormat::Float16_b, 2048, false);
        const std::string name_fp32_legacy = compile_with_dtype(mesh_device, tt::DataFormat::Float32, 4096, false);

        EXPECT_NE(name_bf16_legacy, name_fp32_legacy);
        EXPECT_NE(name_bf16_inv, name_bf16_legacy);
        EXPECT_NE(name_fp32_inv, name_fp32_legacy);
    }
}

TEST_F(MeshDeviceFixture, TensixTestDtypeInvariantDMRejectsGetTileSizeAndGetDataformatAtCompileTime) {
    const std::string kernel_using_get_tile_size = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    volatile uint32_t sz = get_tile_size(0);
    (void)sz;
}
)";
    const std::string kernel_using_get_dataformat = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    volatile auto df = get_dataformat(0);
    (void)df;
}
)";

    for (const auto& mesh_device : this->devices_) {
        jit_build_cache_clear();

        for (const auto& bad_src : {kernel_using_get_tile_size, kernel_using_get_dataformat}) {
            Program program = CreateProgram(*mesh_device);
            CircularBufferConfig cb_cfg(2048 * 2, {{0, tt::DataFormat::Float16_b}});
            cb_cfg.set_page_size(0, 2048);
            CreateCircularBuffer(program, CoreCoord(0, 0), cb_cfg);

            DataMovementConfig dm_cfg{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .dtype_invariant = true,
            };
            CreateKernelFromString(program, bad_src, CoreCoord(0, 0), dm_cfg);
            EXPECT_THROW(program.impl().compile(mesh_device.get()), std::exception);
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestDtypeInvariantDMExecutionAndPerf) {
    // Compare opted-in dtype_invariant=true (runtime fifo_page_size, single ELF across BF16 & FP32)
    // against legacy dtype_invariant=false (compile-time get_tile_size, 2 ELFs).
    const std::string kernel_inv = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cb_id = 0;
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t iters = get_arg_val<uint32_t>(1);
    const uint32_t page_size = get_local_cb_interface(cb_id).fifo_page_size;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        cb_reserve_back(cb_id, 1);
        cb_push_back(cb_id, 1);
        cb_wait_front(cb_id, 1);
        cb_pop_front(cb_id, 1);
        acc += page_size;
    }
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    out[0] = page_size;
    out[1] = acc;
}
)";

    const std::string kernel_legacy = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t cb_id = 0;
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t iters = get_arg_val<uint32_t>(1);
    const uint32_t page_size = get_tile_size(cb_id);
    uint32_t acc = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        cb_reserve_back(cb_id, 1);
        cb_push_back(cb_id, 1);
        cb_wait_front(cb_id, 1);
        cb_pop_front(cb_id, 1);
        acc += page_size;
    }
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    out[0] = page_size;
    out[1] = acc;
}
)";

    constexpr uint32_t kIters = 256;
    const CoreCoord core(0, 0);

    for (const auto& mesh_device : this->devices_) {
        auto run_pair = [&](const std::string& src, bool dtype_invariant, const char* label) {
            jit_build_cache_clear();
            distributed::DeviceLocalBufferConfig local_cfg{
                .page_size = 64, .buffer_type = BufferType::L1, .bottom_up = false};
            distributed::ReplicatedBufferConfig global_cfg{.size = 64};
            auto out_buf = distributed::MeshBuffer::create(global_cfg, local_cfg, mesh_device.get());

            std::vector<std::pair<tt::DataFormat, uint32_t>> cases = {
                {tt::DataFormat::Float16_b, 2048},
                {tt::DataFormat::Float32, 4096},
            };

            double total_compile_ms = 0.0;
            double total_exec_ms = 0.0;
            std::string first_name;

            for (const auto& [df, page_size] : cases) {
                Program program = CreateProgram(*mesh_device);
                CircularBufferConfig cb_cfg(page_size * 2, {{0, df}});
                cb_cfg.set_page_size(0, page_size);
                CreateCircularBuffer(program, core, cb_cfg);

                DataMovementConfig dm_cfg{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::RISCV_0_default,
                    .dtype_invariant = dtype_invariant,
                };
                KernelHandle kh = CreateKernelFromString(program, src, core, dm_cfg);
                SetRuntimeArgs(program, kh, core, {out_buf->address(), kIters});

                auto t0 = std::chrono::steady_clock::now();
                program.impl().compile(mesh_device.get());
                auto t1 = std::chrono::steady_clock::now();
                total_compile_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

                const auto& kernels =
                    program.impl().get_kernels(static_cast<uint32_t>(HalProgrammableCoreType::TENSIX));
                const std::string kname = kernels.at(kh)->get_full_kernel_name();
                if (first_name.empty()) {
                    first_name = kname;
                } else if (dtype_invariant) {
                    EXPECT_EQ(first_name, kname);
                } else {
                    EXPECT_NE(first_name, kname);
                }

                distributed::MeshWorkload workload;
                workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
                auto e0 = std::chrono::steady_clock::now();
                distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, true);
                auto e1 = std::chrono::steady_clock::now();
                total_exec_ms += std::chrono::duration<double, std::milli>(e1 - e0).count();

                std::vector<uint32_t> host_out;
                tt::tt_metal::detail::ReadFromDeviceL1(
                    mesh_device->get_devices()[0], core, out_buf->address(), 64, host_out);
                ASSERT_GE(host_out.size(), 2u);
                EXPECT_EQ(host_out[0], page_size);
                EXPECT_EQ(host_out[1], page_size * kIters);
            }

            std::cout << "[M2-Fix-c] " << label << ": total_compile_ms=" << total_compile_ms
                      << " total_exec_ms=" << total_exec_ms << std::endl;
        };

        run_pair(kernel_inv, true, "dtype_invariant=true (1 ELF for BF16+FP32)");
        run_pair(kernel_legacy, false, "dtype_invariant=false (2 ELFs for BF16+FP32)");
    }
}
