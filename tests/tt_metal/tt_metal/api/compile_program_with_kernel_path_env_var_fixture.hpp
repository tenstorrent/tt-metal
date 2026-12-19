// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <optional>
#include <string>

#include <gtest/gtest.h>
#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-logger/tt-logger.hpp>

#include "device_fixture.hpp"
#include "impl/context/metal_context.hpp"

class CompileProgramWithKernelPathEnvVarFixture : public tt::tt_metal::UnitMeshAnyDispatchFixture {
protected:
    void SetUp() override {
        if (!this->are_preconditions_satisfied()) {
            GTEST_SKIP();
        }

        tt::tt_metal::UnitMeshAnyDispatchFixture::SetUp();
    }

    // Makes program_ a Metal 2.0 program with one data-movement kernel, built from kernel_file, on core (0, 0).
    void create_kernel(const std::string& kernel_file) {
        using namespace tt::tt_metal;
        const KernelSpecName KERNEL{"kernel"};
        KernelSpec kernel_spec{
            .unique_id = KERNEL,
            .source = std::filesystem::path(kernel_file),
            .num_threads = 1,
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_1,
                            .noc = NOC::RISCV_1_default,
                        },
                },
        };
        ProgramSpec spec{
            .name = "kernel_path",
            .kernels = {kernel_spec},
            .work_units = {{.name = "main", .kernels = {KERNEL}, .target_nodes = NodeCoord{0, 0}}},
        };
        this->program_.emplace(Program(this->device(), spec));
    }

    void setup_kernel_dir(const std::string& orig_kernel_file, const std::string& new_kernel_file) {
        const std::string& kernel_dir = tt::tt_metal::MetalContext::instance().rtoptions().get_kernel_dir();
        const std::filesystem::path& kernel_file_path_under_kernel_dir(kernel_dir + new_kernel_file);
        const std::filesystem::path& dirs_under_kernel_dir = kernel_file_path_under_kernel_dir.parent_path();
        std::filesystem::create_directories(dirs_under_kernel_dir);

        const std::string& metal_root = tt::tt_metal::MetalContext::instance().rtoptions().get_root_dir();
        const std::filesystem::path& kernel_file_path_under_metal_root(metal_root + orig_kernel_file);
        std::filesystem::copy(kernel_file_path_under_metal_root, kernel_file_path_under_kernel_dir);
    }

    void cleanup_kernel_dir() {
        const std::string& kernel_dir = tt::tt_metal::MetalContext::instance().rtoptions().get_kernel_dir();
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(kernel_dir)) {
            std::filesystem::remove_all(entry);
        }
    }

    std::optional<tt::tt_metal::Program> program_;

private:
    bool are_preconditions_satisfied() { return this->are_env_vars_set() && this->is_kernel_dir_valid(); }

    bool are_env_vars_set() {
        bool are_set = true;
        if (!tt::tt_metal::MetalContext::instance().rtoptions().is_kernel_dir_specified()) {
            log_info(tt::LogTest, "Skipping test: TT_METAL_KERNEL_PATH must be set");
            are_set = false;
        }
        return are_set;
    }

    bool is_kernel_dir_valid() {
        bool is_valid = true;
        const std::string& kernel_dir = tt::tt_metal::MetalContext::instance().rtoptions().get_kernel_dir();
        if (!this->does_path_exist(kernel_dir) || !this->is_path_a_directory(kernel_dir) ||
            !this->is_dir_empty(kernel_dir)) {
            log_info(tt::LogTest, "Skipping test: TT_METAL_KERNEL_PATH must be an existing, empty directory");
            is_valid = false;
        }
        return is_valid;
    }

    bool does_path_exist(const std::string& path) {
        const std::filesystem::path& file_path(path);
        return std::filesystem::exists(file_path);
    }

    bool is_path_a_directory(const std::string& path) {
        TT_FATAL(this->does_path_exist(path), "{} does not exist", path);
        const std::filesystem::path& file_path(path);
        return std::filesystem::is_directory(file_path);
    }

    bool is_dir_empty(const std::string& path) {
        TT_FATAL(this->does_path_exist(path), "{} does not exist", path);
        TT_FATAL(this->is_path_a_directory(path), "{} is not a directory", path);
        const std::filesystem::path& file_path(path);
        return std::filesystem::is_empty(file_path);
    }
};
