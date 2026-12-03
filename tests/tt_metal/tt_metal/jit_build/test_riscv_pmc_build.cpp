// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device-free (mock Blackhole) check that TT_METAL_PROFILE_RISCV_PMC reaches the kernel entries: a data-movement and a
// compute kernel are JIT-compiled and their ELFs must read mhpmcounter3 with the option set and must not without it.
// With the option off the hooks compile to nothing, so no other test would notice a break here.

#include <gtest/gtest.h>

#include <elf.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"
#include "jit_build_device_fixture.hpp"

namespace tt::tt_metal {

namespace {

constexpr const char* kDmKernel = "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_dm.cpp";
constexpr const char* kComputeKernel = "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_compute.cpp";
constexpr uint32_t kMhpmcounter3 = 0xB03;

// csrr rd, mhpmcounter3 is csrrs rd, 0xB03, x0: every field but rd is fixed.
bool is_read_of_mhpmcounter3(uint32_t insn) {
    return (insn & 0xFFFFF07Fu) == ((kMhpmcounter3 << 20) | (2u << 12) | 0x73u);
}

bool elf_reads_mhpmcounter3(const std::string& elf_path) {
    std::ifstream file(elf_path, std::ios::binary);
    EXPECT_TRUE(file.is_open()) << elf_path;
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    Elf32_Ehdr ehdr{};
    EXPECT_GE(bytes.size(), sizeof(ehdr)) << elf_path;
    std::memcpy(&ehdr, bytes.data(), sizeof(ehdr));
    for (uint32_t i = 0; i < ehdr.e_shnum; i++) {
        const size_t shoff = static_cast<size_t>(ehdr.e_shoff) + static_cast<size_t>(i) * ehdr.e_shentsize;
        Elf32_Shdr shdr{};
        if (shoff + sizeof(shdr) > bytes.size()) {
            break;
        }
        std::memcpy(&shdr, bytes.data() + shoff, sizeof(shdr));
        if (shdr.sh_type != SHT_PROGBITS || (shdr.sh_flags & SHF_EXECINSTR) == 0 ||
            static_cast<size_t>(shdr.sh_offset) + shdr.sh_size > bytes.size()) {
            continue;
        }
        // The march has no compressed extension, so instructions are aligned 4-byte words.
        for (uint32_t off = 0; off + 4 <= shdr.sh_size; off += 4) {
            uint32_t insn = 0;
            std::memcpy(&insn, bytes.data() + shdr.sh_offset + off, 4);
            if (is_read_of_mhpmcounter3(insn)) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

class RiscvPmcBuildFixtureBase : public JitBuildDeviceFixture<MockBlackhole> {
protected:
    // Number of the kernel's ELFs (one for data movement, three TRISCs for compute) that read mhpmcounter3.
    int elfs_reading_counter(const char* path, bool compute) {
        distributed::MeshDevice* device = devices_.at(0).get();
        Program program = CreateProgram(*device);
        const std::map<std::string, std::string> defines = {{"NOP_COUNT", "\"8\""}};
        KernelHandle handle = compute ? CreateKernel(program, path, CoreCoord{0, 0}, ComputeConfig{.defines = defines})
                                      : CreateKernel(
                                            program,
                                            path,
                                            CoreCoord{0, 0},
                                            DataMovementConfig{
                                                .processor = DataMovementProcessor::RISCV_0,
                                                .noc = NOC::RISCV_0_default,
                                                .defines = defines});
        program.impl().compile(device);
        auto kernel = program.impl().get_kernel(handle);
        auto& context = MetalContext::instance(kernel->get_context_id());
        auto& build_env_manager = context.build_env_manager();
        const auto& hal = context.hal();
        const uint32_t core_idx = hal.get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
        const uint32_t class_idx = enchantum::to_underlying(kernel->get_kernel_processor_class());
        int reading = 0;
        const int processors = compute ? 3 : 1;
        for (int processor_id = 0; processor_id < processors; processor_id++) {
            const std::string elf = build_env_manager.get_kernel_binary_path(
                device->build_id(),
                core_idx,
                class_idx,
                processor_id,
                build_env_manager.get_device_build_env(device->build_id()).build_env.get_out_kernel_root_path(),
                kernel->get_full_kernel_name());
            EXPECT_TRUE(std::filesystem::exists(elf)) << elf;
            reading += elf_reads_mhpmcounter3(elf) ? 1 : 0;
        }
        return reading;
    }
};

// The option reaches the JIT build through the environment at context creation, so the on suite sets it before the
// shared mock device opens and clears it after the suite.
class RiscvPmcOnMockBlackholeFixture : public RiscvPmcBuildFixtureBase {
protected:
    static void SetUpTestSuite() {
        setenv("TT_METAL_PROFILE_RISCV_PMC", "0x10110111,0xA0000000", 1);
        RiscvPmcBuildFixtureBase::SetUpTestSuite();
    }
    static void TearDownTestSuite() {
        RiscvPmcBuildFixtureBase::TearDownTestSuite();
        unsetenv("TT_METAL_PROFILE_RISCV_PMC");
    }
};

class RiscvPmcOffMockBlackholeFixture : public RiscvPmcBuildFixtureBase {};

TEST_F(RiscvPmcOnMockBlackholeFixture, DataMovementKernelReadsTheCounter) {
    EXPECT_EQ(elfs_reading_counter(kDmKernel, /*compute=*/false), 1);
}

TEST_F(RiscvPmcOnMockBlackholeFixture, EveryComputeKernelReadsTheCounter) {
    EXPECT_EQ(elfs_reading_counter(kComputeKernel, /*compute=*/true), 3);
}

TEST_F(RiscvPmcOffMockBlackholeFixture, KernelsDoNotReadTheCounterWithoutTheOption) {
    EXPECT_EQ(elfs_reading_counter(kDmKernel, /*compute=*/false), 0);
    EXPECT_EQ(elfs_reading_counter(kComputeKernel, /*compute=*/true), 0);
}

}  // namespace tt::tt_metal
