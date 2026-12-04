// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device-free (mock Blackhole) check that TT_METAL_PROFILE_NOC_COUNTERS reaches both halves of the capture: the BRISC
// firmware opens the window and the BRISC kernel entry closes it, and the kernel links against the start values the
// firmware holds. With the option off both compile to nothing, so no other test would notice a break here.

#include <gtest/gtest.h>

#include <elf.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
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

constexpr const char* kNocDmKernel = "tests/tt_metal/tools/profiler/kernels/riscv_pmc_count_dm.cpp";

// True when the ELF defines a symbol of the given type (STT_NOTYPE: any) whose name contains the text.
bool noc_elf_defines_symbol_containing(const std::string& elf_path, const std::string& text, uint8_t type = STT_NOTYPE) {
    std::ifstream file(elf_path, std::ios::binary);
    EXPECT_TRUE(file.is_open()) << elf_path;
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    Elf32_Ehdr ehdr{};
    EXPECT_GE(bytes.size(), sizeof(ehdr)) << elf_path;
    std::memcpy(&ehdr, bytes.data(), sizeof(ehdr));
    auto section = [&](uint32_t index) {
        Elf32_Shdr shdr{};
        const size_t off = static_cast<size_t>(ehdr.e_shoff) + static_cast<size_t>(index) * ehdr.e_shentsize;
        if (off + sizeof(shdr) <= bytes.size()) {
            std::memcpy(&shdr, bytes.data() + off, sizeof(shdr));
        }
        return shdr;
    };
    for (uint32_t i = 0; i < ehdr.e_shnum; i++) {
        const Elf32_Shdr symtab = section(i);
        if (symtab.sh_type != SHT_SYMTAB || symtab.sh_entsize == 0) {
            continue;
        }
        const Elf32_Shdr strtab = section(symtab.sh_link);
        for (uint32_t s = 0; s < symtab.sh_size / symtab.sh_entsize; s++) {
            Elf32_Sym sym{};
            const size_t sym_off = static_cast<size_t>(symtab.sh_offset) + static_cast<size_t>(s) * symtab.sh_entsize;
            const size_t name_off = static_cast<size_t>(strtab.sh_offset);
            if (sym_off + sizeof(sym) > bytes.size()) {
                break;
            }
            std::memcpy(&sym, bytes.data() + sym_off, sizeof(sym));
            if (sym.st_shndx == SHN_UNDEF || name_off + sym.st_name >= bytes.size() ||
                (type != STT_NOTYPE && ELF32_ST_TYPE(sym.st_info) != type)) {
                continue;
            }
            const char* name = bytes.data() + name_off + sym.st_name;
            if (std::string(name).find(text) != std::string::npos) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace

class NocCountersBuildFixtureBase : public JitBuildDeviceFixture<MockBlackhole> {
protected:
    // Compiles the data-movement kernel on BRISC and reports whether its ELF and the BRISC firmware ELF define the
    // capture's functions and the start values.
    struct Elfs {
        bool kernel_closes_window = false;
        bool firmware_opens_window = false;
        bool firmware_holds_start_values = false;
    };

    Elfs compile_brisc_kernel() {
        distributed::MeshDevice* device = devices_.at(0).get();
        Program program = CreateProgram(*device);
        const std::map<std::string, std::string> defines = {{"NOP_COUNT", "\"8\""}};
        KernelHandle handle = CreateKernel(
            program,
            kNocDmKernel,
            CoreCoord{0, 0},
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .defines = defines});
        program.impl().compile(device);
        auto kernel = program.impl().get_kernel(handle);
        auto& context = MetalContext::instance(kernel->get_context_id());
        auto& build_env_manager = context.build_env_manager();
        const auto& hal = context.hal();
        const uint32_t core_idx = hal.get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
        const uint32_t class_idx = enchantum::to_underlying(kernel->get_kernel_processor_class());
        const std::string kernel_elf = build_env_manager.get_kernel_binary_path(
            device->build_id(),
            core_idx,
            class_idx,
            /*processor_id=*/0,
            build_env_manager.get_device_build_env(device->build_id()).build_env.get_out_kernel_root_path(),
            kernel->get_full_kernel_name());
        const std::string firmware_elf =
            build_env_manager.get_firmware_binary_path(device->build_id(), core_idx, class_idx, /*processor_id=*/0);
        EXPECT_TRUE(std::filesystem::exists(kernel_elf)) << kernel_elf;
        EXPECT_TRUE(std::filesystem::exists(firmware_elf)) << firmware_elf;
        return Elfs{
            .kernel_closes_window = noc_elf_defines_symbol_containing(kernel_elf, "noc_counters3end"),
            .firmware_opens_window = noc_elf_defines_symbol_containing(firmware_elf, "noc_counters5begin"),
            .firmware_holds_start_values = noc_elf_defines_symbol_containing(firmware_elf, "noc_counters_", STT_OBJECT)};
    }
};

// The option reaches the JIT build through the environment at context creation, so the on suite sets it before the
// shared mock device opens and clears it after the suite.
class NocCountersOnMockBlackholeFixture : public NocCountersBuildFixtureBase {
protected:
    static void SetUpTestSuite() {
        setenv("TT_METAL_PROFILE_NOC_COUNTERS", "3", 1);
        NocCountersBuildFixtureBase::SetUpTestSuite();
    }
    static void TearDownTestSuite() {
        NocCountersBuildFixtureBase::TearDownTestSuite();
        unsetenv("TT_METAL_PROFILE_NOC_COUNTERS");
    }
};

class NocCountersOffMockBlackholeFixture : public NocCountersBuildFixtureBase {};

TEST_F(NocCountersOnMockBlackholeFixture, FirmwareOpensAndKernelClosesTheWindow) {
    const Elfs elfs = compile_brisc_kernel();
    EXPECT_TRUE(elfs.kernel_closes_window);
    EXPECT_TRUE(elfs.firmware_opens_window);
    EXPECT_TRUE(elfs.firmware_holds_start_values);
}

TEST_F(NocCountersOffMockBlackholeFixture, NothingIsCompiledWithoutTheOption) {
    const Elfs elfs = compile_brisc_kernel();
    EXPECT_FALSE(elfs.kernel_closes_window);
    EXPECT_FALSE(elfs.firmware_opens_window);
    EXPECT_FALSE(elfs.firmware_holds_start_values);
}

}  // namespace tt::tt_metal
