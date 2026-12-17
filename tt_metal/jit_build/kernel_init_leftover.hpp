// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

// Start-up code for the part of a compute kernel's static data that the compiler leaves over.
//
// With an sfpi compiler that defines __riscv_tt_init_code, a compute kernel's start-up code
// (hw/firmware/src/tt-*xx/trisck.cc) no longer clears .bss and copies .data with loops that work
// for any size. The compiler generates code that initialises the kernel's static objects, and those
// objects leave .data and .bss (hw/toolchain/main.ld, script_tng.ld). What stays in .data and .bss
// is data that is not a variable in the compilation: a table that the linker takes from libgcc with
// a soft-float routine, a constant or a string literal that the compiler keeps in memory, a jump
// table. Most kernels have none.
//
// Only the linker knows how much of it there is, so it is dealt with after the link: the kernel is
// linked, the sizes are read from the ELF, and a kernel that has such data is linked again with a
// definition of __kernel_init_leftover() (declared in trisck.cc, where the default is empty) that
// copies and clears exactly that many words. The aim of the whole scheme (tt-metal issue 69989) is
// start-up code in which every instruction runs in every run of the kernel, so this code, like the
// code the compiler generates, has no entry test and no branch that depends on a size.
//
// Nothing here applies to an ELF whose start-up code is not of that kind (a compiler without the
// feature, a kernel that is not a compute kernel, firmware): such an ELF carries no mark, see
// read_kernel_init_leftover().

namespace tt::jit_build {

struct KernelInitLeftover {
    // How .tt_init_info is laid out, and with that which symbol names the image of .data:
    // 1 for tt-1xx (main.ld), 2 for tt-2xx (script_tng.ld).
    std::uint32_t layout = 0;
    // What the compiler-generated start-up code does not set up, in bytes (multiples of 4).
    std::uint32_t data_bytes = 0;
    std::uint32_t bss_bytes = 0;
    // tt-2xx only: the same for the kernel's own thread-local data.
    std::uint32_t tdata_bytes = 0;
    std::uint32_t tbss_bytes = 0;

    bool empty() const { return (data_bytes | bss_bytes | tdata_bytes | tbss_bytes) == 0; }
    bool operator==(const KernelInitLeftover&) const = default;
};

// Read what the linker script recorded in a linked kernel's .tt_init_info section. Empty optional
// when the ELF's start-up code clears and copies its data itself, i.e. when trisck.cc did not place
// its mark in that section or the ELF has no such section at all. Any kernel's ELF can be given.
// Throws when the file is not an ELF file, or its section table or that section is malformed.
std::optional<KernelInitLeftover> read_kernel_init_leftover(const std::string& elf_path);

// C++ source of __kernel_init_leftover() for |leftover|: a copy of data_bytes from the image and a
// clear of bss_bytes, shaped like l1_to_local_mem_copy and wzerorange (three words copied and four
// cleared per pass) but for a known number of words, so without an entry test or tail code that
// might not run. Thread-local data is not covered.
std::string kernel_init_leftover_source(const KernelInitLeftover& leftover);

// To be called after a kernel has been linked to |elf_path|. Does nothing unless the kernel's
// start-up code is compiler generated and data is left that it does not set up. Otherwise writes
// the source for that data to a file, has it compiled by |compile(src, obj)| and has the kernel
// linked again, to |elf_path|, by |relink(obj)| with that object added to the link. Both callbacks
// report their own failures by throwing. |work_path| is a path prefix for the files written here,
// the kernel's output directory plus its target name: the source is kept as
// <work_path>_init_leftover.cpp, the object is removed.
// Throws when thread-local data is left, for which there is no start-up code, or when the sizes
// read after the second link are not those the code was generated for. Whenever this throws, also
// from a callback, the file at |elf_path| is removed: its start-up code is incomplete.
// Returns true when the kernel was linked again.
bool link_kernel_init_leftover(
    const std::string& elf_path,
    const std::string& work_path,
    const std::function<void(const std::string& src, const std::string& obj)>& compile,
    const std::function<void(const std::string& obj)>& relink);

}  // namespace tt::jit_build
