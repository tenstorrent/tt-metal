// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_init_leftover.hpp"

#include <elf.h>

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string_view>
#include <system_error>
#include <vector>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "jit_build_utils.hpp"

namespace fs = std::filesystem;

namespace tt::jit_build {

namespace {

constexpr std::uint32_t LAYOUT_TT_1XX = 1;
constexpr std::uint32_t LAYOUT_TT_2XX = 2;
// The word that trisck.cc adds to .tt_init_info when its start-up code is compiler generated.
constexpr std::uint32_t MARK = 1;
constexpr std::uint32_t WORD = sizeof(std::uint32_t);

// The copy moves three words per pass and the clear four, as l1_to_local_mem_copy and wzerorange
// do. A loop is used from two passes on: the backward branch of a single pass would never be taken.
constexpr std::uint32_t COPY_WORDS_PER_PASS = 3;
constexpr std::uint32_t CLEAR_WORDS_PER_PASS = 4;

std::uint32_t loop_passes(std::uint32_t words, std::uint32_t words_per_pass) {
    const std::uint32_t passes = words / words_per_pass;
    return passes >= 2 ? passes : 0;
}

void append_copy(std::string& out, std::uint32_t words, std::string_view image) {
    if (words == 0) {
        return;
    }
    const std::uint32_t passes = loop_passes(words, COPY_WORDS_PER_PASS);
    // The image is in the kernel's text, which the loader relocates: it pairs the two instructions
    // that form such an address by searching backwards (llrt/tt_elffile.cpp). Forming the address
    // once and hiding it from the optimizer keeps that to one pair, whatever the code below becomes.
    fmt::format_to(
        std::back_inserter(out),
        "    {{\n"
        "        word_t tt_l1_ptr* src = {};\n"
        "        asm volatile(\"\" : \"+r\"(src));\n"
        "        word_t* dst = __ldm_data_start;\n",
        image);
    if (passes != 0) {
        // The pointer updates are hidden in an asm, in the shadow of the loads, as in
        // l1_to_local_mem_copy: the optimizer must not turn this into a call to memcpy.
        fmt::format_to(
            std::back_inserter(out),
            "        word_t* const end = dst + {};\n"
            "#pragma GCC unroll 0\n"
            "        do {{\n"
            "            word_t v0 = src[0], v1 = src[1], v2 = src[2];\n"
            "            asm inline(\"addi %0,%0,{}\\n\\taddi %1,%1,{}\" : \"+r\"(src), \"+r\"(dst));\n"
            "            dst[-3] = v0, dst[-2] = v1, dst[-1] = v2;\n"
            "        }} while (dst != end);\n",
            passes * COPY_WORDS_PER_PASS,
            COPY_WORDS_PER_PASS * WORD,
            COPY_WORDS_PER_PASS * WORD);
    }
    for (std::uint32_t ix = 0; ix != words - passes * COPY_WORDS_PER_PASS; ix++) {
        fmt::format_to(std::back_inserter(out), "        dst[{}] = src[{}];\n", ix, ix);
    }
    out += "    }\n";
}

void append_clear(std::string& out, std::uint32_t words) {
    if (words == 0) {
        return;
    }
    const std::uint32_t passes = loop_passes(words, CLEAR_WORDS_PER_PASS);
    out += "    {\n        word_t* dst = __ldm_bss_start;\n";
    if (passes != 0) {
        // As in wzerorange: the optimizer must not turn this into a call to memset.
        fmt::format_to(
            std::back_inserter(out),
            "        word_t* const end = dst + {};\n"
            "#pragma GCC unroll 0\n"
            "        do {{\n"
            "            dst[0] = dst[1] = dst[2] = dst[3] = 0;\n"
            "            asm inline(\"addi %0,%0,{}\" : \"+r\"(dst));\n"
            "        }} while (dst != end);\n",
            passes * CLEAR_WORDS_PER_PASS,
            CLEAR_WORDS_PER_PASS * WORD);
    }
    for (std::uint32_t ix = 0; ix != words - passes * CLEAR_WORDS_PER_PASS; ix++) {
        fmt::format_to(std::back_inserter(out), "        dst[{}] = 0;\n", ix);
    }
    out += "    }\n";
}

// The words of the .tt_init_info section of the ELF file in |file|; empty when it has none. Compute
// kernels are 32-bit little-endian ELF files; anything else has no such section. This reads only
// the section table, so that it can be asked of any kernel that was just linked, whatever else
// the loader (llrt/tt_elffile.cpp) requires of that kernel.
std::vector<std::uint32_t> init_info_words(const std::string& elf_path, const std::vector<std::uint8_t>& file) {
    Elf32_Ehdr ehdr;
    if (file.size() < sizeof(ehdr) || std::memcmp(file.data(), ELFMAG, SELFMAG) != 0) {
        TT_THROW("{}: not an ELF file", elf_path);
    }
    if (file[EI_CLASS] != ELFCLASS32 || file[EI_DATA] != ELFDATA2LSB) {
        return {};
    }
    std::memcpy(&ehdr, file.data(), sizeof(ehdr));
    auto section = [&](std::size_t ix) {
        Elf32_Shdr shdr;
        std::memcpy(&shdr, file.data() + ehdr.e_shoff + ix * sizeof(shdr), sizeof(shdr));
        if (shdr.sh_type != SHT_NOBITS && std::uint64_t{shdr.sh_offset} + shdr.sh_size > file.size()) {
            TT_THROW("{}: section {} is outside the file", elf_path, ix);
        }
        return shdr;
    };
    if (ehdr.e_shnum == 0) {
        return {};
    }
    if (ehdr.e_shentsize != sizeof(Elf32_Shdr) || ehdr.e_shstrndx >= ehdr.e_shnum ||
        std::uint64_t{ehdr.e_shoff} + std::uint64_t{ehdr.e_shnum} * sizeof(Elf32_Shdr) > file.size()) {
        TT_THROW("{}: the section table is malformed", elf_path);
    }
    const Elf32_Shdr names = section(ehdr.e_shstrndx);
    if (names.sh_type != SHT_STRTAB) {
        TT_THROW("{}: the section table is malformed", elf_path);
    }
    constexpr std::string_view wanted = ".tt_init_info";
    for (std::size_t ix = 0; ix != ehdr.e_shnum; ix++) {
        const Elf32_Shdr shdr = section(ix);
        // The name, with its terminator, has to be inside the string table.
        if (shdr.sh_type != SHT_PROGBITS || std::uint64_t{shdr.sh_name} + wanted.size() + 1 > names.sh_size ||
            std::memcmp(file.data() + names.sh_offset + shdr.sh_name, wanted.data(), wanted.size() + 1) != 0) {
            continue;
        }
        if (shdr.sh_size % WORD != 0) {
            TT_THROW("{}: .tt_init_info is malformed ({} bytes)", elf_path, shdr.sh_size);
        }
        std::vector<std::uint32_t> words(shdr.sh_size / WORD);
        std::memcpy(words.data(), file.data() + shdr.sh_offset, shdr.sh_size);
        return words;
    }
    return {};
}

std::string describe(const KernelInitLeftover& leftover) {
    std::string text = fmt::format("{} bytes of .data and {} bytes of .bss", leftover.data_bytes, leftover.bss_bytes);
    if (leftover.layout == LAYOUT_TT_2XX) {
        text += fmt::format(", {} bytes of .tdata and {} bytes of .tbss", leftover.tdata_bytes, leftover.tbss_bytes);
    }
    return text;
}

}  // namespace

std::optional<KernelInitLeftover> read_kernel_init_leftover(const std::string& elf_path) {
    const std::vector<std::uint32_t> words = init_info_words(elf_path, utils::read_file_bytes(elf_path));
    if (words.empty()) {
        // Not linked with a compute kernel's linker script.
        return std::nullopt;
    }

    KernelInitLeftover leftover;
    leftover.layout = words[0];
    // The words from the linker script: the layout, then one size per region.
    std::size_t script_words;
    switch (leftover.layout) {
        case LAYOUT_TT_1XX: script_words = 3; break;
        case LAYOUT_TT_2XX: script_words = 5; break;
        default: TT_THROW("{}: .tt_init_info has unknown layout {}", elf_path, leftover.layout);
    }
    if (words.size() < script_words || words.size() > script_words + 1) {
        TT_THROW("{}: .tt_init_info is malformed ({} words, layout {})", elf_path, words.size(), leftover.layout);
    }
    if (words.size() == script_words) {
        // No mark from trisck.cc: the start-up code clears and copies all of the kernel's data.
        return std::nullopt;
    }
    if (words[script_words] != MARK) {
        TT_THROW(
            "{}: .tt_init_info is malformed (mark {:#x}, layout {})", elf_path, words[script_words], leftover.layout);
    }
    leftover.data_bytes = words[1];
    leftover.bss_bytes = words[2];
    if (leftover.layout == LAYOUT_TT_2XX) {
        leftover.tdata_bytes = words[3];
        leftover.tbss_bytes = words[4];
    }
    if ((leftover.data_bytes | leftover.bss_bytes | leftover.tdata_bytes | leftover.tbss_bytes) % WORD != 0) {
        TT_THROW("{}: kernel data is not a whole number of words: {}", elf_path, describe(leftover));
    }
    return leftover;
}

std::string kernel_init_leftover_source(const KernelInitLeftover& leftover) {
    // On tt-2xx the image of .data follows that of the kernel's own .tdata, which starts at
    // __tdata_lma and is empty here (link_kernel_init_leftover() refuses the kernel otherwise).
    const std::string_view image = leftover.layout == LAYOUT_TT_2XX ? "__tdata_lma" : "__kernel_data_lma";
    std::string out = fmt::format(
        "// Generated by the kernel build (tt_metal/jit_build/kernel_init_leftover.cpp) for this kernel.\n"
        "// Start-up code for the part of the kernel's static data that the compiler did not turn into\n"
        "// start-up code: {}.\n"
        "// `riscv-tt-elf-nm -n -S` on the kernel's ELF lists what is between __ldm_data_start and\n"
        "// __ldm_data_end, and between __ldm_bss_start and __ldm_bss_end.\n"
        "typedef __UINT32_TYPE__ word_t;\n"
        "#define tt_l1_ptr __attribute__((rvtt_l1_ptr))\n"
        "extern \"C\" {{\n"
        "extern word_t __ldm_data_start[];\n"
        "extern word_t __ldm_bss_start[];\n"
        "extern word_t tt_l1_ptr {}[];\n"
        "\n"
        "void __kernel_init_leftover() {{\n",
        describe(leftover),
        image);
    append_copy(out, leftover.data_bytes / WORD, image);
    append_clear(out, leftover.bss_bytes / WORD);
    out += "}\n}\n";
    return out;
}

bool link_kernel_init_leftover(
    const std::string& elf_path,
    const std::string& work_path,
    const std::function<void(const std::string& src, const std::string& obj)>& compile,
    const std::function<void(const std::string& obj)>& relink) {
    const std::optional<KernelInitLeftover> leftover = read_kernel_init_leftover(elf_path);
    if (!leftover || leftover->empty()) {
        return false;
    }

    const std::string src_name = work_path + "_init_leftover.cpp";
    // Unique per process, as other processes may be building the same kernel in the same directory.
    const std::string src = utils::FileRenamer::generate_temp_path(src_name);
    const std::string obj = fs::path(src).replace_extension(".o").string();
    try {
        if (leftover->tdata_bytes != 0 || leftover->tbss_bytes != 0) {
            TT_THROW(
                "{}: the kernel has {} bytes of .tdata and {} bytes of .tbss that the compiler did not generate "
                "start-up code for, and the kernel build has start-up code only for such data in .data and .bss. "
                "In the ELF, this data is between __ldm_tdata_init and __kernel_tdata_end, and between "
                "__kernel_tbss_rest and __kernel_tbss_end.",
                elf_path,
                leftover->tdata_bytes,
                leftover->tbss_bytes);
        }
        {
            std::ofstream file(src, std::ios::trunc);
            file << kernel_init_leftover_source(*leftover);
            file.close();
            if (file.fail()) {
                TT_THROW("Failed to write {}", src);
            }
        }
        compile(src, obj);
        relink(obj);
        // The second link adds code to _start, not data: the sizes are expected to be the same.
        const std::optional<KernelInitLeftover> linked = read_kernel_init_leftover(elf_path);
        if (!linked) {
            TT_THROW("{}: the kernel lost its mark in .tt_init_info when linked with {}", elf_path, src_name);
        }
        if (*linked != *leftover) {
            TT_THROW(
                "{}: linking with {} changed the size of the data that needs start-up code, from {} to {}",
                elf_path,
                src_name,
                describe(*leftover),
                describe(*linked));
        }
    } catch (...) {
        // The ELF's start-up code does not set up the leftover data: it must not be taken for a
        // finished kernel. The source, if it was written, is kept next to the failure log.
        std::error_code ec;
        fs::remove(elf_path, ec);
        fs::remove(obj, ec);
        fs::rename(src, src_name, ec);
        throw;
    }
    std::error_code ec;
    fs::remove(obj, ec);
    fs::rename(src, src_name, ec);
    log_debug(tt::LogBuildKernels, "{}: linked again with start-up code for {}", elf_path, describe(*leftover));
    return true;
}

}  // namespace tt::jit_build
