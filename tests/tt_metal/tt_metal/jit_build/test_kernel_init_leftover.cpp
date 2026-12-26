// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <elf.h>
#include <stdlib.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "jit_build/kernel_init_leftover.hpp"
#include "llrt/rtoptions.hpp"
#include "sfpi_probe.hpp"

namespace tt::jit_build {
namespace {

namespace fs = std::filesystem;

constexpr std::uint32_t kLayout1xx = 1;
constexpr std::uint32_t kLayout2xx = 2;
// The word that trisck.cc adds to .tt_init_info when its start-up code is compiler generated.
constexpr std::uint32_t kMark = 1;

// A minimal ELF32 file: the null section, .tt_init_info holding |info_words| unless that is empty
// optional, and the section name table.
std::vector<std::uint8_t> make_elf(
    const std::optional<std::vector<std::uint32_t>>& info_words, unsigned char elf_class = ELFCLASS32) {
    const std::string names = std::string("\0.tt_init_info\0.shstrtab\0", 25);
    const std::uint32_t info_bytes = info_words ? info_words->size() * sizeof(std::uint32_t) : 0;

    Elf32_Ehdr ehdr{};
    std::memcpy(ehdr.e_ident, ELFMAG, SELFMAG);
    ehdr.e_ident[EI_CLASS] = elf_class;
    ehdr.e_ident[EI_DATA] = ELFDATA2LSB;
    ehdr.e_ident[EI_VERSION] = EV_CURRENT;
    ehdr.e_type = ET_EXEC;
    ehdr.e_machine = EM_RISCV;
    ehdr.e_version = EV_CURRENT;
    ehdr.e_ehsize = sizeof(Elf32_Ehdr);
    ehdr.e_shentsize = sizeof(Elf32_Shdr);

    std::vector<Elf32_Shdr> sections(1);
    if (info_words) {
        Elf32_Shdr info{};
        info.sh_name = 1;
        info.sh_type = SHT_PROGBITS;
        info.sh_offset = sizeof(Elf32_Ehdr);
        info.sh_size = info_bytes;
        sections.push_back(info);
    }
    Elf32_Shdr strtab{};
    strtab.sh_name = 15;
    strtab.sh_type = SHT_STRTAB;
    strtab.sh_offset = sizeof(Elf32_Ehdr) + info_bytes;
    strtab.sh_size = names.size();
    sections.push_back(strtab);

    ehdr.e_shnum = sections.size();
    ehdr.e_shstrndx = sections.size() - 1;
    ehdr.e_shoff = strtab.sh_offset + strtab.sh_size;

    std::vector<std::uint8_t> file(ehdr.e_shoff + sections.size() * sizeof(Elf32_Shdr));
    std::memcpy(file.data(), &ehdr, sizeof(ehdr));
    if (info_words) {
        std::memcpy(file.data() + sizeof(ehdr), info_words->data(), info_bytes);
    }
    std::memcpy(file.data() + strtab.sh_offset, names.data(), names.size());
    std::memcpy(file.data() + ehdr.e_shoff, sections.data(), sections.size() * sizeof(Elf32_Shdr));
    return file;
}

std::string read_text(const fs::path& path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::size_t occurrences(std::string_view text, std::string_view what) {
    std::size_t found = 0;
    for (std::size_t at = text.find(what); at != std::string_view::npos; at = text.find(what, at + 1)) {
        found++;
    }
    return found;
}

// The message of what |action| throws; empty when it does not throw.
template <typename Action>
std::string thrown_message(Action&& action) {
    try {
        action();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

class KernelInitLeftoverTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto pattern = (fs::temp_directory_path() / "kernel_init_leftover_XXXXXX").string();
        ASSERT_NE(mkdtemp(pattern.data()), nullptr);
        dir_ = pattern;
        elf_ = (dir_ / "trisc1.elf").string();
        work_ = (dir_ / "trisc1").string();
    }
    void TearDown() override { fs::remove_all(dir_); }

    void write_elf(const std::vector<std::uint8_t>& bytes) const {
        std::ofstream file(elf_, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    void write_info(const std::vector<std::uint32_t>& words) const { write_elf(make_elf(words)); }

    // Files in the directory besides the ELF.
    std::vector<std::string> other_files() const {
        std::vector<std::string> names;
        for (const auto& entry : fs::directory_iterator(dir_)) {
            if (entry.path() != elf_) {
                names.push_back(entry.path().filename().string());
            }
        }
        return names;
    }

    fs::path dir_;
    std::string elf_;
    std::string work_;
};

TEST_F(KernelInitLeftoverTest, NothingToReadWithoutSectionOrMark) {
    // Not linked with a compute kernel's linker script.
    write_elf(make_elf(std::nullopt));
    EXPECT_FALSE(read_kernel_init_leftover(elf_).has_value());
    // A compute kernel whose start-up code copies and clears all of its data: the linker script's
    // words, no mark, whatever the sizes are.
    write_info({kLayout1xx, 364, 16});
    EXPECT_FALSE(read_kernel_init_leftover(elf_).has_value());
    write_info({kLayout2xx, 8, 0, 4, 8});
    EXPECT_FALSE(read_kernel_init_leftover(elf_).has_value());
    // No section table at all.
    {
        std::vector<std::uint8_t> header_only = make_elf(std::nullopt);
        header_only.resize(sizeof(Elf32_Ehdr));
        Elf32_Ehdr ehdr;
        std::memcpy(&ehdr, header_only.data(), sizeof(ehdr));
        ehdr.e_shnum = 0;
        ehdr.e_shoff = 0;
        ehdr.e_shstrndx = 0;
        std::memcpy(header_only.data(), &ehdr, sizeof(ehdr));
        write_elf(header_only);
        EXPECT_FALSE(read_kernel_init_leftover(elf_).has_value());
    }
    // Not a 32-bit kernel.
    write_elf(make_elf(std::vector<std::uint32_t>{kLayout1xx, 364, 16, kMark}, ELFCLASS64));
    EXPECT_FALSE(read_kernel_init_leftover(elf_).has_value());
}

TEST_F(KernelInitLeftoverTest, ReadsSizesOfMarkedKernel) {
    write_info({kLayout1xx, 364, 16, kMark});
    auto leftover = read_kernel_init_leftover(elf_);
    ASSERT_TRUE(leftover.has_value());
    EXPECT_EQ(*leftover, (KernelInitLeftover{.layout = kLayout1xx, .data_bytes = 364, .bss_bytes = 16}));
    EXPECT_FALSE(leftover->empty());

    write_info({kLayout2xx, 108, 4, 8, 12, kMark});
    leftover = read_kernel_init_leftover(elf_);
    ASSERT_TRUE(leftover.has_value());
    EXPECT_EQ(
        *leftover,
        (KernelInitLeftover{
            .layout = kLayout2xx, .data_bytes = 108, .bss_bytes = 4, .tdata_bytes = 8, .tbss_bytes = 12}));

    write_info({kLayout1xx, 0, 0, kMark});
    leftover = read_kernel_init_leftover(elf_);
    ASSERT_TRUE(leftover.has_value());
    EXPECT_TRUE(leftover->empty());
}

TEST_F(KernelInitLeftoverTest, RejectsMalformedInput) {
    {
        std::ofstream file(elf_, std::ios::trunc);
        file << "not an ELF file, but long enough to hold the header of one, so the check is of its contents";
    }
    EXPECT_NE(thrown_message([&] { read_kernel_init_leftover(elf_); }).find("not an ELF file"), std::string::npos);

    write_info({3, 0, 0, kMark});
    EXPECT_NE(thrown_message([&] { read_kernel_init_leftover(elf_); }).find("unknown layout 3"), std::string::npos);

    // Too few and too many words for the layout.
    write_info({kLayout1xx, 0});
    EXPECT_NE(thrown_message([&] { read_kernel_init_leftover(elf_); }).find("malformed"), std::string::npos);
    write_info({kLayout2xx, 0, 0, 0, 0, kMark, kMark});
    EXPECT_NE(thrown_message([&] { read_kernel_init_leftover(elf_); }).find("malformed"), std::string::npos);

    // The last word has to be the mark of trisck.cc.
    write_info({kLayout1xx, 364, 16, 2});
    EXPECT_NE(thrown_message([&] { read_kernel_init_leftover(elf_); }).find("malformed (mark 0x2"), std::string::npos);

    // Sizes are in whole words.
    write_info({kLayout1xx, 6, 0, kMark});
    EXPECT_NE(
        thrown_message([&] { read_kernel_init_leftover(elf_); }).find("not a whole number of words"),
        std::string::npos);
}

// The code for seven words to copy and nine to clear, as a reference for the shape: two passes of
// each loop and one word after it.
TEST(KernelInitLeftoverSource, GeneratesLoopsAndSingleWords) {
    const std::string source = kernel_init_leftover_source({.layout = kLayout1xx, .data_bytes = 28, .bss_bytes = 36});
    const std::string expected = R"(void __kernel_init_leftover() {
    {
        word_t tt_l1_ptr* src = __kernel_data_lma;
        asm volatile("" : "+r"(src));
        word_t* dst = __ldm_data_start;
        word_t* const end = dst + 6;
#pragma GCC unroll 0
        do {
            word_t v0 = src[0], v1 = src[1], v2 = src[2];
            asm inline("addi %0,%0,12\n\taddi %1,%1,12" : "+r"(src), "+r"(dst));
            dst[-3] = v0, dst[-2] = v1, dst[-1] = v2;
        } while (dst != end);
        dst[0] = src[0];
    }
    {
        word_t* dst = __ldm_bss_start;
        word_t* const end = dst + 8;
#pragma GCC unroll 0
        do {
            dst[0] = dst[1] = dst[2] = dst[3] = 0;
            asm inline("addi %0,%0,16" : "+r"(dst));
        } while (dst != end);
        dst[0] = 0;
    }
}
}
)";
    const std::size_t at = source.find("void __kernel_init_leftover()");
    ASSERT_NE(at, std::string::npos);
    EXPECT_EQ(source.substr(at), expected);
}

// The copy takes three words per pass and the clear four, in a loop only from two passes on, and
// the words that do not fill a pass are written one by one: for 0 to 40 words, the loop's end and
// the number of single words add up to the word count.
TEST(KernelInitLeftoverSource, LoopAndSingleWordsAddUpToTheWordCount) {
    for (std::uint32_t words = 0; words <= 40; words++) {
        SCOPED_TRACE(words);
        const std::string copy = kernel_init_leftover_source({.layout = kLayout1xx, .data_bytes = words * 4});
        const std::uint32_t copy_passes = words / 3 >= 2 ? words / 3 : 0;
        EXPECT_EQ(occurrences(copy, "do {"), copy_passes != 0 ? 1u : 0u);
        if (copy_passes != 0) {
            EXPECT_NE(copy.find("end = dst + " + std::to_string(copy_passes * 3) + ";"), std::string::npos);
        }
        EXPECT_EQ(occurrences(copy, "] = src["), words - copy_passes * 3);
        EXPECT_EQ(copy.find("__ldm_bss_start;"), std::string::npos);

        const std::string clear = kernel_init_leftover_source({.layout = kLayout1xx, .bss_bytes = words * 4});
        const std::uint32_t clear_passes = words / 4 >= 2 ? words / 4 : 0;
        EXPECT_EQ(occurrences(clear, "do {"), clear_passes != 0 ? 1u : 0u);
        if (clear_passes != 0) {
            EXPECT_NE(clear.find("end = dst + " + std::to_string(clear_passes * 4) + ";"), std::string::npos);
        }
        // The statement in the loop ends in one too.
        EXPECT_EQ(occurrences(clear, "] = 0;"), words - clear_passes * 4 + (clear_passes != 0 ? 1 : 0));
        EXPECT_EQ(clear.find("src"), std::string::npos);
    }
}

TEST(KernelInitLeftoverSource, CopiesFromTheImageOfTheLayout) {
    const std::string tt_1xx = kernel_init_leftover_source({.layout = kLayout1xx, .data_bytes = 4});
    EXPECT_NE(tt_1xx.find("src = __kernel_data_lma;"), std::string::npos);
    EXPECT_EQ(tt_1xx.find("__tdata_lma"), std::string::npos);
    const std::string tt_2xx = kernel_init_leftover_source({.layout = kLayout2xx, .data_bytes = 4});
    EXPECT_NE(tt_2xx.find("src = __tdata_lma;"), std::string::npos);
    EXPECT_EQ(tt_2xx.find("__kernel_data_lma"), std::string::npos);
}

// No kernel is built with this source until the compiler has the feature, so compile it here
// (without LTO, so that the assembler sees it too).
TEST_F(KernelInitLeftoverTest, SourceCompilesWithKernelCompiler) {
    const llrt::RunTimeOptions options;
    const std::string& root = options.get_root_dir();
    if (tt_metal::jit_build_test::sfpi_gxx_path(root).empty()) {
        GTEST_SKIP() << "sfpi g++ not found";
    }
    const std::vector<KernelInitLeftover> cases = {
        {.layout = kLayout1xx, .data_bytes = 364, .bss_bytes = 36},
        {.layout = kLayout1xx, .data_bytes = 4},
        {.layout = kLayout1xx, .bss_bytes = 12},
        {.layout = kLayout2xx, .data_bytes = 108, .bss_bytes = 4},
    };
    for (const KernelInitLeftover& leftover : cases) {
        const std::string src = work_ + "_init_leftover.cpp";
        std::ofstream(src, std::ios::trunc) << kernel_init_leftover_source(leftover);
        const char* mcpu = leftover.layout == kLayout2xx ? "-mcpu=tt-qsr32-tensix" : "-mcpu=tt-wh-tensix";
        EXPECT_TRUE(tt_metal::jit_build_test::sfpi_gxx_accepts(
            root, {mcpu, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-c", src, "-o", work_ + ".o"}))
            << kernel_init_leftover_source(leftover);
    }
}

TEST_F(KernelInitLeftoverTest, DoesNothingWithoutLeftoverData) {
    unsigned calls = 0;
    auto compile = [&](const std::string&, const std::string&) { calls++; };
    auto relink = [&](const std::string&) { calls++; };

    write_elf(make_elf(std::nullopt));
    EXPECT_FALSE(link_kernel_init_leftover(elf_, work_, compile, relink));
    write_info({kLayout1xx, 364, 16});
    EXPECT_FALSE(link_kernel_init_leftover(elf_, work_, compile, relink));
    write_info({kLayout1xx, 0, 0, kMark});
    EXPECT_FALSE(link_kernel_init_leftover(elf_, work_, compile, relink));
    write_info({kLayout2xx, 0, 0, 0, 0, kMark});
    EXPECT_FALSE(link_kernel_init_leftover(elf_, work_, compile, relink));

    EXPECT_EQ(calls, 0u);
    EXPECT_TRUE(other_files().empty());
}

TEST_F(KernelInitLeftoverTest, LinksAgainWithCodeForTheLeftoverData) {
    const std::vector<std::uint32_t> info = {kLayout1xx, 364, 16, kMark};
    write_info(info);
    std::string compiled_source;
    std::string compiled_obj;
    std::vector<std::string> linked_objs;
    const bool linked_again = link_kernel_init_leftover(
        elf_,
        work_,
        [&](const std::string& src, const std::string& obj) {
            compiled_source = read_text(src);
            compiled_obj = obj;
            std::ofstream(obj) << "object";
        },
        [&](const std::string& obj) {
            linked_objs.push_back(obj);
            // The second link adds code, not data.
            write_info(info);
        });
    EXPECT_TRUE(linked_again);
    const std::string expected =
        kernel_init_leftover_source({.layout = kLayout1xx, .data_bytes = 364, .bss_bytes = 16});
    EXPECT_EQ(compiled_source, expected);
    EXPECT_EQ(linked_objs, std::vector<std::string>{compiled_obj});
    // The source stays beside the ELF; the object and the temporary names do not.
    EXPECT_EQ(other_files(), std::vector<std::string>{"trisc1_init_leftover.cpp"});
    EXPECT_EQ(read_text(work_ + "_init_leftover.cpp"), expected);
}

// A failure after the first link must not leave that link's ELF behind: its start-up code does not
// set up the leftover data.
TEST_F(KernelInitLeftoverTest, FailsWhenTheSecondLinkChangesTheSizes) {
    write_info({kLayout1xx, 364, 16, kMark});
    const std::string message = thrown_message([&] {
        link_kernel_init_leftover(
            elf_,
            work_,
            [](const std::string&, const std::string&) {},
            [&](const std::string&) { write_info({kLayout1xx, 368, 16, kMark}); });
    });
    EXPECT_NE(message.find(elf_), std::string::npos) << message;
    EXPECT_NE(
        message.find("from 364 bytes of .data and 16 bytes of .bss to 368 bytes of .data and 16 bytes of .bss"),
        std::string::npos)
        << message;
    EXPECT_FALSE(fs::exists(elf_));
    EXPECT_EQ(other_files(), std::vector<std::string>{"trisc1_init_leftover.cpp"});
}

TEST_F(KernelInitLeftoverTest, FailsWhenTheSecondLinkLosesTheMark) {
    write_info({kLayout1xx, 364, 16, kMark});
    const std::string message = thrown_message([&] {
        link_kernel_init_leftover(
            elf_,
            work_,
            [](const std::string&, const std::string&) {},
            [&](const std::string&) { write_info({kLayout1xx, 364, 16}); });
    });
    EXPECT_NE(message.find("lost its mark"), std::string::npos) << message;
    EXPECT_FALSE(fs::exists(elf_));
}

// There is no start-up code for thread-local data that the compiler leaves over (Quasar).
TEST_F(KernelInitLeftoverTest, FailsOnThreadLocalLeftoverData) {
    unsigned calls = 0;
    auto compile = [&](const std::string&, const std::string&) { calls++; };
    auto relink = [&](const std::string&) { calls++; };

    write_info({kLayout2xx, 108, 4, 8, 12, kMark});
    const std::string message = thrown_message([&] { link_kernel_init_leftover(elf_, work_, compile, relink); });
    EXPECT_NE(message.find(elf_), std::string::npos) << message;
    EXPECT_NE(message.find("8 bytes of .tdata and 12 bytes of .tbss"), std::string::npos) << message;
    EXPECT_NE(message.find("did not generate start-up code for"), std::string::npos) << message;
    EXPECT_NE(message.find("__kernel_tdata_end"), std::string::npos) << message;
    EXPECT_NE(message.find("__kernel_tbss_rest"), std::string::npos) << message;
    EXPECT_FALSE(fs::exists(elf_));

    // Thread-local data alone is refused too.
    write_info({kLayout2xx, 0, 0, 0, 4, kMark});
    EXPECT_NE(
        thrown_message([&] {
            link_kernel_init_leftover(elf_, work_, compile, relink);
        }).find("0 bytes of .tdata and 4 bytes of .tbss"),
        std::string::npos);

    EXPECT_EQ(calls, 0u);
    EXPECT_TRUE(other_files().empty());
}

TEST_F(KernelInitLeftoverTest, RemovesTheElfAndKeepsTheSourceWhenTheCompileFails) {
    write_info({kLayout1xx, 364, 16, kMark});
    bool linked = false;
    EXPECT_THROW(
        link_kernel_init_leftover(
            elf_,
            work_,
            [](const std::string&, const std::string&) { throw std::runtime_error("compile failed"); },
            [&](const std::string&) { linked = true; }),
        std::runtime_error);
    EXPECT_FALSE(linked);
    EXPECT_FALSE(fs::exists(elf_));
    EXPECT_EQ(other_files(), std::vector<std::string>{"trisc1_init_leftover.cpp"});
}

}  // namespace
}  // namespace tt::jit_build
