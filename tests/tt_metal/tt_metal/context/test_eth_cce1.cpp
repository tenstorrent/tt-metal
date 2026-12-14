// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// CCE1 on a Peripheral I/O chiplet HSIO tile.
//
// Each CCE of an HSIO tile is its own ethernet core with eight harts: CCE0 is descriptor core (4, hsio)
// and CCE1 is (5, hsio). Both run the same firmware and see the tile the same way: their own SRAM at local 0
// with the uncached alias 8 MiB up, and the sibling CCE's SRAM in the next 4 MiB window
// (MEM_IERISC_PEER_CCE_BASE) with its alias 8 MiB above that.

#include "eth_cce_fixture.hpp"

#include <set>

#include <tt-metalium/experimental/dispatch_context.hpp>

#include "impl/program/slow_dispatch.hpp"

namespace tt::tt_metal {
namespace {

using namespace eth_cce_test;

constexpr auto kHart0 = DataMovementProcessor::RISCV_0;
// Scratch in a CCE's own SRAM, well above its firmware and kernels (a core offset).
constexpr uint32_t kScratch = 0x200000;

class EthCce1 : public EthCceTest {
protected:
    // An offset relative to the unreserved base (what write_words/read_words take) for a core address.
    uint32_t rel(uint32_t core_offset) const { return core_offset - unreserved_; }

    void add_cpu_copy(
        Program& program, const Hsio& c, uint64_t src, uint64_t dst, uint32_t words, uint32_t local_flags) {
        const KernelHandle k = CreateKernel(
            program,
            std::string(kKernelDir) + "eth_cce_cpu_copy.cpp",
            c.logical,
            EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .processor = kHart0});
        std::vector<uint32_t> args = split(src);
        const auto d = split(dst);
        args.insert(args.end(), d.begin(), d.end());
        args.insert(args.end(), {words, unreserved_ + kStatusOffset, local_flags});
        SetRuntimeArgs(program, k, c.logical, args);
    }

    static std::vector<uint32_t> pattern(uint32_t tag, uint32_t words) {
        std::vector<uint32_t> p(words);
        for (uint32_t i = 0; i < words; i++) {
            p[i] = (tag << 16) | i;
        }
        return p;
    }

    // CCE1 of HSIO 0 copies a block from CCE0's SRAM (its sibling window, through the uncached alias) to
    // `dst`, which the host then reads at `dst_core` offset `dst_offset`.
    void expect_cce1_copy(uint64_t dst, bool dst_local, const Hsio& dst_core, uint32_t dst_offset, uint32_t tag) {
        const auto cce0 = hsio_core(0, 0);
        const auto cce1 = hsio_core(0, 1);
        ASSERT_TRUE(cce0.has_value() && cce1.has_value());
        constexpr uint32_t kWords = 64;
        const auto data = pattern(tag, kWords);
        write_words(*cce0, kSrcOffset, data);
        write_words(dst_core, rel(dst_offset), std::vector<uint32_t>(kWords, 0));
        write_words(*cce1, kStatusOffset, std::vector<uint32_t>(kStatusWords, 0));
        Program program = CreateProgram();
        // The source is an offset in the sibling (CCE0) SRAM; the kernel adds the sibling window itself.
        add_cpu_copy(program, *cce1, local_addr(kSrcOffset), dst, kWords, 4u | (dst_local ? 2u : 0u));
        launch(program, *cce1);
        const auto status = read_words(*cce1, kStatusOffset, kStatusWords);
        EXPECT_EQ(status[4], kAcked) << fmt::format("status: {:#010x}", fmt::join(status, " "));
        EXPECT_EQ(read_words(dst_core, rel(dst_offset), kWords), data);
    }

    // One kernel on both CCEs of a tile, so both cores share one kernel group and one launch message up to the
    // per-core shift. Each core stores `magic` into its own scratch word, which this clears first.
    Program both_cces_program(const Hsio& cce0, const Hsio& cce1, uint32_t magic) {
        write_words(cce0, rel(kScratch), {0});
        write_words(cce1, rel(kScratch), {0});
        Program program = CreateProgram();
        CreateKernel(
            program,
            std::string(kKernelDir) + "eth_cce_write_one_uint32.cpp",
            CoreRangeSet(std::set<CoreRange>{CoreRange(cce0.logical), CoreRange(cce1.logical)}),
            EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .compile_args = {kScratch, magic}});
        return program;
    }

    // The kernel text offsets of the launch message in `c`'s mailbox.
    std::vector<uint32_t> launch_text_offsets(const Hsio& c) {
        const auto& hal = MetalContext::instance().hal();
        auto factory = hal.get_dev_msgs_factory(HalProgrammableCoreType::IDLE_ETH);
        const uint32_t size = factory.create<dev_msgs::launch_msg_t>().size();
        std::vector<uint32_t> raw((size + sizeof(uint32_t) - 1) / sizeof(uint32_t), 0);
        read_eth_sram(
            device_,
            c.logical,
            hal.get_dev_noc_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::LAUNCH),
            raw.data(),
            size);
        const auto view = factory.create_view<dev_msgs::launch_msg_t>(reinterpret_cast<const std::byte*>(raw.data()));
        const auto offsets = view.kernel_config().kernel_text_offset();
        std::vector<uint32_t> words(offsets.size());
        for (uint32_t i = 0; i < offsets.size(); i++) {
            words[i] = offsets[i];
        }
        return words;
    }
};

// CCE1 stores into its own SRAM through its uncached alias.
TEST_F(EthCce1, Cce1HartWritesOwnSram) {
    const auto cce1 = hsio_core(0, 1);
    ASSERT_TRUE(cce1.has_value());
    expect_cce1_copy(kScratch, /*dst_local=*/true, *cce1, kScratch, 0xC1);
}

// CCE1 stores into HSIO 1's CCE1 SRAM through the package SPA (identity HSIO window).
TEST_F(EthCce1, Cce1HartWritesOtherTileCce1Sram) {
    const auto peer = hsio_core(1, 1);
    ASSERT_TRUE(peer.has_value());
    const uint64_t spa = global_addr(*peer, rel(kScratch));
    expect_cce1_copy(spa, /*dst_local=*/false, *peer, kScratch, 0xC2);
}

// CCE1 runs an IDMA copy (its own command buffer) from CCE0's SRAM into its own, both as package SPAs.
TEST_F(EthCce1, Cce1IdmaCopyCce0ToCce1) {
    const auto cce0 = hsio_core(0, 0);
    const auto cce1 = hsio_core(0, 1);
    ASSERT_TRUE(cce0.has_value() && cce1.has_value());
    constexpr uint32_t kBytes = 256;
    const auto data = pattern(0xC3, kBytes / sizeof(uint32_t));
    write_words(*cce0, kSrcOffset, data);
    write_words(*cce1, rel(kScratch), std::vector<uint32_t>(data.size(), 0));
    write_words(*cce1, kStatusOffset, std::vector<uint32_t>(kStatusWords, 0));
    Program program = CreateProgram();
    add_idma_copy(
        program,
        *cce1,
        {.src = global_addr(*cce0, kSrcOffset),
         .dst = global_addr(*cce1, rel(kScratch)),
         .len = kBytes,
         .hart = kHart0});
    launch(program, *cce1);
    const auto status = read_words(*cce1, kStatusOffset, kStatusWords);
    EXPECT_EQ(status[4], kAcked) << fmt::format("status: {:#010x}", fmt::join(status, " "));
    EXPECT_EQ(read_words(*cce1, rel(kScratch), data.size()), data);
}

// CCE0 and CCE1 of one tile hand a flag back and forth through CCE0's SRAM: the local sync a sender/receiver
// split (Blackhole erisc0/erisc1) needs. CCE0 reaches the flags in its own SRAM and CCE1 through its sibling
// window, in two programs on two cores launched together.
TEST_F(EthCce1, Cce0Cce1PingPong) {
    const auto cce0 = hsio_core(0, 0);
    const auto cce1 = hsio_core(0, 1);
    ASSERT_TRUE(cce0.has_value() && cce1.has_value());
    constexpr uint32_t kRounds = 32;
    constexpr uint32_t kFlags = kSrcOffset;
    write_words(*cce0, kFlags, {0, 0});
    write_words(*cce0, kStatusOffset, std::vector<uint32_t>(kStatusWords, 0));
    write_words(*cce1, kStatusOffset, std::vector<uint32_t>(kStatusWords, 0));
    Program program = CreateProgram();
    // role 0 is the sender (CCE0), role 1 the responder (CCE1); each core's local flag address differs.
    for (const auto& [core, role, flags_local] :
         {std::tuple{*cce0, 0u, unreserved_ + kFlags}, std::tuple{*cce1, 1u, unreserved_ + kFlags}}) {
        const KernelHandle k = CreateKernel(
            program,
            std::string(kKernelDir) + "eth_cce_peer_ping_pong.cpp",
            core.logical,
            EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .processor = kHart0});
        SetRuntimeArgs(program, k, core.logical, {flags_local, role, kRounds, unreserved_ + kStatusOffset});
    }
    launch(program, *cce0);
    for (const Hsio& core : {*cce0, *cce1}) {
        const auto status = read_words(core, kStatusOffset, kStatusWords);
        EXPECT_EQ(status[1], kRounds) << fmt::format("status: {:#010x}", fmt::join(status, " "));
        EXPECT_EQ(status[4], kAcked);
    }
    EXPECT_EQ(read_words(*cce0, kFlags, 2), (std::vector<uint32_t>{kRounds, kRounds}));
}

// Each of CCE1's eight harts runs its own kernel in one program, writing its own word of CCE1's SRAM.
TEST_F(EthCce1, AllCce1HartsWriteOwnSram) {
    const auto cce1 = hsio_core(0, 1);
    ASSERT_TRUE(cce1.has_value());
    constexpr uint32_t kHarts = 8;
    write_words(*cce1, rel(kScratch), std::vector<uint32_t>(kHarts, 0));
    Program program = CreateProgram();
    std::vector<uint32_t> expected(kHarts);
    for (uint32_t hart = 0; hart < kHarts; hart++) {
        expected[hart] = 0xCE1B0000u + hart;
        CreateKernel(
            program,
            std::string(kKernelDir) + "eth_cce_write_one_uint32.cpp",
            cce1->logical,
            EthernetConfig{
                .eth_mode = Eth::IDLE,
                .noc = NOC::NOC_0,
                .processor = static_cast<DataMovementProcessor>(hart),
                .compile_args = {kScratch + hart * static_cast<uint32_t>(sizeof(uint32_t)), expected[hart]}});
    }
    launch(program, *cce1);
    EXPECT_EQ(read_words(*cce1, rel(kScratch), kHarts), expected);
}

// The same one-word store on CCE1 of every HSIO tile.
TEST_F(EthCce1, EveryCce1CoreWritesOwnSram) {
    bool any = false;
    for (uint32_t hsio = 0; hsio < 8; hsio++) {
        const auto cce1 = hsio_core(hsio, 1);
        if (!cce1) {
            continue;
        }
        any = true;
        const uint32_t magic = 0xCE1C0000u | hsio;
        write_words(*cce1, rel(kScratch), {0});
        Program program = CreateProgram();
        CreateKernel(
            program,
            std::string(kKernelDir) + "eth_cce_write_one_uint32.cpp",
            cce1->logical,
            EthernetConfig{.eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .compile_args = {kScratch, magic}});
        launch(program, *cce1);
        EXPECT_EQ(read_words(*cce1, rel(kScratch), 1), std::vector<uint32_t>{magic}) << "HSIO " << hsio << " CCE1";
    }
    EXPECT_TRUE(any);
}

// CCE0 and CCE1 of one tile run different kernels at the same time and neither disturbs the other's SRAM.
TEST_F(EthCce1, BothCcesRunTogether) {
    const auto cce0 = hsio_core(1, 0);
    const auto cce1 = hsio_core(1, 1);
    ASSERT_TRUE(cce0.has_value() && cce1.has_value());
    write_words(*cce0, rel(kScratch), {0});
    write_words(*cce1, rel(kScratch), {0});
    Program program = CreateProgram();
    uint32_t magic = 0xCE0D0000;
    for (const Hsio* core : {&*cce0, &*cce1}) {
        CreateKernel(
            program,
            std::string(kKernelDir) + "eth_cce_write_one_uint32.cpp",
            core->logical,
            EthernetConfig{
                .eth_mode = Eth::IDLE, .noc = NOC::NOC_0, .compile_args = {kScratch, magic + core->eth_cce}});
    }
    launch(program, *cce0);
    EXPECT_EQ(read_words(*cce0, rel(kScratch), 1), std::vector<uint32_t>{magic});
    EXPECT_EQ(read_words(*cce1, rel(kScratch), 1), std::vector<uint32_t>{magic + 1});
}

// Configuring without a launch sends no go, so the launch messages are read back from the mailboxes: CCE1's kernel
// text offsets are CCE0's one SRAM up, CCE0's are unshifted, and neither core has run.
TEST_F(EthCce1, ConfigureWithoutLaunchShiftsCce1TextOffsets) {
    const auto cce0 = hsio_core(1, 0);
    const auto cce1 = hsio_core(1, 1);
    ASSERT_TRUE(cce0.has_value() && cce1.has_value());
    Program program = both_cces_program(*cce0, *cce1, 0xCE0E0000);
    experimental::ConfigureProgramWithoutLaunch(device_, program);
    const auto cce0_offsets = launch_text_offsets(*cce0);
    const auto cce1_offsets = launch_text_offsets(*cce1);
    std::vector<uint32_t> expected(cce0_offsets.size(), 0);
    bool any = false;
    for (uint32_t i = 0; i < cce0_offsets.size(); i++) {
        EXPECT_LT(cce0_offsets[i], MEM_IERISC_ETH_CCE_BASE(1)) << "CCE0 offset " << i;
        if (cce0_offsets[i] != 0) {
            any = true;
            expected[i] = cce0_offsets[i] + MEM_IERISC_ETH_CCE_BASE(1);
        }
    }
    EXPECT_TRUE(any) << "no kernel text offset in CCE0's launch message";
    EXPECT_EQ(cce1_offsets, expected) << fmt::format(
        "CCE0: {:#x}\nCCE1: {:#x}", fmt::join(cce0_offsets, " "), fmt::join(cce1_offsets, " "));
    EXPECT_EQ(read_words(*cce0, rel(kScratch), 1), std::vector<uint32_t>{0});
    EXPECT_EQ(read_words(*cce1, rel(kScratch), 1), std::vector<uint32_t>{0});
}

// The path a mesh takes for each device after the first: a program compiled once, then staged and started on a
// device. Driven directly, since a unit mesh has only the first device.
TEST_F(EthCce1, DispatchCompiledProgramRunsBothCces) {
    const auto cce0 = hsio_core(1, 0);
    const auto cce1 = hsio_core(1, 1);
    ASSERT_TRUE(cce0.has_value() && cce1.has_value());
    constexpr uint32_t kMagic = 0xCE0F0000;
    Program program = both_cces_program(*cce0, *cce1, kMagic);
    slow_dispatch::PrepareProgram(*device_, program);
    try {
        experimental::DispatchCompiledProgramToDevice(device_, program);
        slow_dispatch::WaitProgramDone(*device_, program);
    } catch (const std::exception& e) {
        FAIL() << "dispatch failed: " << e.what();
    }
    EXPECT_EQ(read_words(*cce0, rel(kScratch), 1), std::vector<uint32_t>{kMagic});
    EXPECT_EQ(read_words(*cce1, rel(kScratch), 1), std::vector<uint32_t>{kMagic});
}

}  // namespace
}  // namespace tt::tt_metal
