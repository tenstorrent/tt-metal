// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Runs on chip 0, or the chip DRISC_SERVICE_TEST_CHIP names.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "impl/drisc_service/drisc_core.hpp"
#include "impl/drisc_service/service.hpp"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_elffile.hpp"

namespace tt::tt_metal {
namespace {

namespace abi = internal::drisc_service::abi;
using internal::drisc_service::DriscCore;
using internal::drisc_service::Seat;

const ChipId chip_id = [] {
    const char* chip = std::getenv("DRISC_SERVICE_TEST_CHIP");
    return chip != nullptr ? static_cast<ChipId>(std::atoi(chip)) : ChipId{0};
}();
constexpr uint32_t niu_cfg_noc2axi = 1u << NIU_CFG_0_AXI_SUBORDINATE_ENABLE;

constexpr std::chrono::milliseconds stop_timeout{2000};
constexpr std::chrono::milliseconds reply_timeout{2000};

// The chip under test through a bare UMD cluster, as a client process opens it.
class Device {
public:
    Device() : umd(tt::umd::ClusterOptions{.num_host_mem_ch_per_mmio_device = 0}) {
        if (umd.get_cluster_description()->get_arch(chip_id) == tt::ARCH::BLACKHOLE) {
            soc.emplace(internal::drisc_service::soc_descriptor(umd, chip_id));
        }
    }

    bool blackhole() const { return soc.has_value(); }
    uint32_t num_banks() const { return static_cast<uint32_t>(soc->get_num_dram_views()); }
    std::array<Seat, NUM_NOCS> seats(uint32_t bank) {
        return internal::drisc_service::bank_seats(umd, chip_id, *soc, bank);
    }
    DriscCore core(const Seat& seat) { return DriscCore(umd, chip_id, seat.translated); }

    tt::umd::Cluster umd;
    std::optional<metal_SocDescriptor> soc;
};

template <typename F>
bool wait_until(std::chrono::milliseconds timeout, F&& done) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!done()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Empty when the seat's kernel stops within stop_timeout and leaves its NIUs as DRISC firmware does.
std::string check_stopped(Device& device, const Seat& seat) {
    const DriscCore core = device.core(seat);
    const auto state = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::state_addr); };
    if (!wait_until(stop_timeout, [&] { return state() == abi::SERVICE_STOPPED; })) {
        return fmt::format(
            "bank {} NoC{} seat {} did not stop: state {:#x}", seat.bank, seat.noc, seat.translated.str(), state());
    }
    const std::array<uint32_t, NUM_NOCS> cfg = core.read_niu_cfg();
    for (uint32_t niu = 0; niu < cfg.size(); niu++) {
        const bool noc2axi = (cfg[niu] & niu_cfg_noc2axi) != 0;
        if (noc2axi != (((seat.noc2axi_mask >> niu) & 1u) != 0)) {
            return fmt::format(
                "bank {} NoC{} seat {} stopped with NIU{} cfg {:#x}, mask {:#x}",
                seat.bank,
                seat.noc,
                seat.translated.str(),
                niu,
                cfg[niu],
                seat.noc2axi_mask);
        }
    }
    return {};
}

// Loads the service on `seat` and starts it with `block`, after filling in the header fields the seat decides.
void launch(Device& device, const Seat& seat, abi::L1CommandBlock block) {
    const DriscCore core = device.core(seat);
    ll_api::ElfFile image;
    image.ReadImage(fmt::format(
        "{}runtime/hw/lib/blackhole/drisc_service_noc{}.elf",
        internal::drisc_service::runtime_options().get_root_dir(),
        seat.noc));
    core.load(image);
    block.header.state = abi::SERVICE_BOOTING;
    block.header.bank_size = seat.bank_size;
    std::copy(seat.bank_noc_xy_addr.begin(), seat.bank_noc_xy_addr.end(), block.header.bank_noc_xy_addr);
    block.header.noc2axi_niu_mask = seat.noc2axi_mask;
    core.write_l1(abi::L1CommandBlockLayout::base_addr, &block, sizeof(block));
    core.start();
}

// ---- Tests ---------------------------------------------------------------------------------------------------------

class DriscService : public ::testing::Test {
protected:
    static void SetUpTestSuite() { device_ = std::make_unique<Device>(); }
    static void TearDownTestSuite() { device_.reset(); }
    void SetUp() override {
        if (!device_->blackhole()) {
            GTEST_SKIP() << "The DRISC service is Blackhole-only";
        }
    }

    static Device& device() { return *device_; }

private:
    static inline std::unique_ptr<Device> device_;
};

// With no client, the kernel boots, sets its NIU modes, stamps its build block, scans its slots and stops. Both NIUs
// start in NOC2AXI mode, so the mode check fails unless the kernel set them.
TEST_F(DriscService, KernelWithNoClientBootsAndStops) {
    for (const Seat& seat : device().seats(0)) {
        const std::optional<internal::drisc_service::SeatLock> lock =
            internal::drisc_service::SeatLock::try_acquire_client(seat.id);
        ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC" << seat.noc << " seat is in use";
        const DriscCore core = device().core(seat);
        core.force_stop();
        const std::array<uint32_t, NUM_NOCS> cfg = core.read_niu_cfg();
        for (uint32_t niu = 0; niu < cfg.size(); niu++) {
            const uint32_t noc2axi = cfg[niu] | niu_cfg_noc2axi;
            device().umd.write_to_device_reg(
                &noc2axi, sizeof(noc2axi), chip_id, seat.translated, NOC_CFG(NIU_CFG_0) + niu * NOC_INSTANCE_OFFSET);
        }
        launch(device(), seat, {});
        const std::string problem = check_stopped(device(), seat);
        EXPECT_TRUE(problem.empty()) << problem;
        abi::KernelBuildBlock build{};
        core.read_l1(abi::L1CommandBlockLayout::build_addr, &build, sizeof(build));
        EXPECT_EQ(build.magic, abi::BUILD_BLOCK_MAGIC) << "NoC" << seat.noc;
        EXPECT_EQ(build.abi_version, abi::ABI_VERSION) << "NoC" << seat.noc;
        EXPECT_GT(core.read_l1_u32(abi::L1CommandBlockLayout::heartbeat_addr), 0u)
            << "NoC" << seat.noc << " never scanned its slots";
    }
}

// A client written against the ABI alone. It attaches at launch, has a CMD_LOCAL, a CMD_SINGLE and three CMD_BATCHes
// served, reads their completions from a control page in Tensix L1 rather than pinned host memory, and detaches.
// Each batch list is longer than two of the kernel's 8-entry window halves and ends in a partial one, so the kernel
// pulls it in three pieces and reuses its pull TRIDs.
TEST_F(DriscService, KernelServesSlotCommands) {
    const Seat seat = device().seats(0)[0];
    const std::optional<internal::drisc_service::SeatLock> lock =
        internal::drisc_service::SeatLock::try_acquire_client(seat.id);
    ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC0 seat is in use";
    const DriscCore core = device().core(seat);
    core.force_stop();

    constexpr uint32_t bytes = 64 * 1024 + 48;  // several kernel chunks, and not a whole number of them
    constexpr uint64_t src_offset = 0;
    constexpr uint64_t local_dst_offset = 1024 * 1024;
    const CoreCoord view_endpoint = device().soc->get_preferred_worker_core_for_dram_view(seat.bank, 0);
    const tt::umd::CoreCoord bank{view_endpoint.x, view_endpoint.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED};
    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    const uint32_t tensix_xy = abi::noc_xy(tensix.x, tensix.y);
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    constexpr uint64_t single_dst_addr = page_addr + abi::CONTROL_PAGE_SIZE;
    constexpr uint32_t batches = 3;
    constexpr uint32_t batch_entries = 17;
    constexpr uint32_t batch_copies = batches * batch_entries;
    constexpr uint32_t entry_bytes = 256;
    constexpr uint32_t batch_bytes = batch_copies * entry_bytes;
    constexpr uint64_t batch_src_offset = 2 * 1024 * 1024;
    constexpr uint64_t batch_local_dst_offset = 3 * 1024 * 1024;
    constexpr uint64_t batch_lists_addr = single_dst_addr + 128 * 1024;
    constexpr uint64_t batch_single_dst_addr = batch_lists_addr + batches * abi::BATCH_SLOT_SIZE;
    static_assert(single_dst_addr + bytes <= batch_lists_addr);
    static_assert(batch_lists_addr % abi::NOC_ALIGNMENT == 0);

    std::vector<uint8_t> pattern(bytes);
    for (uint32_t i = 0; i < bytes; i++) {
        pattern[i] = static_cast<uint8_t>(i * 7 + 1);
    }
    const std::vector<uint8_t> zeros(bytes);
    const abi::ControlPage empty_page{};
    device().umd.write_to_device(pattern.data(), bytes, chip_id, bank, src_offset);
    device().umd.write_to_device(zeros.data(), bytes, chip_id, bank, local_dst_offset);
    device().umd.write_to_device(zeros.data(), bytes, chip_id, tensix, single_dst_addr);
    device().umd.write_to_device(&empty_page, sizeof(empty_page), chip_id, tensix, page_addr);

    std::vector<uint32_t> batch_pattern(batch_bytes / sizeof(uint32_t));
    for (uint32_t i = 0; i < batch_pattern.size(); i++) {
        batch_pattern[i] = i * 2654435761u;
    }
    const std::vector<uint8_t> batch_zeros(batch_bytes);
    device().umd.write_to_device(batch_pattern.data(), batch_bytes, chip_id, bank, batch_src_offset);
    device().umd.write_to_device(batch_zeros.data(), batch_bytes, chip_id, bank, batch_local_dst_offset);
    device().umd.write_to_device(batch_zeros.data(), batch_bytes, chip_id, tensix, batch_single_dst_addr);
    // Every third entry is a CMD_LOCAL; the rest copy to Tensix L1.
    const auto is_local = [](uint32_t i) { return i % 3 == 2; };
    std::vector<abi::KernelCommand> lists(batch_copies);
    for (uint32_t i = 0; i < batch_copies; i++) {
        const uint64_t offset = uint64_t{i} * entry_bytes;
        lists[i] = is_local(i) ? abi::make_local_command(
                                     batch_src_offset + offset, batch_local_dst_offset + offset, entry_bytes)
                               : abi::make_single_command(
                                     abi::NocEndpoint{batch_src_offset + offset, seat.bank_noc_xy_addr[0]},
                                     abi::NocEndpoint{batch_single_dst_addr + offset, tensix_xy},
                                     entry_bytes);
    }

    constexpr uint32_t slot = 0;
    constexpr uint32_t gen = 1;
    abi::L1CommandBlock block{};
    block.slots[slot].control_page = abi::NocEndpoint{page_addr, tensix_xy};
    block.slots[slot].request = abi::slot_word(abi::SLOT_ATTACH, gen);
    launch(device(), seat, block);
    const auto ack = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(slot)); };
    ASSERT_TRUE(wait_until(reply_timeout, [&] { return ack() == abi::slot_word(abi::SLOT_ATTACH, gen); }))
        << "not attached: ack " << ack();

    std::vector<abi::KernelCommand> commands{
        abi::make_local_command(src_offset, local_dst_offset, bytes),
        abi::make_single_command(
            abi::NocEndpoint{src_offset, seat.bank_noc_xy_addr[0]},
            abi::NocEndpoint{single_dst_addr, tensix_xy},
            bytes),
    };
    for (uint32_t b = 0; b < batches; b++) {
        const uint64_t list_addr = batch_lists_addr + b * abi::BATCH_SLOT_SIZE;
        device().umd.write_to_device(
            &lists[b * batch_entries], batch_entries * sizeof(abi::KernelCommand), chip_id, tensix, list_addr);
        commands.push_back(abi::make_batch_command(abi::NocEndpoint{list_addr, tensix_xy}, batch_entries));
    }
    core.write_l1(
        abi::L1CommandBlockLayout::command_queue_addr(slot),
        commands.data(),
        commands.size() * sizeof(abi::KernelCommand));
    const uint32_t doorbell = static_cast<uint32_t>(commands.size());
    core.write_l1(abi::L1CommandBlockLayout::doorbell_addr(slot), &doorbell, sizeof(doorbell));
    const auto done_count = [&] {
        abi::ControlPage page{};
        device().umd.read_from_device(&page, chip_id, tensix, page_addr, sizeof(page));
        return page.done_count;
    };
    EXPECT_TRUE(wait_until(reply_timeout, [&] { return done_count() == doorbell; }))
        << "done_count " << done_count() << " of " << doorbell;

    std::vector<uint8_t> local_dst(bytes);
    device().umd.read_from_device(local_dst.data(), chip_id, bank, local_dst_offset, bytes);
    EXPECT_EQ(local_dst, pattern) << "CMD_LOCAL";
    std::vector<uint8_t> single_dst(bytes);
    device().umd.read_from_device(single_dst.data(), chip_id, tensix, single_dst_addr, bytes);
    EXPECT_EQ(single_dst, pattern) << "CMD_SINGLE";
    std::vector<uint32_t> batch_local_dst(batch_pattern.size());
    device().umd.read_from_device(batch_local_dst.data(), chip_id, bank, batch_local_dst_offset, batch_bytes);
    std::vector<uint32_t> batch_single_dst(batch_pattern.size());
    device().umd.read_from_device(batch_single_dst.data(), chip_id, tensix, batch_single_dst_addr, batch_bytes);
    constexpr uint32_t entry_words = entry_bytes / sizeof(uint32_t);
    for (uint32_t i = 0; i < batch_copies; i++) {
        const auto first = static_cast<std::ptrdiff_t>(i) * entry_words;
        const std::vector<uint32_t>& dst = is_local(i) ? batch_local_dst : batch_single_dst;
        EXPECT_TRUE(std::equal(dst.begin() + first, dst.begin() + first + entry_words, batch_pattern.begin() + first))
            << "batch " << i / batch_entries << " entry " << i % batch_entries;
    }
    const auto free_pull_trids = [&] { return core.read_l1_u32(abi::L1CommandBlockLayout::free_pull_trid_count_addr); };
    EXPECT_TRUE(wait_until(reply_timeout, [&] { return free_pull_trids() == abi::PULL_TRIDS; }))
        << free_pull_trids() << " of " << abi::PULL_TRIDS << " pull TRIDs free";

    const uint32_t detach = abi::slot_word(abi::SLOT_DETACH, gen);
    core.write_l1(abi::L1CommandBlockLayout::exit_mailbox_addr(slot), &detach, sizeof(detach));
    EXPECT_TRUE(wait_until(reply_timeout, [&] { return ack() == abi::slot_word(abi::SLOT_FREED, gen); }))
        << "not freed: ack " << ack();
    const std::string problem = check_stopped(device(), seat);
    EXPECT_TRUE(problem.empty()) << problem;
}

// A request whose client has already written DETACH, as when a client dies while the kernel boots, is never attached:
// the kernel writes neither its ack nor its control page, and stops.
TEST_F(DriscService, KernelSkipsAttachAlreadyDetached) {
    const Seat seat = device().seats(0)[0];
    const std::optional<internal::drisc_service::SeatLock> lock =
        internal::drisc_service::SeatLock::try_acquire_client(seat.id);
    ASSERT_TRUE(lock.has_value() && lock->sole()) << "bank 0's NoC0 seat is in use";
    const DriscCore core = device().core(seat);
    core.force_stop();

    const tt::umd::CoreCoord tensix = device().soc->get_cores(tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED).at(0);
    constexpr uint64_t page_addr = MEM_L1_SIZE / 2;
    constexpr uint32_t poison = 0xA5A5A5A5;
    abi::ControlPage page{.done_count = poison, .heartbeat = poison};
    device().umd.write_to_device(&page, sizeof(page), chip_id, tensix, page_addr);

    constexpr uint32_t slot = 0;
    constexpr uint32_t gen = 1;
    abi::L1CommandBlock block{};
    block.slots[slot].control_page = abi::NocEndpoint{page_addr, abi::noc_xy(tensix.x, tensix.y)};
    block.slots[slot].request = abi::slot_word(abi::SLOT_ATTACH, gen);
    block.slots[slot].exit_mailbox = abi::slot_word(abi::SLOT_DETACH, gen);
    launch(device(), seat, block);

    const std::string problem = check_stopped(device(), seat);
    EXPECT_TRUE(problem.empty()) << problem;
    EXPECT_EQ(core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(slot)), 0u)
        << "the kernel answered a request whose client had left";
    device().umd.read_from_device(&page, chip_id, tensix, page_addr, sizeof(page));
    EXPECT_EQ(page.done_count, poison) << "the kernel published to the control page of a client that had left";
    EXPECT_EQ(page.heartbeat, poison) << "the kernel published to the control page of a client that had left";
}

}  // namespace
}  // namespace tt::tt_metal
