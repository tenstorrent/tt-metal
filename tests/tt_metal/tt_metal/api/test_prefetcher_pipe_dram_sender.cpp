// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM-sender PrefetcherPipes: a programmable DRAM core (Blackhole DRISC) produces into a durable
// remote dataflow buffer that ordinary worker cores consume through the device PrefetcherPipe
// class.
//
// These tests exercise the host side of the plumbing the Tensor prefetcher's PrefetcherPipe delivery
// path is built on, without involving the prefetcher itself:
//   * the host stamping a real PrefetcherPipe sender config page into DRISC L1,
//   * per-sender DRISC L1 placement: a pipe reserves its config page on its own sender core, so a
//     whole set of pipes costs the small DRISC zone one offset,
//   * carving, re-carving and binding pipe sets.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "multi_device_fixture.hpp"
#include "tests/tt_metal/tt_metal/api/dram_sender_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "hostdev/remote_dfb_config_layout.h"
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/drisc_l1_arena.hpp"
#include "impl/buffers/prefetcher_pipe_dram_sender_internal.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe_dram_sender_internal.hpp"
#include "impl/kernels/kernel.hpp"  // DramConfig
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"
#include "impl/dispatch/host_device_transfer.hpp"

namespace tt::tt_metal {

class PrefetcherPipeDramSenderFixture : public DramSenderFixture {};

namespace {

constexpr const char* kReceiverKernel = "tests/tt_metal/tt_metal/test_kernels/dataflow/prefetcher_pipe_receiver.cpp";

constexpr uint32_t kEntrySize = 256;  // multiple of L1_ALIGNMENT (16 on Blackhole)
constexpr uint32_t kRingDepth = 4;

// A Tensor-prefetcher delivery target: the bank-major pipe list the factory returns, plus the
// sender topology read back out of it through GetPrefetcherPipeSenderReceiverMapping -- the same
// helper a consumer one layer up reads it through, so this test cannot disagree with it about pipe
// order. `pipes` and `mapping` index alongside each other.
struct PipeSet {
    // One entry per pipe, bank-major: that pipe's sender core and its receivers.
    std::vector<std::pair<CoreCoord, CoreRangeSet>> mapping;
    // Declared before the pipes so it is destroyed after them: a space must outlive its pipes.
    std::optional<experimental::PrefetcherPipeSpace> space;
    std::vector<experimental::PrefetcherPipe> pipes;

    // The pipes as the borrowed list the tt-metal PrefetcherPipe calls take.
    std::vector<std::reference_wrapper<const experimental::PrefetcherPipe>> pipe_refs() const {
        return {pipes.begin(), pipes.end()};
    }
};

PipeSet make_pipe_set(
    distributed::MeshDevice& mesh_device,
    const std::vector<std::pair<uint32_t, CoreRangeSet>>& bank_to_receivers,
    bool dual_senders_per_bank,
    uint32_t entry_size = kEntrySize,
    uint32_t num_entries = kRingDepth) {
    PipeSet set;
    CoreRangeSet receiver_domain;
    uint32_t max_receivers = 0;
    for (const auto& [_bank, receivers] : bank_to_receivers) {
        receiver_domain = receiver_domain.merge(receivers);
        max_receivers = std::max(max_receivers, receivers.num_cores());
    }
    set.space.emplace(experimental::CreatePrefetcherPipeSpace(
        mesh_device.mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = {},
            .num_dram_senders = static_cast<uint32_t>(2 * bank_to_receivers.size()),
            .receiver_domain = receiver_domain,
            .ring_size = entry_size * num_entries,
            .max_receivers_per_pipe = max_receivers,
            .buffer_type = BufferType::L1}));
    set.pipes = experimental::CreatePrefetcherPipesForTensorPrefetcher(
        *set.space,
        bank_to_receivers,
        /*support_multi_receiver_shards=*/!dual_senders_per_bank);
    set.mapping = experimental::GetPrefetcherPipeSenderReceiverMapping(set.pipe_refs());
    return set;
}

// Receivers in bank-local slab order, which is the order the sender's NOC XY table uses and hence
// the order pattern_word's receiver label follows.
std::vector<CoreCoord> receivers_in_slab_order(const CoreRangeSet& receivers) {
    return corerange_to_cores(receivers, /*max_cores=*/std::nullopt, /*row_wise=*/true);
}

}  // namespace

TEST_F(PrefetcherPipeDramSenderFixture, TwoPipeSetsOnOneSenderKeepDisjointConfigPages) {
    // Two pipe sets driven by the same DRISC sender (bank 0, one sender each), with disjoint
    // receivers. Each reserves its own config page on that core, so their credit counters and write
    // cursors never overlap.
    const CoreRangeSet receivers_a(CoreRange({0, 0}));
    const CoreRangeSet receivers_b(CoreRange({1, 0}));
    PipeSet set_a = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receivers_a}}, /*dual_senders_per_bank=*/false);
    PipeSet set_b = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receivers_b}}, /*dual_senders_per_bank=*/false);
    const CoreCoord sender_logical = set_a.mapping.at(0).first;
    ASSERT_EQ(set_b.mapping.at(0).first, sender_logical) << "both sets must be driven by the same DRISC core";

    const DeviceAddr page_a = experimental::sender_state_drisc_l1_base(set_a.pipes[0]);
    const DeviceAddr page_b = experimental::sender_state_drisc_l1_base(set_b.pipes[0]);
    const uint32_t page_size = set_a.pipes[0].config_page_size();
    EXPECT_TRUE(page_a + page_size <= page_b || page_b + page_size <= page_a)
        << "the two sets' config pages on sender " << sender_logical.str() << " overlap: 0x" << std::hex << page_a
        << " and 0x" << page_b << ", " << std::dec << page_size << " B each";
}

TEST_F(PrefetcherPipeDramSenderFixture, DualSendersSplitBankReceivers) {
    // Receiver-contiguous mode lets one bank be driven by two DRISC cores, each owning a disjoint
    // half of the bank's receivers -- which is what makes them two independent one-sender pipes.
    constexpr uint32_t kNumReceivers = 4;
    const CoreRangeSet receiver_cores(CoreRange({0, 0}, {kNumReceivers - 1, 0}));

    PipeSet set = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receiver_cores}}, /*dual_senders_per_bank=*/true);
    ASSERT_EQ(set.pipes.size(), 2u) << "expected the bank's receivers to be split across two DRISC senders";
    ASSERT_EQ(set.mapping.at(0).second.num_cores(), 2u);
    ASSERT_EQ(set.mapping.at(1).second.num_cores(), 2u);
    ASSERT_NE(set.mapping.at(0).first, set.mapping.at(1).first);
    // Both senders drive this bank, and the leading pipe owns ceil(n/2) of its receivers. Each
    // pipe carries the bank-local slab base that split gives it, so a caller passing the pipes on
    // is free to reorder them.
    EXPECT_EQ(set.pipes.at(0).sender_core().x, set.pipes.at(1).sender_core().x);
    EXPECT_EQ(set.pipes.at(0).receiver_cores().num_cores(), (kNumReceivers + 1) / 2);
    EXPECT_EQ(set.pipes.at(0).impl().recv_index_base(), 0u);
    EXPECT_EQ(set.pipes.at(1).impl().recv_index_base(), (kNumReceivers + 1) / 2);
}

TEST_F(PrefetcherPipeDramSenderFixture, PipesOnDistinctSendersShareOneDriscOffset) {
    // A pipe reserves its config page on its own sender core, so a whole set of one-sender pipes
    // costs the small DRISC zone one page rather than one page per pipe. A second range on a sender
    // core that already holds one still has to go somewhere else.
    PipeSet split_bank = make_pipe_set(
        *mesh_device_,
        {{/*bank_id=*/0, CoreRangeSet(CoreRange({0, 0}, {1, 0}))}},
        /*dual_senders_per_bank=*/true);
    ASSERT_EQ(split_bank.pipes.size(), 2u) << "expected the bank's receivers to be split across two DRISC senders";
    PipeSet other_bank = make_pipe_set(
        *mesh_device_,
        {{/*bank_id=*/1, CoreRangeSet(CoreRange({2, 0}, {3, 0}))}},
        /*dual_senders_per_bank=*/false);
    ASSERT_EQ(other_bank.pipes.size(), 1u);

    const DeviceAddr shared_base = experimental::sender_state_drisc_l1_base(split_bank.pipes[0]);
    EXPECT_EQ(experimental::sender_state_drisc_l1_base(split_bank.pipes[1]), shared_base)
        << "a bank's two senders are distinct DRISC cores and may hold the same offset";
    EXPECT_EQ(experimental::sender_state_drisc_l1_base(other_bank.pipes[0]), shared_base);

    auto& arena = mesh_device_->impl().drisc_l1_arena();
    const uint32_t l1_alignment = mesh_device_->impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    // A config page is placed at the credit-block alignment so its page-relative block offsets are
    // line-aligned too; probe with the same alignment the live pages were allocated with.
    const uint32_t page_alignment = std::max(l1_alignment, PREFETCHER_PIPE_CREDIT_BLOCK_ALIGN);
    const uint32_t page_size = split_bank.pipes[0].config_page_size();
    EXPECT_NE(arena.allocate_on(split_bank.mapping[0].first, page_size, page_alignment)->addr(), shared_base)
        << "a second range on a live sender's own core must not overlap its config page";
}

TEST_F(PrefetcherPipeDramSenderFixture, RejectsDuplicateBank) {
    const CoreRangeSet first(CoreRange({0, 0}, {0, 0}));
    const CoreRangeSet second(CoreRange({1, 0}, {1, 0}));
    EXPECT_ANY_THROW(make_pipe_set(*mesh_device_, {{0, first}, {0, second}}, /*dual_senders_per_bank=*/true));
}

TEST_F(PrefetcherPipeDramSenderFixture, InvalidBatchLeavesSpaceReusable) {
    const CoreRangeSet receiver_domain(CoreRange({0, 0}, {1, 0}));
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device_->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = {},
            .num_dram_senders = 2,
            .receiver_domain = receiver_domain,
            .ring_size = kEntrySize * kRingDepth,
            .max_receivers_per_pipe = 1,
        });

    const CoreRangeSet duplicated_receiver(CoreRange({0, 0}));
    EXPECT_ANY_THROW(experimental::CreatePrefetcherPipesForTensorPrefetcher(
        space,
        {{0, duplicated_receiver}, {1, duplicated_receiver}},
        /*support_multi_receiver_shards=*/true));

    // The rejected two-bank plan must not have fixed this space to its sender set or claimed the
    // receiver. A different one-bank plan can still reserve and carve it.
    auto pipes = experimental::CreatePrefetcherPipesForTensorPrefetcher(
        space,
        {{0, CoreRangeSet(CoreRange({1, 0}))}},
        /*support_multi_receiver_shards=*/true);
    ASSERT_EQ(pipes.size(), 1u);
    EXPECT_EQ(pipes[0].receiver_cores(), CoreRangeSet(CoreRange({1, 0})));
}

TEST_F(PrefetcherPipeDramSenderFixture, DirectSenderReservationRejectsInvalidDramCoordinate) {
    auto space = experimental::CreatePrefetcherPipeSpace(
        mesh_device_->mesh_command_queue(0),
        experimental::PrefetcherPipeSpaceConfig{
            .sender_cores = {},
            .num_dram_senders = 1,
            .receiver_domain = CoreRangeSet(CoreRange({0, 0})),
            .ring_size = kEntrySize * kRingDepth,
            .max_receivers_per_pipe = 1,
        });
    const std::vector<CoreCoord> invalid_senders = {{999, 999}};
    EXPECT_ANY_THROW(experimental::set_dram_sender_cores(space, invalid_senders));
}

TEST_F(PrefetcherPipeDramSenderFixture, DroppedPipesRecarveSameSpaceWithoutAllocation) {
    const CoreRangeSet receivers(CoreRange({0, 0}, {1, 0}));
    auto set = make_pipe_set(*mesh_device_, {{0, receivers}}, /*dual_senders_per_bank=*/false);
    ASSERT_EQ(set.pipes.size(), 1u);
    const uint32_t buffer_address = set.pipes[0].buffer_address();
    const uint32_t config_address = set.pipes[0].config_address();
    const DeviceAddr sender_state_address = experimental::sender_state_drisc_l1_base(set.pipes[0]);
    const experimental::PrefetcherPipeIdentity first_identity = set.pipes[0].identity();

    set.pipes.clear();
    auto replacement = experimental::CreatePrefetcherPipesForTensorPrefetcher(
        *set.space, {{0, receivers}}, /*support_multi_receiver_shards=*/true);
    ASSERT_EQ(replacement.size(), 1u);
    EXPECT_EQ(replacement[0].buffer_address(), buffer_address);
    EXPECT_EQ(replacement[0].config_address(), config_address);
    EXPECT_EQ(experimental::sender_state_drisc_l1_base(replacement[0]), sender_state_address);
    EXPECT_NE(replacement[0].identity(), first_identity);
}

TEST_F(PrefetcherPipeDramSenderFixture, RecarveSwitchesBetweenOneAndTwoSendersPerBank) {
    const CoreRangeSet receivers(CoreRange({0, 0}, {1, 0}));
    auto set = make_pipe_set(*mesh_device_, {{0, receivers}}, /*dual_senders_per_bank=*/false);
    ASSERT_EQ(set.pipes.size(), 1u);
    const CoreCoord primary_sender = set.pipes[0].sender_core();
    const DeviceAddr primary_state_address = experimental::sender_state_drisc_l1_base(set.pipes[0]);

    // Growing to both of the bank's senders reserves only the second one.
    set.pipes.clear();
    auto dual = experimental::CreatePrefetcherPipesForTensorPrefetcher(
        *set.space, {{0, receivers}}, /*support_multi_receiver_shards=*/false);
    ASSERT_EQ(dual.size(), 2u);
    EXPECT_EQ(dual[0].sender_core(), primary_sender);
    EXPECT_EQ(experimental::sender_state_drisc_l1_base(dual[0]), primary_state_address);

    // Shrinking back to a subset of the reserved senders reuses the primary's state.
    dual.clear();
    auto single = experimental::CreatePrefetcherPipesForTensorPrefetcher(
        *set.space, {{0, receivers}}, /*support_multi_receiver_shards=*/true);
    ASSERT_EQ(single.size(), 1u);
    EXPECT_EQ(single[0].sender_core(), primary_sender);
    EXPECT_EQ(experimental::sender_state_drisc_l1_base(single[0]), primary_state_address);
}

TEST_F(PrefetcherPipeDramSenderFixture, ReceiverShardsFollowEachSendersBankLocalBase) {
    // Two senders split bank 0's three receivers two and one, so the second sender's receiver is
    // sent the bank's third shard, not its first. Bank 1's one receiver is sent that bank's first.
    const CoreRangeSet bank0_receivers(CoreRange({0, 0}, {2, 0}));
    const CoreRangeSet bank1_receivers(CoreRange({0, 1}));
    PipeSet set =
        make_pipe_set(*mesh_device_, {{0, bank0_receivers}, {1, bank1_receivers}}, /*dual_senders_per_bank=*/true);
    ASSERT_EQ(set.pipes.size(), 3u);

    const auto shards = experimental::GetTensorPrefetcherReceiverShards(set.pipe_refs());
    const std::vector<experimental::TensorPrefetcherReceiverShard> expected = {
        {.receiver = {0, 0}, .bank = 0, .bank_local_shard = 0},
        {.receiver = {1, 0}, .bank = 0, .bank_local_shard = 1},
        {.receiver = {2, 0}, .bank = 0, .bank_local_shard = 2},
        {.receiver = {0, 1}, .bank = 1, .bank_local_shard = 0},
    };
    ASSERT_EQ(shards.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(shards[i].receiver, expected[i].receiver) << "entry " << i;
        EXPECT_EQ(shards[i].bank, expected[i].bank) << "entry " << i;
        EXPECT_EQ(shards[i].bank_local_shard, expected[i].bank_local_shard) << "entry " << i;
    }
}

TEST_F(PrefetcherPipeDramSenderFixture, BindingAcceptsAnyEntrySizeTheRingHolds) {
    // An entry size the ring does not divide is legal: the remainder is a trailing gap holding no
    // entry, which both endpoints credit as padding at the wrap. Only a size the ring cannot hold
    // at all is rejected.
    const CoreRangeSet receiver_cores(CoreRange({0, 0}, {1, 0}));
    PipeSet set = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receiver_cores}}, /*dual_senders_per_bank=*/false);
    const uint32_t ring_size = set.pipes[0].ring_size();

    const auto make_consumer = [&](uint32_t entry_size) {
        const experimental::PrefetcherPipeParamName name{"pipe"};
        KernelSpec receiver{.unique_id = KernelSpecName{"receiver"}, .source = std::filesystem::path{kReceiverKernel}};
        receiver.advanced_options.prefetcher_pipe_bindings = {{{name}, "in"}};
        receiver.compile_time_args = {{"num_entries", 1u}};
        receiver.hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}};
        ProgramSpec spec{
            .name = "entry_size_consumer",
            .kernels = {std::move(receiver)},
            .work_units =
                {{.name = "receiver_wu", .kernels = {KernelSpecName{"receiver"}}, .target_nodes = receiver_cores}},
            .advanced_options = {
                .prefetcher_pipe_parameters = {
                    {.unique_id = name,
                     .receivers = receiver_cores,
                     .ring_size = ring_size,
                     .entry_size = entry_size}}}};
        Program program(*mesh_device_, spec);
        ProgramRunArgs args;
        args.advanced_options.prefetcher_pipe_args.emplace(name, experimental::PrefetcherPipeArgument{set.pipes[0]});
        program.set_program_run_args(args);
    };
    // L1-aligned and well inside the ring, so only a divisibility rule could have rejected it.
    constexpr uint32_t kRingIndivisibleEntrySize = 48;
    ASSERT_NE(ring_size % kRingIndivisibleEntrySize, 0u);
    EXPECT_NO_THROW(make_consumer(kRingIndivisibleEntrySize));
    EXPECT_NO_THROW(make_consumer(kEntrySize / 2));
    EXPECT_NO_THROW(make_consumer(kEntrySize));
    EXPECT_ANY_THROW(make_consumer(ring_size + kEntrySize));
}

// One MeshDevice spanning two chips, which is what makes the per-device fan-out inside one pipe set
// observable. A MeshDispatchFixture would hand back unit meshes (one 1x1 MeshDevice per chip),
// collapsing every per-device loop below to a single iteration.
// Runs under fast dispatch (MeshDeviceFixtureBase's requirement, and what CI defaults to). Nothing
// here needs slow dispatch: with no Tensor prefetcher running, the factory waits for the command
// queue to write every config page before it returns, so the raw L1 reads below are safe.
class PrefetcherPipeDramSenderMultiDeviceFixture : public MeshDeviceFixtureBase {
protected:
    PrefetcherPipeDramSenderMultiDeviceFixture() :
        MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{1, 2}, .arch = tt::ARCH::BLACKHOLE}) {}

    void SetUp() override {
        // Opens the 1x2 mesh, or skips on a non-Blackhole arch / a system mesh smaller than two devices.
        MeshDeviceFixtureBase::SetUp();
        if (mesh_device_ == nullptr) {
            return;
        }
        if (!dram_cores_programmable(*mesh_device_)) {
            GTEST_SKIP() << "DRAM programmable cores not enabled";
        }
    }
};

TEST_F(PrefetcherPipeDramSenderMultiDeviceFixture, ConfigPagesUsePerDeviceDramTopology) {
    constexpr uint32_t kSendersPerBank = 2;

    // Sweep every bank rather than pinning bank 0. Logical bank ids are the compacted (harvested)
    // view index, so a pair of devices that harvest different late channels still agrees on bank 0
    // while diverging on some later bank; testing one bank can therefore miss the very divergence
    // this test exists to catch.
    const uint32_t num_banks = mesh_device_->dram_grid_size().x;
    ASSERT_GT(num_banks, 0u);

    // Bank b's two receivers are the column (b, 0)..(b, 1), so every bank gets a disjoint receiver
    // pair and the row-wise dual-sender split hands (b, 0) to role 0 and (b, 1) to role 1.
    std::vector<std::pair<uint32_t, CoreRangeSet>> bank_to_receivers;
    std::vector<std::vector<CoreCoord>> receivers_per_bank;
    bank_to_receivers.reserve(num_banks);
    receivers_per_bank.reserve(num_banks);
    for (uint32_t bank = 0; bank < num_banks; ++bank) {
        bank_to_receivers.emplace_back(bank, CoreRangeSet(CoreRange({bank, 0}, {bank, kSendersPerBank - 1})));
        receivers_per_bank.push_back(receivers_in_slab_order(bank_to_receivers.back().second));
    }

    PipeSet set = make_pipe_set(*mesh_device_, bank_to_receivers, /*dual_senders_per_bank=*/true);
    ASSERT_EQ(set.pipes.size(), num_banks * kSendersPerBank);

    auto& env = mesh_device_->impl().metal_env();
    const uint64_t dram_l1_noc_offset = env.get_hal().get_l1_noc_offset(HalProgrammableCoreType::DRAM);
    auto& cluster = env.get_cluster();
    const uint32_t page_words = set.pipes.front().config_page_size() / sizeof(uint32_t);

    // Tracks whether this device pair actually places any sender differently. Harvest masks are a
    // property of the silicon, so a homogeneous pair exercises the per-device path without
    // distinguishing it from a mesh-wide reference translation; say so rather than let a green run
    // read as proof.
    bool any_sender_placement_differs = false;
    auto* reference_device = mesh_device_->impl().get_devices().front();

    for (auto* device : mesh_device_->impl().get_devices()) {
        for (uint32_t bank = 0; bank < num_banks; ++bank) {
            const std::vector<CoreCoord> device_senders = mesh_device_->impl().dram_sender_logical_cores(device, bank);
            ASSERT_EQ(device_senders.size(), kSendersPerBank);

            for (uint32_t sender_role = 0; sender_role < kSendersPerBank; ++sender_role) {
                SCOPED_TRACE(fmt::format("device {}, bank {}, sender role {}", device->id(), bank, sender_role));
                const size_t pipe_idx = (bank * kSendersPerBank) + sender_role;
                const experimental::PrefetcherPipe& pipe = set.pipes[pipe_idx];

                // Logical sender coords name an endpoint role, so they are the same on every device;
                // only the physical subchannel they resolve to tracks that device's DRAM harvest
                // mask. The set's one mapping is only valid for the whole mesh because of this.
                EXPECT_EQ(device_senders[sender_role], set.mapping[pipe_idx].first);

                const CoreCoord expected_sender_virtual =
                    device->virtual_core_from_logical_core(device_senders[sender_role], CoreType::DRAM);
                any_sender_placement_differs |=
                    (expected_sender_virtual !=
                     reference_device->virtual_core_from_logical_core(device_senders[sender_role], CoreType::DRAM));

                // The receiver's config page names its sender in its NOC XY table: where it aims its
                // ack atomics. With dual senders and two receivers, role s owns receiver s. Reads the
                // physical Device, not the mesh, because each device is checked separately.
                const CoreCoord receiver_logical = receivers_per_bank[bank][sender_role];
                std::vector<uint32_t> receiver_page;
                tt::tt_metal::detail::ReadFromDeviceL1(
                    device,
                    receiver_logical,
                    pipe.config_address(),
                    page_words * sizeof(uint32_t),
                    receiver_page,
                    CoreType::WORKER);
                ASSERT_EQ(receiver_page.size(), page_words);
                const uint32_t receiver_xy_word =
                    receiver_page[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET] / static_cast<uint32_t>(sizeof(uint32_t));
                EXPECT_EQ(receiver_page[receiver_xy_word], expected_sender_virtual.x);
                EXPECT_EQ(receiver_page[receiver_xy_word + 1], expected_sender_virtual.y);

                // The sender's config page in this device's DRISC L1 names its receivers' physical
                // coords, which the sender writes data and credits to.
                std::vector<uint32_t> sender_page(page_words, 0);
                cluster.read_core(
                    sender_page.data(),
                    page_words * sizeof(uint32_t),
                    tt_cxy_pair(device->id(), expected_sender_virtual),
                    dram_l1_noc_offset + experimental::sender_state_drisc_l1_base(pipe));
                EXPECT_EQ(sender_page[REMOTE_DFB_CFG_IS_SENDER], 1u);
                EXPECT_EQ(sender_page[REMOTE_DFB_CFG_NUM_RECEIVERS], 1u);
                const CoreCoord expected_receiver_phys = device->worker_core_from_logical_core(receiver_logical);
                const uint32_t sender_xy_word =
                    sender_page[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET] / static_cast<uint32_t>(sizeof(uint32_t));
                EXPECT_EQ(sender_page[sender_xy_word], expected_receiver_phys.x);
                EXPECT_EQ(sender_page[sender_xy_word + 1], expected_receiver_phys.y);
            }
        }
    }

    if (!any_sender_placement_differs) {
        log_warning(
            tt::LogTest,
            "This device pair harvests DRAM identically, so no bank resolves to a different physical sender "
            "across the mesh. The per-device assertions above still hold, but this run cannot distinguish "
            "per-device translation from a mesh-wide reference translation.");
    }
}

}  // namespace tt::tt_metal
