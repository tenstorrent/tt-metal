// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM-sender PrefetcherPipes: a programmable DRAM core (Blackhole DRISC) produces into a durable
// remote dataflow buffer that ordinary worker cores consume through the device PrefetcherPipe
// class.
//
// These tests exercise the plumbing the Tensor prefetcher's PrefetcherPipe delivery path is built
// on, without involving the prefetcher itself:
//   * the host stamping a real PrefetcherPipe sender config page into DRISC L1,
//   * credits crossing L1 address spaces in both directions (sender credit -> worker L1,
//     receiver ack -> DRISC L1),
//   * the sender keeping each receiver's write cursor in that receiver's SENT credit slot in the
//     config page, so the cursor survives across programs,
//   * per-sender DRISC L1 placement: a pipe reserves its config page on its own sender core, so a
//     whole set of pipes costs the small DRISC zone one offset.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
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

namespace tt::tt_metal {

class PrefetcherPipeDramSenderFixture : public DramSenderFixture {};

namespace {

constexpr const char* kSenderKernel = "tests/tt_metal/tt_metal/test_kernels/misc/prefetcher_pipe_dram_smoke_sender.cpp";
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

// Distinct bytes per (receiver, entry, word) so a mis-addressed write shows up as the wrong
// receiver's or wrong slot's data rather than as a hang.
uint32_t pattern_word(uint32_t receiver, uint32_t entry, uint32_t word) {
    return 0xD0FB0000u | (receiver << 12) | (entry << 8) | (word & 0xFFu);
}

// Where the host parks the sender's payload pattern in DRISC L1: above the arena's fixed zone, in
// the region the arena reports as free for a co-resident DRISC kernel.
DeviceAddr drisc_pattern_base(distributed::MeshDevice& mesh_device) {
    return mesh_device.impl().drisc_l1_arena().kernel_working_region_base();
}

uint64_t drisc_noc_addr(distributed::MeshDevice& mesh_device, DeviceAddr local_addr) {
    return mesh_device.impl().metal_env().get_hal().get_l1_noc_offset(HalProgrammableCoreType::DRAM) + local_addr;
}

tt_cxy_pair drisc_cxy(distributed::MeshDevice& mesh_device, const CoreCoord& sender_logical) {
    auto* device = mesh_device.impl().get_devices().at(0);
    return tt_cxy_pair(device->id(), device->virtual_core_from_logical_core(sender_logical, CoreType::DRAM));
}

void write_drisc_l1(
    distributed::MeshDevice& mesh_device,
    const CoreCoord& sender_logical,
    DeviceAddr local_addr,
    const std::vector<uint32_t>& words) {
    mesh_device.impl().metal_env().get_cluster().write_core(
        words.data(),
        words.size() * sizeof(uint32_t),
        drisc_cxy(mesh_device, sender_logical),
        drisc_noc_addr(mesh_device, local_addr));
}

std::vector<uint32_t> read_drisc_l1(
    distributed::MeshDevice& mesh_device, const CoreCoord& sender_logical, DeviceAddr local_addr, uint32_t num_words) {
    std::vector<uint32_t> out(num_words, 0);
    mesh_device.impl().metal_env().get_cluster().read_core(
        out.data(),
        num_words * sizeof(uint32_t),
        drisc_cxy(mesh_device, sender_logical),
        drisc_noc_addr(mesh_device, local_addr));
    return out;
}

// Preload the payload the sender pushes: receiver r's entry i at
// pattern_base + (r * num_entries + i) * entry_size, matching the smoke kernel's addressing.
// `entry_label` distinguishes successive programs' batches in the pattern bytes.
void preload_pattern(
    distributed::MeshDevice& mesh_device,
    const CoreCoord& sender_logical,
    uint32_t num_entries,
    uint32_t num_receivers,
    uint32_t entry_label,
    uint32_t entry_size = kEntrySize) {
    const uint32_t words_per_entry = entry_size / sizeof(uint32_t);
    std::vector<uint32_t> pattern(static_cast<size_t>(num_receivers) * num_entries * words_per_entry, 0);
    for (uint32_t r = 0; r < num_receivers; ++r) {
        for (uint32_t i = 0; i < num_entries; ++i) {
            for (uint32_t w = 0; w < words_per_entry; ++w) {
                pattern[(r * num_entries + i) * words_per_entry + w] = pattern_word(r, entry_label + i, w);
            }
        }
    }
    write_drisc_l1(mesh_device, sender_logical, drisc_pattern_base(mesh_device), pattern);
}

// One push/pop cycle. The DRISC senders first fill at most one ring, then the worker receiver
// Program drains it. Receivers get their generated pipe slots through ProgramSpec/ProgramRunArgs;
// DRAM cores remain a legacy-program detail because Metal 2.0 WorkUnits target worker nodes.
//
// num_entries must fit the ring so a sender can publish its whole batch even if its receivers
// start late.
void run_push_and_pop(
    distributed::MeshDevice& mesh_device, PipeSet& set, uint32_t num_entries, uint32_t entry_size = kEntrySize) {
    std::vector<experimental::PrefetcherPipeParamName> pipe_names;
    std::vector<experimental::PrefetcherPipeParameter> pipe_parameters;
    ProgramRunArgs run_args;
    for (size_t s = 0; s < set.pipes.size(); ++s) {
        experimental::PrefetcherPipeParamName name{fmt::format("pipe_{}", s)};
        pipe_names.push_back(name);
        pipe_parameters.push_back(experimental::PrefetcherPipeParameter{
            .unique_id = name,
            .receivers = set.pipes[s].receiver_cores(),
            .ring_size = set.pipes[s].ring_size(),
            .entry_size = entry_size});
        run_args.advanced_options.prefetcher_pipe_args.emplace(
            name, experimental::PrefetcherPipeArgument{set.pipes[s]});
    }
    KernelSpec receiver{.unique_id = KernelSpecName{"receiver"}, .source = std::filesystem::path{kReceiverKernel}};
    receiver.advanced_options.prefetcher_pipe_bindings = {{.pipe_parameter_names = pipe_names, .accessor_name = "in"}};
    receiver.compile_time_args = {{"num_entries", num_entries}};
    receiver.hw_config = DataMovementHardwareConfig{
        .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}};
    ProgramSpec spec{
        .name = "dram_sender_pipe_receiver",
        .kernels = {std::move(receiver)},
        .work_units =
            {{.name = "receiver_wu",
              .kernels = {KernelSpecName{"receiver"}},
              .target_nodes = experimental::GetPrefetcherPipeReceiverCores(set.pipe_refs())}},
        .advanced_options = {.prefetcher_pipe_parameters = std::move(pipe_parameters)}};
    Program receiver_program(mesh_device, spec);
    receiver_program.set_program_run_args(run_args);

    const uint32_t pattern_base = static_cast<uint32_t>(drisc_pattern_base(mesh_device));
    Program sender_program = CreateProgram(mesh_device);
    for (size_t s = 0; s < set.pipes.size(); ++s) {
        experimental::PrefetcherPipe& pipe = set.pipes[s];
        const auto config_page_addr = static_cast<uint32_t>(experimental::sender_state_drisc_l1_base(pipe));
        CreateKernel(
            sender_program,
            kSenderKernel,
            set.mapping[s].first,
            DramConfig{.noc = NOC::NOC_0, .compile_args = {config_page_addr, num_entries, pattern_base, entry_size}});
    }

    // The sender consumes receiver credits after the first entry, while the receiver waits for
    // sender data. Queue both programs before waiting so those two sides can make progress
    // concurrently under slow dispatch.
    experimental::DispatchContext::get().enable_asynchronous_slow_dispatch(&mesh_device);
    {
        distributed::MeshWorkload sender_workload;
        sender_workload.add_program(distributed::MeshCoordinateRange({0, 0}, {0, 0}), std::move(sender_program));
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), sender_workload, /*blocking=*/false);

        distributed::MeshWorkload receiver_workload;
        receiver_workload.add_program(distributed::MeshCoordinateRange({0, 0}, {0, 0}), std::move(receiver_program));
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), receiver_workload, /*blocking=*/false);
        distributed::Finish(mesh_device.mesh_command_queue(0));
    }
    experimental::DispatchContext::get().disable_asynchronous_slow_dispatch(&mesh_device);
}

// Read one entry-sized slot out of a receiver's ring.
std::vector<uint32_t> read_ring_slot(
    distributed::MeshDevice& mesh_device,
    experimental::PrefetcherPipe& pipe,
    const CoreCoord& receiver_logical,
    uint32_t slot,
    uint32_t entry_size) {
    std::vector<uint32_t> out;
    detail::ReadFromDeviceL1(
        mesh_device.impl().get_devices().at(0),
        receiver_logical,
        pipe.buffer_address() + slot * entry_size,
        entry_size,
        out,
        CoreType::WORKER);
    return out;
}

void expect_ring_slot(
    distributed::MeshDevice& mesh_device,
    experimental::PrefetcherPipe& pipe,
    const CoreCoord& receiver_logical,
    uint32_t slot,
    uint32_t receiver_label,
    uint32_t entry_label,
    uint32_t entry_size = kEntrySize) {
    const auto got = read_ring_slot(mesh_device, pipe, receiver_logical, slot, entry_size);
    ASSERT_EQ(got.size(), entry_size / sizeof(uint32_t));
    for (uint32_t w = 0; w < got.size(); ++w) {
        const uint32_t expected = pattern_word(receiver_label, entry_label, w);
        ASSERT_EQ(got[w], expected) << "receiver " << receiver_logical.str() << " ring slot " << slot << " word " << w
                                    << ": expected 0x" << std::hex << expected << ", got 0x" << got[w] << std::dec;
    }
}

// Every receiver acked everything its sender published, read back from that sender's DRISC-L1
// credit blocks. The page header words name both block bases, and within a block a receiver's slot
// is one L1_ALIGNMENT -- a DRAM-sender pipe reserves one credit lane per receiver.
void expect_credits_drained(distributed::MeshDevice& mesh_device, PipeSet& set, uint32_t expected_units_per_receiver) {
    const uint32_t l1_alignment = mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    const uint32_t stride_words = l1_alignment / sizeof(uint32_t);

    for (size_t s = 0; s < set.pipes.size(); ++s) {
        const auto& [sender_logical, receivers] = set.mapping[s];
        const uint32_t num_receivers = receivers.num_cores();
        const DeviceAddr page_base = experimental::sender_state_drisc_l1_base(set.pipes[s]);
        const auto header = read_drisc_l1(mesh_device, sender_logical, page_base, PREFETCHER_PIPE_CONFIG_HEADER_WORDS);
        const auto read_block = [&](uint32_t base_word) {
            return read_drisc_l1(
                mesh_device, sender_logical, page_base + header[base_word], num_receivers * stride_words);
        };
        const auto sent_block = read_block(PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET);
        const auto acked_block = read_block(PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET);
        for (uint32_t r = 0; r < num_receivers; ++r) {
            const uint32_t sent = sent_block[r * stride_words];
            const uint32_t acked = acked_block[r * stride_words];
            EXPECT_EQ(sent, expected_units_per_receiver)
                << "sender " << sender_logical.str() << " receiver " << r << " published " << sent << " credit units";
            EXPECT_EQ(sent, acked) << "sender " << sender_logical.str() << " receiver " << r
                                   << " left credits outstanding (sent=" << sent << ", acked=" << acked << ")";
        }
    }
}

// Credit is counted in L1_ALIGNMENT-byte units, so a run's expected credit is the bytes it moved --
// payload plus any pad the sender published to snap onto a new entry grid.
uint32_t credit_units(distributed::MeshDevice& mesh_device, uint32_t bytes) {
    const uint32_t l1_alignment = mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    return bytes / l1_alignment;
}

// Receivers in bank-local slab order, which is the order the sender's NOC XY table uses and hence
// the order pattern_word's receiver label follows.
std::vector<CoreCoord> receivers_in_slab_order(const CoreRangeSet& receivers) {
    return corerange_to_cores(receivers, /*max_cores=*/std::nullopt, /*row_wise=*/true);
}

}  // namespace

// One DRISC sender fills a whole ring on every core in `receiver_cores` and each receiver checks it
// landed its own entries. Parameterized on the receiver set: a receiver's credit slot is its index in
// a row-wise flatten of that set, so a set spanning both rows and columns is what catches a sender NOC
// XY table ordered differently than the receivers' config pages.
static void run_one_sender_smoke(distributed::MeshDevice& mesh_device, const CoreRangeSet& receiver_cores) {
    // dual_senders_per_bank=false forces a single sender for the bank, so every receiver hangs off
    // one DRISC core and the set collapses to one pipe.
    PipeSet set = make_pipe_set(mesh_device, {{/*bank_id=*/0, receiver_cores}}, /*dual_senders_per_bank=*/false);
    ASSERT_EQ(set.pipes.size(), 1u);
    ASSERT_EQ(set.pipes[0].sender_core().x, 0u) << "a pipe's DRAM-logical sender x is the bank it is fed from";
    ASSERT_EQ(set.pipes[0].sender_core_type(), experimental::SenderCoreType::Dram);

    const CoreCoord sender_logical = set.mapping.at(0).first;
    preload_pattern(mesh_device, sender_logical, kRingDepth, receiver_cores.num_cores(), /*entry_label=*/0);
    run_push_and_pop(mesh_device, set, kRingDepth);

    const auto receivers = receivers_in_slab_order(receiver_cores);
    for (uint32_t r = 0; r < receivers.size(); ++r) {
        for (uint32_t i = 0; i < kRingDepth; ++i) {
            expect_ring_slot(
                mesh_device, set.pipes[0], receivers[r], /*slot=*/i, /*receiver_label=*/r, /*entry_label=*/i);
        }
    }
    expect_credits_drained(mesh_device, set, credit_units(mesh_device, kRingDepth * kEntrySize));
}

TEST_F(PrefetcherPipeDramSenderFixture, SmokeOneSenderFourReceivers) {
    run_one_sender_smoke(*mesh_device_, CoreRangeSet(CoreRange({0, 0}, {3, 0})));
}

TEST_F(PrefetcherPipeDramSenderFixture, SmokeReceiverGridSpansRowsAndColumns) {
    // A 2x2 receiver grid, where row-wise and column-wise flattening disagree: (1,0) and (0,1) trade
    // places. A sender whose NOC XY table is ordered one way while the receivers' credit slots are
    // assigned the other way credits the wrong receiver -- each side then waits on a counter nobody
    // advances, so this hangs rather than returning bad data.
    run_one_sender_smoke(*mesh_device_, CoreRangeSet(CoreRange({0, 0}, {1, 1})));
}

TEST_F(PrefetcherPipeDramSenderFixture, TwoPipeSetsOnOneSenderKeepDisjointConfigPages) {
    // Two pipe sets driven by the same DRISC sender (bank 0, one sender each), with disjoint
    // receivers. Each reserves its own config page on that core, so their credit counters and write
    // cursors never overlap: both stay live across both runs, each run drives one of them, and each
    // set's receivers get exactly that set's data while its counters drain to what it sent.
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

    // Distinct entry labels per run, so set A's ring showing set B's bytes (or the reverse) is visible.
    preload_pattern(*mesh_device_, sender_logical, kRingDepth, /*num_receivers=*/1, /*entry_label=*/0);
    run_push_and_pop(*mesh_device_, set_a, kRingDepth);
    preload_pattern(*mesh_device_, sender_logical, kRingDepth, /*num_receivers=*/1, /*entry_label=*/kRingDepth);
    run_push_and_pop(*mesh_device_, set_b, kRingDepth);

    for (uint32_t i = 0; i < kRingDepth; ++i) {
        expect_ring_slot(*mesh_device_, set_a.pipes[0], CoreCoord{0, 0}, i, /*receiver_label=*/0, /*entry_label=*/i);
        expect_ring_slot(
            *mesh_device_, set_b.pipes[0], CoreCoord{1, 0}, i, /*receiver_label=*/0, /*entry_label=*/kRingDepth + i);
    }
    expect_credits_drained(*mesh_device_, set_a, credit_units(*mesh_device_, kRingDepth * kEntrySize));
    expect_credits_drained(*mesh_device_, set_b, credit_units(*mesh_device_, kRingDepth * kEntrySize));
}

TEST_F(PrefetcherPipeDramSenderFixture, CursorPersistsAcrossPrograms) {
    // The sender's write cursors live in its config page, beside the credit counters, and no
    // Attach resets either. A second program must therefore resume mid-ring rather than restart at
    // slot 0.
    constexpr uint32_t kNumReceivers = 2;
    constexpr uint32_t kBatch = 2;
    const CoreRangeSet receiver_cores(CoreRange({0, 0}, {kNumReceivers - 1, 0}));

    PipeSet set = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receiver_cores}}, /*dual_senders_per_bank=*/false);
    const CoreCoord sender_logical = set.mapping.at(0).first;

    preload_pattern(*mesh_device_, sender_logical, kBatch, kNumReceivers, /*entry_label=*/0);
    run_push_and_pop(*mesh_device_, set, kBatch);

    // Second batch carries different bytes so landing on slots 0-1 again would be visible.
    preload_pattern(*mesh_device_, sender_logical, kBatch, kNumReceivers, /*entry_label=*/kBatch);
    run_push_and_pop(*mesh_device_, set, kBatch);

    const auto receivers = receivers_in_slab_order(receiver_cores);
    for (uint32_t r = 0; r < receivers.size(); ++r) {
        for (uint32_t i = 0; i < 2 * kBatch; ++i) {
            expect_ring_slot(
                *mesh_device_, set.pipes[0], receivers[r], /*slot=*/i, /*receiver_label=*/r, /*entry_label=*/i);
        }
    }
    expect_credits_drained(*mesh_device_, set, credit_units(*mesh_device_, 2 * kBatch * kEntrySize));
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

    // Each sender addresses its own receivers as local indices 0..n-1, so the pattern is preloaded
    // per sender with labels restarting at 0.
    for (const auto& [sender_logical, receivers] : set.mapping) {
        preload_pattern(*mesh_device_, sender_logical, kRingDepth, receivers.num_cores(), /*entry_label=*/0);
    }
    run_push_and_pop(*mesh_device_, set, kRingDepth);

    for (size_t s = 0; s < set.mapping.size(); ++s) {
        const auto local_receivers = receivers_in_slab_order(set.mapping[s].second);
        for (uint32_t r = 0; r < local_receivers.size(); ++r) {
            for (uint32_t i = 0; i < kRingDepth; ++i) {
                expect_ring_slot(
                    *mesh_device_,
                    set.pipes[s],
                    local_receivers[r],
                    /*slot=*/i,
                    /*receiver_label=*/r,
                    /*entry_label=*/i);
            }
        }
    }
    expect_credits_drained(*mesh_device_, set, credit_units(*mesh_device_, kRingDepth * kEntrySize));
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

TEST_F(PrefetcherPipeDramSenderFixture, EntrySizeNotDividingRingWrapsOnTheGap) {
    // An entry size the ring does not divide leaves a trailing gap that holds no entry. The sender
    // lands back on slot 0 only if it credits that gap along with the entry reaching the usable
    // limit: the cursor advances by the units credited, so an uncredited gap would leave the next
    // lap starting inside the gap instead of at the ring base.
    constexpr uint32_t kNumReceivers = 2;
    const CoreRangeSet receiver_cores(CoreRange({0, 0}, {kNumReceivers - 1, 0}));
    PipeSet set = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receiver_cores}}, /*dual_senders_per_bank=*/false);
    const CoreCoord sender_logical = set.mapping.at(0).first;
    const uint32_t ring_size = set.pipes[0].ring_size();

    const uint32_t l1_alignment = mesh_device_->impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    // Two thirds of the creation entry size, rounded down to L1 alignment: divides neither it nor
    // the ring, so every lap ends on a gap.
    const uint32_t entry_size = ((kEntrySize * 2) / 3) / l1_alignment * l1_alignment;
    ASSERT_GT(entry_size, 0u);
    ASSERT_NE(ring_size % entry_size, 0u) << "this test is only meaningful with a trailing gap";
    const uint32_t entries_per_lap = ring_size / entry_size;

    // One full lap, then a second carrying different bytes: the second must overwrite slot 0
    // onward, which it does only if the first lap's wrap landed the cursor back on the ring base.
    preload_pattern(*mesh_device_, sender_logical, entries_per_lap, kNumReceivers, /*entry_label=*/0, entry_size);
    run_push_and_pop(*mesh_device_, set, entries_per_lap, entry_size);
    preload_pattern(
        *mesh_device_, sender_logical, entries_per_lap, kNumReceivers, /*entry_label=*/entries_per_lap, entry_size);
    run_push_and_pop(*mesh_device_, set, entries_per_lap, entry_size);

    const auto receivers = receivers_in_slab_order(receiver_cores);
    for (uint32_t r = 0; r < receivers.size(); ++r) {
        for (uint32_t i = 0; i < entries_per_lap; ++i) {
            expect_ring_slot(
                *mesh_device_,
                set.pipes[0],
                receivers[r],
                /*slot=*/i,
                /*receiver_label=*/r,
                /*entry_label=*/entries_per_lap + i,
                entry_size);
        }
    }
    // Two laps credit exactly two rings' worth: the payload plus one gap per lap. This is the
    // assertion that fails if the gap term is dropped.
    expect_credits_drained(*mesh_device_, set, credit_units(*mesh_device_, 2 * ring_size));
}

TEST_F(PrefetcherPipeDramSenderFixture, EntryLargerThanNocBurstIsSplitIntoPackets) {
    // A block larger than one NoC packet has to go out as several packets; a single oversized
    // packet command would not deliver it intact. One receiver and a two-entry ring keep the
    // sender's DRISC-side pattern (receivers * entries * entry_size) inside its working region.
    constexpr uint32_t kNumReceivers = 1;
    constexpr uint32_t kNumEntries = 2;
    constexpr uint32_t kLargeEntrySize = 20 * 1024;
    const uint32_t max_packet_bytes = mesh_device_->impl().metal_env().get_hal().get_noc_max_burst_size_bytes();
    ASSERT_GT(kLargeEntrySize, max_packet_bytes) << "this test needs an entry that spans several NoC packets";
    ASSERT_LE(
        kNumReceivers * kNumEntries * kLargeEntrySize,
        mesh_device_->impl().drisc_l1_arena().kernel_working_region_size());

    const CoreRangeSet receiver_cores(CoreRange({0, 0}));
    PipeSet set = make_pipe_set(
        *mesh_device_,
        {{/*bank_id=*/0, receiver_cores}},
        /*dual_senders_per_bank=*/false,
        kLargeEntrySize,
        kNumEntries);
    const CoreCoord sender_logical = set.mapping.at(0).first;

    preload_pattern(*mesh_device_, sender_logical, kNumEntries, kNumReceivers, /*entry_label=*/0, kLargeEntrySize);
    run_push_and_pop(*mesh_device_, set, kNumEntries, kLargeEntrySize);

    for (uint32_t i = 0; i < kNumEntries; ++i) {
        expect_ring_slot(
            *mesh_device_,
            set.pipes[0],
            receiver_cores.ranges().front().start_coord,
            /*slot=*/i,
            /*receiver_label=*/0,
            /*entry_label=*/i,
            kLargeEntrySize);
    }
    expect_credits_drained(*mesh_device_, set, credit_units(*mesh_device_, kNumEntries * kLargeEntrySize));
}

TEST_F(PrefetcherPipeDramSenderFixture, BlockSizeChangeAcrossPrograms) {
    // Two consumers of one pipe set that read different block sizes. The ring size is fixed at
    // creation and both sizes divide it, so the DRAM sender snaps each cursor onto the new grid and
    // publishes the skipped bytes as pad credits, which the receivers' own resize consumes. Each
    // endpoint snaps its own pointer, so the two snaps have to agree by arithmetic.
    constexpr uint32_t kNumReceivers = 2;
    constexpr uint32_t kFirstEntrySize = kEntrySize;
    constexpr uint32_t kSecondEntrySize = 2 * kEntrySize;
    // Leaves the cursor at 3/4 of the ring, which is not on the second size's grid: the snap has to
    // wrap it to zero and credit the quarter ring it skips.
    constexpr uint32_t kFirstBatch = 3;
    constexpr uint32_t kSecondBatch = 2;
    constexpr uint32_t kRingBytes = kEntrySize * kRingDepth;
    static_assert(kRingBytes % kFirstEntrySize == 0);
    static_assert(kRingBytes % kSecondEntrySize == 0);
    static_assert(kFirstBatch * kFirstEntrySize < kRingBytes);
    constexpr uint32_t kPadBytes = kRingBytes - kFirstBatch * kFirstEntrySize;
    const CoreRangeSet receiver_cores(CoreRange({0, 0}, {kNumReceivers - 1, 0}));

    PipeSet set = make_pipe_set(*mesh_device_, {{/*bank_id=*/0, receiver_cores}}, /*dual_senders_per_bank=*/false);
    const CoreCoord sender_logical = set.mapping.at(0).first;

    preload_pattern(*mesh_device_, sender_logical, kFirstBatch, kNumReceivers, /*entry_label=*/0, kFirstEntrySize);
    run_push_and_pop(*mesh_device_, set, kFirstBatch, kFirstEntrySize);

    preload_pattern(
        *mesh_device_, sender_logical, kSecondBatch, kNumReceivers, /*entry_label=*/kFirstBatch, kSecondEntrySize);
    run_push_and_pop(*mesh_device_, set, kSecondBatch, kSecondEntrySize);

    const auto receivers = receivers_in_slab_order(receiver_cores);
    for (uint32_t r = 0; r < receivers.size(); ++r) {
        // The second batch starts over at ring offset 0: the snap wrapped the cursor rather than
        // leaving a partial entry at the end of the ring.
        for (uint32_t i = 0; i < kSecondBatch; ++i) {
            expect_ring_slot(
                *mesh_device_,
                set.pipes[0],
                receivers[r],
                /*slot=*/i,
                /*receiver_label=*/r,
                /*entry_label=*/kFirstBatch + i,
                kSecondEntrySize);
        }
    }
    // Pad bytes are credited like payload, so sent == acked only if both endpoints snapped by the
    // same amount.
    expect_credits_drained(
        *mesh_device_,
        set,
        credit_units(*mesh_device_, kFirstBatch * kFirstEntrySize + kPadBytes + kSecondBatch * kSecondEntrySize));
}

TEST_F(PrefetcherPipeDramSenderFixture, DriscKernelReadsDramAndWorkerL1OverNoc) {
    // The Tensor prefetcher reads a device-written expert mask before it streams, which makes it a
    // DRISC kernel that issues NoC reads rather than only DMAs and NoC writes. Both of a bank's
    // sender roles read a DRAM page in their own bank, one in another bank, and one page of worker
    // L1, all through virtual NoC coordinates resolved on the host the way the prefetcher resolves
    // its mask page.
    constexpr uint32_t kPageBytes = 256;
    constexpr uint32_t kOwnBank = 0;
    constexpr uint32_t kOtherBank = 1;
    const CoreCoord kWorker{0, 0};
    IDevice* device = mesh_device_->get_devices().at(0);
    const auto& allocator = device->allocator();
    const uint32_t num_banks = allocator->get_num_banks(BufferType::DRAM);
    ASSERT_GT(num_banks, kOtherBank);

    // One page per bank: interleaved page p lives in bank p.
    auto dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_banks * kPageBytes},
        distributed::DeviceLocalBufferConfig{.page_size = kPageBytes, .buffer_type = BufferType::DRAM},
        mesh_device_);
    std::vector<uint32_t> dram_words(num_banks * kPageBytes / sizeof(uint32_t));
    for (uint32_t w = 0; w < dram_words.size(); ++w) {
        dram_words[w] = 0xD7A40000u | w;
    }
    distributed::EnqueueWriteMeshBuffer(
        mesh_device_->mesh_command_queue(0), dram_buffer, dram_words, /*blocking=*/true);

    std::vector<uint32_t> worker_words(kPageBytes / sizeof(uint32_t));
    for (uint32_t w = 0; w < worker_words.size(); ++w) {
        worker_words[w] = 0x10C40000u | w;
    }
    const auto worker_addr = static_cast<uint32_t>(allocator->get_base_allocator_addr(HalMemType::L1));
    detail::WriteToDeviceL1(device, kWorker, worker_addr, worker_words, CoreType::WORKER);

    Buffer* dram_device_buffer = dram_buffer->get_device_buffer(distributed::MeshCoordinate(0, 0));
    const auto dram_source = [&](uint32_t bank) {
        const CoreCoord xy = mesh_device_->impl()
                                 .metal_env()
                                 .get_cluster()
                                 .get_soc_desc(device->id())
                                 .get_preferred_worker_core_for_dram_view(
                                     static_cast<int>(allocator->impl().get_dram_channel_from_bank_id(bank)),
                                     static_cast<uint8_t>(NOC::NOC_0));
        return std::vector<uint32_t>{
            static_cast<uint32_t>(xy.x),
            static_cast<uint32_t>(xy.y),
            static_cast<uint32_t>(dram_device_buffer->page_address(bank, /*page_index=*/bank))};
    };
    const CoreCoord worker_xy = device->worker_core_from_logical_core(kWorker);
    std::vector<uint32_t> rt_args = {3};
    for (const auto& source :
         {dram_source(kOwnBank),
          dram_source(kOtherBank),
          std::vector<uint32_t>{static_cast<uint32_t>(worker_xy.x), static_cast<uint32_t>(worker_xy.y), worker_addr}}) {
        rt_args.insert(rt_args.end(), source.begin(), source.end());
    }

    // A NoC read lands at the same offset within a DRAM-alignment word as its source.
    const uint32_t dram_alignment = allocator->get_alignment(BufferType::DRAM);
    const auto dst_l1_base = static_cast<uint32_t>(align(drisc_pattern_base(*mesh_device_), dram_alignment));
    const std::vector<CoreCoord> senders = mesh_device_->impl().dram_sender_logical_cores(device, kOwnBank);
    Program program = CreateProgram(*mesh_device_);
    for (const CoreCoord& sender : senders) {
        const KernelHandle kernel = CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/drisc_noc_read.cpp",
            sender,
            DramConfig{.noc = NOC::NOC_0, .compile_args = {dst_l1_base, kPageBytes}});
        SetRuntimeArgs(program, kernel, sender, rt_args);
    }
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange({0, 0}, {0, 0}), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device_->mesh_command_queue(0), workload, /*blocking=*/true);

    const uint32_t words_per_page = kPageBytes / sizeof(uint32_t);
    const auto dram_page = [&](uint32_t bank) {
        return std::vector<uint32_t>(
            dram_words.begin() + bank * words_per_page, dram_words.begin() + (bank + 1) * words_per_page);
    };
    const std::vector<std::vector<uint32_t>> expected = {dram_page(kOwnBank), dram_page(kOtherBank), worker_words};
    for (const CoreCoord& sender : senders) {
        const auto got = read_drisc_l1(*mesh_device_, sender, dst_l1_base, expected.size() * words_per_page);
        for (uint32_t i = 0; i < expected.size(); ++i) {
            const std::vector<uint32_t> got_page(
                got.begin() + i * words_per_page, got.begin() + (i + 1) * words_per_page);
            EXPECT_EQ(got_page, expected[i]) << "sender " << sender.str() << " source " << i;
        }
    }
}

TEST_F(PrefetcherPipeDramSenderFixture, TensorPrefetcherGateKeepsBlackholeResultAndRejectsQuasarConfig) {
    const bool streaming_profiler_enabled =
        mesh_device_->impl().metal_env().get_rtoptions().get_streaming_profiler_enabled();
    EXPECT_EQ(experimental::IsTensorPrefetcherSupported(*mesh_device_), !streaming_profiler_enabled);
    if (streaming_profiler_enabled) {
        GTEST_SKIP();
    }
    EXPECT_THAT(
        [this] {
            experimental::StartTensorPrefetcher(
                *mesh_device_,
                experimental::TensorPrefetcherConfig{.quasar = experimental::QuasarTensorPrefetcherConfig{}});
        },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("Quasar tensor prefetcher configuration cannot be used on architecture")));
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
                // physical IDevice, not the mesh, because each device is checked separately.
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
