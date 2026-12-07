// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <map>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "circular_buffer_test_utils.hpp"
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include "quasar_skip.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include <stdexcept>
#include <string>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/xy_pair.hpp>

// Access to internal API: ProgramImpl::get_cb_base_addr, circular_buffers_unique_coreranges, etc.
#include "impl/program/program_impl.hpp"
// program_dispatch::program_base_addr_on_core
#include "impl/program/dispatch.hpp"
#include "impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include "impl/context/metal_context.hpp"
// ::dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM
#include "tt_metal/hw/inc/internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"
// Access to CircularBufferImpl::size(), local_buffer_indices(), etc.
#include "impl/buffers/circular_buffer.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

using std::vector;
using namespace tt::tt_metal;

namespace basic_tests::circular_buffer {
// Everything of this file is in a namespace of its own: basic_tests::circular_buffer is shared with
// test_CircularBuffer_creation.cpp and circular_buffer_test_utils.hpp in the same unity build.
namespace allocation_tests {

// Why the CircularBuffer tests below are skipped on Quasar rather than ported to Metal 2.0.
//
// Their subject is the Gen 1 circular buffer host API: CreateCircularBuffer with a CircularBufferConfig at a buffer
// index the caller chooses, the CBHandle update calls (UpdateCircularBufferTotalSize, UpdateCircularBufferPageSize,
// UpdateDynamicCircularBufferAddress), and the per-index local CB config words that dispatch writes to L1. A Metal
// 2.0 ProgramSpec has no circular buffers (program_spec.hpp declares dataflow_buffers only): it has DataflowBuffers,
// whose ids the framework assigns, whose config has a different layout, and which are resized / re-pointed through
// ProgramRunArgs (dfb_run_overrides, a borrowed-memory DFB's tensor argument) instead of a handle. A Gen 1 program
// with circular buffers also needs Gen 1 kernels to be enqueued (initialize_program), which Quasar rejects. The
// DataflowBuffer behaviour that corresponds to each group has its own Metal 2.0 tests, named in the reasons.
// The tests whose subject had no DataflowBuffer test are ported to DataflowBuffers below:
// TensixTestCircularBuffersSequentiallyPlaced, TensixTestCircularBufferSequentialAcrossAllCores and
// TensixTestCircularBuffersAndL1BuffersCollision.
constexpr const char* kGloballyAllocatedCbIsGen1Only =
    "this test checks that a globally allocated circular buffer (a CircularBufferConfig given an L1 buffer) has the "
    "buffer's address at both of its caller-chosen CB indices, which exists only in the Gen 1 API. The Metal 2.0 "
    "counterpart is a borrowed-memory DataflowBuffer and a DataflowBuffer that aliases it, whose addresses are "
    "tested in api/dataflow_buffer/test_alias_dataflow_buffer.cpp (AliasDFBBorrowedMemoryAddressEquality) and "
    "test_borrowed_memory_dataflow_buffer.cpp (BorrowedMemoryDMDM1Sx1S).";
constexpr const char* kCbResizeIsGen1Only =
    "this test checks UpdateCircularBufferTotalSize / UpdateCircularBufferPageSize on a CBHandle, which exist only "
    "in the Gen 1 API: a Metal 2.0 DataflowBuffer is resized with ProgramRunArgs::dfb_run_overrides, tested in "
    "api/dataflow_buffer/test_dataflow_buffer_overrides.cpp (DataflowBufferSizeOverrideReenqueue), "
    "test_dataflow_buffer_configs.cpp (DFBReentryOverridePreservesTcAndRecomputesTxn) and "
    "test_alias_dataflow_buffer.cpp (AliasDFBAgreedGroupResize, which checks that the DataflowBuffer after a "
    "resized one moves).";
constexpr const char* kCbTotalSizeBelowPageSizeIsGen1Only =
    "this test checks that a circular buffer whose total size was set below its page size "
    "(UpdateCircularBufferTotalSize on a CBHandle) is rejected, which exists only in the Gen 1 API and cannot be "
    "expressed for a Metal 2.0 DataflowBuffer: its size is entry_size * num_entries, so it is never smaller than "
    "one entry.";
constexpr const char* kCbAddressUpdateIsGen1Only =
    "this test checks UpdateDynamicCircularBufferAddress on a CBHandle, which exists only in the Gen 1 API: a Metal "
    "2.0 DataflowBuffer is re-pointed by giving its borrowed-memory tensor parameter another tensor argument, "
    "tested in api/dataflow_buffer/test_borrowed_memory_dataflow_buffer.cpp (BorrowedMemoryDMDM1Sx1S_UpdateAddress, "
    "BorrowedMemoryDMDM1Sx1S_UpdateAddressAndSize) and "
    "api/metal2_host_api/unit_tests/program_run_args/borrowed_dfb_attach.cpp.";

void validate_cb_address(
    distributed::MeshWorkload& workload,
    std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreRangeSet& cr_set,
    const std::map<CoreCoord, std::map<uint8_t, uint32_t>>& core_to_address_per_buffer_index) {
    auto& cq = mesh_device->mesh_command_queue();
    distributed::EnqueueMeshWorkload(cq, workload, false);
    uint32_t max_dfbs = MetalContext::instance().hal().get_num_dataflow_buffers();

    vector<uint32_t> cb_config_vector;
    uint32_t cb_config_buffer_size = max_dfbs * UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * sizeof(uint32_t);

    for (const CoreRange& core_range : cr_set.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                CoreCoord core_coord(x, y);
                auto address = workload.get_cb_base_addr(mesh_device, core_coord, tt::CoreType::WORKER);
                slow_dispatch::ReadFromL1(*mesh_device, core_coord, address, cb_config_buffer_size, cb_config_vector);

                std::map<uint8_t, uint32_t> address_per_buffer_index = core_to_address_per_buffer_index.at(core_coord);

                for (const auto& [buffer_index, expected_address] : address_per_buffer_index) {
                    auto base_index = UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * buffer_index;
                    EXPECT_EQ(expected_address, cb_config_vector.at(base_index));
                }
            }
        }
    }
}

// One of the two data-movement kernels (a producer and a consumer) the placement tests put on a set of nodes. The
// kernels are blank: the tests only make the program, which allocates its dataflow buffers, and never run it.
KernelSpec make_blank_dfb_endpoint_kernel(
    tt::ARCH arch, const std::string& name, bool is_producer, const std::vector<DFBSpecName>& dfbs) {
    DataMovementHardwareConfig hw_config;
    if (arch == tt::ARCH::QUASAR) {
        // With DFB implicit sync (the Quasar default) every DFB endpoint takes a NOC transaction id from a pool of
        // 24, fewer than the endpoints of the DFBs a node can have, so the kernels opt out of it.
        hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = is_producer ? DataMovementProcessor::RISCV_1 : DataMovementProcessor::RISCV_0,
                    .noc = is_producer ? NOC::RISCV_1_default : NOC::RISCV_0_default,
                },
        };
    }
    KernelSpec kernel_spec{
        .unique_id = KernelSpecName{name},
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        .num_threads = 1,
        .hw_config = hw_config,
    };
    for (size_t i = 0; i < dfbs.size(); i++) {
        const std::string accessor_name = "d" + std::to_string(i);
        kernel_spec.dfb_bindings.push_back(
            is_producer ? ProducerOf(dfbs[i], accessor_name)
                        : ConsumerOf(dfbs[i], accessor_name));
    }
    return kernel_spec;
}

// A DataflowBuffer of one page, as the circular buffers of these tests were.
DataflowBufferSpec make_one_page_dfb(const DFBSpecName& name) {
    CBConfig cb_config;
    return DataflowBufferSpec{
        .unique_id = name,
        .entry_size = cb_config.page_size,
        .num_entries = cb_config.num_pages,
        .data_format_metadata = cb_config.data_format,
    };
}

// The L1 address the program allocated for a dataflow buffer (the same on every node the DFB is on).
uint32_t dfb_address(const Program& program, const DFBSpecName& name) {
    return program.impl().get_dataflow_buffer(program.impl().get_dfb_handle(name.get()))->uniform_alloc_addr();
}

// Runs the program (its kernels are blank) and checks that dispatch wrote the address of each of the given
// dataflow buffers to the DFB config of each of the given nodes in L1, as validate_cb_address checks for circular
// buffers. Wormhole and Blackhole only: there the DFB config of a node is a table of four words per device slot,
// [address, total size, number of entries, entry size] (the layout slow dispatch writes at the dfb_offset of the
// program config; see DFBConfigSerializationPreservesGappedDeviceSlots in
// api/dataflow_buffer/test_dataflow_buffer_configs.cpp). The Quasar DFB config has a different layout, so on Quasar
// the tests check the addresses the host allocated only.
void validate_dfb_address_on_device(
    std::shared_ptr<distributed::MeshDevice>& mesh_device,
    Program program,
    const ProgramSpec& spec,
    const std::map<CoreCoord, std::vector<DFBSpecName>>& node_to_dfb_names) {
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        return;
    }
    constexpr uint32_t words_per_slot = 4;

    ProgramRunArgs run_args;
    for (const auto& kernel_spec : spec.kernels) {
        run_args.kernel_run_args.push_back(
            ProgramRunArgs::KernelRunArgs{.kernel = kernel_spec.unique_id});
    }
    program.set_program_run_args(run_args);

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, true);

    const uint32_t tensix_index =
        MetalContext::instance().hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    const uint32_t dfb_config_addr = program_dispatch::program_base_addr_on_core(
                                         program_.impl(), mesh_device.get(), HalProgrammableCoreType::TENSIX) +
                                     program_.impl().get_program_config(tensix_index).dfb_offset;

    for (const auto& [core, dfb_names] : node_to_dfb_names) {
        for (const auto& dfb_name : dfb_names) {
            const auto dfb = program_.impl().get_dataflow_buffer(program_.impl().get_dfb_handle(dfb_name.get()));
            std::vector<uint32_t> address_word;
            slow_dispatch::ReadFromL1(
                *mesh_device,
                core,
                dfb_config_addr + dfb->device_slot * words_per_slot * sizeof(uint32_t),
                sizeof(uint32_t),
                address_word);
            ASSERT_EQ(address_word.size(), 1u);
            EXPECT_EQ(address_word.at(0), dfb->uniform_alloc_addr())
                << "Address of DFB " << dfb_name.get() << " (device slot " << dfb->device_slot
                << ") in the DFB config of node " << core.str();
        }
    }
}

// The dataflow buffers of a node (the Metal 2.0 successor of circular buffers) are placed one after the other,
// in the order the ProgramSpec declares them, from the base of the L1 allocator region.
TEST_F(MeshDeviceFixture, TensixTestCircularBuffersSequentiallyPlaced) {
    for (auto& device : this->devices_) {
        CBConfig cb_config;
        const NodeCoord node{0, 0};

        // As many DFBs as a node can have between a producer and a consumer data-movement kernel. On Wormhole and
        // Blackhole that is the number of DFBs of a node. On Quasar each such DFB takes one of the 16 tile counters
        // of a Tensix engine that data-movement processors can see, and one more is rejected ("Out of DM-visible
        // tile counters").
        constexpr uint32_t quasar_num_dm_to_dm_dfbs = ::dfb::NUM_TENSIX_TILE_COUNTERS_FOR_DM;
        const uint32_t num_dfbs = device->arch() == tt::ARCH::QUASAR ? quasar_num_dm_to_dm_dfbs : max_dfbs_;
        std::vector<DFBSpecName> dfb_names;
        std::vector<DataflowBufferSpec> dfb_specs;
        for (uint32_t dfb_id = 0; dfb_id < num_dfbs; dfb_id++) {
            dfb_names.emplace_back("dfb_" + std::to_string(dfb_id));
            dfb_specs.push_back(make_one_page_dfb(dfb_names.back()));
        }
        const auto producer =
            make_blank_dfb_endpoint_kernel(device->arch(), "producer", /*is_producer=*/true, dfb_names);
        const auto consumer =
            make_blank_dfb_endpoint_kernel(device->arch(), "consumer", /*is_producer=*/false, dfb_names);
        ProgramSpec spec{
            .name = "dfbs_sequentially_placed",
            .kernels = {producer, consumer},
            .dataflow_buffers = dfb_specs,
            .work_units = {WorkUnitSpec{
                .name = "main", .kernels = {producer.unique_id, consumer.unique_id}, .target_nodes = node}},
        };
        Program program = Program(*device, spec);

        const uint32_t alignment = device->allocator()->get_alignment(BufferType::DRAM);
        uint32_t expected_dfb_addr = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        for (uint32_t dfb_id = 0; dfb_id < num_dfbs; dfb_id++) {
            expected_dfb_addr = tt::align(expected_dfb_addr, alignment);
            EXPECT_EQ(dfb_address(program, dfb_names[dfb_id]), expected_dfb_addr) << "DFB " << dfb_id;
            expected_dfb_addr += cb_config.page_size * cb_config.num_pages;
        }

        validate_dfb_address_on_device(device, std::move(program), spec, {{CoreCoord(0, 0), dfb_names}});
    }
}

// Nodes with different numbers of dataflow buffers each place their own from the base of the L1 allocator region,
// and a dataflow buffer that is on all of them is placed, at the same address on every node, after the buffers
// of the node that has the most.
TEST_F(MeshDeviceFixture, TensixTestCircularBufferSequentialAcrossAllCores) {
    for (auto& device : this->devices_) {
        CBConfig cb_config;
        const CoreCoord grid = device->compute_with_storage_grid_size();

        // The nodes and how many DFBs of its own each has. With three nodes in a line these are the cores and counts
        // the test has always used (the middle node has only the DFB all of them share). A smaller grid (e.g. the
        // 2x1 compute grid of the Quasar 2x3_DISPATCH device) has the two nodes that have DFBs of their own.
        std::vector<std::pair<CoreCoord, uint32_t>> node_to_num_dfbs;
        if (grid.y >= 3) {
            node_to_num_dfbs = {{CoreCoord(0, 0), 3}, {CoreCoord(0, 1), 0}, {CoreCoord(0, 2), 5}};
        } else if (grid.x >= 3) {
            node_to_num_dfbs = {{CoreCoord(0, 0), 3}, {CoreCoord(1, 0), 0}, {CoreCoord(2, 0), 5}};
        } else if (grid.x >= 2) {
            node_to_num_dfbs = {{CoreCoord(0, 0), 3}, {CoreCoord(1, 0), 5}};
        } else if (grid.y >= 2) {
            node_to_num_dfbs = {{CoreCoord(0, 0), 3}, {CoreCoord(0, 1), 5}};
        } else {
            GTEST_SKIP() << "Needs at least 2 compute cores (nodes with different numbers of dataflow buffers); this "
                            "device has a "
                         << grid.x << "x" << grid.y << " compute grid.";
        }

        // Each node has its own producer and consumer kernel, which bind the node's own DFBs and the shared DFB.
        const DFBSpecName SHARED_DFB{"shared_dfb"};
        ProgramSpec spec{.name = "dfbs_sequential_across_all_nodes"};
        std::map<CoreCoord, std::vector<DFBSpecName>> node_to_dfb_names;
        uint32_t max_num_dfbs = 0;
        for (const auto& [core, num_dfbs] : node_to_num_dfbs) {
            const std::string node_name = std::to_string(core.x) + "_" + std::to_string(core.y);
            max_num_dfbs = std::max(max_num_dfbs, num_dfbs);
            auto& dfb_names = node_to_dfb_names[core];
            for (uint32_t dfb_id = 0; dfb_id < num_dfbs; dfb_id++) {
                dfb_names.emplace_back("dfb_" + node_name + "_" + std::to_string(dfb_id));
                spec.dataflow_buffers.push_back(make_one_page_dfb(dfb_names.back()));
            }
            auto bound_dfbs = dfb_names;
            bound_dfbs.push_back(SHARED_DFB);
            const auto producer = make_blank_dfb_endpoint_kernel(
                device->arch(), "producer_" + node_name, /*is_producer=*/true, bound_dfbs);
            const auto consumer = make_blank_dfb_endpoint_kernel(
                device->arch(), "consumer_" + node_name, /*is_producer=*/false, bound_dfbs);
            spec.kernels.push_back(producer);
            spec.kernels.push_back(consumer);
            spec.work_units.push_back(WorkUnitSpec{
                .name = "work_unit_" + node_name,
                .kernels = {producer.unique_id, consumer.unique_id},
                .target_nodes = NodeCoord{core.x, core.y},
            });
        }
        // Declared last, as the multi-core circular buffer of this test was created last.
        spec.dataflow_buffers.push_back(make_one_page_dfb(SHARED_DFB));

        Program program = Program(*device, spec);

        const uint32_t alignment = device->allocator()->get_alignment(BufferType::DRAM);
        const uint32_t l1_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        const uint32_t dfb_size = cb_config.page_size * cb_config.num_pages;
        ASSERT_EQ(dfb_size % alignment, 0u) << "Test setup error: the expected addresses assume aligned DFB sizes";
        ASSERT_EQ(l1_base % alignment, 0u) << "Test setup error: the expected addresses assume an aligned L1 base";

        for (const auto& [core, dfb_names] : node_to_dfb_names) {
            for (uint32_t dfb_id = 0; dfb_id < dfb_names.size(); dfb_id++) {
                EXPECT_EQ(dfb_address(program, dfb_names[dfb_id]), l1_base + dfb_id * dfb_size)
                    << "DFB " << dfb_id << " of node " << core.str();
            }
        }
        EXPECT_EQ(dfb_address(program, SHARED_DFB), l1_base + max_num_dfbs * dfb_size);

        // The shared DFB is at that address on every node.
        const auto shared_dfb = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle(SHARED_DFB.get()));
        for (const auto& [core, num_dfbs] : node_to_num_dfbs) {
            bool on_node = false;
            for (const auto& dfb : program.impl().dataflow_buffers_on_core(core)) {
                on_node = on_node || dfb == shared_dfb;
            }
            EXPECT_TRUE(on_node) << "The shared DFB is not on node " << core.str();
        }

        // On the device, every node has the addresses of its own DFBs and of the shared DFB.
        auto node_to_dfb_names_on_device = node_to_dfb_names;
        for (auto& [core, dfb_names] : node_to_dfb_names_on_device) {
            dfb_names.push_back(SHARED_DFB);
        }
        validate_dfb_address_on_device(device, std::move(program), spec, node_to_dfb_names_on_device);
    }
}

TEST_F(MeshDeviceFixture, TensixTestValidCircularBufferAddress) {
    SKIP_ON_QUASAR(kGloballyAllocatedCbIsGen1Only);
    for (auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;

        auto buffer_size = cb_config.page_size;
        auto l1_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = buffer_size},
            {.page_size = buffer_size, .buffer_type = tt::tt_metal::BufferType::L1},
            device.get());

        CoreRange cr({0, 0}, {0, 2});
        CoreRangeSet cr_set({cr});
        std::vector<uint8_t> buffer_indices = {16, 24};

        uint32_t expected_cb_addr = l1_buffer->address();
        CircularBufferConfig config1 =
            CircularBufferConfig(
                cb_config.page_size,
                {{buffer_indices[0], cb_config.data_format}, {buffer_indices[1], cb_config.data_format}},
                *l1_buffer->get_reference_buffer())
                .set_page_size(buffer_indices[0], cb_config.page_size)
                .set_page_size(buffer_indices[1], cb_config.page_size);
        CreateCircularBuffer(program_, cr_set, config1);

        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_addresses_per_core;
        for (const CoreRange& core_range : cr_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord core_coord(x, y);
                    for (uint8_t buffer_index : buffer_indices) {
                        golden_addresses_per_core[core_coord][buffer_index] = expected_cb_addr;
                    }
                }
            }
        }

        initialize_program(program_, cr_set);
        validate_cb_address(workload, device, cr_set, golden_addresses_per_core);
    }
}

// The L1 region of a program's dataflow buffers (the Metal 2.0 successor of circular buffers) must not overlap an
// allocated L1 buffer: making such a program throws.
TEST_F(MeshDeviceFixture, TensixTestCircularBuffersAndL1BuffersCollision) {
    for (auto& mesh_device : this->devices_) {
        uint32_t page_size = tt::tile_size(tt::DataFormat::Float16_b);

        auto core = mesh_device->allocator()->get_logical_core_from_bank_id(0);
        const NodeCoord node{core.x, core.y};

        // A reader -> DFB -> writer program on `core`, whose DFB needs four tiles of L1. It is never run.
        const DFBSpecName DFB{"dfb"};
        const KernelSpecName READER{"reader"};
        const KernelSpecName WRITER{"writer"};
        auto dm_config = [](DataMovementProcessor processor, NOC noc) {
            return DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = processor,
                        .noc = noc,
                    },
            };
        };
        ProgramSpec spec{
            .name = "dfb_l1_buffer_collision",
            .kernels =
                {KernelSpec{
                     .unique_id = READER,
                     .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_n_2_0.cpp",
                     .num_threads = 1,
                     .dfb_bindings = {ProducerOf(DFB, "out")},
                     .runtime_arg_schema =
                         {.runtime_arg_names =
                              {"src_addr", "src_dram_bank_id", "num_tiles", "ublock_size_tiles", "reader_only"}},
                     .hw_config = dm_config(DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
                 },
                 KernelSpec{
                     .unique_id = WRITER,
                     .source =
                         "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
                     .num_threads = 1,
                     .dfb_bindings = {ConsumerOf(DFB, "in")},
                     .runtime_arg_schema =
                         {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
                     .hw_config = dm_config(DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
                 }},
            .dataflow_buffers = {DataflowBufferSpec{
                .unique_id = DFB,
                .entry_size = page_size,
                .num_entries = 4,
                .data_format_metadata = tt::DataFormat::Float16_b,
            }},
            .work_units = {WorkUnitSpec{
                .name = "main", .kernels = {READER, WRITER}, .target_nodes = node}},
        };
        // Control: with L1 free, the program is accepted.
        EXPECT_NO_THROW(Program(*mesh_device, spec));

        DeviceAddr l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
        DeviceAddr l1_max_size = mesh_device->l1_size_per_core();
        DeviceAddr l1_bank_size = l1_max_size - l1_unreserved_base;

        // Allocate a MeshBuffer that consumes most of L1 bank 0 (top-down), leaving room for
        // only one tile worth of DFBs.
        uint32_t alignment = mesh_device->allocator()->get_alignment(BufferType::L1);
        DeviceAddr buffer_size = (l1_bank_size - page_size) / alignment * alignment;
        distributed::ReplicatedBufferConfig replicated_config = {
            .size = buffer_size,
        };
        distributed::DeviceLocalBufferConfig local_config = {
            .page_size = buffer_size,
            .buffer_type = tt::tt_metal::BufferType::L1,
        };
        auto l1_mesh_buffer = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());

        // The four-tile DFB pushes the DFB region past the MeshBuffer's lowest occupied address, triggering the
        // collision. The Program constructor allocates and validates the L1 regions of the program it makes.
        EXPECT_THAT(
            [&] { Program(*mesh_device, spec); },
            ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("clash with L1 buffers")));
    }
}

TEST_F(MeshDeviceFixture, TensixTestValidUpdateCircularBufferSize) {
    SKIP_ON_QUASAR(kCbResizeIsGen1Only);
    for (auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;
        CoreCoord core0(0, 0);
        CoreRange cr(core0, core0);
        CoreRangeSet cr_set({cr});

        initialize_program(program_, cr_set);

        const uint32_t core0_num_cbs = 2;
        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_addresses_per_core;
        std::vector<CBHandle> cb_ids;
        uint32_t l1_unreserved_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        auto expected_cb_addr = l1_unreserved_base;
        for (uint32_t buffer_idx = 0; buffer_idx < core0_num_cbs; buffer_idx++) {
            CircularBufferConfig config1 =
                CircularBufferConfig(cb_config.page_size, {{buffer_idx, cb_config.data_format}})
                    .set_page_size(buffer_idx, cb_config.page_size);
            auto cb = CreateCircularBuffer(program_, core0, config1);
            golden_addresses_per_core[core0][buffer_idx] = expected_cb_addr;
            cb_ids.push_back(cb);
            expected_cb_addr += cb_config.page_size;
        }

        validate_cb_address(workload, device, cr_set, golden_addresses_per_core);

        // Update size of the first CB
        UpdateCircularBufferTotalSize(program_, cb_ids[0], cb_config.page_size * 2);
        golden_addresses_per_core[core0][0] = l1_unreserved_base;
        golden_addresses_per_core[core0][1] = (l1_unreserved_base + (cb_config.page_size * 2));

        validate_cb_address(workload, device, cr_set, golden_addresses_per_core);
    }
}

TEST_F(MeshDeviceFixture, TensixTestInvalidUpdateCircularBufferSize) {
    SKIP_ON_QUASAR(kCbTotalSizeBelowPageSizeIsGen1Only);
    for (auto& device : this->devices_) {
        auto& cq = device->mesh_command_queue();
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;
        CoreCoord core0(0, 0);
        CoreRange cr(core0, core0);
        CoreRangeSet cr_set({cr});

        initialize_program(program_, cr_set);

        const uint32_t core0_num_cbs = 2;
        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_addresses_per_core;
        std::vector<CBHandle> cb_ids;
        auto expected_cb_addr = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        for (uint32_t buffer_idx = 0; buffer_idx < core0_num_cbs; buffer_idx++) {
            CircularBufferConfig config1 =
                CircularBufferConfig(cb_config.page_size, {{buffer_idx, cb_config.data_format}})
                    .set_page_size(buffer_idx, cb_config.page_size);
            auto cb = CreateCircularBuffer(program_, core0, config1);
            golden_addresses_per_core[core0][buffer_idx] = expected_cb_addr;
            cb_ids.push_back(cb);
            expected_cb_addr += cb_config.page_size;
        }

        validate_cb_address(workload, device, cr_set, golden_addresses_per_core);

        // Update size of the first CB
        UpdateCircularBufferTotalSize(program_, cb_ids[0], cb_config.page_size / 2);
        EXPECT_ANY_THROW(distributed::EnqueueMeshWorkload(cq, workload, false));
    }
}

TEST_F(MeshDeviceFixture, TensixTestUpdateCircularBufferAddress) {
    SKIP_ON_QUASAR(kCbAddressUpdateIsGen1Only);
    for (auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;
        CoreCoord core0(0, 0);
        CoreRange cr(core0, core0);
        CoreRangeSet cr_set({cr});

        auto buffer_size = cb_config.page_size;
        auto l1_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = buffer_size},
            {.page_size = buffer_size, .buffer_type = tt::tt_metal::BufferType::L1},
            device.get());

        initialize_program(program_, cr_set);

        const uint32_t core0_num_cbs = 2;
        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_addresses_per_core;
        std::vector<CBHandle> cb_ids;
        auto expected_cb_addr = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        for (uint32_t buffer_idx = 0; buffer_idx < core0_num_cbs; buffer_idx++) {
            CircularBufferConfig config1 =
                CircularBufferConfig(cb_config.page_size, {{buffer_idx, cb_config.data_format}})
                    .set_page_size(buffer_idx, cb_config.page_size);
            auto cb = CreateCircularBuffer(program_, core0, config1);
            golden_addresses_per_core[core0][buffer_idx] = expected_cb_addr;
            cb_ids.push_back(cb);
            expected_cb_addr += cb_config.page_size;
        }

        validate_cb_address(workload, device, cr_set, golden_addresses_per_core);
        // Update address of the first CB
        UpdateDynamicCircularBufferAddress(program_, cb_ids[0], *l1_buffer->get_reference_buffer());
        golden_addresses_per_core[core0][0] = l1_buffer->address();
        validate_cb_address(workload, device, cr_set, golden_addresses_per_core);
    }
}

TEST_F(MeshDeviceFixture, TensixTestCircularBufferBoundLater) {
    SKIP_ON_QUASAR(kCbAddressUpdateIsGen1Only);
    for (auto& device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        workload.add_program(device_range, CreateProgram(*device));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;
        CoreCoord core0(0, 0);
        CoreRangeSet cr_set({CoreRange(core0, core0)});
        initialize_program(program_, cr_set);

        CBDescriptor descriptor{
            .total_size = cb_config.page_size,
            .core_ranges = cr_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = 0, .data_format = cb_config.data_format, .page_size = cb_config.page_size}}},
            .experimental_options = {.globally_allocated_bound_later = true},
        };
        EXPECT_NE(
            CircularBufferConfig(descriptor),
            CircularBufferConfig(cb_config.page_size, {{0, cb_config.data_format}})
                .set_page_size(0, cb_config.page_size));
        auto cb = CreateCircularBuffer(program_, core0, CircularBufferConfig(descriptor));

        auto l1_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = cb_config.page_size},
            {.page_size = cb_config.page_size, .buffer_type = tt::tt_metal::BufferType::L1},
            device.get());
        UpdateDynamicCircularBufferAddress(program_, cb, *l1_buffer->get_reference_buffer());
        validate_cb_address(workload, device, cr_set, {{core0, {{0, l1_buffer->address()}}}});
    }
}

TEST_F(MeshDeviceFixture, TensixTestUpdateCircularBufferAddressFromMeshTensor) {
    SKIP_ON_QUASAR(kCbAddressUpdateIsGen1Only);
    for (auto& mesh_device : this->devices_) {
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*mesh_device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;
        CoreCoord core0(0, 0);
        CoreRange cr(core0, core0);
        CoreRangeSet cr_set({cr});

        auto tensor_layout = TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
        auto spec = TensorSpec(Shape{32, 32}, tensor_layout);
        auto tensor = MeshTensor::allocate_on_device(*mesh_device, spec);
        Buffer* tensor_buffer = tensor.mesh_buffer().get_reference_buffer();
        ASSERT_NE(tensor_buffer, nullptr);

        initialize_program(program_, cr_set);

        const uint32_t core0_num_cbs = 2;
        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_addresses_per_core;
        std::vector<CBHandle> cb_ids;
        auto expected_cb_addr = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
        for (uint32_t buffer_idx = 0; buffer_idx < core0_num_cbs; buffer_idx++) {
            CircularBufferConfig config1 =
                CircularBufferConfig(cb_config.page_size, {{buffer_idx, cb_config.data_format}})
                    .set_page_size(buffer_idx, cb_config.page_size);
            auto cb = CreateCircularBuffer(program_, core0, config1);
            golden_addresses_per_core[core0][buffer_idx] = expected_cb_addr;
            cb_ids.push_back(cb);
            expected_cb_addr += cb_config.page_size;
        }

        validate_cb_address(workload, mesh_device, cr_set, golden_addresses_per_core);
        UpdateDynamicCircularBufferAddress(program_, cb_ids[0], tensor);
        golden_addresses_per_core[core0][0] = tensor_buffer->address();
        validate_cb_address(workload, mesh_device, cr_set, golden_addresses_per_core);
    }
}

// Verifies that the MeshTensor overloads of CircularBufferConfig::set_globally_allocated_address[_and_total_size]
// produce a CircularBufferConfig with identical state to the underlying Buffer overload. CircularBufferConfig's
// operator== compares total_size, globally_allocated_address, data_formats, page_sizes, tiles, and
// shadow_global_buffer.
TEST_F(MeshDeviceFixture, TensixTestSetGloballyAllocatedAddressFromMeshTensorMatchesBuffer) {
    for (auto& mesh_device : this->devices_) {
        CBConfig cb_config;

        // Single-tile BFLOAT16 tensor → exactly one L1 page of cb_config.page_size (2048 B) bytes in one bank,
        // matching the CB's total_size and satisfying the dynamic-CB bank-size validation.
        auto tensor_layout = TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
        auto spec = TensorSpec(Shape{32, 32}, tensor_layout);
        auto tensor = MeshTensor::allocate_on_device(*mesh_device, spec);

        Buffer* underlying_buffer = tensor.mesh_buffer().get_reference_buffer();
        ASSERT_NE(underlying_buffer, nullptr);

        CircularBufferConfig config_via_buffer = CircularBufferConfig(cb_config.page_size, {{0, cb_config.data_format}})
                                                     .set_page_size(0, cb_config.page_size)
                                                     .set_globally_allocated_address(*underlying_buffer);
        CircularBufferConfig config_via_tensor = CircularBufferConfig(cb_config.page_size, {{0, cb_config.data_format}})
                                                     .set_page_size(0, cb_config.page_size)
                                                     .set_globally_allocated_address(tensor);

        EXPECT_EQ(config_via_buffer, config_via_tensor);
    }
}

TEST_F(MeshDeviceFixture, TensixTestSetGloballyAllocatedAddressAndTotalSizeFromMeshTensorMatchesBuffer) {
    for (auto& mesh_device : this->devices_) {
        CBConfig cb_config;

        auto tensor_layout = TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
        auto spec = TensorSpec(Shape{32, 32}, tensor_layout);
        auto tensor = MeshTensor::allocate_on_device(*mesh_device, spec);

        Buffer* underlying_buffer = tensor.mesh_buffer().get_reference_buffer();
        ASSERT_NE(underlying_buffer, nullptr);

        const uint32_t new_total_size = cb_config.page_size / 2;

        CircularBufferConfig config_via_buffer =
            CircularBufferConfig(cb_config.page_size, {{0, cb_config.data_format}})
                .set_page_size(0, cb_config.page_size)
                .set_globally_allocated_address_and_total_size(*underlying_buffer, new_total_size);
        CircularBufferConfig config_via_tensor =
            CircularBufferConfig(cb_config.page_size, {{0, cb_config.data_format}})
                .set_page_size(0, cb_config.page_size)
                .set_globally_allocated_address_and_total_size(tensor, new_total_size);

        EXPECT_EQ(config_via_buffer, config_via_tensor);
        EXPECT_EQ(config_via_buffer.total_size(), new_total_size);
        EXPECT_EQ(config_via_tensor.total_size(), new_total_size);
        EXPECT_EQ(config_via_buffer.globally_allocated_address(), underlying_buffer->address());
        EXPECT_EQ(config_via_tensor.globally_allocated_address(), underlying_buffer->address());
    }
}

TEST_F(MeshDeviceFixture, TensixTestUpdateCircularBufferPageSize) {
    SKIP_ON_QUASAR(kCbResizeIsGen1Only);
    for (auto& device : this->devices_) {
        auto& cq = device->mesh_command_queue();
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CBConfig cb_config;
        CoreCoord core0(0, 0);
        CoreRange cr(core0, core0);
        CoreRangeSet cr_set({cr});

        initialize_program(program_, cr_set);

        const uint32_t core0_num_cbs = 2;
        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_addresses_per_core;
        std::map<CoreCoord, std::map<uint8_t, uint32_t>> golden_num_pages_per_core;
        std::vector<CBHandle> cb_ids;
        auto expected_cb_addr = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        for (uint32_t buffer_idx = 0; buffer_idx < core0_num_cbs; buffer_idx++) {
            CircularBufferConfig config1 =
                CircularBufferConfig(cb_config.page_size, {{buffer_idx, cb_config.data_format}})
                    .set_page_size(buffer_idx, cb_config.page_size);
            auto cb = CreateCircularBuffer(program_, core0, config1);
            golden_addresses_per_core[core0][buffer_idx] = expected_cb_addr;
            golden_num_pages_per_core[core0][buffer_idx] = 1;
            cb_ids.push_back(cb);
            expected_cb_addr += cb_config.page_size;
        }

        distributed::EnqueueMeshWorkload(cq, workload, false);

        vector<uint32_t> cb_config_vector;
        uint32_t cb_config_buffer_size = max_dfbs_ * UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * sizeof(uint32_t);

        for (const CoreRange& core_range : cr_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord core_coord(x, y);
                    auto address = workload.get_cb_base_addr(device, core_coord, tt::CoreType::WORKER);
                    slow_dispatch::ReadFromL1(*device, core_coord, address, cb_config_buffer_size, cb_config_vector);

                    std::map<uint8_t, uint32_t> address_per_buffer_index = golden_addresses_per_core.at(core_coord);
                    const std::map<uint8_t, uint32_t>& num_pages_per_buffer_index =
                        golden_num_pages_per_core.at(core_coord);

                    for (const auto& [buffer_index, expected_address] : address_per_buffer_index) {
                        auto base_index = UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * buffer_index;
                        EXPECT_EQ(expected_address,
                                  cb_config_vector.at(base_index));  // address validation
                        EXPECT_EQ(
                            num_pages_per_buffer_index.at(buffer_index),
                            cb_config_vector.at(base_index + 2));  // num pages validation
                    }
                }
            }
        }

        UpdateCircularBufferPageSize(program_, cb_ids[1], 1, cb_config.page_size / 2);
        golden_num_pages_per_core[core0][1] = 2;

        distributed::EnqueueMeshWorkload(cq, workload, false);

        // addresses should not be changed
        for (const CoreRange& core_range : cr_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord core_coord(x, y);
                    auto address = workload.get_cb_base_addr(device, core_coord, tt::CoreType::WORKER);
                    slow_dispatch::ReadFromL1(*device, core_coord, address, cb_config_buffer_size, cb_config_vector);

                    std::map<uint8_t, uint32_t> address_per_buffer_index = golden_addresses_per_core.at(core_coord);
                    const std::map<uint8_t, uint32_t>& num_pages_per_buffer_index =
                        golden_num_pages_per_core.at(core_coord);

                    for (const auto& [buffer_index, expected_address] : address_per_buffer_index) {
                        auto base_index = UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * buffer_index;
                        EXPECT_EQ(expected_address,
                                  cb_config_vector.at(base_index));  // address validation
                        EXPECT_EQ(
                            num_pages_per_buffer_index.at(buffer_index),
                            cb_config_vector.at(base_index + 2));  // num pages validation
                    }
                }
            }
        }
    }
}

TEST_F(MeshDeviceFixture, TensixTestDataCopyWithUpdatedCircularBufferConfig) {
    SKIP_ON_QUASAR(kCbAddressUpdateIsGen1Only);
    for (auto& device : this->devices_) {
        auto& cq = device->mesh_command_queue();
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);
        CoreCoord core(0, 0);

        uint32_t single_tile_size = 2 * 1024;
        uint32_t num_tiles = 2;
        uint32_t buffer_size = single_tile_size * num_tiles;

        auto src_dram_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = buffer_size},
            {.page_size = buffer_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
            device.get());
        auto dst_dram_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = buffer_size},
            {.page_size = buffer_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
            device.get());
        auto global_cb_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = buffer_size},
            {.page_size = buffer_size, .buffer_type = tt::tt_metal::BufferType::L1},
            device.get());

        uint32_t cb_index = 0;
        CircularBufferConfig cb_src0_config = CircularBufferConfig(buffer_size, {{cb_index, tt::DataFormat::Float16_b}})
                                                  .set_page_size(cb_index, single_tile_size);
        auto cb_src0 = CreateCircularBuffer(program_, core, cb_src0_config);

        auto reader_kernel = CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary.cpp",
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1,
                .noc = NOC::RISCV_1_default,
                .compile_args = {cb_index, /*use_dfbs=*/false}});

        auto writer_kernel = CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary.cpp",
            core,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_0,
                .noc = NOC::RISCV_0_default,
                .compile_args = {cb_index, /*use_dfbs=*/false}});

        // DRAM buffers use page_size = buffer_size (whole buffer), so compute
        // the per-tile stride directly. single_tile_size is the real per-tile
        // stride here since tiles are packed contiguously inside the buffer.
        SetRuntimeArgs(
            program_,
            reader_kernel,
            core,
            {
                (uint32_t)src_dram_buffer->address(),
                0,
                (uint32_t)num_tiles,
                single_tile_size,
            });
        SetRuntimeArgs(
            program_,
            writer_kernel,
            core,
            {
                (uint32_t)dst_dram_buffer->address(),
                0,
                (uint32_t)num_tiles,
                single_tile_size,
            });

        std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
            buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());
        distributed::EnqueueWriteMeshBuffer(cq, src_dram_buffer, src_vec, true);

        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        std::vector<uint32_t> result_vec;
        distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_dram_buffer, true);
        EXPECT_EQ(src_vec, result_vec);

        std::vector<uint32_t> input_cb_data;
        slow_dispatch::ReadFromL1(
            *device, core, device->allocator()->get_base_allocator_addr(HalMemType::L1), buffer_size, input_cb_data);
        EXPECT_EQ(src_vec, input_cb_data);

        // update cb address
        UpdateDynamicCircularBufferAddress(program_, cb_src0, *global_cb_buffer->get_reference_buffer());

        // zero out dst buffer
        std::vector<uint32_t> zero_vec = create_constant_vector_of_bfloat16(buffer_size, 0);
        distributed::EnqueueWriteMeshBuffer(cq, dst_dram_buffer, zero_vec, true);

        // relaunch program
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        std::vector<uint32_t> second_result_vec;
        distributed::EnqueueReadMeshBuffer(cq, second_result_vec, dst_dram_buffer, true);
        EXPECT_EQ(src_vec, second_result_vec);

        std::vector<uint32_t> second_cb_data;
        slow_dispatch::ReadFromL1(*device, core, global_cb_buffer->address(), buffer_size, second_cb_data);
        EXPECT_EQ(src_vec, second_cb_data);
    }
}

// Regression test for CB config dispatch corruption bug (same pattern as argmax).
// Replicates dispatch.cpp's CB config payload construction using
// circular_buffers_unique_coreranges() and circular_buffers_on_corerange().
TEST_F(MeshDispatchFixture, TensixTestCircularBufferConfigDispatchWithOverlappingCoreRanges) {
    // The argmax factory creates:
    //   1. CB index 0 on cores0 with size0   (first core group)
    //   2. CB index 0 on cores1 with size1   (second core group, different size)
    //   3. CB index 1 on all_cores           (union of cores0 + cores1)
    //
    // CreateCircularBuffer internally calls merge_ranges() on the input CoreRangeSet.
    // When all_cores = {(0,0)-(2,0), (3,0)-(4,0)}, merge_ranges() combines these
    // adjacent ranges into {(0,0)-(4,0)}.
    //
    // Without fix, circular_buffers_unique_coreranges() returns:
    //   {(0,0)-(2,0)}, {(3,0)-(4,0)}, {(0,0)-(4,0)}
    //                                   ^^^^^^^^^^^^^ overlaps both!
    //
    // Dispatch builds one multicast payload per unique range (dispatch.cpp:1046-1096).
    // For the merged {(0,0)-(4,0)}, circular_buffers_on_corerange() returns all three
    // CBs. CB#1 writes size0 for index 0, then CB#2 overwrites with size1.
    // This payload gets multicast to ALL cores, corrupting cores0's config.
    CBConfig cb_config;

    // Two non-overlapping core groups, adjacent so merge_ranges() combines them.
    CoreRange cores0_range({0, 0}, {2, 0});  // 3 cores
    CoreRange cores1_range({3, 0}, {4, 0});  // 2 cores
    CoreRangeSet cores0({cores0_range});
    CoreRangeSet cores1({cores1_range});
    // Two separate ranges — merge_ranges() inside CreateCircularBuffer will
    // merge them into {(0,0)-(4,0)}.
    CoreRangeSet all_cores(std::vector<CoreRange>{cores0_range, cores1_range});

    Program program = CreateProgram(*this->devices_[0]);

    uint32_t size0 = cb_config.page_size;
    uint32_t size1 = cb_config.page_size * 2;

    // CB index 0 on cores0 with size0
    CircularBufferConfig cfg0 =
        CircularBufferConfig(size0, {{0, cb_config.data_format}}).set_page_size(0, cb_config.page_size);
    CreateCircularBuffer(program, cores0, cfg0);

    // CB index 0 on cores1 with size1 — different size, same index
    CircularBufferConfig cfg1 =
        CircularBufferConfig(size1, {{0, cb_config.data_format}}).set_page_size(0, cb_config.page_size);
    CreateCircularBuffer(program, cores1, cfg1);

    // CB index 1 spanning all_cores.
    // merge_ranges() merges {(0,0)-(2,0), (3,0)-(4,0)} into {(0,0)-(4,0)}.
    CircularBufferConfig spanning_cfg =
        CircularBufferConfig(cb_config.page_size, {{1, cb_config.data_format}}).set_page_size(1, cb_config.page_size);
    CreateCircularBuffer(program, all_cores, spanning_cfg);

    // Replicate dispatch.cpp's CB config payload construction (lines 1046-1096).
    // For each unique core range, dispatch builds a payload from all intersecting CBs
    // via circular_buffers_on_corerange(), then multicasts it to all cores in that range.
    const auto& unique_ranges = program.impl().circular_buffers_unique_coreranges();

    // Simulate multicast: build per-range payload, write to all covered cores.
    // Last range covering a core overwrites previous values (same as hardware multicast).
    std::map<CoreCoord, uint32_t> core_to_cb0_size;
    for (const CoreRange& range : unique_ranges) {
        // Build payload for this range exactly like dispatch.cpp:1054-1066
        uint32_t payload_cb0_size = 0;
        const auto& cbs_on_range = program.impl().circular_buffers_on_corerange(range);
        for (const auto& cb : cbs_on_range) {
            for (const auto& buffer_index : cb->local_buffer_indices()) {
                if (buffer_index == 0) {
                    payload_cb0_size = cb->size();
                }
            }
        }

        // Simulate multicast to all cores in this range
        for (uint32_t x = range.start_coord.x; x <= range.end_coord.x; x++) {
            for (uint32_t y = range.start_coord.y; y <= range.end_coord.y; y++) {
                core_to_cb0_size[CoreCoord(x, y)] = payload_cb0_size;
            }
        }
    }

    // Verify: cores0 should have size0, cores1 should have size1.
    // Without the fix, cores0 gets size1 because the merged range's payload
    // (with CB#2 overwriting CB#1 for index 0) is multicast last to all cores.
    for (uint32_t x = cores0_range.start_coord.x; x <= cores0_range.end_coord.x; x++) {
        EXPECT_EQ(size0, core_to_cb0_size[CoreCoord(x, 0)])
            << "Core (" << x << ", 0) in cores0 got wrong size for CB index 0";
    }
    for (uint32_t x = cores1_range.start_coord.x; x <= cores1_range.end_coord.x; x++) {
        EXPECT_EQ(size1, core_to_cb0_size[CoreCoord(x, 0)])
            << "Core (" << x << ", 0) in cores1 got wrong size for CB index 0";
    }
}

}  // namespace allocation_tests
}  // end namespace basic_tests::circular_buffer
