// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Automated coexistence test: verifies that the X280 Tensor Prefetcher (TT_METAL_TP_X280_SERVICE=1)
// and a concurrent host drisc_service::Client share Blackhole DRAM bank seats cleanly in both attach
// orders (host-first and TP-first), under simultaneous dual-sender byte-exact TP prefetches and
// verified host DRAM -> Host CMD_BATCH traffic on both noc0 and noc1, with clean detach/re-attach.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-umd/system_memory/sysmem_buffer.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "api/internal/drisc_service/client.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/tt_cluster.hpp"

namespace {

using namespace tt::tt_metal;
using namespace std::chrono_literals;
namespace drisc = tt::tt_metal::internal::drisc_service;

constexpr const char* kValidatorKernel =
    "tests/tt_metal/tt_metal/test_kernels/misc/prefetcher_pipe_validator_receiver.cpp";

constexpr uint32_t kHostTestBank = 0;
constexpr uint64_t kHostDramOffsetNoc0 = 256ull * 1024ull * 1024ull;
constexpr uint64_t kHostDramOffsetNoc1 = kHostDramOffsetNoc0 + 16ull * 1024ull * 1024ull;
constexpr uint32_t kHostBatchCopies = 16;
constexpr uint32_t kHostCopyBytes = 16 * 1024;
constexpr uint32_t kHostRegionBytes = kHostBatchCopies * kHostCopyBytes;

constexpr uint32_t kTileDim = 32;
constexpr uint32_t kRecvPerBank = 2;
constexpr uint32_t kNumLayers = 4;
constexpr uint32_t kKBlockWTiles = 1;
constexpr uint32_t kNPerRecvTiles = 1;
constexpr uint32_t kRingDepthPages = 4;

uint32_t host_pattern_word(uint32_t noc, uint32_t word_idx) {
    return 0xC0E50000u ^ (noc << 24) ^ (word_idx * 0x9E3779B1u);
}

// Background host drisc::Client blasting verified DRAM -> Host CMD_BATCH copies on both noc0 and noc1.
struct HostDriscBlaster {
    tt::umd::Cluster& umd;
    tt::ChipId chip;
    std::unique_ptr<drisc::Client> client;
    std::unique_ptr<tt::umd::SysmemBuffer> src_buf[2];
    std::unique_ptr<tt::umd::SysmemBuffer> dst_buf[2];
    uint64_t src_iova[2]{};
    uint64_t dst_iova[2]{};

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> batches_done[2]{{0}, {0}};
    std::atomic<uint64_t> verify_errors{0};
    std::thread worker;

    HostDriscBlaster(tt::umd::Cluster& umd_in, tt::ChipId chip_in) : umd(umd_in), chip(chip_in) {
        client =
            std::make_unique<drisc::Client>(umd, chip, std::vector<uint32_t>{kHostTestBank}, drisc::IssuePath::Window);
        const uint64_t dram_offsets[2] = {kHostDramOffsetNoc0, kHostDramOffsetNoc1};
        for (uint32_t noc = 0; noc < 2; ++noc) {
            src_buf[noc] = drisc::allocate_host_buffer(umd, chip, kHostRegionBytes, src_iova[noc]);
            dst_buf[noc] = drisc::allocate_host_buffer(umd, chip, kHostRegionBytes, dst_iova[noc]);
            auto* src_words = static_cast<uint32_t*>(src_buf[noc]->get_buffer_va());
            const uint32_t total_words = kHostRegionBytes / sizeof(uint32_t);
            for (uint32_t w = 0; w < total_words; ++w) {
                src_words[w] = host_pattern_word(noc, w);
            }
            // Seed DRAM bank 0 via drisc::Client H->D copy and verify round-trip once before starting.
            std::vector<drisc::Copy> seed_copies;
            seed_copies.reserve(kHostBatchCopies);
            for (uint32_t i = 0; i < kHostBatchCopies; ++i) {
                const uint64_t off = static_cast<uint64_t>(i) * kHostCopyBytes;
                seed_copies.push_back(
                    {client->host(src_iova[noc] + off),
                     client->dram(kHostTestBank, dram_offsets[noc] + off),
                     kHostCopyBytes});
            }
            auto& seat = client->seat(kHostTestBank, noc);
            TT_FATAL(seat.issue_batch(seed_copies).has_value(), "Failed to issue DRAM seed batch on noc {}", noc);
            seat.drain(5000ms);
        }
    }

    ~HostDriscBlaster() { stop_and_join(); }

    void start() {
        stop.store(false, std::memory_order_release);
        worker = std::thread([this]() { run(); });
    }

    void stop_and_join() {
        stop.store(true, std::memory_order_release);
        if (worker.joinable()) {
            worker.join();
        }
    }

    void run_once_and_verify() {
        const uint64_t dram_offsets[2] = {kHostDramOffsetNoc0, kHostDramOffsetNoc1};
        for (uint32_t noc = 0; noc < 2; ++noc) {
            std::memset(dst_buf[noc]->get_buffer_va(), 0xA5, kHostRegionBytes);
            std::vector<drisc::Copy> copies;
            copies.reserve(kHostBatchCopies);
            for (uint32_t i = 0; i < kHostBatchCopies; ++i) {
                const uint64_t off = static_cast<uint64_t>(i) * kHostCopyBytes;
                copies.push_back(
                    {client->dram(kHostTestBank, dram_offsets[noc] + off),
                     client->host(dst_iova[noc] + off),
                     kHostCopyBytes});
            }
            auto& seat = client->seat(kHostTestBank, noc);
            while (!seat.issue_batch(copies).has_value()) {
                std::this_thread::yield();
            }
        }
        client->drain(5000ms);
        for (uint32_t noc = 0; noc < 2; ++noc) {
            const auto* got = static_cast<const uint32_t*>(dst_buf[noc]->get_buffer_va());
            const uint32_t total_words = kHostRegionBytes / sizeof(uint32_t);
            for (uint32_t w = 0; w < total_words; ++w) {
                if (got[w] != host_pattern_word(noc, w)) {
                    verify_errors.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
            batches_done[noc].fetch_add(1, std::memory_order_relaxed);
        }
    }

    void run() {
        while (!stop.load(std::memory_order_acquire)) {
            run_once_and_verify();
        }
    }
};

struct TpValidationHarness {
    distributed::MeshDevice& mesh_device;
    uint32_t num_banks = 0;
    uint32_t ring_size = 0;
    uint32_t page_bytes = 0;
    std::vector<std::pair<uint32_t, CoreRangeSet>> bank_to_receivers;
    std::vector<CoreCoord> receiver_order;  // ring_pos -> core
    std::vector<uint32_t> recv_bank_id;
    std::vector<uint32_t> recv_local_idx;
    std::optional<experimental::PrefetcherPipeSpace> space;
    std::vector<experimental::PrefetcherPipe> pipes;
    std::optional<MeshTensor> weight;

    explicit TpValidationHarness(distributed::MeshDevice& md) : mesh_device(md) {
        num_banks = mesh_device.dram_grid_size().x;
        ring_size = num_banks * kRecvPerBank;
        const uint32_t tile_bytes = tile_size(DataType::BFLOAT16);
        page_bytes = kKBlockWTiles * kNPerRecvTiles * tile_bytes;

        const CoreCoord grid = mesh_device.compute_with_storage_grid_size();
        TT_FATAL(grid.x * grid.y >= ring_size, "Need at least {} worker cores", ring_size);

        // Strided mapping: ring_pos = r * num_banks + bank (matches ROUND_ROBIN_1D receiver-contiguous layout).
        receiver_order.resize(ring_size);
        recv_bank_id.resize(ring_size);
        recv_local_idx.resize(ring_size);
        CoreRangeSet receiver_domain;
        bank_to_receivers.reserve(num_banks);
        for (uint32_t b = 0; b < num_banks; ++b) {
            std::vector<CoreRange> ranges;
            for (uint32_t r = 0; r < kRecvPerBank; ++r) {
                const uint32_t ring_pos = r * num_banks + b;
                const CoreCoord core{ring_pos % grid.x, ring_pos / grid.x};
                receiver_order[ring_pos] = core;
                recv_bank_id[ring_pos] = b;
                recv_local_idx[ring_pos] = r;
                ranges.emplace_back(core, core);
            }
            CoreRangeSet bank_set(ranges);
            receiver_domain = receiver_domain.merge(bank_set);
            bank_to_receivers.emplace_back(b, std::move(bank_set));
        }

        space.emplace(experimental::CreatePrefetcherPipeSpace(
            mesh_device.mesh_command_queue(0),
            experimental::PrefetcherPipeSpaceConfig{
                .sender_cores = {},
                .num_dram_senders = 2 * num_banks,
                .receiver_domain = receiver_domain,
                .ring_size = page_bytes * kRingDepthPages,
                .max_receivers_per_pipe = kRecvPerBank,
                .buffer_type = BufferType::L1}));
        // Dual senders per bank (both noc0 and noc1 DRISC seats active on every bank).
        pipes = experimental::CreatePrefetcherPipesForTensorPrefetcher(
            *space, bank_to_receivers, /*support_multi_receiver_shards=*/false);

        const uint32_t k_elems = ring_size * kKBlockWTiles * kTileDim;
        const uint32_t n_per_recv_elems = kNPerRecvTiles * kTileDim;
        const uint32_t n_elems = ring_size * n_per_recv_elems;

        NdShardSpec nd_shard{
            .shard_shape = Shape{k_elems, n_per_recv_elems},
            .grid = CoreRangeSet(CoreRange({0, 0}, {num_banks - 1, 0})),
            .orientation = ShardOrientation::ROW_MAJOR,
            .shard_distribution_strategy = ShardDistributionStrategy::ROUND_ROBIN_1D};
        TensorLayout layout(DataType::BFLOAT16, PageConfig(Layout::TILE), MemoryConfig(BufferType::DRAM, nd_shard));
        TensorSpec spec(Shape{k_elems, n_elems}, layout);
        weight.emplace(MeshTensor::allocate_on_device(mesh_device, spec));

        // Fill weight tensor with deterministic non-zero bfloat16 values.
        const size_t total_elems = static_cast<size_t>(k_elems) * n_elems;
        std::vector<bfloat16> host_vals(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            const uint16_t bits = static_cast<uint16_t>(0x3F80u ^ ((i * 2654435761u) & 0x03FFu));
            host_vals[i] = std::bit_cast<bfloat16>(bits);
        }
        auto host_tensor = HostTensor::from_vector(std::move(host_vals), spec);
        mesh_device.mesh_command_queue(0).enqueue_write_tensor(host_tensor, *weight);
        distributed::Finish(mesh_device.mesh_command_queue(0));
    }

    std::vector<std::reference_wrapper<const experimental::PrefetcherPipe>> pipe_refs() const {
        return {pipes.begin(), pipes.end()};
    }

    void run_validated_prefetch(bool streaming, uint32_t num_layers = kNumLayers) {
        std::vector<uint32_t> rotation;
        if (streaming) {
            rotation.resize(ring_size);
            std::iota(rotation.begin(), rotation.end(), 0u);
        }

        std::vector<experimental::PrefetcherPipeParamName> pipe_names;
        std::vector<experimental::PrefetcherPipeParameter> pipe_params;
        ProgramRunArgs run_args;
        for (size_t i = 0; i < pipes.size(); ++i) {
            experimental::PrefetcherPipeParamName name{fmt::format("pipe_{}", i)};
            pipe_names.push_back(name);
            pipe_params.push_back(experimental::PrefetcherPipeParameter{
                .unique_id = name,
                .receivers = pipes[i].receiver_cores(),
                .ring_size = pipes[i].ring_size(),
                .entry_size = page_bytes});
            run_args.advanced_options.prefetcher_pipe_args.emplace(
                name, experimental::PrefetcherPipeArgument{pipes[i]});
        }

        const TensorParamName source_name{"source_tensor"};
        const ScratchpadSpecName scratch_name{"expected"};
        KernelSpec receiver{.unique_id = KernelSpecName{"receiver"}, .source = std::filesystem::path{kValidatorKernel}};
        receiver.tensor_bindings = {{.tensor_parameter_name = source_name, .accessor_name = "source_tensor"}};
        receiver.scratchpad_bindings = {{.scratchpad_spec_name = scratch_name, .accessor_name = "expected"}};
        receiver.advanced_options.prefetcher_pipe_bindings = {
            {.pipe_parameter_names = pipe_names, .accessor_name = "in"}};
        receiver.compile_time_args = {
            {"num_layers", num_layers},
            {"num_blocks", ring_size},
            {"print_stride", 0u},
            {"streaming", streaming ? 1u : 0u},
            {"compare_word_stride", 1u}};
        receiver.compile_time_array_args = {{"listed_groups", std::vector<uint32_t>{0u}}};
        receiver.runtime_arg_schema.runtime_arg_names = {
            "bank_id",
            "recv_idx_in_bank",
            "k_block_w_tiles",
            "total_n_tiles",
            "n_per_recv_tiles",
            "n_col_start",
            "lead_block"};
        receiver.hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}};

        ProgramSpec spec{
            .name = streaming ? "x280_tp_coex_validator_streaming" : "x280_tp_coex_validator_batched",
            .kernels = {std::move(receiver)},
            .scratchpads = {{.unique_id = scratch_name, .size_per_node = page_bytes}},
            .tensor_parameters = {{.unique_id = source_name, .spec = weight->tensor_spec()}},
            .work_units =
                {{.name = "receiver_wu",
                  .kernels = {KernelSpecName{"receiver"}},
                  .target_nodes = experimental::GetPrefetcherPipeReceiverCores(pipe_refs())}},
            .advanced_options = {.prefetcher_pipe_parameters = std::move(pipe_params)}};

        Program program(mesh_device, spec);
        ProgramRunArgs::KernelRunArgs kernel_args{.kernel = KernelSpecName{"receiver"}};
        const uint32_t total_n_tiles = ring_size * kNPerRecvTiles;
        for (uint32_t pos = 0; pos < ring_size; ++pos) {
            AddRuntimeArgsForNode(
                kernel_args.runtime_arg_values,
                receiver_order[pos],
                {{"bank_id", recv_bank_id[pos]},
                 {"recv_idx_in_bank", recv_local_idx[pos]},
                 {"k_block_w_tiles", kKBlockWTiles},
                 {"total_n_tiles", total_n_tiles},
                 {"n_per_recv_tiles", kNPerRecvTiles},
                 {"n_col_start", pos * kNPerRecvTiles},
                 {"lead_block", streaming ? rotation[pos] : 0u}});
        }
        run_args.kernel_run_args.push_back(std::move(kernel_args));
        run_args.tensor_args.emplace(source_name, TensorArgument{*weight});
        program.set_program_run_args(run_args);

        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), std::move(program));

        std::vector<experimental::TensorPrefetcherInput> inputs;
        inputs.reserve(num_layers);
        for (uint32_t l = 0; l < num_layers; ++l) {
            inputs.push_back({.tensor = *weight, .block_count = ring_size, .rotation = rotation});
        }
        experimental::QueueTensorPrefetcherRequest(mesh_device, pipe_refs(), std::nullopt, inputs);
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/false);
        distributed::Finish(mesh_device.mesh_command_queue(0));
    }
};

// Byte-exact KRowMajor harness sized so sole chunk = 40 KB (5 rows * 4 recv * 2 KB -> 2-slot 48 KB sole plan with
// wait_posted_depart) and shared chunk = 24 KB (3+2 row split). Exercises krow_switch_plan() sole <-> shared live.
struct TpKRowValidationHarness {
    static constexpr uint32_t kKRowRecvPerBank = 4;
    static constexpr uint32_t kKRowKBlockWTiles = 5;
    static constexpr uint32_t kKRowNPerRecvTiles = 1;
    static constexpr uint32_t kKRowRingDepthPages = 4;

    distributed::MeshDevice& mesh_device;
    uint32_t num_banks = 0;
    uint32_t ring_size = 0;
    uint32_t page_bytes = 0;
    std::vector<std::pair<uint32_t, CoreRangeSet>> bank_to_receivers;
    std::vector<CoreCoord> receiver_order;  // ring_pos -> core
    std::vector<uint32_t> recv_bank_id;
    std::vector<uint32_t> recv_local_idx;
    std::optional<experimental::PrefetcherPipeSpace> space;
    std::vector<experimental::PrefetcherPipe> pipes;
    std::optional<MeshTensor> weight;

    explicit TpKRowValidationHarness(distributed::MeshDevice& md) : mesh_device(md) {
        num_banks = mesh_device.dram_grid_size().x;
        ring_size = num_banks * kKRowRecvPerBank;
        const uint32_t tile_bytes = tile_size(DataType::BFLOAT16);
        page_bytes = kKRowKBlockWTiles * kKRowNPerRecvTiles * tile_bytes;

        const CoreCoord grid = mesh_device.compute_with_storage_grid_size();
        TT_FATAL(grid.x * grid.y >= ring_size, "Need at least {} worker cores", ring_size);

        // Contiguous per-bank mapping: ring_pos = b * kKRowRecvPerBank + r (matches WIDTH_SHARDED KRowMajor layout).
        receiver_order.resize(ring_size);
        recv_bank_id.resize(ring_size);
        recv_local_idx.resize(ring_size);
        CoreRangeSet receiver_domain;
        bank_to_receivers.reserve(num_banks);
        for (uint32_t b = 0; b < num_banks; ++b) {
            std::vector<CoreRange> ranges;
            for (uint32_t r = 0; r < kKRowRecvPerBank; ++r) {
                const uint32_t ring_pos = b * kKRowRecvPerBank + r;
                const CoreCoord core{ring_pos % grid.x, ring_pos / grid.x};
                receiver_order[ring_pos] = core;
                recv_bank_id[ring_pos] = b;
                recv_local_idx[ring_pos] = r;
                ranges.emplace_back(core, core);
            }
            CoreRangeSet bank_set(ranges);
            receiver_domain = receiver_domain.merge(bank_set);
            bank_to_receivers.emplace_back(b, std::move(bank_set));
        }

        space.emplace(experimental::CreatePrefetcherPipeSpace(
            mesh_device.mesh_command_queue(0),
            experimental::PrefetcherPipeSpaceConfig{
                .sender_cores = {},
                .num_dram_senders = num_banks,
                .receiver_domain = receiver_domain,
                .ring_size = page_bytes * kKRowRingDepthPages,
                .max_receivers_per_pipe = kKRowRecvPerBank,
                .buffer_type = BufferType::L1}));
        pipes = experimental::CreatePrefetcherPipesForTensorPrefetcher(
            *space, bank_to_receivers, /*support_multi_receiver_shards=*/true);

        const uint32_t k_elems = ring_size * kKRowKBlockWTiles * kTileDim;
        const uint32_t n_per_recv_elems = kKRowNPerRecvTiles * kTileDim;
        const uint32_t n_per_bank_elems = kKRowRecvPerBank * n_per_recv_elems;
        const uint32_t n_elems = num_banks * n_per_bank_elems;

        ShardSpec shard_spec(
            CoreRangeSet(CoreRange({0, 0}, {num_banks - 1, 0})),
            {k_elems, n_per_bank_elems},
            ShardOrientation::ROW_MAJOR);
        TensorLayout layout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, shard_spec));
        TensorSpec spec(Shape{k_elems, n_elems}, layout);
        weight.emplace(MeshTensor::allocate_on_device(mesh_device, spec));

        const size_t total_elems = static_cast<size_t>(k_elems) * n_elems;
        std::vector<bfloat16> host_vals(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            const uint16_t bits = static_cast<uint16_t>(0x3F80u ^ ((i * 2654435761u) & 0x03FFu));
            host_vals[i] = std::bit_cast<bfloat16>(bits);
        }
        auto host_tensor = HostTensor::from_vector(std::move(host_vals), spec);
        mesh_device.mesh_command_queue(0).enqueue_write_tensor(host_tensor, *weight);
        distributed::Finish(mesh_device.mesh_command_queue(0));
    }

    std::vector<std::reference_wrapper<const experimental::PrefetcherPipe>> pipe_refs() const {
        return {pipes.begin(), pipes.end()};
    }

    void run_validated_prefetch(uint32_t num_layers = 6) {
        std::vector<experimental::PrefetcherPipeParamName> pipe_names;
        std::vector<experimental::PrefetcherPipeParameter> pipe_params;
        ProgramRunArgs run_args;
        for (size_t i = 0; i < pipes.size(); ++i) {
            experimental::PrefetcherPipeParamName name{fmt::format("pipe_{}", i)};
            pipe_names.push_back(name);
            pipe_params.push_back(experimental::PrefetcherPipeParameter{
                .unique_id = name,
                .receivers = pipes[i].receiver_cores(),
                .ring_size = pipes[i].ring_size(),
                .entry_size = page_bytes});
            run_args.advanced_options.prefetcher_pipe_args.emplace(
                name, experimental::PrefetcherPipeArgument{pipes[i]});
        }

        const TensorParamName source_name{"source_tensor"};
        const ScratchpadSpecName scratch_name{"expected"};
        KernelSpec receiver{.unique_id = KernelSpecName{"receiver"}, .source = std::filesystem::path{kValidatorKernel}};
        receiver.tensor_bindings = {{.tensor_parameter_name = source_name, .accessor_name = "source_tensor"}};
        receiver.scratchpad_bindings = {{.scratchpad_spec_name = scratch_name, .accessor_name = "expected"}};
        receiver.advanced_options.prefetcher_pipe_bindings = {
            {.pipe_parameter_names = pipe_names, .accessor_name = "in"}};
        receiver.compile_time_args = {
            {"num_layers", num_layers},
            {"num_blocks", ring_size},
            {"print_stride", 0u},
            {"streaming", 0u},
            {"compare_word_stride", 1u}};
        receiver.compile_time_array_args = {{"listed_groups", std::vector<uint32_t>{0u}}};
        receiver.runtime_arg_schema.runtime_arg_names = {
            "bank_id",
            "recv_idx_in_bank",
            "k_block_w_tiles",
            "total_n_tiles",
            "n_per_recv_tiles",
            "n_col_start",
            "lead_block"};
        receiver.hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}};

        ProgramSpec spec{
            .name = "x280_tp_coex_validator_krow",
            .kernels = {std::move(receiver)},
            .scratchpads = {{.unique_id = scratch_name, .size_per_node = page_bytes}},
            .tensor_parameters = {{.unique_id = source_name, .spec = weight->tensor_spec()}},
            .work_units =
                {{.name = "receiver_wu",
                  .kernels = {KernelSpecName{"receiver"}},
                  .target_nodes = experimental::GetPrefetcherPipeReceiverCores(pipe_refs())}},
            .advanced_options = {.prefetcher_pipe_parameters = std::move(pipe_params)}};

        Program program(mesh_device, spec);
        ProgramRunArgs::KernelRunArgs kernel_args{.kernel = KernelSpecName{"receiver"}};
        const uint32_t total_n_tiles = ring_size * kKRowNPerRecvTiles;
        for (uint32_t pos = 0; pos < ring_size; ++pos) {
            AddRuntimeArgsForNode(
                kernel_args.runtime_arg_values,
                receiver_order[pos],
                {{"bank_id", recv_bank_id[pos]},
                 {"recv_idx_in_bank", recv_local_idx[pos]},
                 {"k_block_w_tiles", kKRowKBlockWTiles},
                 {"total_n_tiles", total_n_tiles},
                 {"n_per_recv_tiles", kKRowNPerRecvTiles},
                 {"n_col_start", pos * kKRowNPerRecvTiles},
                 {"lead_block", 0u}});
        }
        run_args.kernel_run_args.push_back(std::move(kernel_args));
        run_args.tensor_args.emplace(source_name, TensorArgument{*weight});
        program.set_program_run_args(run_args);

        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), std::move(program));

        std::vector<experimental::TensorPrefetcherInput> inputs;
        inputs.reserve(num_layers);
        for (uint32_t l = 0; l < num_layers; ++l) {
            inputs.push_back({.tensor = *weight, .block_count = ring_size, .rotation = {}});
        }
        experimental::QueueTensorPrefetcherRequest(mesh_device, pipe_refs(), std::nullopt, inputs);
        distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, /*blocking=*/false);
        distributed::Finish(mesh_device.mesh_command_queue(0));
    }
};

class X280TpCoexistenceTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        setenv("TT_METAL_TP_X280_SERVICE", "1", /*overwrite=*/1);
        mesh_device_ = distributed::MeshDevice::create_unit_mesh(0);
    }

    static void TearDownTestSuite() { mesh_device_.reset(); }

    void SetUp() override {
        ASSERT_NE(mesh_device_, nullptr);
        if (mesh_device_->arch() != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "X280 Tensor Prefetcher coexistence test requires Blackhole silicon";
        }
        if (!experimental::IsTensorPrefetcherSupported(*mesh_device_)) {
            GTEST_SKIP() << "Tensor Prefetcher is not supported on this device configuration";
        }
    }

    static std::shared_ptr<distributed::MeshDevice> mesh_device_;
};

std::shared_ptr<distributed::MeshDevice> X280TpCoexistenceTest::mesh_device_;

TEST_F(X280TpCoexistenceTest, HostFirstThenTpConcurrentValidatedCopies) {
    auto& md = *mesh_device_;
    tt::umd::Cluster* umd = md.impl().metal_env().get_cluster().get_driver().get();
    ASSERT_NE(umd, nullptr);
    const tt::ChipId chip = md.get_devices().front()->id();

    TpValidationHarness tp(md);

    // 1. Host drisc::Client attaches FIRST (slot 0, launches drisc_service on bank 0) and starts blasting.
    HostDriscBlaster host(*umd, chip);
    host.start();
    while (host.batches_done[0].load(std::memory_order_relaxed) < 5 ||
           host.batches_done[1].load(std::memory_order_relaxed) < 5) {
        std::this_thread::sleep_for(1ms);
    }

    // 2. X280 TP joins live drisc_service on bank 0 (slots 1+2) and launches banks 1..7.
    experimental::StartTensorPrefetcher(md, {});
    for (int round = 0; round < 3; ++round) {
        tp.run_validated_prefetch(/*streaming=*/false, kNumLayers);
        tp.run_validated_prefetch(/*streaming=*/true, kNumLayers);
    }
    experimental::StopTensorPrefetcher(md);

    // 3. Stop host blaster and verify zero errors and substantial concurrent throughput on both seats.
    host.stop_and_join();
    EXPECT_EQ(host.verify_errors.load(), 0u);
    EXPECT_GE(host.batches_done[0].load(), 20u);
    EXPECT_GE(host.batches_done[1].load(), 20u);
}

TEST_F(X280TpCoexistenceTest, TpFirstThenHostJoinsLiveAndDetachesCleanly) {
    auto& md = *mesh_device_;
    tt::umd::Cluster* umd = md.impl().metal_env().get_cluster().get_driver().get();
    ASSERT_NE(umd, nullptr);
    const tt::ChipId chip = md.get_devices().front()->id();

    TpValidationHarness tp(md);

    // 1. X280 TP starts FIRST (slots 0+1 on bank 0).
    experimental::StartTensorPrefetcher(md, {});
    tp.run_validated_prefetch(/*streaming=*/true, kNumLayers);

    // 2. Host drisc::Client joins live running kernels on bank 0 (slot 2) and runs concurrently.
    {
        HostDriscBlaster host(*umd, chip);
        host.start();
        for (int round = 0; round < 3; ++round) {
            tp.run_validated_prefetch(/*streaming=*/false, kNumLayers);
            tp.run_validated_prefetch(/*streaming=*/true, kNumLayers);
        }
        host.stop_and_join();
        EXPECT_EQ(host.verify_errors.load(), 0u);
        EXPECT_GE(host.batches_done[0].load(), 20u);
        EXPECT_GE(host.batches_done[1].load(), 20u);
    }

    // 3. Host client detached while TP is still running; TP must keep delivering cleanly.
    tp.run_validated_prefetch(/*streaming=*/true, kNumLayers);
    experimental::StopTensorPrefetcher(md);

    // 4. Fresh host client attaches after TP stops and completes a verified round-trip copy.
    {
        HostDriscBlaster fresh_host(*umd, chip);
        fresh_host.run_once_and_verify();
        EXPECT_EQ(fresh_host.verify_errors.load(), 0u);
    }
}


TEST_F(X280TpCoexistenceTest, KRowMajorDynamicChunkPlanSwitchWithLiveHostDma) {
    auto& md = *mesh_device_;
    tt::umd::Cluster* umd = md.impl().metal_env().get_cluster().get_driver().get();
    ASSERT_NE(umd, nullptr);
    const tt::ChipId chip = md.get_devices().front()->id();

    TpKRowValidationHarness tp(md);

    // 1. TP starts alone in 40 KB sole KRowMajor mode (2-slot BounceArena ping-pong, wait_posted_depart=true).
    experimental::StartTensorPrefetcher(md, {});
    tp.run_validated_prefetch(/*num_layers=*/4);

    // 2. Host drisc::Client joins live on bank 0 and blasts CMD_BATCH copies while KRowMajor runs 6-layer streams,
    //    exercising live krow_switch_plan() transitions between 40 KB sole and 24 KB shared chunks.
    {
        HostDriscBlaster host(*umd, chip);
        host.start();
        while (host.batches_done[0].load(std::memory_order_relaxed) < 3 ||
               host.batches_done[1].load(std::memory_order_relaxed) < 3) {
            std::this_thread::sleep_for(1ms);
        }
        for (int round = 0; round < 4; ++round) {
            tp.run_validated_prefetch(/*num_layers=*/6);
        }
        host.stop_and_join();
        EXPECT_EQ(host.verify_errors.load(), 0u);
        EXPECT_GE(host.batches_done[0].load(), 20u);
        EXPECT_GE(host.batches_done[1].load(), 20u);
    }

    // 3. Host detached while TP stays active; KRowMajor returns cleanly to 40 KB sole mode.
    tp.run_validated_prefetch(/*num_layers=*/4);
    experimental::StopTensorPrefetcher(md);

    // 4. Host-first attach order: host blasts before KRowMajor TP attaches, runs concurrently, then TP stops.
    {
        HostDriscBlaster host(*umd, chip);
        host.start();
        while (host.batches_done[0].load(std::memory_order_relaxed) < 3 ||
               host.batches_done[1].load(std::memory_order_relaxed) < 3) {
            std::this_thread::sleep_for(1ms);
        }
        experimental::StartTensorPrefetcher(md, {});
        for (int round = 0; round < 3; ++round) {
            tp.run_validated_prefetch(/*num_layers=*/6);
        }
        experimental::StopTensorPrefetcher(md);
        host.stop_and_join();
        EXPECT_EQ(host.verify_errors.load(), 0u);
        EXPECT_GE(host.batches_done[0].load(), 15u);
        EXPECT_GE(host.batches_done[1].load(), 15u);
    }
}

}  // namespace
