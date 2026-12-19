// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "device_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/float8_utils.hpp"
#include "tt_metal/test_utils/matmul_expected.hpp"
#include "tt_metal/hw/inc/internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"
#include "impl/dataflow_buffer/dataflow_buffer.hpp"
#include "impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include "impl/program/program_impl.hpp"
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <thread>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include "impl/context/metal_context.hpp"
#include <llrt/tt_cluster.hpp>

namespace tt::tt_metal {

// Host readback of NEO-local tile-counter mirror fields used by isolation tests.
// NEO mirror: tiles_available@0x8, space_available@0xC, capacity@0x10.
struct LiveTcSnapshot {
    std::vector<uint32_t> capacity;
    std::vector<uint32_t> tiles_available;
    std::vector<uint32_t> space_available;
};

inline LiveTcSnapshot read_live_tcs(
    distributed::MeshDevice& unit_mesh, const CoreCoord& logical_core, uint32_t neo_id) {
    const auto& hal = MetalContext::instance().hal();
    const uint32_t base = hal.get_neo_tile_counters_base_addr() + neo_id * hal.get_neo_tile_counters_stride();
    const uint32_t size = hal.get_neo_tile_counters_size();
    const uint32_t cap_offset = hal.get_neo_tile_counters_buffer_capacity_offset();
    const uint32_t tiles_available_offset = hal.get_neo_tile_counters_tiles_available_offset();
    // Same offset as NEO_REGS_*_SPACE_AVAILABLE.
    constexpr uint32_t space_available_offset = 0x0000000Cu;
    const uint32_t num_counters = size != 0 ? static_cast<uint32_t>(::dfb::NUM_TILE_COUNTERS_PER_TENSIX) : 0u;
    const CoreCoord virtual_core = unit_mesh.worker_core_from_logical_core(logical_core);

    LiveTcSnapshot snap;
    snap.capacity.reserve(num_counters);
    snap.tiles_available.reserve(num_counters);
    snap.space_available.reserve(num_counters);
    auto& cluster = MetalContext::instance().get_cluster();
    const auto device_id = unit_mesh.get_device_ids()[0];
    for (uint32_t i = 0; i < num_counters; i++) {
        const uint32_t tc_base = base + i * size;
        snap.capacity.push_back(cluster.read_core(device_id, virtual_core, tc_base + cap_offset, sizeof(uint32_t))[0]);
        snap.tiles_available.push_back(
            cluster.read_core(device_id, virtual_core, tc_base + tiles_available_offset, sizeof(uint32_t))[0]);
        snap.space_available.push_back(
            cluster.read_core(device_id, virtual_core, tc_base + space_available_offset, sizeof(uint32_t))[0]);
    }
    return snap;
}

// ---- endpoint kind enums (legacy + Metal 2.0) ----
enum class DFBPorCType : uint8_t { DM, TENSIX };
enum class M2PorCType : uint8_t { DM, TENSIX };

// ---- parameterized fixtures (legacy + Metal 2.0) ----
class DFBImplicitSyncParamFixture : public UnitMeshFixture, public ::testing::WithParamInterface<bool> {};
class DFBImplicitSyncParamFixture_2_0 : public UnitMeshFixture, public ::testing::WithParamInterface<bool> {};

// ---- shared kernel / tensor factory helpers (Metal 2.0) ----
// Default dtype UINT32 keeps the legacy two-argument call sites (entry_size, total_entries)
// byte-identical: Shape{num_pages, page_size_bytes/4} == the old Shape{total_entries, entry_size/4}.
inline TensorSpec make_flat_dram_tensor_spec(
    uint32_t page_size_bytes, uint32_t num_pages, DataType dtype = DataType::UINT32) {
    auto page_config = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto tensor_layout = TensorLayout(dtype, page_config, memory_config);
    // Page size in elements
    const uint32_t elem_size = dtype == DataType::UINT32 ? 4u : 2u;  // UINT32 or BFLOAT16
    const uint32_t elements_per_page = page_size_bytes / elem_size;
    return TensorSpec(Shape{num_pages, elements_per_page}, tensor_layout);
}

// UINT32 L1 tensor: one height shard on shard_core, or interleaved without one.
inline TensorSpec make_l1_tensor_spec(
    uint32_t page_size_bytes, uint32_t num_pages, std::optional<CoreCoord> shard_core) {
    const std::array<uint32_t, 2> shape{num_pages, page_size_bytes / 4};
    auto memory_config =
        shard_core
            ? MemoryConfig{TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, ShardSpec(CoreRangeSet(CoreRange(*shard_core, *shard_core)), shape)}
            : MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1};
    auto tensor_layout = TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), memory_config);
    return TensorSpec(Shape{shape[0], shape[1]}, tensor_layout);
}

// DRAM tensor for one DM side of a DFB: one page per entry, or one page per block (block_pages). The flat host data
// is the same either way.
inline TensorSpec make_dfb_side_tensor_spec(
    uint32_t entry_size, uint32_t num_entries, bool block_pages, uint32_t block_size, DataType dtype) {
    if (!block_pages) {
        return make_flat_dram_tensor_spec(entry_size, num_entries, dtype);
    }
    TT_FATAL(
        block_size > 0 && num_entries % block_size == 0,
        "num_entries {} must be a whole number of blocks of {}",
        num_entries,
        block_size);
    return make_flat_dram_tensor_spec(entry_size * block_size, num_entries / block_size, dtype);
}

template <typename T>
inline void m2_writeshard_barrier_uint32(
    distributed::MeshDevice& unit_mesh, const MeshTensor& in_tensor, const std::vector<T>& input) {
    if (unit_mesh.arch() != ARCH::QUASAR) {
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::vector<T> rdback;
    slow_dispatch::ReadFromBuffer(in_tensor.mesh_buffer(), rdback);
    tt_driver_atomics::mfence();
    ASSERT_EQ(rdback, input) << "M2: WriteShard did not complete before LaunchProgram (Quasar emu #38042)";
}

inline KernelSpec make_dm_kernel(
    const KernelSpecName& unique_id,
    const std::string& source_path,
    uint8_t num_threads = 1,
    std::vector<DFBSpecName> disable_implicit_sync_for = {}) {
    return KernelSpec{
        .unique_id = unique_id,
        .source = std::filesystem::path{source_path},
        .num_threads = num_threads,
        .hw_config =
            DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for = std::move(disable_implicit_sync_for),
                    },
            },
    };
}

inline KernelSpec make_compute_kernel(
    const KernelSpecName& unique_id, const std::string& source_path, uint8_t num_threads = 1) {
    return KernelSpec{
        .unique_id = unique_id,
        .source = std::filesystem::path{source_path},
        .num_threads = num_threads,
        .hw_config = ComputeHardwareConfig{},
    };
}

inline void disable_implicit_sync_for(KernelSpec& kernel, DFBSpecName dfb_name) {
    auto& dm_cfg = std::get<DataMovementHardwareConfig>(kernel.hw_config);
    if (!dm_cfg.config_2xx) {
        dm_cfg.config_2xx = DataMovementHardwareConfig::DataMovement2XXConfig{};
    }
    auto& config_2xx = *dm_cfg.config_2xx;
    config_2xx.disable_dfb_implicit_sync_for.push_back(std::move(dfb_name));
}

// Hand one side of a DFB to a compute kernel's SFPU pipeline (Quasar).
inline void use_sfpu_pipeline_for(KernelSpec& kernel, DFBSpecName dfb_name, DFBEndpointType side) {
    auto& compute_cfg = std::get<ComputeHardwareConfig>(kernel.hw_config);
    if (!compute_cfg.config_2xx) {
        compute_cfg.config_2xx = ComputeHardwareConfig::Compute2XXConfig{};
    }
    auto& listed = side == DFBEndpointType::CONSUMER ? compute_cfg.config_2xx->sfpu_pipeline_consumed_dfbs
                                                     : compute_cfg.config_2xx->sfpu_pipeline_produced_dfbs;
    listed.push_back(std::move(dfb_name));
}

inline void maybe_disable_implicit_sync(KernelSpec& kernel, bool implicit_sync, DFBSpecName dfb_name) {
    if (!implicit_sync) {
        disable_implicit_sync_for(kernel, std::move(dfb_name));
    }
}

inline KernelSpec make_dm_dfb_producer(
    const KernelSpecName& unique_id,
    const DFBSpecName& dfb,
    const TensorParamName& tensor,
    uint32_t num_entries_per_producer,
    bool implicit_sync,
    DFBAccessPattern pap = DFBAccessPattern::STRIDED,
    uint8_t num_threads = 1) {
    auto kernel =
        make_dm_kernel(unique_id, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_2_0.cpp", num_threads);
    kernel.dfb_bindings = {
        {.dfb_spec_name = dfb,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = pap}};
    kernel.tensor_bindings = {{.tensor_parameter_name = tensor, .accessor_name = "src_tensor"}};
    kernel.compile_time_args = {
        {"num_entries_per_producer", num_entries_per_producer}, {"implicit_sync", implicit_sync ? 1u : 0u}};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
    return kernel;
}

inline KernelSpec make_dm_dfb_consumer(
    const KernelSpecName& unique_id,
    const DFBSpecName& dfb,
    const TensorParamName& tensor,
    uint32_t num_entries_per_consumer,
    bool blocked_consumer,
    bool implicit_sync,
    DFBAccessPattern cap = DFBAccessPattern::STRIDED,
    uint8_t num_threads = 1) {
    auto kernel =
        make_dm_kernel(unique_id, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp", num_threads);
    kernel.dfb_bindings = {
        {.dfb_spec_name = dfb,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = cap}};
    kernel.tensor_bindings = {{.tensor_parameter_name = tensor, .accessor_name = "dst_tensor"}};
    kernel.compile_time_args = {
        {"num_entries_per_consumer", num_entries_per_consumer},
        {"blocked_consumer", blocked_consumer ? 1u : 0u},
        {"implicit_sync", implicit_sync ? 1u : 0u}};
    kernel.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
    return kernel;
}

// Which oracle verifies a DM-consumer run.
//   ORDERED   -- output must equal a positionally-derived expectation. Requires knowing the
//                slot->page mapping, so it is only usable where that mapping is settled.
//   MULTISET  -- output must be a permutation of the expected multiset: with a host-prefilled
//                ring whose slots the producer never rewrites, slot s always holds input[s], and
//                every posted credit is consumed exactly once, so each input page must appear
//                exactly entries_per_core/num_entries times somewhere in the output. Derived from
//                the DFB contract alone and INDEPENDENT of the interleave, which is what makes it
//                usable on shapes whose mapping is not yet established.
enum class M2Oracle { ORDERED, MULTISET };

struct M2SingleDFBParams {
    M2PorCType producer_type;
    M2PorCType consumer_type;
    uint32_t num_producers;
    uint32_t num_consumers;
    DFBAccessPattern pap = DFBAccessPattern::STRIDED;
    DFBAccessPattern cap = DFBAccessPattern::STRIDED;
    bool implicit_sync = false;
    // Implicit sync for the DM consumer, when it differs from the producer's.
    std::optional<bool> consumer_implicit_sync = std::nullopt;
    // Where the in and out tensors live, and whether an L1 tensor is one shard on tensor_shard_core.
    BufferType tensor_buffer_type = BufferType::DRAM;
    bool tensor_sharded = false;
    CoreCoord tensor_shard_core = CoreCoord(0, 0);
    // The out tensor's own buffer type and sharding, when they differ from the in tensor's.
    std::optional<BufferType> out_tensor_buffer_type = std::nullopt;
    std::optional<bool> out_tensor_sharded = std::nullopt;
    // Set either one when the host must keep the ring in page order although the DM sides have one page per entry.
    // The value says whether that side must move one entry per NoC transaction.
    std::optional<bool> producer_entry_transfers = std::nullopt;
    std::optional<bool> consumer_entry_transfers = std::nullopt;
    uint32_t entry_size = 1024;
    uint32_t num_entries = 16;
    std::optional<uint32_t> num_entries_in_buffer = std::nullopt;  // override for ring pressure
    M2Oracle oracle = M2Oracle::ORDERED;
    uint32_t block_size = 0;                                       // BLOCKED only: tiles per block (0 for STRIDED/ALL)
    // DM STRIDED implicit sync only: spread each DM kernel's transfers over a temporary, a copy passed to
    // a helper and the main object, so the kernel-exit finish must see one shared count per DFB.
    bool use_temporaries = false;
    // Quasar only: run the Tensix producer / consumer side on trisc3 instead of trisc2 / trisc0.
    bool producer_on_trisc3 = false;
    bool consumer_on_trisc3 = false;
    // An implicit-sync BLOCKED DM side's tensor holds one block per page even on a ring that could be bank-major.
    bool block_pages = false;
    // The DM producer also binds the out tensor, which it never uses.
    bool producer_binds_out_tensor = false;
    // Picks what the BLOCKED DM producer's implicit-sync read goes through: a PageView (DFB_TEST_PAGE_VIEW), the
    // type-erased wrapper (DFB_TEST_ACCESSOR_WRAPPER), or the tensor accessor itself (empty).
    std::string producer_endpoint_define;
};

inline uint32_t default_num_entries(uint32_t num_p, uint32_t num_c) {
    const uint32_t m = (num_p / std::gcd(num_p, num_c)) * num_c;
    return ((16u + m - 1u) / m) * m;
}

// ---- Tensix-consumer digest verification ----
// A Tensix consumer has no DRAM output, so dfb_t6_consumer_2_0.cpp reports an FNV-1a
// digest of every entry it drains into an L1 scratch region. These two helpers are the
// host side of that contract: the same hash, and the region's placement/sizing.
constexpr uint32_t k_dfb_digest_sentinel = 0xDEADBEEFu;

// A Tensix producer stamps word 0 of every entry it pushes with this base plus its thread id, so
// the output shows which thread pushed each entry.
constexpr uint32_t k_dfb_producer_stamp_base = 0x7D000000u;

inline uint32_t fnv1a_page_digest(const std::vector<uint32_t>& words, uint32_t page_id, uint32_t words_per_entry) {
    uint32_t digest = 2166136261u;  // FNV-1a offset basis
    for (uint32_t w = 0; w < words_per_entry; ++w) {
        digest = (digest ^ words[page_id * words_per_entry + w]) * 16777619u;  // FNV-1a prime
    }
    return digest;
}

// Top of L1, below anything the allocator hands out (a single-DFB program's ring sits at
// the allocator base). Canonical placement for host-seeded scratch the device writes back
// (digests, read_tile_value results, extent probes, multi-touch results).
inline uint32_t top_of_l1_scratch_addr(distributed::MeshDevice& mesh_device, uint32_t bytes) {
    const uint32_t alignment = mesh_device.allocator()->get_alignment(BufferType::L1);
    const uint32_t aligned = (bytes + alignment - 1u) / alignment * alignment;
    return static_cast<uint32_t>(mesh_device.l1_size_per_core()) - aligned;
}

// Host-side size of the Tensix-consumer digest region. Layout is
// [consumer_idx][drain_index], one uint32_t each — the same indexing
// dfb_t6_consumer_2_0.cpp uses: result_l1_addr + get_my_thread_id() *
// num_entries_per_consumer * sizeof(uint32_t). `num_entries_per_consumer` here
// must be the compile-time arg compiled into that kernel.
inline uint32_t dfb_tensix_digest_region_bytes(uint32_t num_consumers, uint32_t num_entries_per_consumer) {
    return num_consumers * num_entries_per_consumer * static_cast<uint32_t>(sizeof(uint32_t));
}

// ---- shared skip macros + ring-size helper (used by base + overrides) ----
#define DFB_SKIP_IF_UNSUPPORTED(num_p, num_c)                                                  \
    if (this->device().arch() != ARCH::QUASAR && (GetParam() || (num_p) > 1 || (num_c) > 1)) { \
        GTEST_SKIP();                                                                          \
    }

// ---- mismatch diagnostics ----
inline const char* access_pattern_name(DFBAccessPattern pattern) {
    switch (pattern) {
        case DFBAccessPattern::BLOCKED: return "BLOCKED";
        case DFBAccessPattern::ALL: return "ALL";
        default: return "STRIDED";
    }
}

inline const char* endpoint_name(M2PorCType type) { return type == M2PorCType::DM ? "DM" : "Tensix"; }

// For each of the first 16 output tiles, find which input page (0..num_entries-1) it matches.
// That tells us the real ring-slot assignment.
inline void log_output_provenance(
    const std::vector<uint32_t>& input,
    const std::vector<uint32_t>& output,
    uint32_t wpe,
    uint32_t num_entries,
    const std::string& label) {
    const uint32_t output_tiles = static_cast<uint32_t>(output.size() / wpe);
    for (uint32_t t = 0; t < std::min<uint32_t>(output_tiles, 16); ++t) {
        int match = -1;
        for (uint32_t src = 0; src < num_entries; ++src) {
            if (std::equal(input.begin() + src * wpe, input.begin() + (src + 1) * wpe, output.begin() + t * wpe)) {
                match = static_cast<int>(src);
                break;
            }
        }
        log_info(
            tt::LogTest,
            "  {} output tile {} <- {}",
            label,
            t,
            match >= 0 ? ("input page " + std::to_string(match)) : std::string("UNKNOWN"));
    }
}

// ---- single-DFB program driver ----

inline void run_single_dfb_program_2_0(distributed::MeshDevice& mesh_device, const M2SingleDFBParams& p) {
    // The DFB 2.0 host/device path is arch-abstracted: on WH/BH a DFB has no tile-counter
    // registers so it lowers to a 4-word circular-buffer config, and the _2_0 kernels' explicit
    // path is arch-agnostic (only the implicit async_read/write<TXN_ID> path is #ifdef ARCH_QUASAR).
    // So the simple 1x1 explicit-sync cases run on WH/BH too; only implicit-sync and multi-core
    // are Quasar-only (mirrors the legacy DFB_SKIP_IF_UNSUPPORTED gate).
    // BLOCKED is also Quasar-only.
    if (mesh_device.arch() != ARCH::QUASAR &&
        (p.implicit_sync || p.num_producers > 1 || p.num_consumers > 1 || p.pap == DFBAccessPattern::BLOCKED ||
         p.cap == DFBAccessPattern::BLOCKED)) {
        GTEST_SKIP() << "M2 non-Quasar: only 1x1 explicit-sync non-BLOCKED DFB runs on WH/BH "
                        "(implicit-sync, multi-core and BLOCKED are Quasar-only)";
    }
    // Tensix→Tensix is unsupported (legacy parity).
    if (p.producer_type == M2PorCType::TENSIX && p.consumer_type == M2PorCType::TENSIX) {
        GTEST_SKIP() << "Tensix→Tensix unsupported (no NoC transfer)";
    }
    if (mesh_device.arch() != ARCH::QUASAR && (p.producer_on_trisc3 || p.consumer_on_trisc3)) {
        GTEST_SKIP() << "trisc3 DFB endpoints require Quasar";
    }
    // An ALL (broadcast) DM consumer under implicit sync deadlocks: the broadcast
    // credit path is not driven for a DM consumer regardless of producer -- DM→DM
    // has no DM↔DM remapper, and a Tensix producer cannot post the DM consumer's
    // implicit credits (the ISR poster is DM-only). The explicit-sync variant is
    // fine. Legacy skipped DM→DM ALL implicit via DFB_SKIP_DM_DM_ALL_IMPLICIT_SYNC;
    // the DM-consumer ALL case (DM→DM and Tensix→DM) needs the same gate or the
    // per-config DFB_TEST_2_0 path hangs.
    if (p.consumer_type == M2PorCType::DM && p.cap == DFBAccessPattern::ALL && p.implicit_sync) {
        GTEST_SKIP() << "ALL DM consumer with implicit_sync not supported (legacy parity)";
    }

    const NodeCoord node{0, 0};
    const uint32_t entries_per_core = p.num_entries_in_buffer.value_or(p.num_entries);
    const bool is_all = (p.cap == DFBAccessPattern::ALL);
    const bool producer_blocked = (p.pap == DFBAccessPattern::BLOCKED);
    const bool consumer_blocked = (p.cap == DFBAccessPattern::BLOCKED);
    // A Tensix BLOCKED producer with STRIDED consumers runs the generic producer kernel;
    // every other BLOCKED producer runs the dedicated per-block kernel.
    const bool blocked_to_strided = producer_blocked && (p.cap == DFBAccessPattern::STRIDED);

    const DFBSpecName DFB{"dfb"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    // Implicit-sync BLOCKED DM sides get one page per entry, so the ring should be bank-major unless an entry_transfers
    // field is set. With block_pages or an end on trisc3, they get one page per block and the ring keeps page order.
    const bool consumer_implicit = p.consumer_implicit_sync.value_or(p.implicit_sync);
    const bool page_order = p.producer_entry_transfers.has_value() || p.consumer_entry_transfers.has_value();
    const bool bank_major = p.implicit_sync && p.block_size > 1 && !p.block_pages && !page_order &&
                            ((producer_blocked && p.producer_type == M2PorCType::DM) ||
                             (consumer_blocked && p.consumer_type == M2PorCType::DM)) &&
                            !p.producer_on_trisc3 && !p.consumer_on_trisc3;
    const bool producer_block_pages = producer_blocked && p.implicit_sync && !bank_major && !page_order;
    const bool consumer_block_pages = consumer_blocked && consumer_implicit && !bank_major && !page_order;
    const auto side_tensor_spec = [&](BufferType buffer_type, bool sharded, bool block_pages) {
        return buffer_type == BufferType::L1
                   ? make_l1_tensor_spec(
                         p.entry_size,
                         entries_per_core,
                         sharded ? std::optional<CoreCoord>(p.tensor_shard_core) : std::nullopt)
                   : make_dfb_side_tensor_spec(
                         p.entry_size, entries_per_core, block_pages, p.block_size, DataType::UINT32);
    };
    // Only allocate (and bind) a DRAM tensor on the side that has a DM kernel.
    // Tensix producer reads from host-prefilled L1; Tensix consumer doesn't write DRAM.
    std::optional<MeshTensor> in_tensor;
    std::optional<MeshTensor> out_tensor;
    if (p.producer_type == M2PorCType::DM) {
        in_tensor = MeshTensor::allocate_on_device(
            mesh_device, side_tensor_spec(p.tensor_buffer_type, p.tensor_sharded, producer_block_pages));
    }
    if (p.consumer_type == M2PorCType::DM) {
        out_tensor = MeshTensor::allocate_on_device(
            mesh_device,
            side_tensor_spec(
                p.out_tensor_buffer_type.value_or(p.tensor_buffer_type),
                p.out_tensor_sharded.value_or(p.tensor_sharded),
                consumer_block_pages));
    }

    DataflowBufferSpec dfb_spec{
        .unique_id = DFB,
        .entry_size = p.entry_size,
        .num_entries = p.num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    const uint32_t num_entries_per_producer = (entries_per_core + p.num_producers - 1) / p.num_producers;
    const uint32_t num_entries_per_consumer =
        is_all ? entries_per_core : (entries_per_core + p.num_consumers - 1) / p.num_consumers;

    // Producer kernel
    KernelSpec producer;
    if (p.producer_type == M2PorCType::DM) {
        // A BLOCKED producer moves whole blocks; everyone else moves single entries.
        const char* producer_src = producer_blocked
                                       ? "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_blocked_producer.cpp"
                                       : "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_2_0.cpp";
        producer = make_dm_kernel(PRODUCER, producer_src, p.num_producers);
        if (p.use_temporaries) {
            producer.compiler_options = {.defines = {{"DFB_TEST_TEMPORARIES", "1"}}};
        }
        if (!p.producer_endpoint_define.empty()) {
            producer.compiler_options = {.defines = {{p.producer_endpoint_define, "1"}}};
        }
        producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
        if (p.producer_binds_out_tensor) {
            producer.tensor_bindings.push_back({.tensor_parameter_name = OUT_TENSOR, .accessor_name = "unused_tensor"});
        }
        producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
    } else {
        // Tensix producer: num_threads must match num_producers so total credits
        // posted = num_producers * num_entries_per_producer = entries_per_core.
        // A BLOCKED producer posts credits one block at a time.
        producer = make_compute_kernel(
            PRODUCER,
            (producer_blocked && !blocked_to_strided)
                ? "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_blocked_producer.cpp"
                : "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_producer_2_0.cpp",
            static_cast<uint8_t>(p.num_producers));
    }
    producer.dfb_bindings = {
        {.dfb_spec_name = DFB,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = p.pap,
         .block_size = producer_blocked ? p.block_size : 0u}};
    if (p.producer_on_trisc3) {
        use_sfpu_pipeline_for(producer, DFB, DFBEndpointType::PRODUCER);
    }
    // The BLOCKED kernels also take block_size.
    if (producer_blocked) {
        producer.compile_time_args = {
            {"num_entries_per_producer", num_entries_per_producer},
            {"block_size", p.block_size},
            {"entries_per_page", producer_block_pages ? p.block_size : 1u},
            {"implicit_sync", p.implicit_sync ? 1u : 0u}};
    } else {
        producer.compile_time_args = {
            {"num_entries_per_producer", num_entries_per_producer}, {"implicit_sync", p.implicit_sync ? 1u : 0u}};
    }
    if (p.producer_type == M2PorCType::TENSIX) {
        producer.compile_time_args.insert({"producer_on_trisc3", p.producer_on_trisc3 ? 1u : 0u});
        producer.compile_time_args.insert({"producer_stamp_base", k_dfb_producer_stamp_base});
    }

    // Consumer kernel
    KernelSpec consumer;
    if (p.consumer_type == M2PorCType::DM) {
        consumer = make_dm_kernel(
            CONSUMER,
            consumer_blocked ? "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_blocked_consumer.cpp"
                             : "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp",
            p.num_consumers);
        if (p.use_temporaries) {
            consumer.compiler_options = {.defines = {{"DFB_TEST_TEMPORARIES", "1"}}};
        }
        consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
        // "blocked_consumer" is the ALL-pattern flag, not BLOCKED.
        if (consumer_blocked) {
            consumer.compile_time_args = {
                {"num_entries_per_consumer", num_entries_per_consumer},
                {"block_size", p.block_size},
                {"entries_per_page", consumer_block_pages ? p.block_size : 1u},
                {"implicit_sync", consumer_implicit ? 1u : 0u}};
        } else {
            consumer.compile_time_args = {
                {"num_entries_per_consumer", num_entries_per_consumer},
                {"blocked_consumer", is_all ? 1u : 0u},
                {"implicit_sync", consumer_implicit ? 1u : 0u}};
        }
        consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
    } else {  // Tensix consumer
        consumer = make_compute_kernel(
            CONSUMER,
            "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_consumer_2_0.cpp",
            static_cast<uint8_t>(p.num_consumers));
        // The Tensix consumer needs no block_size arg; the kernel reads it from the ring. It does need
        // consumer_on_trisc3: the kernel runs on every TRISC, and only the consuming one hashes the entries.
        consumer.compile_time_args = {
            {"num_entries_per_consumer", num_entries_per_consumer},
            {"consumer_on_trisc3", p.consumer_on_trisc3 ? 1u : 0u}};
        consumer.runtime_arg_schema = {.runtime_arg_names = {"result_l1_addr"}};
    }
    consumer.dfb_bindings = {
        {.dfb_spec_name = DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = p.cap,
         .block_size = consumer_blocked ? p.block_size : 0u}};
    if (p.consumer_on_trisc3) {
        use_sfpu_pipeline_for(consumer, DFB, DFBEndpointType::CONSUMER);
    }

    // Config is arch-specific (the _2_0 kernels are the same either way). On WH/BH a DFB lowers to
    // a circular buffer and ValidateProgramSpec requires config_1xx on DM kernels, so mirror the
    // legacy driver -- DM producer -> RISCV_0, DM consumer -> RISCV_1/NOC_1, Tensix -> default
    // ComputeHardwareConfig. The make_*_kernel helpers set no config_1xx; override on WH/BH here
    // (only 1x1 explicit-sync cases reach WH/BH per the skip gate above).
    if (mesh_device.arch() == ARCH::QUASAR) {
        // Gen2 implicit-sync opt-out (#45160): only DM endpoints carry the per-kernel flag; for
        // ImplicitSyncFalse it keeps the host from programming implicit ISR/txn metadata over the
        // kernels' explicit credit-flow path. Tensix endpoints have no DM side.
        if (p.producer_type == M2PorCType::DM) {
            maybe_disable_implicit_sync(producer, p.implicit_sync, DFB);
        }
        if (p.consumer_type == M2PorCType::DM) {
            maybe_disable_implicit_sync(consumer, consumer_implicit, DFB);
        }
    } else {
        // WH/BH: config_1xx pins (WH/BH has no implicit sync, so no disable knob needed).
        if (p.producer_type == M2PorCType::DM) {
            producer.hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                    },
            };
        } else {
            producer.hw_config = ComputeHardwareConfig{};
        }
        if (p.consumer_type == M2PorCType::DM) {
            consumer.hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1,
                        .noc = NOC::NOC_1,
                    },
            };
        } else {
            consumer.hw_config = ComputeHardwareConfig{};
        }
    }

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER}, .target_nodes = node};

    std::vector<TensorParameter> tensor_params;
    if (in_tensor) {
        tensor_params.push_back({.unique_id = IN_TENSOR, .spec = in_tensor->tensor_spec()});
    }
    if (out_tensor) {
        tensor_params.push_back({.unique_id = OUT_TENSOR, .spec = out_tensor->tensor_spec()});
    }

    ProgramSpec spec{
        .name = "single_dfb_2_0",
        .kernels = {producer, consumer},
        .dataflow_buffers = {dfb_spec},
        .tensor_parameters = tensor_params,
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    if (p.producer_type == M2PorCType::DM) {
        params.kernel_run_args.push_back({
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", entries_per_core}}),
        });
    } else {
        params.kernel_run_args.push_back({.kernel = PRODUCER});
    }
    // Tensix consumer: hand it the L1 region it reports per-entry digests into (see the
    // verification block after LaunchProgram). Size it from the CTA compiled into the
    // kernel so the host region and dfb_t6_consumer_2_0.cpp indexing cannot drift.
    uint32_t digest_region_bytes = 0;
    if (p.consumer_type == M2PorCType::TENSIX) {
        const auto cta_num_entries_per_consumer = consumer.compile_time_args.get("num_entries_per_consumer");
        ASSERT_TRUE(cta_num_entries_per_consumer.has_value())
            << "Tensix consumer kernel must compile with num_entries_per_consumer";
        ASSERT_EQ(*cta_num_entries_per_consumer, num_entries_per_consumer)
            << "digest region must be sized from the same num_entries_per_consumer CTA the kernel compiles with";
        digest_region_bytes =
            dfb_tensix_digest_region_bytes(p.num_consumers, cta_num_entries_per_consumer->to_uint32());
    }
    const uint32_t digest_l1_addr =
        p.consumer_type == M2PorCType::TENSIX ? top_of_l1_scratch_addr(mesh_device, digest_region_bytes) : 0u;
    if (p.consumer_type == M2PorCType::DM) {
        params.kernel_run_args.push_back({
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", entries_per_core}}),
        });
    } else {
        params.kernel_run_args.push_back({
            .kernel = CONSUMER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"result_l1_addr", digest_l1_addr}}),
        });
    }
    if (in_tensor) {
        params.tensor_args.insert({IN_TENSOR, std::cref(*in_tensor)});
    }
    if (out_tensor) {
        params.tensor_args.insert({OUT_TENSOR, std::cref(*out_tensor)});
    }
    program.set_program_run_args(params);

    // Stimulus
    const uint32_t total_words = p.entry_size * entries_per_core / sizeof(uint32_t);
    auto input = tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 1000000, total_words);
    if (in_tensor) {
        slow_dispatch::WriteToBuffer(in_tensor->mesh_buffer(), input);
        m2_writeshard_barrier_uint32(mesh_device, *in_tensor, input);
    }

    // Checks the host's choice: block_banks is the DRAM bank count if the ring should be bank-major, else 1, and a side
    // moves one entry per NoC transaction only if its entry_transfers field says so.
    const auto dfb_impl = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle(DFB.get()));
    ASSERT_EQ(dfb_impl->block_banks, bank_major ? mesh_device.num_dram_channels() : 1);
    EXPECT_EQ(dfb_impl->producer_entry_transfers, p.producer_entry_transfers.value_or(false));
    EXPECT_EQ(dfb_impl->consumer_entry_transfers, p.consumer_entry_transfers.value_or(false));

    // For Tensix producer: host-prefill the DFB L1 ring with the input data so the
    // producer kernel (which only posts credits) has something for the consumer to read.
    //
    // The physical ring layout depends on stride_in_entries, which the finalize derives
    // from the consumer access pattern:
    //   STRIDED: stride = num_producers -> interleaved (slot = e*P + p), which is exactly
    //            linear page order, so an input[0..ring) copy is correct.
    //   ALL:     stride = 1 -> each producer owns a contiguous block (slot = p*E + e). The
    //            ALL consumer round-robins across the P blocks (drains slot (k%P)*E + k/P for
    //            the k-th entry), so producer p's e-th entry (input page e*P + p) must sit at
    //            slot p*E + e for the drained order to reconstruct the identity output. A
    //            linear copy only works for a single producer; with P>1 it drains a P-way
    //            transpose of the input.
    //   BLOCKED: linear page order as well, so the ALL transpose is skipped for a BLOCKED producer.
    //            In a bank-major ring each page then goes to the slot the ring keeps for it.
    if (p.producer_type == M2PorCType::TENSIX) {
        const uint32_t dfb_l1_addr =
            static_cast<uint32_t>(mesh_device.allocator()->get_base_allocator_addr(HalMemType::L1));
        const uint32_t wpe = p.entry_size / sizeof(uint32_t);
        const uint32_t ring_words = p.num_entries * wpe;
        std::vector<uint32_t> slice(ring_words, 0u);
        const uint32_t block = std::max<uint32_t>(p.block_size, 1u);
        for (uint32_t prod = 0; prod < p.num_producers; ++prod) {
            for (uint32_t e = 0; e < num_entries_per_producer; ++e) {
                const uint32_t page_id = e * p.num_producers + prod;
                if (page_id >= entries_per_core) {
                    break;
                }
                const uint32_t dst_slot = (is_all && !producer_blocked) ? (prod * num_entries_per_producer + e)
                                                                        : (e * p.num_producers + prod);
                // Ring-pressure: stop once the physical ring is full; later pages alias
                // back onto already-filled slots (the producer cycles them).
                if (dst_slot >= p.num_entries) {
                    break;
                }
                const uint32_t ring_pos = ::dfb::bank_major_entry(block, dfb_impl->block_banks, dst_slot);
                std::copy(
                    input.begin() + page_id * wpe, input.begin() + (page_id + 1) * wpe, slice.begin() + ring_pos * wpe);
            }
        }
        slow_dispatch::WriteToL1(mesh_device, CoreCoord(0, 0), dfb_l1_addr, slice);

        // The producing thread overwrites word 0 of every entry with its stamp, so every output page
        // must carry the stamp of the thread the host asked for.
        const uint32_t expected_stamp = k_dfb_producer_stamp_base + (p.producer_on_trisc3 ? 3u : 2u);
        for (uint32_t page_id = 0; page_id < entries_per_core; ++page_id) {
            input[page_id * wpe] = expected_stamp;
        }
    }

    // Seed the digest region so a slot the consumer never reached reads back as the
    // sentinel rather than as stale data from a previous test in the same binary.
    if (p.consumer_type == M2PorCType::TENSIX) {
        std::vector<uint32_t> sentinel(digest_region_bytes / sizeof(uint32_t), k_dfb_digest_sentinel);
        slow_dispatch::WriteToL1(mesh_device, CoreCoord(0, 0), digest_l1_addr, sentinel);
    }

    LaunchProgram(mesh_device, std::move(program));

    // Verify (DM consumer only — Tensix consumer doesn't write DRAM).
    if (p.consumer_type == M2PorCType::DM) {
        std::vector<uint32_t> output;
        slow_dispatch::ReadFromBuffer(out_tensor->mesh_buffer(), output);
        const uint32_t wpe = p.entry_size / sizeof(uint32_t);
        const std::string label = fmt::format(
            "{}→{} {}→{}",
            endpoint_name(p.producer_type),
            endpoint_name(p.consumer_type),
            access_pattern_name(p.pap),
            access_pattern_name(p.cap));
        if (p.oracle == M2Oracle::MULTISET) {
            // Mapping-independent check -- see M2Oracle. Each ring slot must be delivered exactly
            // reps times across the whole output, in any order. A consumer sub-stream that receives
            // no valid data shows up as output pages matching no input slot.
            const uint32_t reps = entries_per_core / p.num_entries;
            // Both preconditions of the oracle, asserted rather than assumed. It only holds for a
            // host-prefilled ring (TENSIX producer) whose slots the producer never rewrites, and only
            // when the stream is a whole number of ring-fills.
            ASSERT_EQ(p.producer_type, M2PorCType::TENSIX) << "MULTISET assumes a host-prefilled ring";
            ASSERT_EQ(entries_per_core % p.num_entries, 0u) << "MULTISET oracle needs whole ring-fills";
            ASSERT_EQ(output.size(), input.size());

            std::vector<int> match_of(entries_per_core, -1);
            std::vector<uint32_t> delivered(p.num_entries, 0u);
            uint32_t unmatched = 0;
            for (uint32_t t = 0; t < entries_per_core; ++t) {
                for (uint32_t src = 0; src < p.num_entries; ++src) {
                    if (std::equal(
                            input.begin() + src * wpe, input.begin() + (src + 1) * wpe, output.begin() + t * wpe)) {
                        match_of[t] = static_cast<int>(src);
                        break;
                    }
                }
                if (match_of[t] < 0) {
                    ++unmatched;
                } else {
                    ++delivered[match_of[t]];
                }
            }

            // Attribute failures to consumer sub-streams the way the STRIDED split assigns them, so
            // the "exactly num_consumers-of-N serviced" signature is visible rather than inferred.
            if (unmatched != 0) {
                std::vector<uint32_t> bad_per_residue(p.num_consumers, 0u);
                for (uint32_t t = 0; t < entries_per_core; ++t) {
                    if (match_of[t] < 0) {
                        ++bad_per_residue[t % p.num_consumers];
                    }
                }
                for (uint32_t c = 0; c < p.num_consumers; ++c) {
                    log_info(
                        tt::LogTest,
                        "  consumer residue {}: {} of {} output entries match no ring slot",
                        c,
                        bad_per_residue[c],
                        entries_per_core / p.num_consumers);
                }
            }

            EXPECT_EQ(unmatched, 0u) << "M2 MULTISET: " << unmatched << " of " << entries_per_core
                                     << " output entries match no ring slot";
            for (uint32_t src = 0; src < p.num_entries; ++src) {
                EXPECT_EQ(delivered[src], reps) << "M2 MULTISET: ring slot " << src << " delivered " << delivered[src]
                                                << " times, expected " << reps;
            }
            return;
        }
        // For Tensix→DM ring-pressure with STRIDED, each consumer reads ring slot
        // (c % num_entries), so expected output is the corresponding input slice.
        if (p.producer_type == M2PorCType::TENSIX && entries_per_core > p.num_entries &&
            p.cap == DFBAccessPattern::STRIDED) {
            std::vector<uint32_t> expected(input.size(), 0u);
            // Metal 2.0 STRIDED consumer slot allocation differs from legacy:
            // - Legacy: consumer c reads only slot c (formula (p % num_c) % num_entries)
            // - M2: consumer c reads slots {c, c+num_c, c+2*num_c, ...} interleaved
            //   across the ring. Diagnostic re-derived this formula by mapping
            //   output tile → input page (see TensixDMTest1xDFB_RingPressure_2Sx4S_2_0).
            // The resulting expected: output[p] = input[p % num_entries] (assumes
            // num_consumers divides num_entries cleanly, which is the case for the
            // 2Sx4S variant with 16-entry ring).
            for (uint32_t i = 0; i < entries_per_core; ++i) {
                const uint32_t ring_slot = i % p.num_entries;
                std::copy(
                    input.begin() + ring_slot * wpe, input.begin() + (ring_slot + 1) * wpe, expected.begin() + i * wpe);
            }
            // Diagnostic: identify which input page actually landed at each
            // output page. If the formula is off, this dump tells us the true
            // ring-slot → consumer mapping under Metal 2.0 so we can correct it.
            if (expected != output) {
                auto mm = std::mismatch(expected.begin(), expected.end(), output.begin());
                size_t first_diff = mm.first - expected.begin();
                if (first_diff < expected.size()) {
                    const size_t bad_tile = first_diff / wpe;
                    log_info(
                        tt::LogTest,
                        "M2 Tensix→DM ring-pressure: first mismatch at tile {} word {}. "
                        "expected=0x{:x} output=0x{:x}. Searching which input page produced this output:",
                        bad_tile,
                        first_diff % wpe,
                        expected[first_diff],
                        output[first_diff]);
                    log_output_provenance(input, output, wpe, p.num_entries, label);
                }
            }
            EXPECT_EQ(expected, output) << "M2 Tensix→DM ring-pressure mismatch";
        } else {
            // Every other configuration is an in-order round trip, so the output must equal the input.
            if (input != output) {
                log_output_provenance(input, output, wpe, p.num_entries, label);
            }
            EXPECT_EQ(input, output) << "M2 " << label << " identity mismatch";
        }
    }
    // DM→Tensix: the Tensix consumer writes no DRAM, so it reports an FNV-1a digest of each
    // entry it drained into L1 (see dfb_t6_consumer_2_0.cpp). Verifying it needs no new golden
    // machinery -- the delivery mapping is the one the DM consumer's identity check above
    // already relies on, read off that kernel's page_id:
    //   STRIDED: the k-th entry handed to consumer c is input page k*num_consumers + c
    //            (dfb_consumer_2_0.cpp writes it to exactly that page and we expect identity).
    //            The same holds with a BLOCKED producer: the ring is filled in page order and
    //            the STRIDED consumer still takes every num_consumers-th tile.
    //   ALL:     every consumer sees the whole stream in order, so the k-th entry is input
    //            page k (blocked_consumer writes page_id = tile_id, again with identity
    //            expected). ALL is the *simpler* case, not a harder one.
    //   BLOCKED: consumer c drains whole blocks c, c+C, c+2C, ... in order.
    // This checks the payload bytes and the per-consumer delivery order of every entry, which
    // is what the DM-consumer path gets from its DRAM readback.
    if (p.consumer_type == M2PorCType::TENSIX) {
        // Under STRIDED/BLOCKED each consumer drains num_entries_per_consumer entries unconditionally
        // (unlike the DM consumer, which breaks once page_id runs past the tensor), so an
        // indivisible split would mean waiting on entries no producer sends. default_num_entries
        // returns a multiple of lcm(P,C), so every config in the sweep divides.
        if (!is_all) {
            ASSERT_EQ(entries_per_core % p.num_consumers, 0u)
                << "M2 DM→Tensix STRIDED/BLOCKED: entries_per_core must divide across consumers";
        }
        if (consumer_blocked) {
            ASSERT_GT(p.block_size, 0u) << "M2 DM→Tensix BLOCKED consumer needs block_size";
            ASSERT_EQ(num_entries_per_consumer % p.block_size, 0u)
                << "M2 DM→Tensix BLOCKED: each consumer must drain whole blocks";
        }
        std::vector<uint32_t> digests;
        slow_dispatch::ReadFromL1(mesh_device, CoreCoord(0, 0), digest_l1_addr, digest_region_bytes, digests);
        const uint32_t wpe = p.entry_size / sizeof(uint32_t);
        for (uint32_t c = 0; c < p.num_consumers; ++c) {
            for (uint32_t k = 0; k < num_entries_per_consumer; ++k) {
                uint32_t page_id = 0;
                if (is_all) {
                    page_id = k;
                } else if (consumer_blocked) {
                    page_id = ((k / p.block_size) * p.num_consumers + c) * p.block_size + (k % p.block_size);
                } else {
                    page_id = k * p.num_consumers + c;
                }
                ASSERT_LT(page_id, entries_per_core);
                EXPECT_EQ(digests[c * num_entries_per_consumer + k], fnv1a_page_digest(input, page_id, wpe))
                    << "M2 DM→Tensix digest mismatch: consumer " << c << " drain index " << k
                    << " should have been input page " << page_id;
            }
        }
    }
}

inline void run_a1_blocked_pipeline(
    distributed::MeshDevice& mesh_device,
    DFBAccessPattern cap_in,
    uint32_t P,
    uint32_t block_size,
    uint32_t num_entries,
    bool implicit = false,
    bool block_pages = true) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 path is Quasar-only (Gen2Config)";
    }
    constexpr uint32_t entry_size = 2 * 32 * 32;  // bf16 tile = 2048 B
    const NodeCoord node{0, 0};
    block_pages = block_pages && implicit;

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, num_entries, DataType::BFLOAT16);
    auto in_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_dfb_side_tensor_spec(entry_size, num_entries, block_pages, block_size, DataType::BFLOAT16));
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Front half: P DM BLOCKED producers -> DFB_IN.
    auto producer = make_dm_kernel(
        PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_blocked_producer.cpp", static_cast<uint8_t>(P));
    producer.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::BLOCKED,
         .block_size = block_size}};
    producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
    producer.compile_time_args = {
        {"num_entries_per_producer", num_entries / P},
        {"block_size", block_size},
        {"entries_per_page", block_pages ? block_size : 1u},
        {"implicit_sync", implicit ? 1u : 0u}};
    producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    // Middle: one Tensix thread consumes DFB_IN with cap_in and copies each tile to DFB_OUT (STRIDED).
    auto compute =
        make_compute_kernel(COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_eltwise_copy_2_0.cpp");
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = cap_in,
         .block_size = (cap_in == DFBAccessPattern::BLOCKED) ? block_size : 0u},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    compute.compile_time_args = {{"per_core_tile_cnt", num_entries}};

    // Back half: DFB_OUT -> 1 DM STRIDED consumer -> DRAM.
    auto consumer = make_dm_kernel(CONSUMER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp");
    consumer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    consumer.compile_time_args = {
        {"num_entries_per_consumer", num_entries}, {"blocked_consumer", 0u}, {"implicit_sync", implicit ? 1u : 0u}};
    consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    if (!implicit) {
        disable_implicit_sync_for(producer, DFB_IN);
        disable_implicit_sync_for(consumer, DFB_OUT);
    }

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "a1_blocked_2_0",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = {dfb_in, dfb_out},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program(mesh_device, spec);
    // One DRAM page per tile on the implicit-sync BLOCKED producer makes the input ring bank-major.
    const auto dfb_in_impl = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("dfb_in"));
    EXPECT_EQ(dfb_in_impl->block_banks, implicit && !block_pages ? mesh_device.num_dram_channels() : 1);
    EXPECT_FALSE(dfb_in_impl->producer_entry_transfers);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    program.set_program_run_args(params);

    const uint32_t total_bytes = entry_size * num_entries;
    auto input = create_random_vector_of_bfloat16(total_bytes, 2.0f, 0xA1B1);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    const uint32_t wpe = entry_size / sizeof(uint32_t);
    const std::string label = fmt::format("A1 DM→Trisc BLOCKED→{}", access_pattern_name(cap_in));
    // Every pattern here is an in-order round trip, so the output must equal the input.
    if (input != output) {
        log_output_provenance(input, output, wpe, num_entries, label);
    }
    EXPECT_EQ(input, output) << label << " data mismatch (P=" << P << ")";
}

// Two DM BLOCKED readers, one per DRAM-interleaved operand -> Tensix matmul_block -> DM writer. With implicit sync and
// more than one DRAM bank, a block with more tiles than banks is out of page order, so the matmul looks each tile up.
inline void run_matmul_block_pipeline(
    distributed::MeshDevice& mesh_device,
    uint32_t rt,
    uint32_t ct,
    uint32_t kt,
    uint32_t num_blocks,
    bool implicit,
    bool transpose = false,
    uint32_t in0_tile_h = tt::constants::TILE_HEIGHT,
    uint32_t in1_tile_w = tt::constants::TILE_WIDTH) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 path is Quasar-only (Gen2Config)";
    }
    // bf16 tiles: in0 is in0_tile_h x 32, in1 is 32 x in1_tile_w (tiny tiles when below 32), out is the product.
    const Tile in0_tile({in0_tile_h, tt::constants::TILE_WIDTH});
    const Tile in1_tile({tt::constants::TILE_HEIGHT, in1_tile_w});
    const Tile out_tile({in0_tile_h, in1_tile_w});
    const uint32_t in0_entry = 2 * in0_tile.get_tile_hw();
    const uint32_t in1_entry = 2 * in1_tile.get_tile_hw();
    const uint32_t out_entry = 2 * out_tile.get_tile_hw();
    const NodeCoord node{0, 0};
    const uint32_t in0_block = rt * kt;
    const uint32_t in1_block = kt * ct;
    const uint32_t out_block = rt * ct;
    const uint32_t in0_tiles = num_blocks * in0_block;
    const uint32_t in1_tiles = num_blocks * in1_block;
    const uint32_t out_tiles = num_blocks * out_block;
    const uint32_t banks = static_cast<uint32_t>(mesh_device.num_dram_channels());

    auto in0_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_flat_dram_tensor_spec(in0_entry, in0_tiles, DataType::BFLOAT16));
    auto in1_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_flat_dram_tensor_spec(in1_entry, in1_tiles, DataType::BFLOAT16));
    auto out_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_flat_dram_tensor_spec(out_entry, out_tiles, DataType::BFLOAT16));

    const DFBSpecName DFB_IN0{"dfb_in0"};
    const DFBSpecName DFB_IN1{"dfb_in1"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName READER0{"reader0"};
    const KernelSpecName READER1{"reader1"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN0_TENSOR{"in0_tensor"};
    const TensorParamName IN1_TENSOR{"in1_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    // Each ring holds the whole stream.
    DataflowBufferSpec dfb_in0{
        .unique_id = DFB_IN0,
        .entry_size = in0_entry,
        .num_entries = in0_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = in0_tile,
    };
    DataflowBufferSpec dfb_in1{
        .unique_id = DFB_IN1,
        .entry_size = in1_entry,
        .num_entries = in1_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = in1_tile,
    };
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = out_entry,
        .num_entries = out_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = out_tile,
    };

    // One reader per operand, so each reader binds only the tensor its DFB is filled from.
    const auto make_reader = [&](const KernelSpecName& name,
                                 const DFBSpecName& dfb,
                                 const TensorParamName& tensor,
                                 uint32_t block,
                                 uint32_t tiles) {
        auto reader = make_dm_kernel(name, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_blocked_producer.cpp");
        reader.dfb_bindings = {
            {.dfb_spec_name = dfb,
             .accessor_name = "out",
             .endpoint_type = DFBEndpointType::PRODUCER,
             .access_pattern = DFBAccessPattern::BLOCKED,
             .block_size = block}};
        reader.tensor_bindings = {{.tensor_parameter_name = tensor, .accessor_name = "src_tensor"}};
        reader.compile_time_args = {
            {"num_entries_per_producer", tiles},
            {"block_size", block},
            {"entries_per_page", 1u},
            {"implicit_sync", implicit ? 1u : 0u}};
        reader.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};
        return reader;
    };
    auto reader0 = make_reader(READER0, DFB_IN0, IN0_TENSOR, in0_block, in0_tiles);
    auto reader1 = make_reader(READER1, DFB_IN1, IN1_TENSOR, in1_block, in1_tiles);

    auto compute =
        make_compute_kernel(COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_matmul_block_2_0.cpp");
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN0,
         .accessor_name = "in0",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::BLOCKED,
         .block_size = in0_block},
        {.dfb_spec_name = DFB_IN1,
         .accessor_name = "in1",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::BLOCKED,
         .block_size = in1_block},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    compute.compile_time_args = {
        {"rt_dim", rt}, {"ct_dim", ct}, {"kt_dim", kt}, {"num_blocks", num_blocks}, {"transpose", transpose ? 1u : 0u}};

    auto writer = make_dm_kernel(WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp");
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    writer.compile_time_args = {
        {"num_entries_per_consumer", out_tiles}, {"blocked_consumer", 0u}, {"implicit_sync", implicit ? 1u : 0u}};
    writer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    if (!implicit) {
        disable_implicit_sync_for(reader0, DFB_IN0);
        disable_implicit_sync_for(reader1, DFB_IN1);
        disable_implicit_sync_for(writer, DFB_OUT);
    }

    WorkUnitSpec wu{.name = "wu", .kernels = {READER0, READER1, WRITER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "matmul_block_2_0",
        .kernels = {reader0, reader1, writer, compute},
        .dataflow_buffers = {dfb_in0, dfb_in1, dfb_out},
        .tensor_parameters =
            {
                {.unique_id = IN0_TENSOR, .spec = in0_tensor.tensor_spec()},
                {.unique_id = IN1_TENSOR, .spec = in1_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program(mesh_device, spec);

    // The host's layout choice: with implicit sync each operand ring is bank-major and its block moves in one
    // transaction per DRAM bank; with explicit sync both keep page order.
    program.impl().finalize_dataflow_buffer_configs();
    const auto in0_impl = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("dfb_in0"));
    const auto in1_impl = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("dfb_in1"));
    EXPECT_EQ(in0_impl->block_banks, implicit ? banks : 1u);
    EXPECT_EQ(in1_impl->block_banks, implicit ? banks : 1u);
    const bool in0_permuted = implicit && banks > 1 && in0_block > banks;
    const bool in1_permuted = implicit && banks > 1 && in1_block > banks;

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER0,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", in0_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER1,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", in1_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", out_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {IN0_TENSOR, std::cref(in0_tensor)}, {IN1_TENSOR, std::cref(in1_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    program.set_program_run_args(params);

    // Inputs in [-1, 1] in face-major tile order, the order the device reads; the expected output uses the bf16 values.
    const auto packed0 = tt::test_utils::generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        bfloat16(-1.0f), bfloat16(1.0f), in0_tiles * in0_tile.get_tile_hw(), /*seed=*/0);
    const auto packed1 = tt::test_utils::generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        bfloat16(-1.0f), bfloat16(1.0f), in1_tiles * in1_tile.get_tile_hw(), /*seed=*/1);
    const std::vector<float> in0_floats = tt::test_utils::bf16_to_floats(packed0);
    const std::vector<float> in1_floats = tt::test_utils::bf16_to_floats(packed1);
    slow_dispatch::WriteToBuffer(in0_tensor.mesh_buffer(), packed0);
    m2_writeshard_barrier_uint32(mesh_device, in0_tensor, packed0);
    slow_dispatch::WriteToBuffer(in1_tensor.mesh_buffer(), packed1);
    m2_writeshard_barrier_uint32(mesh_device, in1_tensor, packed1);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
    const std::vector<float> out_floats = tt::test_utils::bf16_to_floats(output);

    // The matmul's transpose flag transposes each in1 tile, so the expected output uses in1 with every tile transposed.
    std::vector<float> in1_expected = in1_floats;
    if (transpose) {
        ASSERT_EQ(in1_tile_w, tt::constants::TILE_WIDTH) << "matmul transposes only a full in1 tile";
        for (uint32_t tile = 0; tile < in1_tiles; ++tile) {
            const size_t off = tile * tt::constants::TILE_HW;
            for (uint32_t row = 0; row < tt::constants::TILE_HEIGHT; ++row) {
                for (uint32_t col = 0; col < tt::constants::TILE_WIDTH; ++col) {
                    in1_expected[off + tt::test_utils::byte_tile_face_major_index(col, row)] =
                        in1_floats[off + tt::test_utils::byte_tile_face_major_index(row, col)];
                }
            }
        }
    }
    std::vector<float> expected;
    expected.reserve(out_tiles * out_tile.get_tile_hw());
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const std::vector<float> a(
            in0_floats.begin() + b * in0_block * in0_tile.get_tile_hw(),
            in0_floats.begin() + (b + 1) * in0_block * in0_tile.get_tile_hw());
        const std::vector<float> bb(
            in1_expected.begin() + b * in1_block * in1_tile.get_tile_hw(),
            in1_expected.begin() + (b + 1) * in1_block * in1_tile.get_tile_hw());
        const std::vector<float> e = tt::test_utils::make_expected_matmul(a, bb, rt, kt, ct, in0_tile_h, in1_tile_w);
        expected.insert(expected.end(), e.begin(), e.end());
    }
    ASSERT_EQ(out_floats.size(), expected.size());
    const std::string label = fmt::format(
        "matmul_block rt={} ct={} kt={} blocks={} {}{} (in0 {}, in1 {})",
        rt,
        ct,
        kt,
        num_blocks,
        implicit ? "implicit" : "explicit",
        transpose ? " transposed" : "",
        in0_permuted ? "bank-major" : "page order",
        in1_permuted ? "bank-major" : "page order");
    int argfail = -1;
    const bool close = tt::test_utils::is_close_vectors<float>(
        out_floats, expected, [](float a, float b) { return tt::test_utils::is_close(a, b, 0.05f, 0.2f); }, &argfail);
    EXPECT_TRUE(close) << label << ": first mismatch at element " << argfail << " (tile "
                       << argfail / static_cast<int>(out_tile.get_tile_hw()) << "): got "
                       << out_floats[std::max(argfail, 0)] << " expected " << expected[std::max(argfail, 0)];
    EXPECT_TRUE(tt::test_utils::check_pcc(out_floats, expected, 0.99)) << label << ": PCC below 0.99";
}

// 1 DM STRIDED producer -> P Tensix copy threads -> BLOCKED output ring -> C DM ALL consumers.
// Thread p copies input tiles p, p+P, ... into whole output blocks, so output block g is the
// (g / P)-th block packed by thread g % P. Every ALL consumer writes back the whole ring.
inline void run_tensix_blocked_out_pipeline(
    distributed::MeshDevice& mesh_device,
    uint32_t P,
    uint32_t C,
    uint32_t block_size,
    uint32_t num_entries,
    bool implicit = false) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 path is Quasar-only (Gen2Config)";
    }
    TT_FATAL(num_entries % (P * block_size) == 0, "num_entries must be a whole number of blocks per producer");
    TT_FATAL(
        !implicit || num_entries % (C * block_size) == 0, "num_entries must be a whole number of blocks per consumer");
    constexpr uint32_t entry_size = 2 * 32 * 32;  // bf16 tile = 2048 B
    const NodeCoord node{0, 0};

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, num_entries, DataType::BFLOAT16);
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b};
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b};

    // 1 STRIDED DM producer -> DFB_IN.
    auto producer = make_dm_kernel(
        PRODUCER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_2_0.cpp", /*num_threads=*/1);
    producer.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
    producer.compile_time_args = {{"num_entries_per_producer", num_entries}, {"implicit_sync", 0u}};
    producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    // P compute threads: STRIDED consumers of DFB_IN, BLOCKED producers of DFB_OUT.
    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_eltwise_copy_2_0.cpp", static_cast<uint8_t>(P));
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::BLOCKED,
         .block_size = block_size},
    };
    compute.compile_time_args = {{"per_core_tile_cnt", num_entries / P}};

    // With explicit sync, C DM ALL consumers each write every page. With implicit sync, C DM BLOCKED consumers split
    // the blocks (consumer c writes blocks c, c+C, ...), and the output is the same.
    auto consumer = make_dm_kernel(
        CONSUMER,
        implicit ? "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_blocked_consumer.cpp"
                 : "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp",
        static_cast<uint8_t>(C));
    consumer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = implicit ? DFBAccessPattern::BLOCKED : DFBAccessPattern::ALL,
         .block_size = implicit ? block_size : 0u}};
    consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    if (implicit) {
        consumer.compile_time_args = {
            {"num_entries_per_consumer", num_entries / C},
            {"block_size", block_size},
            {"entries_per_page", 1u},
            {"implicit_sync", 1u}};
    } else {
        // blocked_consumer is the ALL-pattern flag, not BLOCKED.
        consumer.compile_time_args = {
            {"num_entries_per_consumer", num_entries}, {"blocked_consumer", 1u}, {"implicit_sync", 0u}};
    }
    consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    disable_implicit_sync_for(producer, DFB_IN);
    if (!implicit) {
        disable_implicit_sync_for(consumer, DFB_OUT);
    }

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "tensix_blocked_out_2_0",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = {dfb_in, dfb_out},
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
        .work_units = {wu},
    };
    Program program(mesh_device, spec);
    // The implicit-sync BLOCKED DM consumers write one DRAM page per tile, so the output ring is bank-major.
    const auto dfb_out_impl = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("dfb_out"));
    EXPECT_EQ(dfb_out_impl->block_banks, implicit ? mesh_device.num_dram_channels() : 1);
    EXPECT_FALSE(dfb_out_impl->consumer_entry_transfers);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}})},
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}})},
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    program.set_program_run_args(params);

    const uint32_t total_bytes = entry_size * num_entries;
    auto input = create_random_vector_of_bfloat16(total_bytes, 2.0f, 0xB10C);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    const uint32_t wpe = entry_size / sizeof(uint32_t);
    const uint32_t bs = block_size;
    std::vector<uint32_t> expected(input.size(), 0u);
    for (uint32_t r = 0; r < num_entries; ++r) {
        const uint32_t g = r / bs, m = r % bs;
        const uint32_t p = g % P, j = g / P;
        const uint32_t src = p + (j * bs + m) * P;
        std::copy(input.begin() + src * wpe, input.begin() + (src + 1) * wpe, expected.begin() + r * wpe);
    }
    if (expected != output) {
        log_output_provenance(
            input, output, wpe, num_entries, fmt::format("Tensix BLOCKED->ALL P={} C={} bs={}", P, C, bs));
    }
    EXPECT_EQ(expected, output) << "Tensix BLOCKED producer -> DM ALL consumers data mismatch (P=" << P << ", C=" << C
                                << ", bs=" << bs << ")";
}

inline void run_a1_fanout_blocked_pipeline(
    distributed::MeshDevice& mesh_device,
    uint32_t C,
    uint32_t block_size,
    uint32_t num_entries,
    bool implicit = false,
    DFBAccessPattern cap_in = DFBAccessPattern::BLOCKED,
    DFBAccessPattern pap_in = DFBAccessPattern::BLOCKED,
    bool block_pages = true) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 path is Quasar-only (Gen2Config)";
    }
    block_pages = block_pages && implicit && pap_in == DFBAccessPattern::BLOCKED;
    // RUN WITH TT_METAL_WATCHER=1: without watcher polling, C>1 Tensix consumers hit a multi-thread coherence race.
    if (!MetalContext::instance().rtoptions().get_watcher_enabled()) {
        GTEST_SKIP() << "A1 fan-out needs the watcher (TT_METAL_WATCHER=1): multi-thread coherence race";
    }
    constexpr uint32_t entry_size = 2 * 32 * 32;  // bf16 tile = 2048 B
    const NodeCoord node{0, 0};

    const auto tensor_spec = make_flat_dram_tensor_spec(entry_size, num_entries, DataType::BFLOAT16);
    auto in_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_dfb_side_tensor_spec(entry_size, num_entries, block_pages, block_size, DataType::BFLOAT16));
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b};
    DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b};

    const bool prod_blocked = pap_in == DFBAccessPattern::BLOCKED;
    auto producer = make_dm_kernel(
        PRODUCER,
        prod_blocked ? "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_blocked_producer.cpp"
                     : "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_producer_2_0.cpp",
        /*num_threads=*/1);
    producer.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = pap_in,
         .block_size = prod_blocked ? block_size : 0u}};
    producer.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}};
    if (prod_blocked) {
        producer.compile_time_args = {
            {"num_entries_per_producer", num_entries},
            {"block_size", block_size},
            {"entries_per_page", block_pages ? block_size : 1u},
            {"implicit_sync", implicit ? 1u : 0u}};
    } else {
        producer.compile_time_args = {{"num_entries_per_producer", num_entries}, {"implicit_sync", implicit ? 1u : 0u}};
    }
    producer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_eltwise_copy_2_0.cpp", static_cast<uint8_t>(C));
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = cap_in,
         .block_size = (cap_in == DFBAccessPattern::BLOCKED) ? block_size : 0u},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    compute.compile_time_args = {{"per_core_tile_cnt", num_entries / C}};

    auto consumer = make_dm_kernel(
        CONSUMER, "tests/tt_metal/tt_metal/test_kernels/dataflow/dfb_consumer_2_0.cpp", /*num_threads=*/1);
    consumer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED}};
    consumer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}};
    consumer.compile_time_args = {
        {"num_entries_per_consumer", num_entries}, {"blocked_consumer", 0u}, {"implicit_sync", implicit ? 1u : 0u}};
    consumer.runtime_arg_schema = {.runtime_arg_names = {"chunk_offset", "entries_per_core"}};

    if (!implicit) {
        disable_implicit_sync_for(producer, DFB_IN);
        disable_implicit_sync_for(consumer, DFB_OUT);
    }

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "a1_sym_2_0",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = {dfb_in, dfb_out},
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
        .work_units = {wu},
    };
    Program program(mesh_device, spec);
    // One DRAM page per tile on an implicit-sync BLOCKED producer makes the input ring bank-major.
    const auto dfb_in_impl = program.impl().get_dataflow_buffer(program.impl().get_dfb_handle("dfb_in"));
    const bool bank_major = implicit && pap_in == DFBAccessPattern::BLOCKED && !block_pages;
    EXPECT_EQ(dfb_in_impl->block_banks, bank_major ? mesh_device.num_dram_channels() : 1);
    EXPECT_FALSE(dfb_in_impl->producer_entry_transfers);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = PRODUCER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}})},
        ProgramRunArgs::KernelRunArgs{
            .kernel = CONSUMER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", num_entries}})},
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    program.set_program_run_args(params);

    const uint32_t total_bytes = entry_size * num_entries;
    auto input = create_random_vector_of_bfloat16(total_bytes, 2.0f, 0xA1C1);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    const uint32_t wpe = entry_size / sizeof(uint32_t);
    const uint32_t bs = block_size;
    std::vector<uint32_t> expected(input.size(), 0u);
    for (uint32_t r = 0; r < num_entries; ++r) {
        const uint32_t c = r % C;
        const uint32_t m = r / C;
        // The input page Tensix consumer c took as its m-th tile: whole blocks when BLOCKED,
        // the identity when STRIDED.
        const uint32_t src = (cap_in == DFBAccessPattern::BLOCKED) ? ((c + (m / bs) * C) * bs + (m % bs)) : r;
        std::copy(input.begin() + src * wpe, input.begin() + (src + 1) * wpe, expected.begin() + r * wpe);
    }
    if (expected != output) {
        log_output_provenance(input, output, wpe, num_entries, fmt::format("A1-fanout BLOCKED C={}", C));
    }
    EXPECT_EQ(expected, output) << "A1-fanout multi-Tensix-consumer BLOCKED data mismatch (C=" << C << ")";
}

// Metal 2.0 intra-Tensix self-loop harness
inline void run_intra_tensix_dfb_program_2_0(
    distributed::MeshDevice& mesh_device, uint32_t entry_size, uint32_t num_threads) {
    if (mesh_device.arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "M2 INTRA test is Quasar-only";
    }

    constexpr uint32_t num_entries = 16;  // matches legacy
    TT_FATAL(num_entries % num_threads == 0, "num_entries must be divisible by num_threads");
    const uint32_t entries_per_neo = num_entries / num_threads;
    const uint32_t words_per_entry = entry_size / sizeof(uint32_t);
    const uint32_t total_bytes = num_entries * entry_size;

    const DFBSpecName DFB{"intra_dfb"};
    const KernelSpecName COMPUTE{"compute"};

    DataflowBufferSpec dfb_spec{
        .unique_id = DFB,
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // Compute kernel binds the same DFB as both PRODUCER ("out") and CONSUMER
    // ("in"). M2 infers INTRA scope. Names MUST differ: using the same name for
    // both endpoints causes M2 to only wire one Neo's slice, leaving the others'
    // L1 untouched. No tensor_bindings (TRISC compute kernels can't include
    // tensor_accessor.h transitively). Matches the working
    // run_intra_tensix_dfb_program pattern in main's test_dataflow_buffer.cpp.
    auto compute =
        make_compute_kernel(COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/dfb_t6_intra_2_0.cpp", num_threads);
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB,
         .accessor_name = "out",
         .endpoint_type = DFBEndpointType::PRODUCER,
         .access_pattern = DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB,
         .accessor_name = "in",
         .endpoint_type = DFBEndpointType::CONSUMER,
         .access_pattern = DFBAccessPattern::STRIDED},
    };
    compute.compile_time_args = {{"entries_per_neo", entries_per_neo}, {"words_per_entry", words_per_entry}};

    // target_nodes MUST be a NodeRangeSet (not a bare NodeCoord) to match the
    // working legacy M2 helper on main (run_intra_tensix_dfb_program). With a
    // bare NodeCoord the framework takes a different scheduling path that
    // exposes a PACK/UNPACK write race for some Neos' L1 slices.
    const NodeRangeSet node_set{NodeRange{NodeCoord{0, 0}, NodeCoord{0, 0}}};
    ProgramSpec spec{
        .name = "intra_tensix_2_0",
        .kernels = {compute},
        .dataflow_buffers = {dfb_spec},
        .tensor_parameters = {},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {COMPUTE}, .target_nodes = node_set}},
    };

    Program program(mesh_device, spec);

    // Kernel has no runtime args; pass kernel_spec_name only (matches legacy
    // pattern in main's run_intra_tensix_dfb_program).
    ProgramRunArgs params;
    params.kernel_run_args = {{.kernel = COMPUTE}};
    program.set_program_run_args(params);

    // DFB is the first L1 allocation in the program → lands at the base L1
    // allocator address. Same trick the legacy intra test uses.
    const uint32_t dfb_l1_addr =
        static_cast<uint32_t>(mesh_device.allocator()->get_base_allocator_addr(HalMemType::L1));

    auto input = tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 100, total_bytes / sizeof(uint32_t));
    slow_dispatch::WriteToL1(mesh_device, CoreCoord(0, 0), dfb_l1_addr, input);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> expected(input.size());
    std::transform(input.begin(), input.end(), expected.begin(), [](uint32_t v) { return v + 2; });
    std::vector<uint32_t> output;
    slow_dispatch::ReadFromL1(mesh_device, CoreCoord(0, 0), dfb_l1_addr, total_bytes, output);
    EXPECT_EQ(expected, output) << "M2 intra-tensix DFB +2 per word mismatch (num_threads=" << num_threads << ")";
}

}  // namespace tt::tt_metal
