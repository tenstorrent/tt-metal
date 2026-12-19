// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul native launch: the types a planned call hands to the device operation.
//
// The planner and the program builders stay in Python (ttnn/ttnn/_experimental/automatmul): they price every
// candidate from first principles and emit, once per call signature, the fully resolved program(s) of the pick. This
// op takes those programs as data (LaunchSpec) and owns everything that happens per call: the signature lookup, the
// output allocation, the program cache, and the patching of the io tensor addresses.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "automatmul_program_config.hpp"
#include "automatmul_weight_layout.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::automatmul {

// The io tensors of an automatmul program, in order: activation, weight, output; the fused MLP: activation, gate / up
// weight, down weight, hidden, output (_mlp's [x, W_gu, W_down, hidden, y]). The output is always the last.
// the most io tensors a program has (slot indices are checked against it). GCL4 (C8): io kIoChunk1.. are a 2D
// program's further output chunks (io_of_chunk, automatmul_weight_layout.hpp); the next io index is kIoAfterChunks.
// GCL5 (C9): + the fused addcmul's a / b at io kIoTern / + 1 (kIoTern = kIoAfterChunks); GCL4 (two-tensor input): +
// the activation's K suffix at io kIoKspl (= kIoTern + 2)
inline constexpr uint32_t kNumIo = kIoKspl + 1;

// A common runtime arg of kernel `kernel` that holds io tensor `io`'s address (+ offset). The arg-table kernels
// (kernels/amm_args.h) carry [.., row address, io0, io1, io2] as common args: three such slots each.
struct CommonSlot {
    uint32_t kernel = 0;
    uint32_t index = 0;
    uint32_t io = 0;
    uint32_t offset = 0;
};

// A per-core runtime arg that holds io tensor `io`'s address (+ offset): kernels the arg tables could not take
// (non-wrappable source, or a full table store) keep per-core args, patched here per call.
struct CoreSlot {
    uint32_t kernel = 0;
    tt::tt_metal::CoreCoord core;
    uint32_t index = 0;
    uint32_t io = 0;
    uint32_t offset = 0;
};

// One program of a planned call: the descriptor exactly as the Python builder made it (after the arg-table
// conversion), and where the io addresses go. Immutable once built; shared by every call with the signature.
struct LaunchSpec {
    LaunchSpec(
        tt::tt_metal::ProgramDescriptor program, std::vector<CommonSlot> common_slots, std::vector<CoreSlot> core_slots);

    tt::tt_metal::ProgramDescriptor program;
    std::vector<CommonSlot> common_slots;
    std::vector<CoreSlot> core_slots;
    // Program-cache key: the descriptor's structural hash plus every runtime-arg value that is not an io slot
    // (unlike generic_op, a cache hit here patches only the io slots, so every other value must be in the key).
    uint64_t hash = 0;
};

// Per-die programs of one call (the fused collectives: fabric connections, eth channels and neighbour cores differ
// per die; _dispatch.MeshLauncher's non-SPMD case): one LaunchSpec per mesh coordinate range.
struct MeshLaunchSpec {
    std::vector<std::pair<ttnn::MeshCoordinateRange, std::shared_ptr<const LaunchSpec>>> programs;
    uint64_t hash = 0;
    explicit MeshLaunchSpec(std::vector<std::pair<ttnn::MeshCoordinateRange, std::shared_ptr<const LaunchSpec>>> p);
};

// A program a C++ factory builds from a config (no Python descriptor): BANDS, one 2D chunk, or ROWS.
using NativeConfig = std::variant<
    AutomatmulBandsProgramConfig,
    Automatmul2DChunk,
    AutomatmulRowsProgramConfig,
    AutomatmulGatherProgramConfig,
    Automatmul1DProgramConfig,
    AutomatmulMlpProgramConfig>;
struct NativeLaunch {
    NativeConfig config;
    std::shared_ptr<const WeightLayout> weight;  // the weight's strip layout and die geometry
    uint64_t weight_hash = 0;                    // content hash of *weight
    std::shared_ptr<const WeightLayout> weight2;  // the fused MLP's down weight (phase B)
    uint64_t weight2_hash = 0;
    Epilogue epi;                                // final activation key (act_variant applied) and output dtype
    std::optional<uint32_t> cb_room;
    std::string kernel_dir;
    bool arg_tables = true;  // per-core args into the L1 table store (else per-core runtime args)
    // FAB (DESIGN.md 2.41 item 4): built for a fabric-enabled multi-device mesh: every NoC1 DRAM read <= 1 KiB per
    // command (AMM_RD1 on the NoC1 kernels, checked at launch with the routers' acked NoC1 writes counted); in the key
    bool fabric = false;
};

struct AutomatmulParams {
    // Either a planned descriptor (spec) or a native factory launch (bands). The spec is not owned: the caller (a
    // Handle entry or a Python LaunchSpec object) keeps it alive for the launch; the cached Program never keeps it.
    const LaunchSpec* spec = nullptr;
    const MeshLaunchSpec* mesh_spec = nullptr;
    std::optional<NativeLaunch> native;
    uint64_t hash = 0;

    static constexpr auto attribute_names = std::forward_as_tuple("hash");
    auto attribute_values() const { return std::forward_as_tuple(hash); }
};

// The output is allocated by the caller (once per call, shared by a call's launches: 2D runs several programs into
// one output).
struct AutomatmulInputs {
    const Tensor& a;
    const Tensor& w;
    const Tensor& output;
    std::optional<Tensor> w2;      // the fused MLP's down weight
    std::optional<Tensor> hidden;  // the fused MLP's hidden activation (L1, allocated per call by automatmul_mlp)
    std::optional<Tensor> bias;    // NAT: a fused bias (io index 3, after the output)
    std::optional<Tensor> sparsity;  // NWT R1: sparse_matmul's mask or index row (io index 4)
    std::vector<Tensor> outs;        // GCL4 (C8): output chunks 1.. (io_of_chunk(1)..; chunk 0 is `output`)
    std::optional<Tensor> tern_a;    // GCL5 (C9): the fused addcmul's a (io kIoTern)
    std::optional<Tensor> tern_b;    // and b (io kIoTern + 1)
    std::optional<Tensor> a2;        // GCL4 (two-tensor input): the activation's K suffix (io kIoKspl; Epilogue::kspl)
};

}  // namespace ttnn::experimental::prim::automatmul
