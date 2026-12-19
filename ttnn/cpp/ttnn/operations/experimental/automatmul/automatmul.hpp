// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// ttnn.experimental.automatmul, native launch path.
//
// Per call signature the Python planner runs once and hands its programs to a Handle (one per weight). Every later
// call with that signature is Handle::run: a key compare, the output allocation and one device-operation launch per
// planned program, all in C++ (no Python planner, no environment reads, no descriptor copies).

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "device/automatmul_device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::automatmul {

using LaunchSpec = ttnn::experimental::prim::automatmul::LaunchSpec;
using LaunchSpecs = std::vector<std::shared_ptr<const LaunchSpec>>;

// What a planned call depends on besides the weight (the Python call cache's key, automatmul/__init__.py _call_key).
struct CallKey {
    ttnn::Shape shape;
    tt::tt_metal::DataType dtype{};
    tt::tt_metal::Layout layout{};
    uint32_t tile_h = 0;
    tt::tt_metal::MemoryConfig a_mc;
    std::optional<tt::tt_metal::MemoryConfig> out_mc;
    bool preallocated = false;
    std::string activation;
    std::optional<tt::tt_metal::DataType> out_dtype;

    bool operator==(const CallKey&) const = default;
};

CallKey make_key(
    const Tensor& a,
    const std::optional<tt::tt_metal::MemoryConfig>& out_mc,
    bool preallocated,
    const std::string& activation,
    const std::optional<tt::tt_metal::DataType>& out_dtype);

// Process-wide generation: the Python side bumps it whenever a debug hook, switch or newly seen die may change plans
// (automatmul._dispatch.ENV_GEN). Entries of an older generation miss.
uint64_t generation();

// a tensor dtype as the kernels' dtype (bf16 / fp32 / bf8 / bf4; anything else throws std::invalid_argument)
ttnn::experimental::prim::automatmul::Dt dt_of(tt::tt_metal::DataType d);
// a requested output dtype (nullopt: bf16, the low-level entries' default)
ttnn::experimental::prim::automatmul::Dt odt_of(const std::optional<tt::tt_metal::DataType>& d);
tt::tt_metal::DataType data_type_of(ttnn::experimental::prim::automatmul::Dt d);
void bump_generation();
// FAB (DESIGN.md 2.41 item 4): the fabric bit of a call on `d`: fabric enabled (GetFabricConfig != DISABLED) on a mesh of
// more than one device; debug hook FABRIC_BIT=1 forces it on (offline audit, A / B on one die: the safe direction)
bool fabric_enabled(const ttnn::MeshDevice* d);

// Run a planned call: allocate the output (unless preallocated) and launch each program into it.
Tensor launch(
    const Tensor& a,
    const Tensor& w,
    const LaunchSpecs& launches,
    const tt::tt_metal::TensorSpec& out_spec,
    const std::optional<Tensor>& output = std::nullopt);

// The BANDS program built by the C++ factory (config from the caller: the Python planner today, the C++ planner
// later). Allocates the output (unless given) and launches.
tt::tt_metal::TensorSpec bands_output_spec(
    const Tensor& a,
    const ttnn::experimental::prim::automatmul::WeightLayout& w,
    const ttnn::experimental::prim::automatmul::Epilogue& epi,
    uint32_t plan_tile_h,
    tt::tt_metal::BufferType out_buffer,
    bool rm = false);

Tensor automatmul_bands(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::AutomatmulBandsProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output = std::nullopt,
    bool arg_tables = true,
    const std::optional<Tensor>& bias = std::nullopt,  // NAT: a fused bias (io 3)
    uint32_t koff = 0,                                 // NAT5: in0_column_offset in tiles, of a ktf-tile-wide input
    uint32_t ktf = 0,
    bool rm = false);  // NAT17 (NAT13-2): a row-major output

// A 2D multicast call: its chunks (consecutive programs, one output) built by the C++ factory.
Tensor automatmul_2d(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const std::vector<ttnn::experimental::prim::automatmul::Automatmul2DChunk>& chunks,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output = std::nullopt,
    bool arg_tables = true,
    const std::optional<Tensor>& bias = std::nullopt,  // NAT: a fused bias (io 3)
    bool transpose_a = false,   // NAT-4: a is [..., K, M] (the output [..., M, N])
    uint32_t koff = 0,          // NAT5: in0_column_offset in tiles, of an activation ktf tiles wide (0: none)
    uint32_t ktf = 0,
    // GCL4 (C8): the output as nchunks equal column chunks, each its own tensor (tt-metal's chunks), returned in
    // chunk_outs (the result is chunk 0); no preallocated output
    uint32_t nchunks = 1,
    std::vector<Tensor>* chunk_outs = nullptr,
    bool rm = false,  // NAT12b: a row-major output (untilize pass + row-page writers)
    // GCL5 (C9): the fused addcmul's a / b (io kIoTern / + 1) and s (fp32 bits); b one row when its rows are 1
    const std::optional<Tensor>& tern_a = std::nullopt,
    const std::optional<Tensor>& tern_b = std::nullopt,
    uint32_t tern_sc = 0x3f800000u,
    // GCL4 (two-tensor input): a is the K prefix (whole tiles) and a2 the K suffix (io kIoKspl), read by automatmul's in0
    // sender (Epilogue::kspl = a's K tiles)
    const std::optional<Tensor>& a2 = std::nullopt);

// A ROWS call built by the C++ factory.
Tensor automatmul_rows(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::AutomatmulRowsProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output = std::nullopt,
    bool arg_tables = true,
    const std::optional<Tensor>& bias = std::nullopt,  // NAT5: a fused row bias (wdist / compute.cpp AMM_BIAS)
    uint32_t koff = 0,                                 // NAT5: in0_column_offset in tiles, of a ktf-tile-wide input
    uint32_t ktf = 0,
    bool rm = false);  // NAT17 (NAT13-2): a row-major output

// An L1S GATHER call (sharded L1 input and / or sharded output) built by the C++ factory. A sharded output config
// without a shard spec gets tt-metal's DRAM-sharded matmul output layout (l1s::default_out_mc).
Tensor automatmul_gather(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::AutomatmulGatherProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    const tt::tt_metal::MemoryConfig& out_mc,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output = std::nullopt,
    bool arg_tables = true,
    const std::optional<Tensor>& bias = std::nullopt);  // NAT: a fused bias (io 3)

// A 1D call built by the C++ factory.
Tensor automatmul_1d(
    const Tensor& a,
    const Tensor& w,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout,
    const ttnn::experimental::prim::automatmul::Automatmul1DProgramConfig& config,
    const std::optional<std::string>& activation,
    ttnn::experimental::prim::automatmul::Dt odt,
    tt::tt_metal::BufferType out_buffer,
    std::optional<uint32_t> cb_room,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output = std::nullopt,
    bool arg_tables = true,
    const std::optional<Tensor>& bias = std::nullopt,  // NAT: a fused bias (io 3)
    bool transpose_a = false,   // NAT-4: a is [..., K, M] (the output [..., M, N])
    uint32_t koff = 0,          // NAT5: in0_column_offset in tiles, of an activation ktf tiles wide (0: none)
    uint32_t ktf = 0,
    bool rm = false);           // NAT12b: a row-major output (untilize pass + row-page writers)

// The fused decode MLP (gate / up with SwiGLU, then down; _mlp._run_fused) built by the C++ factory: one program, the
// hidden activation in L1 for the call only.
Tensor automatmul_mlp(
    const Tensor& a,
    const Tensor& w_gu,
    const Tensor& w_dn,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_gu,
    const std::shared_ptr<const ttnn::experimental::prim::automatmul::WeightLayout>& layout_dn,
    const ttnn::experimental::prim::automatmul::AutomatmulMlpProgramConfig& config,
    tt::tt_metal::BufferType out_buffer,
    const std::string& kernel_dir,
    const std::optional<Tensor>& output = std::nullopt,
    bool arg_tables = true);

class Handle {
public:
    // A hit runs the call and returns its output; a miss (or an entry of an older generation) returns nullopt.
    std::optional<Tensor> run(
        const Tensor& a,
        const Tensor& w,
        const std::optional<tt::tt_metal::MemoryConfig>& out_mc,
        const std::string& activation,
        const std::optional<tt::tt_metal::DataType>& out_dtype,
        const std::optional<Tensor>& output);

    void insert(CallKey key, LaunchSpecs launches, tt::tt_metal::TensorSpec out_spec);
    void clear() { entries_.clear(); }
    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        CallKey key;
        uint64_t generation;
        LaunchSpecs launches;
        tt::tt_metal::TensorSpec out_spec;
    };
    std::vector<Entry> entries_;  // a few signatures per weight: linear search beats hashing the key
};

}  // namespace ttnn::experimental::automatmul
