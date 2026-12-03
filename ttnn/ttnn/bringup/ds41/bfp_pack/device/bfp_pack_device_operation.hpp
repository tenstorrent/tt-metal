// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.bringup.ds41.ckv_bfp4 and ttnn.bringup.ds41.bfp_round as native device operations (DS.4, rule 21: ported
// from the Python ProgramDescriptor programs of bfp_pack/ckv_bfp4.py; the same kernels, compile-time args, defines,
// circular buffers, cores and runtime args). The program cache keys the structure; buffer addresses and the row
// offset (row0 / page0) are runtime args rewritten on every hit.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::bringup::ds41::bfp_pack {

constexpr uint32_t WIDTH = 512, ROW_BYTES = 320;
constexpr uint32_t BLOCK_EXP2 = (32 * 32) + 32;
constexpr uint32_t BLOCK_DATA = ((BLOCK_EXP2 + (32 * 32) + 63) / 64) * 64;
constexpr uint32_t BLOCK_BYTES = BLOCK_DATA + (32 * WIDTH);
constexpr uint32_t CB_IN = 0, CB_ROWS = 16, CB_ROUNDED = 17;
constexpr uint32_t ROUND_BLOCK = 16;  // bfp_round: tiles a full-sync DEST block
constexpr const char* KERNEL_DIR = "ttnn/ttnn/bringup/ds41/bfp_pack/device/kernels/";
constexpr const char* STOCK_READER =
    "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id.cpp";
inline std::string kernel_path(const char* name) { return std::string(KERNEL_DIR) + name; }

// --------------------------------------------------------------------------------------------------- ckv_bfp4
struct CkvBfp4Params {
    uint32_t row0 = 0;  // a runtime arg (not in the key)
    DataType dtype = DataType::BFLOAT4_B;
    bool blocks = false;
    bool rounded = false;
    bool compact = false;
    uint32_t grid_x = 1, grid_y = 1;
    MemoryConfig rounded_memory_config;
};

struct CkvBfp4Inputs {
    const Tensor& ckv;
    const Tensor& rows;
    const std::optional<Tensor>& prefix;
};

struct CkvBfp4ProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const CkvBfp4Params& attrs, const CkvBfp4Inputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const CkvBfp4Params& attrs,
        const CkvBfp4Inputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

struct CkvBfp4DeviceOperation {
    using operation_attributes_t = CkvBfp4Params;
    using tensor_args_t = CkvBfp4Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<CkvBfp4ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// -------------------------------------------------------------------------------------------------- bfp_round
struct BfpRoundParams {
    uint32_t page0 = 0;  // a runtime arg (not in the key)
    DataType dtype = DataType::BFLOAT4_B;
    bool compact = false;
    uint32_t grid_x = 1, grid_y = 1;
    MemoryConfig memory_config;
};

struct BfpRoundInputs {
    const Tensor& x;
    const std::optional<Tensor>& out;
};

struct BfpRoundProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const BfpRoundParams& attrs, const BfpRoundInputs& tensor_args, Tensor& output);
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const BfpRoundParams& attrs,
        const BfpRoundInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

struct BfpRoundDeviceOperation {
    using operation_attributes_t = BfpRoundParams;
    using tensor_args_t = BfpRoundInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<BfpRoundProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// the work split both programs use: cores (i % gx, i / gx) for i < n, `per` units each and one more on the first
// `extra`
std::vector<CoreCoord> row_major_cores(uint32_t n, uint32_t gx);
tt::tt_metal::CoreRangeSet core_set(const std::vector<CoreCoord>& cores, bool compact);

}  // namespace ttnn::operations::bringup::ds41::bfp_pack

namespace ttnn::prim::bringup::ds41 {

Tensor ckv_bfp4(
    const Tensor& ckv,
    const Tensor& rows,
    const std::optional<Tensor>& prefix,
    const ttnn::operations::bringup::ds41::bfp_pack::CkvBfp4Params& params);

Tensor bfp_round(
    const Tensor& x,
    const std::optional<Tensor>& out,
    const ttnn::operations::bringup::ds41::bfp_pack::BfpRoundParams& params);

}  // namespace ttnn::prim::bringup::ds41
