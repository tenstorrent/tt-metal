// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "aten_strided_copy_device_operation_types.hpp"

// The planner: the Python aten_strided_copy.py taggers / select_regime / pre_transpose_view and every planning step
// of aten_strided_copy_program_descriptor.py (create_program_descriptor, row_shuffle_plan +
// create_row_shuffle_descriptor, row_light_applies + create_row_light_descriptor, transpose_window_applies +
// create_transpose_window_descriptor), solved from integers only. It produces everything the descriptor holds except
// what needs a Buffer or a device: the tensor addresses (address_slots), the TensorAccessorArgs tails (TensorRole
// entries in compile_time_args), the share group's NoC coordinates and the semaphore id.
namespace ttnn::operations::aten_strided_copy {

enum class ViewKind : uint8_t { ROWS, EXPAND, SLICE, TRANSPOSE, GENERAL };
enum class Alignment : uint8_t { TILE_ALIGNED, H_NON_ALIGNED, W_NON_ALIGNED };
enum class Regime : uint8_t {
    TILE_COPY,
    ROW_GATHER,
    TILE_COPY_REPEAT,
    TILE_TRANSPOSE,
    ELEMENT_GATHER_TILE,
    ELEMENT_GATHER_GENERAL
};

// INPUT_TAGGERS' result (tag_view_kind, then tag_alignment), on a view the contract check already admitted.
struct ViewAxes {
    ViewKind view_kind;
    Alignment alignment;
};

// The scalars the plan depends on: the memo key. The program cache key holds the src spec, size and the plan's
// structure_hash, not stride / storage_offset themselves (the override writes what they change).
struct PlanInputs {
    std::vector<uint32_t> src_shape;  // src.logical_shape()
    uint32_t tile_bytes = 0;          // src page size (one 32x32 tile of src's dtype)
    uint32_t element_size = 0;        // bytes per element (2 or 4)
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    std::vector<uint32_t> size;
    std::vector<int64_t> stride;
    int64_t storage_offset = 0;
    uint32_t grid_x = 0;  // device->compute_with_storage_grid_size()
    uint32_t grid_y = 0;
};

PlanInputs plan_inputs(const AtenStridedCopyParams& params, const Tensor& src);

enum class ProgramKind : uint8_t {
    TILE_FAMILY,       // create_program_descriptor: reader + writer (+ transpose compute)
    ROW_SHUFFLE,       // create_row_shuffle_descriptor: reader + writer + compute
    ROW_LIGHT,         // create_row_light_descriptor: one writer-RISC kernel
    TRANSPOSE_WINDOW,  // create_transpose_window_descriptor: reader + writer + compute
};

enum class TensorRole : uint8_t { SRC, DST };
enum class KernelRole : uint8_t { READER, WRITER, COMPUTE };  // ReaderConfig / WriterConfig / ComputeConfig
enum class CbFormat : uint8_t {
    SRC_DTYPE,         // src's dtype
    TRANSPOSE_FORMAT,  // _transpose_compute_format: bfloat16 -> UInt16, float32 / int32 as themselves
};

struct CbPlan {
    uint32_t index = 0;  // aten_strided_copy::cb::*
    uint32_t total_size = 0;
    uint32_t page_size = 0;
    CbFormat format = CbFormat::SRC_DTYPE;
    bool face_tile = false;  // row_shuffle's cb_tile_block: TileDescriptor(16, 16)
};

struct KernelPlan {
    std::string source;  // file name under device/kernels/
    KernelRole role = KernelRole::READER;
    // compile-time args in order; a TensorRole entry stands for that tensor's TensorAccessorArgs appended there
    std::vector<std::variant<uint32_t, TensorRole>> compile_time_args;
    // common args; the slots listed in address_slots hold 0 and take the tensor's Buffer* (and its address on a hit)
    std::vector<uint32_t> common_args;
    std::vector<std::pair<uint32_t, TensorRole>> address_slots;
    // per-core args (only when the view does not derive its start on the core); no addresses
    std::vector<std::pair<tt::tt_metal::CoreCoord, std::vector<uint32_t>>> core_args;
    // shared staging: the factory appends the NoC xy (x | y << 16) of every share_cores entry to common_args, and
    // writes the share semaphore's id at share_sem_ct_slot (a compile_time_args index)
    bool append_share_coords = false;
    std::optional<uint32_t> share_sem_ct_slot;
    // compute only
    bool fp32_dest_acc_en = false;
    bool unpack_to_dest_on_src_tiles = false;  // UnpackToDestFp32 on cb::SRC_TILES
};

struct Plan {
    ProgramKind kind = ProgramKind::TILE_FAMILY;
    uint32_t tensor_out_tiles = 0;            // must equal the output's page count
    tt::tt_metal::CoreRangeSet kernel_cores;  // merged rectangles
    std::vector<CbPlan> cbs;
    std::vector<KernelPlan> kernels;                   // in aten_strided_copy::kernel order
    bool share_semaphore = false;                      // one semaphore on kernel_cores, initial value 0
    std::vector<tt::tt_metal::CoreCoord> share_cores;  // busy cores in split order (logical)
    // Everything above the compiled program depends on (kernels, core sets, compile-time args, CBs, the share group
    // and every arg count and address slot), without the runtime-arg values: the part of the program cache key the
    // view contributes. Two views with equal structure_hash differ only in what override_runtime_arguments writes.
    uint64_t structure_hash = 0;
};

// Memoized on the inputs (a bounded memo, least recently used out): compute_program_hash, create_descriptor and a hit
// that rewrites the view's args look the same plan up, and each holds it for as long as it uses it.
std::shared_ptr<const Plan> solve_plan(const PlanInputs& inputs);

}  // namespace ttnn::operations::aten_strided_copy
