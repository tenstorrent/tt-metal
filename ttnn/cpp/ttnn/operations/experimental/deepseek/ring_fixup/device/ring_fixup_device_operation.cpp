// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_fixup_device_operation.hpp"

#include <tt-metalium/constants.hpp>

#include "ttnn/device_operation.hpp"

namespace ttnn::operations::experimental::deepseek::ring_fixup {

namespace {

using namespace tt::tt_metal;

bool is_dram_interleaved(const Tensor& t) {
    return t.memory_config().buffer_type() == BufferType::DRAM &&
           t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
}

void check_tile_tensor(const Tensor& t, const char* what) {
    TT_FATAL(
        t.storage_type() == StorageType::DEVICE && t.buffer() != nullptr, "spec_ring_fixup: {} not on device", what);
    TT_FATAL(t.dtype() == DataType::BFLOAT16, "spec_ring_fixup: {} must be BFLOAT16", what);
    TT_FATAL(t.layout() == Layout::TILE, "spec_ring_fixup: {} must be TILE", what);
    TT_FATAL(
        t.tensor_spec().tile().get_height() == tt::constants::TILE_HEIGHT &&
            t.tensor_spec().tile().get_width() == tt::constants::TILE_WIDTH,
        "spec_ring_fixup: {} must use 32 x 32 tiles",
        what);
    TT_FATAL(is_dram_interleaved(t), "spec_ring_fixup: {} must be DRAM interleaved", what);
    const auto& s = t.padded_shape();
    TT_FATAL(s.rank() == 4 && s[0] == 1 && s[1] == 1, "spec_ring_fixup: {} must be [1, 1, R, D], got {}", what, s);
}

}  // namespace

void RingFixupDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& a) {
    TT_FATAL(!a.rings.empty() && a.rings.size() == a.shadows.size(), "spec_ring_fixup: one shadow per ring");
    const auto& s0 = a.shadows[0].padded_shape();
    for (size_t i = 0; i < a.rings.size(); ++i) {
        check_tile_tensor(a.rings[i], "a ring");
        check_tile_tensor(a.shadows[i], "a shadow");
        const auto& r = a.rings[i].padded_shape();
        const auto& s = a.shadows[i].padded_shape();
        TT_FATAL(s == s0, "spec_ring_fixup: every shadow must have the same shape");
        TT_FATAL(
            r[3] == s[3] && r[2] >= s[2], "spec_ring_fixup: a ring {} is narrower or shorter than its shadow {}", r, s);
    }
    const auto& info = a.info;
    TT_FATAL(info.storage_type() == StorageType::DEVICE && info.buffer() != nullptr, "spec_ring_fixup: info on device");
    TT_FATAL(info.dtype() == DataType::INT32 && info.layout() == Layout::ROW_MAJOR, "spec_ring_fixup: info INT32 RM");
    TT_FATAL(is_dram_interleaved(info), "spec_ring_fixup: info must be DRAM interleaved");
    const auto& is = info.logical_shape();
    TT_FATAL(
        is.rank() == 4 && is[0] == 1 && is[1] == 1 && is[2] == 1 && is[3] >= 3 && is[3] <= 64,
        "spec_ring_fixup: info must be [1, 1, 1, 3..64], got {}",
        is);
}

void RingFixupDeviceOperation::validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&) {}

RingFixupDeviceOperation::spec_return_value_t RingFixupDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& a) {
    return a.rings[0].tensor_spec();
}

RingFixupDeviceOperation::tensor_return_value_t RingFixupDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& a) {
    return a.rings[0];
}

}  // namespace ttnn::operations::experimental::deepseek::ring_fixup

namespace ttnn::prim {

Tensor spec_ring_fixup(const std::vector<Tensor>& rings, const std::vector<Tensor>& shadows, const Tensor& info) {
    using Op = ttnn::operations::experimental::deepseek::ring_fixup::RingFixupDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{}, Op::tensor_args_t{.rings = rings, .shadows = shadows, .info = info});
}

}  // namespace ttnn::prim
