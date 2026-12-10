// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ttnn/tensor/tensor.hpp"
namespace ttnn::operations::op_slicing {

struct Op2DSliceConfig {
    // Determines the dimension along which the input & output tensors are sliced.
    // Slices based on [N, H, W, C] shape.
    // Using width slicing is more efficient as it reduces memory usage. This is because the overlap of data between
    // cores is minimized in width slicing, reducing the size of the Halo output. If the Height & Width dimensions are
    // similar, then use Width slicing. Use Height slicing if the Height dimension is significantly larger than the
    // Width dimension.
    enum class SliceType : uint8_t {
        DRAM_HEIGHT,
        DRAM_WIDTH,
        L1_FULL  // This option can be used to force conv2d with a DRAM Input to move it to L1, and output will be in
                 // L1.
    };
    SliceType slice_type = SliceType::DRAM_WIDTH;

    // Number of slices that the output tensor should be divided into.
    uint32_t num_slices = 0;

    // Fixed 2D slices. With both set, the output is cut into slices of
    // slice_height x slice_width pixels each (over the whole batch), and
    // slice_type and num_slices are ignored. The last slice along each axis is
    // shifted back to end at the edge, so every slice has the same shape and
    // the overlap is computed twice. Along W the slices start on whole tiles,
    // so the last one ends at the output width rounded up to whole tiles; an
    // input slice that reaches past the input is filled with zeros. With every
    // slice the same shape, the per-slice programs are the same at every input
    // size, and the slicing ops take their offsets at run time. An output
    // smaller than one slice still gets the full slice, clipped when written.
    // Fixed slices need an op that supports them
    // (OpSliceAttr::supports_fixed_slices), a row-major interleaved input and a
    // tiled output, and slice_width must be a whole number of tiles. Only
    // conv2d supports them; pool2d and conv_transpose2d reject them.
    uint32_t slice_height = 0;
    uint32_t slice_width = 0;

    bool is_fixed() const { return slice_height > 0 && slice_width > 0; }

    // Checks that slice_height and slice_width are both set or both unset, and
    // that a fixed slice width is whole tiles.
    void validate() const;
};

class OpSliceAttr {
public:
    using OptionalRefTensor = std::optional<std::reference_wrapper<ttnn::Tensor>>;
    using RefTensor = std::reference_wrapper<ttnn::Tensor>;

    virtual ~OpSliceAttr() = default;
    using IOShape = std::tuple<uint32_t, uint32_t>;
    virtual std::tuple<IOShape, IOShape> get_input_slice(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const = 0;

    virtual uint32_t get_L1_usage(
        const IOShape& output_slice_start,
        const IOShape& output_slice_end,
        const op_slicing::Op2DSliceConfig& slice_config) const = 0;

    virtual tt::tt_metal::MemoryConfig get_input_memory_config(
        const IOShape& output_slice_start, const IOShape& output_slice_end) const = 0;
    virtual std::vector<ttnn::Tensor> run_L1_op(
        const ttnn::Tensor& sliced_input_tensor,
        const IOShape& output_slice_start,
        const IOShape& output_slice_end) = 0;
    virtual std::string name() const = 0;

    // Whether the op supports fixed 2D slices (Op2DSliceConfig::slice_height
    // and slice_width).
    virtual bool supports_fixed_slices() const { return false; }
    // Switches the op to fixed 2D slices, which it must support: get_input_slice
    // then returns input slices that may end past the input (run_sliced_op fills
    // that part with zeros), and the slice's own padding covers only what lies
    // before the input.
    virtual void enable_fixed_slices() {}
};

Op2DSliceConfig determine_slice_config(
    OpSliceAttr* op_slice_attr,
    const ttnn::Shape& input_shape,
    const ttnn::Shape& output_shape,
    std::optional<Op2DSliceConfig> slice_config_,
    tt::tt_metal::Layout output_layout,
    tt::tt_metal::distributed::MeshDevice* device);

void run_sliced_op(
    const ttnn::Tensor& input_tensor,
    std::vector<OpSliceAttr::RefTensor>& output_tensor,
    OpSliceAttr* op_slice_attr,
    std::optional<Op2DSliceConfig> dram_slice_config_);

}  // namespace ttnn::operations::op_slicing
