// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/reshape_view/device/reshape_tiled_program_factory.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/experimental/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/data_movement/reshape_view/codegen/reshape_codegen_plan.hpp"
#include "ttnn/operations/data_movement/reshape_view/device/hostdevcommon/common.hpp"

namespace ttnn::prim {

namespace detail {

struct Dims {
    Dims(const Shape& shape, const std::array<uint32_t, 2>& tile_shape) :
        w(tt::div_up(shape[-1], tile_shape[1])),
        h(tt::div_up(shape[-2], tile_shape[0])),
        c(w * h),
        total(shape[-3] * c) {}

    const uint32_t w;
    const uint32_t h;
    const uint32_t c;
    const uint32_t total;
};

std::tuple<uint32_t, uint32_t, uint32_t> page_index_to_tensor_idxs(
    const uint32_t& page_index, const std::array<uint32_t, 2>& tile_shape, const Dims& tile_dims) {
    const uint32_t c = page_index / tile_dims.c;

    const uint32_t hw_tile_offset = page_index % tile_dims.c;
    const uint32_t h_tile = hw_tile_offset / tile_dims.w;
    const uint32_t w_tile = hw_tile_offset % tile_dims.w;

    return std::make_tuple(c, h_tile * tile_shape[0], w_tile * tile_shape[1]);
}

inline auto idxs_to_reshaped_idxs(
    const uint32_t c1, const uint32_t h1, const uint32_t w1, const Shape& shape1, const Shape& shape2) {
    const uint32_t flat_offset = (c1 * shape1[-2] * shape1[-1]) + (h1 * shape1[-1]) + w1;

    const uint32_t c2 = flat_offset / (shape2[-2] * shape2[-1]);
    const uint32_t hw2 = flat_offset % (shape2[-2] * shape2[-1]);

    const uint32_t h2 = hw2 / shape2[-1];
    const uint32_t w2 = hw2 % shape2[-1];

    return std::make_tuple(c2, h2, w2);
}

uint32_t tensor_idxs_to_page_idx(
    const uint32_t c,
    const uint32_t h,
    const uint32_t w,
    const Shape& /*shape*/,
    const std::array<uint32_t, 2>& tile_shape,
    const Dims& tile_dims) {
    return (c * tile_dims.c) + (h / tile_shape[0] * tile_dims.w) + (w / tile_shape[1]);
}

uint32_t tensor_idxs_to_faced_tile_offset(
    const uint32_t h,
    const uint32_t w,
    const std::array<uint32_t, 2>& tile_shape,
    const std::array<uint32_t, 2>& face_shape) {
    const uint32_t face_dim_w = tile_shape[1] / face_shape[1];

    const uint32_t intra_tile_h = h % tile_shape[0];
    const uint32_t intra_tile_w = w % tile_shape[1];

    const uint32_t hf = intra_tile_h / face_shape[0];
    const uint32_t wf = intra_tile_w / face_shape[1];
    const uint32_t intra_face_h = intra_tile_h % face_shape[0];
    const uint32_t intra_face_w = intra_tile_w % face_shape[1];

    const uint32_t faceoffset = (hf * face_dim_w) + wf;

    return (faceoffset * (face_shape[0] * face_shape[1])) + (intra_face_h * face_shape[1]) + intra_face_w;
}

struct TileIterator {
    TileIterator(
        const uint32_t& in_start_h, const uint32_t& in_start_w, const uint32_t& in_end_h, const uint32_t& in_end_w) :
        start_h(in_start_h), start_w(in_start_w), tile_end_h(in_end_h - 1), tile_end_w(in_end_w - 1) {};

    bool next() {
        if (first) {
            first = false;
            return true;
        }
        if (tile_idx_w < tile_end_w) {
            ++tile_idx_w;
            return true;
        }
        if (tile_idx_h < tile_end_h) {
            tile_idx_w = 0;
            ++tile_idx_h;
            return true;
        }
        return false;
    }

    auto operator*() { return std::make_tuple(this->h(), this->w()); }

    uint32_t size() const { return (tile_end_h + 1) * (tile_end_w + 1); }

protected:
    const uint32_t& start_h;
    const uint32_t& start_w;
    uint32_t tile_idx_h{0};
    uint32_t tile_idx_w{0};
    const uint32_t tile_end_h;
    const uint32_t tile_end_w;
    bool first{true};

    uint32_t h() const { return start_h + tile_idx_h; }

    uint32_t w() const { return start_w + tile_idx_w; }
};

std::vector<SegmentMapData> reshape_map_output_page(
    const uint32_t output_page_index,
    const Shape& input_shape,
    const Shape& output_shape,
    const Dims& tile_dims_input,
    const Dims& tile_dims_output,
    const std::array<uint32_t, 2>& tile_shape,
    const std::array<uint32_t, 2>& face_shape) {
    TT_ASSERT(input_shape.rank() == 3);
    TT_ASSERT(output_shape.rank() == 3);

    std::map<uint32_t, std::vector<SegmentMapData>> map_data;

    const auto [co_0, ho_0, wo_0] = page_index_to_tensor_idxs(output_page_index, tile_shape, tile_dims_output);
    const uint32_t ho_sz = std::min(output_shape[-2] - ho_0, tile_shape[0]);
    const uint32_t wo_sz = std::min(output_shape[-1] - wo_0, tile_shape[1]);

    TT_FATAL(
        co_0 < output_shape[0],
        "co_0 ({}) should be less than output_shape[0] ({}) but isn't",
        co_0,
        output_shape[0]);

    TileIterator output_tile_iterator(ho_0, wo_0, ho_sz, wo_sz);

    uint32_t prev_offset_i{}, prev_offset_o{}, prev_page_idx_i{};

    // TODO there are properties of the mapping we could take advantage of to avoid some computation.
    while (output_tile_iterator.next()) {
        const auto [ho, wo] = *output_tile_iterator;
        const auto offset_o = tensor_idxs_to_faced_tile_offset(ho, wo, tile_shape, face_shape);

        TT_FATAL(
            ho < output_shape[1],
            "ho ({}) should be less than output_shape[1] ({}) but isn't",
            ho,
            output_shape[1]);
        TT_FATAL(
            wo < output_shape[2],
            "wo ({}) should be less than output_shape[2] ({}) but isn't",
            wo,
            output_shape[2]);
        TT_FATAL(
            offset_o < tile_shape[0] * tile_shape[1],
            "offset_o ({}) should be less than the tile size ({}x{} = {}) but isn't",
            offset_o,
            tile_shape[0],
            tile_shape[1],
            tile_shape[0] * tile_shape[1]);

        const auto [ci, hi, wi] = idxs_to_reshaped_idxs(co_0, ho, wo, output_shape, input_shape);
        const auto page_idx_i = tensor_idxs_to_page_idx(ci, hi, wi, input_shape, tile_shape, tile_dims_input);
        const auto offset_i = tensor_idxs_to_faced_tile_offset(hi, wi, tile_shape, face_shape);

        TT_FATAL(ci < input_shape[0], "ci ({}) should be less than input_shape[0] ({}) but isn't", ci, input_shape[0]);
        TT_FATAL(hi < input_shape[1], "hi ({}) should be less than input_shape[1] ({}) but isn't", hi, input_shape[1]);
        TT_FATAL(wi < input_shape[2], "wi ({}) should be less than input_shape[2] ({}) but isn't", wi, input_shape[2]);
        TT_FATAL(
            offset_i < tile_shape[0] * tile_shape[1],
            "offset_i ({}) should be less than the tile size ({}x{} = {}) but isn't",
            offset_i,
            tile_shape[0],
            tile_shape[1],
            tile_shape[0] * tile_shape[1]);

        if (map_data.contains(page_idx_i)) {
            if (page_idx_i == prev_page_idx_i && offset_i - prev_offset_i == 1 && offset_o - prev_offset_o == 1) {
                ++map_data[page_idx_i].back().num_elements;
            } else {
                map_data[page_idx_i].emplace_back(page_idx_i, offset_i, offset_o, 1);
            }
        } else {
            map_data[page_idx_i].emplace_back(page_idx_i, offset_i, offset_o, 1);
        }

        prev_offset_o = offset_o;
        prev_offset_i = offset_i;
        prev_page_idx_i = page_idx_i;
    }

    auto total_num_elements = std::accumulate(map_data.begin(), map_data.end(), 0, [](auto acc, auto& v) {
        return acc + std::accumulate(
                         v.second.begin(), v.second.end(), 0, [](auto acc2, auto& d) { return acc2 + d.num_elements; });
    });

    TT_ASSERT(output_tile_iterator.size() == total_num_elements);

    // flatten map
    uint32_t max_input_segments_page = std::max_element(map_data.begin(), map_data.end(), [](auto& a, auto& b) {
                                           return a.second.size() < b.second.size();
                                       })->second.size();

    std::vector<SegmentMapData> flat_map_data(max_input_segments_page * map_data.size());
    auto it = flat_map_data.begin();
    for (const auto& m : map_data) {
        std::copy(m.second.begin(), m.second.end(), it);

        it += max_input_segments_page;
    }
    return flat_map_data;
}

// Width of a mapping page in segments, with the padding that keeps the map data aligned.
uint32_t aligned_segments(const uint32_t segments, const uint32_t l1_alignment) {
    return segments + segments % l1_alignment;
}

// The largest segment count of any output page, before the alignment padding. It depends only on the shapes, and
// finding it walks every output element, so it is remembered per shape pair: the program hash asks for it on
// every call.
uint32_t max_segments_per_output_page(
    const Shape& input_shape,
    const Shape& output_shape,
    const std::array<uint32_t, 2>& tile_shape,
    const std::array<uint32_t, 2>& face_shape) {
    using Key = std::array<uint64_t, 10>;
    constexpr size_t memo_entries = 1024;
    static ttnn::operations::data_movement::reshape_codegen::PlanMemo<Key, uint32_t> memo(memo_entries);
    const Key key{
        input_shape[0],
        input_shape[1],
        input_shape[2],
        output_shape[0],
        output_shape[1],
        output_shape[2],
        tile_shape[0],
        tile_shape[1],
        face_shape[0],
        face_shape[1]};
    if (const auto hit = memo.find(key)) {
        return *hit;
    }
    const Dims tile_dims_input(input_shape, tile_shape), tile_dims_output(output_shape, tile_shape);
    uint32_t max_segments = 0;
    for (uint32_t page = 0; page < tile_dims_output.total; ++page) {
        const uint32_t segments =
            reshape_map_output_page(
                page, input_shape, output_shape, tile_dims_input, tile_dims_output, tile_shape, face_shape)
                .size();
        max_segments = std::max(max_segments, segments);
    }
    memo.insert(key, max_segments);
    return max_segments;
}

Tensor compute_reshape_mapping_host_tensor(
    const uint32_t /*num_input_pages*/,
    const uint32_t num_output_pages,
    const Shape& input_shape,
    const Shape& output_shape,
    const std::array<uint32_t, 2>& tile_shape,
    const std::array<uint32_t, 2>& face_shape,
    const uint32_t l1_alignment) {
    Dims tile_dims_input(input_shape, tile_shape), tile_dims_output(output_shape, tile_shape);

    std::vector<std::vector<SegmentMapData>> mapping_vector;
    mapping_vector.reserve(num_output_pages);

    for (uint32_t output_page_idx = 0; output_page_idx < num_output_pages; ++output_page_idx) {
        mapping_vector.emplace_back(reshape_map_output_page(
            output_page_idx, input_shape, output_shape, tile_dims_input, tile_dims_output, tile_shape, face_shape));
    }

    // flatten again
    uint32_t max_input_segments =
        std::max_element(mapping_vector.begin(), mapping_vector.end(), [](const auto& a, const auto& b) {
            return a.size() < b.size();
        })->size();

    // Ensure that map data is always aligned
    max_input_segments = aligned_segments(max_input_segments, l1_alignment);

    // initialize to 0 because that will be checked by the kernel as a stopping condition
    std::vector<uint32_t> flat_mapping_vector(SegmentMapData::size * num_output_pages * max_input_segments, 0);
    auto it = flat_mapping_vector.begin();
    for (const auto& v : mapping_vector) {
        auto* map_ptr = reinterpret_cast<SegmentMapData*>(&(*it));
        std::copy(v.begin(), v.end(), map_ptr);

        it += max_input_segments * SegmentMapData::size;
    }

    const std::array<uint32_t, 2> mapping_shape_vector = {num_output_pages, SegmentMapData::size * max_input_segments};
    const Shape mapping_shape(mapping_shape_vector);
    const tt::tt_metal::TensorLayout mapping_layout(
        tt::tt_metal::convert_to_data_type<decltype(flat_mapping_vector)::value_type>(),
        ttnn::ROW_MAJOR_LAYOUT,
        MemoryConfig());

    return Tensor::from_vector(flat_mapping_vector, tt::tt_metal::TensorSpec(mapping_shape, mapping_layout));
}
}  // namespace detail

// Algorithm overview:
// The host computes the mapping between input shape and the output shapes as a series of data segments that are
// contiguous for both input and output tensors. The mapping data is stored as 4 integers per segment: input page index,
// offset of the segment in the input page, offset of the segment in the output page, number of elements in the segment;
// the ordering of the segments in the map are concomitant with the ordering of the output tensor pages. The mapping
// data is stored as an auxiliary integer tensor where each page corresponds to a page of the output tensor.

// The device operation is parallelized over output tensor pages, where each core operates on a range of pages.

// The reader kernel loads the mapping tensor page that corresponds to the current output tensor page on which it is
// operating and pushes it on to the dataflow buffer. The reader kernel loops over all of the data segments represented
// by the map and loads the specified input pages, avoiding redundant loads of pages for segments that come from the
// same input page, and pushes them to the dataflow buffer.

// The writer kernel pops mapping pages off the dataflow buffer, corresponding to the current page. It loops through
// the input tensor pages specified by the map and, as necessary, pops input pages off the dataflow buffer, again
// accounting for consecutive segments that come from the same input page. Using the offsets and size supplied by the
// map, the writer copies the segment from the input page to a scratch page stored in L1. When all segments are written,
// the scratch page is copied to its output destination.

uint32_t ReshapeViewTiledProgramFactory::num_pairs(const ReshapeViewParams& operation_attributes, const Tensor& input) {
    auto* device = input.device();
    if (device->arch() != tt::ARCH::QUASAR) {
        return 1;
    }
    // Three pairs fill the six DM harts a program can use: eight per cluster, two kept by the firmware.
    constexpr uint32_t max_pairs_per_cluster = 3;
    // Every DM kernel a program launches delays the start of all of them, so a pair is added only while each
    // pair still gets enough pages on the busiest core for this many copy segments. A page's cost follows its
    // segment count, and every page is counted at the largest one's.
    constexpr uint32_t min_map_entries_per_pair = 32;

    const auto& tile_shape = input.tensor_spec().tile().get_tile_shape();
    const auto& face_shape = input.tensor_spec().tile().get_face_shape();
    const uint32_t num_output_pages =
        tt::div_up(operation_attributes.padded_output_shape.volume(), tile_shape[0] * tile_shape[1]);
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = operation_attributes.sub_core_grid.has_value()
                                   ? operation_attributes.sub_core_grid->num_cores()
                                   : grid.x * grid.y;
    const uint32_t pages_on_busiest_core =
        tt::tt_metal::experimental::split_work_to_cores_counts(num_cores, num_output_pages).units_per_leading_core;
    // The cheap limit comes first: a core with one page cannot use a second pair whatever the mapping is.
    if (pages_on_busiest_core <= 1) {
        return 1;
    }
    const uint32_t max_segments = detail::max_segments_per_output_page(
        input.logical_shape(), operation_attributes.logical_output_shape, tile_shape, face_shape);
    const uint32_t pages_per_pair = tt::div_up(min_map_entries_per_pair, std::max(max_segments, 1u));
    const uint32_t pairs_with_work = std::min(pages_on_busiest_core / pages_per_pair, max_pairs_per_cluster);
    // L1 is asked last, so that the answer, and with it the program hash, does not change with L1 for a program
    // that keeps the single pair anyway.
    if (pairs_with_work <= 1) {
        return 1;
    }
    // A pair holds one mapping page, one input tile and one scratch tile.
    const uint32_t l1_alignment = tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment();
    const uint64_t mapping_page_bytes = uint64_t{detail::aligned_segments(max_segments, l1_alignment)} *
                                        detail::SegmentMapData::size * sizeof(detail::SegmentMapData::value_type);
    const uint64_t tile_bytes = tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(input.dtype()));
    const uint64_t pair_bytes = mapping_page_bytes + 2 * tile_bytes;
    return std::clamp<uint64_t>(
        ttnn::operations::core::usable_program_l1_capacity(device) / pair_bytes, 1, pairs_with_work);
}

ttnn::device_operation::ProgramArtifacts ReshapeViewTiledProgramFactory::create_program_artifacts(
    const ReshapeViewParams& operation_attributes, const ReshapeViewInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace tt::tt_metal;

    const auto& input_tensor = tensor_args.input;
    auto& output_tensor = tensor_return_value;
    const auto& input_mt = input_tensor.mesh_tensor();
    const auto& output_mt = output_tensor.mesh_tensor();

    const auto& input_shape = input_tensor.logical_shape();
    const auto& output_shape = output_tensor.logical_shape();

    TT_FATAL(input_shape.volume() == output_shape.volume(), "Requested shapes are not of equal volume");

    const auto& tile_shape = input_tensor.tensor_spec().tile().get_tile_shape();
    const auto& face_shape = input_tensor.tensor_spec().tile().get_face_shape();

    TT_ASSERT(input_shape.size() == 3 && output_shape.size() == 3, "Kernel designed for rank 3 tensors");

    tt::tt_metal::distributed::MeshDevice* device = input_tensor.device();

    const uint32_t num_input_pages = tt::div_up(input_tensor.physical_volume(), tile_shape[0] * tile_shape[1]);
    const uint32_t num_output_pages = tt::div_up(output_tensor.physical_volume(), tile_shape[0] * tile_shape[1]);

    // Host-compute and upload the input->output page-mapping tensor.
    Tensor mapping_tensor = detail::compute_reshape_mapping_host_tensor(
                                num_input_pages,
                                num_output_pages,
                                input_shape,
                                output_shape,
                                tile_shape,
                                face_shape,
                                tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment())
                                .to_device(device);

    const uint32_t mapping_page_size = mapping_tensor.logical_shape()[-1];
    // Quasar has no UInt32 device format (tt::is_data_format_supported rejects it in ValidateProgramSpec),
    // so describe the raw 32-bit mapping words as RawUInt32 there. The metadata is inert for this DFB:
    // it is a DM-only FIFO (neither kernel consults the format; entry_size is the page size, not
    // tile_size(format)), and RawUInt32 has the same datum/tile size. WH/BH keep the dtype-derived format.
    const auto mapping_dataformat = device->arch() == tt::ARCH::QUASAR
                                        ? tt::DataFormat::RawUInt32
                                        : tt::tt_metal::datatype_to_dataformat_converter(mapping_tensor.dtype());
    const uint32_t mapping_page_size_bytes = mapping_page_size * mapping_tensor.element_size();

    // Op-owned tensor: move the owning MeshTensor out of the built Tensor into the artifact so its
    // device allocation outlives the cached program (~Tensor would otherwise force-deallocate it).
    // The mapping depends only on the hashed input/output shapes, so on a cache hit the cached
    // mapping is always valid; operation_attributes.recreate_mapping_tensor stays ignored (it is
    // excluded from the program hash).
    std::vector<tt::tt_metal::MeshTensor> op_owned;
    op_owned.reserve(1);
    op_owned.push_back(mapping_tensor.device_storage().release_mesh_tensor());
    const auto& mapping_owned = op_owned.back();

    const auto grid = device->compute_with_storage_grid_size();

    // PCC fails when this is greater than 1. TODO figure out why.
    constexpr auto reader_dfb_len = 1;

    // input tile DFB / output tile DFB format metadata
    const auto input_dfb_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const auto input_tile_size_bytes = tt::tile_size(input_dfb_data_format);
    // TODO assert output tile size and data format same as input
    const auto output_dfb_data_format = datatype_to_dataformat_converter(output_tensor.dtype());
    const auto output_tile_size_bytes = tt::tile_size(output_dfb_data_format);

    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
            operation_attributes.sub_core_grid.has_value()
                ? split_work_to_cores(operation_attributes.sub_core_grid.value(), num_output_pages)
                : split_work_to_cores(grid, num_output_pages);

    TT_FATAL(
        num_cores <= num_output_pages,
        "num_cores ({}) should be at most num_output_pages ({}) but isn't",
        num_cores,
        num_output_pages);

    const uint32_t max_map_entries = mapping_page_size / detail::SegmentMapData::size;

    // Resource names.
    // One reader/writer hart pair runs at its instruction issue rate on this map-driven copy, and the input
    // tiles a page needs are not a fixed stride, so Quasar runs independent pairs per cluster over disjoint page
    // ranges rather than one multi-threaded pair. num_pairs() holds the rule for how many. Each pair owns its
    // rings, and pairs sync them explicitly, which needs implicit sync off. WH/BH keep the single pair, and a
    // Quasar program with too little work or L1 for a second pair is that same program. On a core with fewer
    // pages than pairs, a pair whose page range is empty exits at once.
    const uint32_t num_pairs = ReshapeViewTiledProgramFactory::num_pairs(operation_attributes, input_tensor);
    const bool split_pairs = num_pairs > 1;
    const TensorParamName INPUT_T{"input"};
    const TensorParamName MAPPING_T{"map"};  // the op-owned page-mapping tensor
    const TensorParamName OUTPUT_T{"output"};

    ProgramSpec spec;
    spec.name = "reshape_view_tiled";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_T, .spec = input_mt.tensor_spec()},
        TensorParameter{.unique_id = MAPPING_T, .spec = mapping_owned.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT_T, .spec = output_mt.tensor_spec()},
    };
    WorkUnitSpec work_unit{.name = "main", .target_nodes = all_cores};
    std::vector<KernelRunArgs> reader_kras;
    std::vector<KernelRunArgs> writer_kras;

    for (uint32_t k = 0; k < num_pairs; ++k) {
        const std::string suffix = k == 0 ? "" : "_" + std::to_string(k);
        const KernelSpecName READER{"reader" + suffix};
        const KernelSpecName WRITER{"writer" + suffix};
        const DFBSpecName MAPPING{"mapping" + suffix};         // reader-produces / writer-consumes mapping-page FIFO
        const DFBSpecName IN_TILES{"in_tiles" + suffix};       // reader-produces / writer-consumes input-tile FIFO
        const ScratchpadSpecName WORKING{"working" + suffix};  // writer-private L1 scratch page

        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = MAPPING,
            .entry_size = mapping_page_size_bytes,
            .num_entries = reader_dfb_len,
            .data_format_metadata = mapping_dataformat,
        });
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = IN_TILES,
            .entry_size = input_tile_size_bytes,
            .num_entries = reader_dfb_len,
            .data_format_metadata = input_dfb_data_format,
        });
        spec.scratchpads.push_back(ScratchpadSpec{
            .unique_id = WORKING,
            .size_per_node = output_tile_size_bytes,  // entry_size * num_entries (1)
        });

        spec.kernels.push_back(KernelSpec{
            .unique_id = READER,
            .source =
                "ttnn/cpp/ttnn/operations/data_movement/reshape_view/device/device/dataflow/reader_reshape_tiled.cpp",
            .dfb_bindings =
                {
                    DFBBinding{
                        .dfb_spec_name = MAPPING,
                        .accessor_name = "mapping",
                        .endpoint_type = DFBEndpointType::PRODUCER},
                    DFBBinding{
                        .dfb_spec_name = IN_TILES,
                        .accessor_name = "in_tiles",
                        .endpoint_type = DFBEndpointType::PRODUCER},
                },
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = INPUT_T, .accessor_name = "input"},
                    TensorBinding{.tensor_parameter_name = MAPPING_T, .accessor_name = "map"},
                },
            .compile_time_args =
                {
                    {"Max_Map_Size_Bytes", mapping_page_size_bytes},
                    {"Tile_size_bytes", input_tile_size_bytes},
                },
            .runtime_arg_schema = {.runtime_arg_names = {"start_output_page_idx", "end_output_page_idx"}},
            .hw_config = create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/split_pairs),
        });

        spec.kernels.push_back(KernelSpec{
            .unique_id = WRITER,
            .source =
                "ttnn/cpp/ttnn/operations/data_movement/reshape_view/device/device/dataflow/writer_reshape_tiled.cpp",
            .dfb_bindings =
                {
                    DFBBinding{
                        .dfb_spec_name = MAPPING,
                        .accessor_name = "mapping",
                        .endpoint_type = DFBEndpointType::CONSUMER},
                    DFBBinding{
                        .dfb_spec_name = IN_TILES,
                        .accessor_name = "in_tiles",
                        .endpoint_type = DFBEndpointType::CONSUMER},
                },
            .scratchpad_bindings =
                {
                    ScratchpadBinding{.scratchpad_spec_name = WORKING, .accessor_name = "working"},
                },
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = OUTPUT_T, .accessor_name = "output"},
                },
            .compile_time_args =
                {
                    {"Tile_size_bytes", input_tile_size_bytes},
                    {"Max_Map_Entries", max_map_entries},
                    {"element_sz_bytes", tt::datum_size(output_dfb_data_format)},
                },
            .runtime_arg_schema = {.runtime_arg_names = {"start_output_page", "end_output_page"}},
            .hw_config = create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/split_pairs),
        });

        work_unit.kernels.push_back(READER);
        work_unit.kernels.push_back(WRITER);
        reader_kras.push_back(KernelRunArgs{.kernel = READER});
        writer_kras.push_back(KernelRunArgs{.kernel = WRITER});
    }
    spec.work_units = {std::move(work_unit)};

    uint32_t page_idx_start = 0;
    for (auto c : corerange_to_cores(all_cores, std::nullopt)) {
        uint32_t increment = 0;
        if (core_group_1.contains(c)) {
            increment = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(c)) {
            increment = num_tiles_per_core_group_2;
        } else {
            continue;
        }

        // The core's page range is dealt out to the pairs in contiguous chunks; the first `increment % num_pairs`
        // pairs take one page more.
        uint32_t chunk_start = page_idx_start;
        for (uint32_t k = 0; k < num_pairs; ++k) {
            const uint32_t chunk = increment / num_pairs + (k < increment % num_pairs ? 1 : 0);
            const uint32_t chunk_end = chunk_start + chunk;
            AddRuntimeArgsForNode(
                reader_kras[k].runtime_arg_values,
                c,
                {{"start_output_page_idx", chunk_start}, {"end_output_page_idx", chunk_end}});
            AddRuntimeArgsForNode(
                writer_kras[k].runtime_arg_values,
                c,
                {{"start_output_page", chunk_start}, {"end_output_page", chunk_end}});
            chunk_start = chunk_end;
        }

        page_idx_start += increment;
    }

    ProgramRunArgs run_args;
    for (uint32_t k = 0; k < num_pairs; ++k) {
        run_args.kernel_run_args.push_back(std::move(reader_kras[k]));
        run_args.kernel_run_args.push_back(std::move(writer_kras[k]));
    }
    run_args.tensor_args = {
        {INPUT_T, TensorArgument{input_mt}},
        {MAPPING_T, TensorArgument{mapping_owned}},
        {OUTPUT_T, TensorArgument{output_mt}},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
        .op_owned_tensors = std::move(op_owned),
    };
}

bool reshape_tiled_rows_layout(const Tensor& tensor) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    if (tensor.layout() != Layout::TILE) {
        return false;
    }
    const auto& tile = tensor.tensor_spec().tile();
    const auto tile_shape = tile.get_tile_shape();
    const auto face_shape = tile.get_face_shape();
    const auto& in = tensor.logical_shape();
    const auto& padded = tensor.padded_shape();
    return tile_shape[0] == TILE_HEIGHT && tile_shape[1] == TILE_WIDTH && face_shape[0] == 16 && face_shape[1] == 16 &&
           in.rank() >= 2 && padded.rank() == in.rank() && padded[-1] == tt::round_up(in[-1], TILE_WIDTH) &&
           padded[-2] == tt::round_up(in[-2], TILE_HEIGHT);
}

bool reshape_view_tiled_keeps_last_dim(const ReshapeViewParams& operation_attributes, const Tensor& input) {
    return reshape_view_tiled_keeps_last_dim(
        input, operation_attributes.logical_output_shape, operation_attributes.padded_output_shape);
}

bool reshape_view_tiled_keeps_last_dim(
    const Tensor& input, const ttnn::Shape& output_shape, const ttnn::Shape& output_padded_shape) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    const auto& in = input.logical_shape();
    const auto& out = output_shape;
    if (in.rank() != 3 || out.rank() != 3 || in[-1] != out[-1] || in[-2] == 0 || out[-2] == 0 ||
        static_cast<uint64_t>(in[-3]) * in[-2] != static_cast<uint64_t>(out[-3]) * out[-2]) {
        return false;
    }
    // The kernels index tiles assuming each of the last two dims is padded to
    // whole tiles only.
    return reshape_tiled_rows_layout(input) && output_padded_shape.rank() == 3 &&
           output_padded_shape[-1] == tt::round_up(out[-1], TILE_WIDTH) &&
           output_padded_shape[-2] == tt::round_up(out[-2], TILE_HEIGHT);
}

namespace {

uint32_t reshape_view_tiled_rows_num_output_pages(const ReshapeViewParams& operation_attributes, const Tensor& input) {
    const auto& output_shape = operation_attributes.logical_output_shape;
    return output_shape[-3] * tt::div_up(output_shape[-2], tt::constants::TILE_HEIGHT) *
           tt::div_up(input.logical_shape()[-1], tt::constants::TILE_WIDTH);
}

// Returns the cores the program runs on. A shape-free program runs on the whole
// grid, and the cores past the work get an empty tile range, so the core set
// does not follow the shape. Any other program runs on the cores that
// split_work_to_cores gives work.
tt::tt_metal::CoreRangeSet reshape_view_tiled_rows_program_cores(
    const ReshapeViewParams& operation_attributes,
    const Tensor& input,
    const tt::tt_metal::CoreCoord& grid,
    const tt::tt_metal::CoreRangeSet& working_cores) {
    if (reshape_view_tiled_rows_is_shape_free(operation_attributes, input)) {
        return tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    }
    return working_cores;
}

// Returns each core's range of output tiles, the shapes and the tensors.
tt::tt_metal::ProgramRunArgs reshape_view_tiled_rows_run_args(
    const ReshapeViewParams& operation_attributes, const Tensor& input_tensor, const Tensor& output_tensor) {
    using namespace tt::tt_metal;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;

    const auto& input_shape = input_tensor.logical_shape();
    const auto& output_shape = output_tensor.logical_shape();
    const uint32_t c_tiles = tt::div_up(input_shape[-1], TILE_WIDTH);
    const uint32_t in_row_tiles = tt::div_up(input_shape[-2], TILE_HEIGHT);
    const uint32_t out_row_tiles = tt::div_up(output_shape[-2], TILE_HEIGHT);
    const uint32_t num_output_pages = reshape_view_tiled_rows_num_output_pages(operation_attributes, input_tensor);
    const auto grid = input_tensor.device()->compute_with_storage_grid_size();
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
            operation_attributes.sub_core_grid.has_value()
                ? split_work_to_cores(operation_attributes.sub_core_grid.value(), num_output_pages)
                : split_work_to_cores(grid, num_output_pages);

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    KernelRunArgs reader_kra{.kernel = READER};
    KernelRunArgs writer_kra{.kernel = WRITER};
    uint32_t page_start = 0;
    const auto program_cores =
        reshape_view_tiled_rows_program_cores(operation_attributes, input_tensor, grid, all_cores);
    for (auto c : corerange_to_cores(program_cores, std::nullopt)) {
        uint32_t increment = 0;
        if (core_group_1.contains(c)) {
            increment = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(c)) {
            increment = num_tiles_per_core_group_2;
        }
        const std::vector<std::pair<std::string, uint32_t>> values = {
            {"start_output_page", page_start},
            {"end_output_page", page_start + increment},
            {"in_rows", input_shape[-2]},
            {"out_rows", output_shape[-2]},
            {"c_tiles", c_tiles},
            {"in_row_tiles", in_row_tiles},
            {"out_row_tiles", out_row_tiles},
        };
        for (auto* kra : {&reader_kra, &writer_kra}) {
            for (const auto& [name, value] : values) {
                kra->runtime_arg_values[name][c] = value;
            }
        }
        page_start += increment;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_kra), std::move(writer_kra)};
    run_args.tensor_args = {
        {TensorParamName{"input"}, TensorArgument{input_tensor.mesh_tensor()}},
        {TensorParamName{"output"}, TensorArgument{output_tensor.mesh_tensor()}},
    };
    return run_args;
}

}  // namespace

// The program is parallelized over output tiles like the general tiled factory:
// each core gets a range of output tiles.
ttnn::device_operation::ProgramArtifacts ReshapeViewTiledRowsProgramFactory::create_program_artifacts(
    const ReshapeViewParams& operation_attributes, const ReshapeViewInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace tt::tt_metal;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;

    const auto& input_tensor = tensor_args.input;
    auto& output_tensor = tensor_return_value;
    const auto& input_mt = input_tensor.mesh_tensor();
    const auto& output_mt = output_tensor.mesh_tensor();
    TT_FATAL(
        reshape_view_tiled_keeps_last_dim(operation_attributes, input_tensor),
        "The row reshape needs rank-3 tiled tensors with the same last dim");

    tt::tt_metal::distributed::MeshDevice* device = input_tensor.device();
    const uint32_t num_output_pages = reshape_view_tiled_rows_num_output_pages(operation_attributes, input_tensor);

    const auto input_dfb_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const auto input_tile_size_bytes = tt::tile_size(input_dfb_data_format);
    const auto output_dfb_data_format = datatype_to_dataformat_converter(output_tensor.dtype());
    const auto output_tile_size_bytes = tt::tile_size(output_dfb_data_format);
    TT_FATAL(input_tile_size_bytes == output_tile_size_bytes, "The row reshape keeps the dtype");

    const auto grid = device->compute_with_storage_grid_size();
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
            operation_attributes.sub_core_grid.has_value()
                ? split_work_to_cores(operation_attributes.sub_core_grid.value(), num_output_pages)
                : split_work_to_cores(grid, num_output_pages);

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName IN_TILES{"in_tiles"};
    const ScratchpadSpecName WORKING{"working"};
    const TensorParamName INPUT_T{"input"};
    const TensorParamName OUTPUT_T{"output"};

    ProgramSpec spec;
    spec.name = "reshape_view_tiled_rows";
    // The buffer keeps two input tiles in flight, so the reader fetches the
    // next while the writer copies from the current one.
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = IN_TILES,
            .entry_size = input_tile_size_bytes,
            .num_entries = 2,
            .data_format_metadata = input_dfb_data_format,
        },
    };
    spec.scratchpads = {
        ScratchpadSpec{.unique_id = WORKING, .size_per_node = output_tile_size_bytes},
    };

    const Group<std::string> shape_arg_names = {
        "start_output_page", "end_output_page", "in_rows", "out_rows", "c_tiles", "in_row_tiles", "out_row_tiles"};
    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/reshape_view/device/device/dataflow/reader_reshape_tiled_rows.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = IN_TILES, .accessor_name = "in_tiles", .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_T, .accessor_name = "input"}},
        .compile_time_args = {{"Tile_size_bytes", input_tile_size_bytes}},
        .runtime_arg_schema = {.runtime_arg_names = shape_arg_names},
        .hw_config = create_reader_datamovement_config(),
    };
    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/reshape_view/device/device/dataflow/writer_reshape_tiled_rows.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = IN_TILES, .accessor_name = "in_tiles", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = WORKING, .accessor_name = "working"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_T, .accessor_name = "output"}},
        .compile_time_args =
            {
                {"Tile_size_bytes", input_tile_size_bytes},
                {"element_sz_bytes", tt::datum_size(output_dfb_data_format)},
            },
        .runtime_arg_schema = {.runtime_arg_names = shape_arg_names},
        .hw_config = create_writer_datamovement_config(),
    };
    spec.kernels = {reader, writer};
    // When shape-free, the program serves tensors of other shapes; tiled
    // interleaved accessors do not depend on them.
    const TensorSpecRelaxations relaxations{
        .dynamic_tensor_shape = reshape_view_tiled_rows_is_shape_free(operation_attributes, input_tensor)};
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_T, .spec = input_mt.tensor_spec(), .relaxations = relaxations},
        TensorParameter{.unique_id = OUTPUT_T, .spec = output_mt.tensor_spec(), .relaxations = relaxations},
    };
    spec.work_units = {WorkUnitSpec{
        .name = "main",
        .kernels = {READER, WRITER},
        .target_nodes = reshape_view_tiled_rows_program_cores(operation_attributes, input_tensor, grid, all_cores)}};

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = reshape_view_tiled_rows_run_args(operation_attributes, input_tensor, output_tensor),
    };
}

bool reshape_view_tiled_rows_is_shape_free(const ReshapeViewParams& operation_attributes, const Tensor& input) {
    return operation_attributes.runtime_shapes && !operation_attributes.sub_core_grid.has_value() &&
           !input.memory_config().is_sharded() && !operation_attributes.output_mem_config.is_sharded() &&
           reshape_view_tiled_keeps_last_dim(operation_attributes, input);
}

tt::tt_metal::ProgramRunArgs ReshapeViewTiledRowsProgramFactory::override_runtime_arguments(
    const ReshapeViewParams& operation_attributes,
    const ReshapeViewInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    if (reshape_view_tiled_rows_is_shape_free(operation_attributes, tensor_args.input)) {
        return reshape_view_tiled_rows_run_args(operation_attributes, tensor_args.input, tensor_return_value);
    }
    // The key holds the shapes, so only the tensors change.
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args = {
        {tt::tt_metal::TensorParamName{"input"}, tt::tt_metal::TensorArgument{tensor_args.input.mesh_tensor()}},
        {tt::tt_metal::TensorParamName{"output"}, tt::tt_metal::TensorArgument{tensor_return_value.mesh_tensor()}},
    };
    return run_args;
}

}  // namespace ttnn::prim
