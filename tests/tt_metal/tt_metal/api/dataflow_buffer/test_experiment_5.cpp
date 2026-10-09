// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <tt-metalium/tilize_utils.hpp>

#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

namespace {

constexpr std::uint32_t tile_dim = 32;
constexpr std::uint32_t tile_elements = tile_dim * tile_dim;
constexpr std::uint32_t tile_bytes = tile_elements * sizeof(std::uint16_t);
constexpr std::uint16_t sentinel = 0xFFFF;
constexpr std::uint32_t max_reported_mismatches = 8;

std::uint32_t pad_to_tile(std::uint32_t value) { return (value + tile_dim - 1) / tile_dim * tile_dim; }

std::uint16_t to_bf16_bits(float value) { return std::bit_cast<std::uint16_t>(bfloat16(value)); }

float from_bf16_bits(std::uint16_t bits) { return static_cast<float>(std::bit_cast<bfloat16>(bits)); }

// Hashes (row, col) onto finite, normal bf16 bit patterns so a pure data-movement op stays bit exact
// and the sentinel (a NaN) can never appear in valid data.
std::uint16_t pattern_value(std::uint32_t row, std::uint32_t col) {
    constexpr std::uint32_t mantissa_values = 128;
    constexpr std::uint32_t normal_exponents = 254;
    constexpr std::uint32_t values_per_sign = normal_exponents * mantissa_values;
    constexpr std::uint32_t sign_value = 32768;
    constexpr std::uint32_t upper_half = 65536;
    const std::uint32_t mixed = (row * 7919u + col) * 2654435761u;
    const std::uint32_t index = mixed / upper_half % (2 * values_per_sign);
    const std::uint32_t sign = index / values_per_sign;
    const std::uint32_t rest = index % values_per_sign;
    return static_cast<std::uint16_t>(
        sign * sign_value + (1 + rest / mantissa_values) * mantissa_values + rest % mantissa_values);
}

std::string hex(std::uint16_t value) {
    std::ostringstream os;
    os << "0x" << std::hex << value;
    return os.str();
}

MeshTensor allocate_tiled_tensor(distributed::MeshDevice& device, std::uint32_t num_tiles) {
    const TensorLayout layout(
        DataType::BFLOAT16,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    const std::uint32_t elements_per_tile = tile_bytes / sizeof(std::uint16_t);
    return MeshTensor::allocate_on_device(
        device, TensorSpec(Shape{std::max(num_tiles, 1u), elements_per_tile}, layout));
}

void write_tensor(distributed::MeshDevice& device, const MeshTensor& tensor, const std::vector<std::uint16_t>& data) {
    slow_dispatch::WriteToBuffer(tensor.mesh_buffer(), data);
    m2_writeshard_barrier_uint32(device, tensor, data);
}

void fill_with_sentinel(distributed::MeshDevice& device, const MeshTensor& tensor) {
    write_tensor(
        device, tensor, std::vector<std::uint16_t>(tensor.mesh_buffer().size() / sizeof(std::uint16_t), sentinel));
}

std::vector<std::uint16_t> read_tensor(const MeshTensor& tensor) {
    std::vector<std::uint16_t> data;
    slow_dispatch::ReadFromBuffer(tensor.mesh_buffer(), data);
    return data;
}

std::vector<std::uint16_t> tilize(const std::vector<std::uint16_t>& row_major, std::uint32_t rows, std::uint32_t cols) {
    return tilize_nfaces(row_major, rows, cols);
}

std::vector<std::uint16_t> untilize(const std::vector<std::uint16_t>& tiled, std::uint32_t rows, std::uint32_t cols) {
    return untilize_nfaces(std::vector<std::uint16_t>(tiled.begin(), tiled.begin() + rows * cols), rows, cols);
}

struct MismatchLog {
    std::uint64_t count = 0;
    std::ostringstream details;

    void add(const std::string& where, std::uint16_t expected, std::uint16_t got, const std::string& note) {
        if (count < max_reported_mismatches) {
            details << "  " << where << ": expected " << hex(expected) << " got " << hex(got) << note << "\n";
        }
        ++count;
    }
};

std::string locate_in_input(
    const std::vector<std::uint16_t>& input, std::uint32_t rows, std::uint32_t cols, std::uint16_t value) {
    if (value == sentinel) {
        return " (sentinel: never written)";
    }
    for (std::uint32_t r = 0; r < rows; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
            if (input[r * cols + c] == value) {
                return " (matches input[" + std::to_string(r) + ", " + std::to_string(c) + "])";
            }
        }
    }
    return " (not in input)";
}

struct NlpCreateQkvHeadsCase {
    std::string id;
    std::uint32_t seq_len;
    std::uint32_t width;
    std::uint32_t num_heads;
    std::optional<std::uint32_t> num_kv_heads;
};

struct NlpConcatHeadsCase {
    std::string id;
    std::uint32_t num_heads;
    std::uint32_t seq_len;
    std::uint32_t head_dim;
};

struct GroupNormCase {
    std::string id;
    std::uint32_t spatial;
    std::uint32_t channels;
    float epsilon;
    bool negative_mask;
};

template <typename Case>
std::string case_name(const ::testing::TestParamInfo<Case>& info) {
    return info.param.id;
}

void PrintTo(const NlpCreateQkvHeadsCase& c, std::ostream* os) { *os << c.id; }
void PrintTo(const NlpConcatHeadsCase& c, std::ostream* os) { *os << c.id; }
void PrintTo(const GroupNormCase& c, std::ostream* os) { *os << c.id; }

}  // namespace

class Experiment5_NlpCreateQkvHeads : public UnitMeshFixture,
                                      public ::testing::WithParamInterface<NlpCreateQkvHeadsCase> {};
class Experiment5_NlpConcatHeads : public UnitMeshFixture, public ::testing::WithParamInterface<NlpConcatHeadsCase> {};
class Experiment5_GroupNorm : public UnitMeshFixture, public ::testing::WithParamInterface<GroupNormCase> {};

TEST_P(Experiment5_NlpCreateQkvHeads, Case) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    const auto& p = GetParam();

    // num_kv_heads=None means num_kv_heads=num_heads (fused [Q|K|V]); 0 means Q-only with head_dim = width / num_heads.
    const std::uint32_t num_q_heads = p.num_heads;
    const std::uint32_t num_kv_heads = p.num_kv_heads.value_or(p.num_heads);
    const std::uint32_t head_dim = p.width / (num_q_heads + 2 * num_kv_heads);
    ASSERT_EQ(p.width % (num_q_heads + 2 * num_kv_heads), 0u);
    ASSERT_EQ(head_dim % tile_dim, 0u);
    ASSERT_EQ(p.width % tile_dim, 0u);

    const std::uint32_t seq_padded = pad_to_tile(p.seq_len);
    const std::uint32_t seq_tiles = seq_padded / tile_dim;
    const std::uint32_t in_tiles = seq_tiles * (p.width / tile_dim);
    const std::uint32_t head_tiles = seq_tiles * (head_dim / tile_dim);

    MeshTensor in_tensor = allocate_tiled_tensor(this->device(), in_tiles);
    MeshTensor q_tensor = allocate_tiled_tensor(this->device(), num_q_heads * head_tiles);
    MeshTensor k_tensor = allocate_tiled_tensor(this->device(), num_kv_heads * head_tiles);
    MeshTensor v_tensor = allocate_tiled_tensor(this->device(), num_kv_heads * head_tiles);

    std::vector<std::uint16_t> input(seq_padded * p.width, 0);
    for (std::uint32_t s = 0; s < p.seq_len; ++s) {
        for (std::uint32_t c = 0; c < p.width; ++c) {
            input[s * p.width + c] = pattern_value(s, c);
        }
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName Q_TENSOR{"q_tensor"};
    const m2::TensorParamName K_TENSOR{"k_tensor"};
    const m2::TensorParamName V_TENSOR{"v_tensor"};

    constexpr std::uint8_t num_readers = 4;
    constexpr std::uint8_t num_writers = 2;
    constexpr std::uint32_t dfb_num_entries = 16;
    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = dfb_num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"num_q_heads", num_q_heads},
        {"num_kv_heads", num_kv_heads},
        {"head_dim", head_dim},
        {"seq_tiles", seq_tiles},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_create_qkv_heads_reader.cpp",
        num_readers);
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto writer = make_dm_kernel(
        WRITER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_create_qkv_heads_writer.cpp",
        num_writers);
    writer.compile_time_args = shape_args;
    writer.runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {
        {.tensor_parameter_name = Q_TENSOR, .accessor_name = "q"},
        {.tensor_parameter_name = K_TENSOR, .accessor_name = "k"},
        {.tensor_parameter_name = V_TENSOR, .accessor_name = "v"},
    };

    // A unit is (seq tile, head); every reader thread needs at least one tile or finish() deadlocks.
    const std::uint32_t unit_tiles = (num_kv_heads > 0 ? 3 : 1) * (head_dim / tile_dim);
    const std::uint32_t num_units = seq_tiles * num_q_heads;
    const std::uint32_t min_units_per_node = (num_readers + unit_tiles - 1) / unit_tiles;
    const auto grid = this->device().compute_with_storage_grid_size();
    const std::uint32_t num_nodes = std::min<std::uint32_t>(grid.x * grid.y, num_units / min_units_per_node);
    const std::uint32_t units_per_node = num_units / num_nodes;
    const std::uint32_t extra_units = num_units % num_nodes;
    std::vector<m2::NodeCoord> nodes;
    m2::NodeRangeSet target_nodes;
    for (std::uint32_t i = 0; i < num_nodes; ++i) {
        nodes.push_back(m2::NodeCoord{i % grid.x, i / grid.x});
        target_nodes = target_nodes.merge(m2::NodeRangeSet(m2::NodeRange(nodes.back(), nodes.back())));
    }

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, WRITER},
        .target_nodes = target_nodes,
    };
    m2::ProgramSpec spec{
        .name = "exp5_create_qkv_heads",
        .kernels = {reader, writer},
        .dataflow_buffers = {dfb_in},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = Q_TENSOR, .spec = q_tensor.tensor_spec()},
                {.unique_id = K_TENSOR, .spec = k_tensor.tensor_spec()},
                {.unique_id = V_TENSOR, .spec = v_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(this->device(), spec);

    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    std::uint32_t start_unit = 0;
    for (std::uint32_t i = 0; i < num_nodes; ++i) {
        const std::uint32_t units = units_per_node + (i < extra_units ? 1 : 0);
        m2::AddRuntimeArgsForNode(
            reader_args.runtime_arg_values, nodes[i], {{"start_unit", start_unit}, {"num_units", units}});
        m2::AddRuntimeArgsForNode(
            writer_args.runtime_arg_values, nodes[i], {{"start_unit", start_unit}, {"num_units", units}});
        start_unit += units;
    }
    ASSERT_EQ(start_unit, num_units);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {reader_args, writer_args};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {Q_TENSOR, std::cref(q_tensor)},
        {K_TENSOR, std::cref(k_tensor)},
        {V_TENSOR, std::cref(v_tensor)},
    };
    m2::SetProgramRunArgs(program, params);

    write_tensor(this->device(), in_tensor, tilize(input, seq_padded, p.width));
    fill_with_sentinel(this->device(), q_tensor);
    fill_with_sentinel(this->device(), k_tensor);
    fill_with_sentinel(this->device(), v_tensor);
    LaunchProgram(this->device(), std::move(program));

    struct Output {
        const char* name;
        const MeshTensor& tensor;
        std::uint32_t num_heads;
        std::uint32_t first_head_col;
    };
    const std::vector<Output> outputs = {
        {"q", q_tensor, num_q_heads, 0},
        {"k", k_tensor, num_kv_heads, num_q_heads * head_dim},
        {"v", v_tensor, num_kv_heads, (num_q_heads + num_kv_heads) * head_dim},
    };
    for (const auto& out : outputs) {
        if (out.num_heads == 0) {
            continue;
        }
        const auto got = untilize(read_tensor(out.tensor), out.num_heads * seq_padded, head_dim);
        MismatchLog log;
        for (std::uint32_t h = 0; h < out.num_heads; ++h) {
            for (std::uint32_t s = 0; s < p.seq_len; ++s) {
                for (std::uint32_t d = 0; d < head_dim; ++d) {
                    const std::uint32_t c = out.first_head_col + h * head_dim + d;
                    const std::uint16_t expected = input[s * p.width + c];
                    const std::uint16_t value = got[(h * seq_padded + s) * head_dim + d];
                    if (value != expected) {
                        log.add(
                            std::string(out.name) + "[h=" + std::to_string(h) + ", s=" + std::to_string(s) + ", d=" +
                                std::to_string(d) + "] <- input[" + std::to_string(s) + ", " + std::to_string(c) + "]",
                            expected,
                            value,
                            log.count < max_reported_mismatches ? locate_in_input(input, p.seq_len, p.width, value)
                                                                : "");
                    }
                }
            }
        }
        EXPECT_EQ(log.count, 0u) << out.name << " mismatches:\n" << log.details.str();
    }
}

INSTANTIATE_TEST_SUITE_P(
    Sdxl,
    Experiment5_NlpCreateQkvHeads,
    ::testing::Values(
        NlpCreateQkvHeadsCase{"00_1x1x4096x1920", 4096, 1920, 10, std::nullopt},
        NlpCreateQkvHeadsCase{"01_1x1x4096x640", 4096, 640, 10, 0},
        NlpCreateQkvHeadsCase{"02_1x77x640", 77, 640, 10, 0},
        NlpCreateQkvHeadsCase{"03_1x1x1024x3840", 1024, 3840, 20, std::nullopt},
        NlpCreateQkvHeadsCase{"04_1x1x1024x1280", 1024, 1280, 20, 0},
        NlpCreateQkvHeadsCase{"05_1x77x1280", 77, 1280, 20, 0}),
    case_name<NlpCreateQkvHeadsCase>);

TEST_P(Experiment5_NlpConcatHeads, Case) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    const auto& p = GetParam();
    ASSERT_EQ(p.head_dim % tile_dim, 0u);

    const std::uint32_t seq_padded = pad_to_tile(p.seq_len);
    const std::uint32_t seq_tiles = seq_padded / tile_dim;
    const std::uint32_t out_width = p.num_heads * p.head_dim;
    const std::uint32_t num_tiles = p.num_heads * seq_tiles * (p.head_dim / tile_dim);
    const std::uint32_t in_rows = p.num_heads * seq_padded;

    MeshTensor in_tensor = allocate_tiled_tensor(this->device(), num_tiles);
    MeshTensor out_tensor = allocate_tiled_tensor(this->device(), num_tiles);

    std::vector<std::uint16_t> input(in_rows * p.head_dim, 0);
    for (std::uint32_t h = 0; h < p.num_heads; ++h) {
        for (std::uint32_t s = 0; s < p.seq_len; ++s) {
            for (std::uint32_t d = 0; d < p.head_dim; ++d) {
                input[(h * seq_padded + s) * p.head_dim + d] = pattern_value(h * seq_padded + s, d);
            }
        }
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    constexpr std::uint8_t num_readers = 4;
    constexpr std::uint8_t num_writers = 2;
    constexpr std::uint32_t dfb_num_entries = 16;
    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = dfb_num_entries,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"num_heads", p.num_heads},
        {"head_dim", p.head_dim},
        {"seq_tiles", seq_tiles},
    };

    auto reader = make_dm_kernel(
        READER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_concat_heads_reader.cpp", num_readers);
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"start_seq_tile", "num_seq_tiles"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto writer = make_dm_kernel(
        WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_concat_heads_writer.cpp", num_writers);
    writer.compile_time_args = shape_args;
    writer.runtime_arg_schema = {.runtime_arg_names = {"start_seq_tile", "num_seq_tiles"}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    const auto grid = this->device().compute_with_storage_grid_size();
    const std::uint32_t num_nodes = std::min<std::uint32_t>(grid.x * grid.y, seq_tiles);
    const std::uint32_t rows_per_node = seq_tiles / num_nodes;
    const std::uint32_t extra_rows = seq_tiles % num_nodes;
    std::vector<m2::NodeCoord> nodes;
    for (std::uint32_t i = 0; i < num_nodes; ++i) {
        nodes.push_back(m2::NodeCoord{i % grid.x, i / grid.x});
    }
    m2::NodeRangeSet target_nodes;
    for (const auto& n : nodes) {
        target_nodes = target_nodes.merge(m2::NodeRangeSet(m2::NodeRange(n, n)));
    }

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, WRITER},
        .target_nodes = target_nodes,
    };
    m2::ProgramSpec spec{
        .name = "exp5_concat_heads",
        .kernels = {reader, writer},
        .dataflow_buffers = {dfb_in},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(this->device(), spec);

    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    std::uint32_t start_row = 0;
    for (std::uint32_t i = 0; i < num_nodes; ++i) {
        const std::uint32_t rows = rows_per_node + (i < extra_rows ? 1 : 0);
        m2::AddRuntimeArgsForNode(
            reader_args.runtime_arg_values, nodes[i], {{"start_seq_tile", start_row}, {"num_seq_tiles", rows}});
        m2::AddRuntimeArgsForNode(
            writer_args.runtime_arg_values, nodes[i], {{"start_seq_tile", start_row}, {"num_seq_tiles", rows}});
        start_row += rows;
    }
    ASSERT_EQ(start_row, seq_tiles);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {reader_args, writer_args};
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(this->device(), in_tensor, tilize(input, in_rows, p.head_dim));
    fill_with_sentinel(this->device(), out_tensor);
    LaunchProgram(this->device(), std::move(program));

    const auto got = untilize(read_tensor(out_tensor), seq_padded, out_width);
    MismatchLog log;
    for (std::uint32_t s = 0; s < p.seq_len; ++s) {
        for (std::uint32_t h = 0; h < p.num_heads; ++h) {
            for (std::uint32_t d = 0; d < p.head_dim; ++d) {
                const std::uint16_t expected = input[(h * seq_padded + s) * p.head_dim + d];
                const std::uint16_t value = got[s * out_width + h * p.head_dim + d];
                if (value != expected) {
                    log.add(
                        "out[s=" + std::to_string(s) + ", c=" + std::to_string(h * p.head_dim + d) + "] <- in[h=" +
                            std::to_string(h) + ", s=" + std::to_string(s) + ", d=" + std::to_string(d) + "]",
                        expected,
                        value,
                        log.count < max_reported_mismatches ? locate_in_input(input, in_rows, p.head_dim, value) +
                                                                  " (row = h * " + std::to_string(seq_padded) + " + s)"
                                                            : "");
                }
            }
        }
    }
    EXPECT_EQ(log.count, 0u) << "out mismatches:\n" << log.details.str();
}

INSTANTIATE_TEST_SUITE_P(
    Sdxl,
    Experiment5_NlpConcatHeads,
    ::testing::Values(
        NlpConcatHeadsCase{"00_1x10x4096x64", 10, 4096, 64}, NlpConcatHeadsCase{"01_1x20x1024x64", 20, 1024, 64}),
    case_name<NlpConcatHeadsCase>);

namespace {

// Host copy of ttnn create_group_norm_input_mask(C, G, num_cores_across_channel=1): per group one
// [32, mask_width] tile row with 1.0 in the group's columns, starting at the group's offset within its first tile.
std::vector<std::uint16_t> make_group_norm_mask(
    std::uint32_t channels, std::uint32_t num_groups, std::uint32_t mask_width, bool negative) {
    const std::uint32_t group_size = channels / num_groups;
    const std::uint16_t inside = to_bf16_bits(negative ? 0.0f : 1.0f);
    const std::uint16_t outside = to_bf16_bits(negative ? 1.0f : 0.0f);
    std::vector<std::uint16_t> mask(num_groups * tile_dim * mask_width, outside);
    std::uint32_t start = 0;
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        const std::uint32_t end = std::min(start + group_size, mask_width);
        for (std::uint32_t r = 0; r < tile_dim; ++r) {
            for (std::uint32_t c = start; c < end; ++c) {
                mask[(g * tile_dim + r) * mask_width + c] = inside;
            }
        }
        start = (start + group_size % tile_dim) % tile_dim;
    }
    return mask;
}

// ttnn find_max_tile_span: widest tile span any group covers, i.e. the mask width in tiles.
std::uint32_t max_group_tile_span(std::uint32_t channels, std::uint32_t group_size) {
    std::uint32_t span = 0;
    for (std::uint32_t start = 0; start < channels; start += group_size) {
        span = std::max(span, (start + group_size - 1) / tile_dim - start / tile_dim + 1);
    }
    return span;
}

double pcc(const std::vector<float>& a, const std::vector<float>& b) {
    double mean_a = 0.0;
    double mean_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mean_a += a[i];
        mean_b += b[i];
    }
    mean_a /= a.size();
    mean_b /= b.size();
    double cov = 0.0;
    double var_a = 0.0;
    double var_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        cov += (a[i] - mean_a) * (b[i] - mean_b);
        var_a += (a[i] - mean_a) * (a[i] - mean_a);
        var_b += (b[i] - mean_b) * (b[i] - mean_b);
    }
    return cov / std::sqrt(var_a * var_b);
}

}  // namespace

TEST_P(Experiment5_GroupNorm, Case) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    const auto& p = GetParam();

    constexpr std::uint32_t num_groups = 32;
    constexpr double min_pcc = 0.999;
    ASSERT_EQ(p.spatial % tile_dim, 0u);
    ASSERT_EQ(p.channels % tile_dim, 0u);
    ASSERT_EQ(p.channels % num_groups, 0u);

    const std::uint32_t group_size = p.channels / num_groups;
    const std::uint32_t spatial_tiles = p.spatial / tile_dim;
    const std::uint32_t channel_tiles = p.channels / tile_dim;
    const std::uint32_t mask_width_tiles = max_group_tile_span(p.channels, group_size);
    const std::uint32_t mask_width = mask_width_tiles * tile_dim;

    std::mt19937 gen(0);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<std::uint16_t> input(p.spatial * p.channels);
    for (auto& x : input) {
        x = to_bf16_bits(normal(gen));
    }
    // Gamma/beta as a TILE [32, C] row: row 0 holds the per-channel values, rows 1..31 are zero padding.
    std::vector<std::uint16_t> gamma(tile_dim * p.channels, 0);
    std::vector<std::uint16_t> beta(tile_dim * p.channels, 0);
    for (std::uint32_t c = 0; c < p.channels; ++c) {
        gamma[c] = to_bf16_bits(normal(gen) * 0.1f + 1.0f);
    }
    for (std::uint32_t c = 0; c < p.channels; ++c) {
        beta[c] = to_bf16_bits(normal(gen) * 0.1f);
    }
    const auto input_mask = make_group_norm_mask(p.channels, num_groups, mask_width, false);
    const auto negative_mask = make_group_norm_mask(p.channels, num_groups, mask_width, true);

    std::vector<float> golden(p.spatial * p.channels);
    for (std::uint32_t g = 0; g < num_groups; ++g) {
        double sum = 0.0;
        for (std::uint32_t s = 0; s < p.spatial; ++s) {
            for (std::uint32_t c = g * group_size; c < (g + 1) * group_size; ++c) {
                sum += from_bf16_bits(input[s * p.channels + c]);
            }
        }
        const double count = static_cast<double>(p.spatial) * group_size;
        const double mean = sum / count;
        double sq = 0.0;
        for (std::uint32_t s = 0; s < p.spatial; ++s) {
            for (std::uint32_t c = g * group_size; c < (g + 1) * group_size; ++c) {
                const double centered = from_bf16_bits(input[s * p.channels + c]) - mean;
                sq += centered * centered;
            }
        }
        const double inv_std = 1.0 / std::sqrt(sq / count + p.epsilon);
        for (std::uint32_t s = 0; s < p.spatial; ++s) {
            for (std::uint32_t c = g * group_size; c < (g + 1) * group_size; ++c) {
                golden[s * p.channels + c] = static_cast<float>(
                    (from_bf16_bits(input[s * p.channels + c]) - mean) * inv_std * from_bf16_bits(gamma[c]) +
                    from_bf16_bits(beta[c]));
            }
        }
    }

    MeshTensor in_tensor = allocate_tiled_tensor(this->device(), spatial_tiles * channel_tiles);
    MeshTensor gamma_tensor = allocate_tiled_tensor(this->device(), channel_tiles);
    MeshTensor beta_tensor = allocate_tiled_tensor(this->device(), channel_tiles);
    MeshTensor mask_tensor = allocate_tiled_tensor(this->device(), num_groups * mask_width_tiles);
    MeshTensor negative_mask_tensor = allocate_tiled_tensor(this->device(), num_groups * mask_width_tiles);
    MeshTensor out_tensor = allocate_tiled_tensor(this->device(), spatial_tiles * channel_tiles);

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_GAMMA{"dfb_gamma"};
    const m2::DFBSpecName DFB_BETA{"dfb_beta"};
    const m2::DFBSpecName DFB_MASK{"dfb_mask"};
    const m2::DFBSpecName DFB_NEGATIVE_MASK{"dfb_negative_mask"};
    const m2::DFBSpecName DFB_OUT{"dfb_out"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName GAMMA_TENSOR{"gamma_tensor"};
    const m2::TensorParamName BETA_TENSOR{"beta_tensor"};
    const m2::TensorParamName MASK_TENSOR{"mask_tensor"};
    const m2::TensorParamName NEGATIVE_MASK_TENSOR{"negative_mask_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    constexpr std::uint32_t data_num_entries = 8;
    constexpr std::uint32_t param_num_entries = 2;
    const auto make_dfb = [](const m2::DFBSpecName& name, std::uint32_t num_entries) {
        return m2::DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_bytes,
            .num_entries = num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };
    const auto bind = [](const m2::DFBSpecName& name, const char* accessor, m2::DFBEndpointType endpoint) {
        return m2::KernelSpec::DFBBinding{
            .dfb_spec_name = name,
            .accessor_name = accessor,
            .endpoint_type = endpoint,
            .access_pattern = m2::DFBAccessPattern::STRIDED};
    };
    constexpr auto PRODUCER = m2::DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = m2::DFBEndpointType::CONSUMER;

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"num_groups", num_groups},
        {"num_channels", p.channels},
        {"spatial_size", p.spatial},
        {"mask_width_tiles", mask_width_tiles},
        {"use_negative_mask", p.negative_mask ? 1u : 0u},
    };
    const std::vector<std::string> block_args = {
        "start_spatial_tile", "num_spatial_tiles", "start_channel_tile", "num_channel_tiles"};

    auto reader = make_dm_kernel(
        READER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_group_norm_reader.cpp", 1);
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = block_args};
    reader.dfb_bindings = {
        bind(DFB_IN, "in", PRODUCER),
        bind(DFB_GAMMA, "gamma", PRODUCER),
        bind(DFB_BETA, "beta", PRODUCER),
        bind(DFB_MASK, "input_mask", PRODUCER),
        bind(DFB_NEGATIVE_MASK, "negative_mask", PRODUCER),
    };
    reader.tensor_bindings = {
        {.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"},
        {.tensor_parameter_name = GAMMA_TENSOR, .accessor_name = "gamma"},
        {.tensor_parameter_name = BETA_TENSOR, .accessor_name = "beta"},
        {.tensor_parameter_name = MASK_TENSOR, .accessor_name = "input_mask"},
        {.tensor_parameter_name = NEGATIVE_MASK_TENSOR, .accessor_name = "negative_mask"},
    };

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_group_norm_compute.cpp", 1);
    compute.compile_time_args = shape_args;
    compute.compile_time_args["epsilon"] = std::bit_cast<std::uint32_t>(p.epsilon);
    compute.runtime_arg_schema = {.runtime_arg_names = block_args};
    compute.dfb_bindings = {
        bind(DFB_IN, "in", CONSUMER),
        bind(DFB_GAMMA, "gamma", CONSUMER),
        bind(DFB_BETA, "beta", CONSUMER),
        bind(DFB_MASK, "input_mask", CONSUMER),
        bind(DFB_NEGATIVE_MASK, "negative_mask", CONSUMER),
        bind(DFB_OUT, "out", PRODUCER),
    };

    auto writer = make_dm_kernel(
        WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_group_norm_writer.cpp", 1);
    writer.compile_time_args = shape_args;
    writer.runtime_arg_schema = {.runtime_arg_names = block_args};
    writer.dfb_bindings = {bind(DFB_OUT, "out", CONSUMER)};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, COMPUTE, WRITER},
        .target_nodes = m2::NodeCoord{0, 0},
    };
    m2::ProgramSpec spec{
        .name = "exp5_group_norm",
        .kernels = {reader, compute, writer},
        .dataflow_buffers =
            {make_dfb(DFB_IN, data_num_entries),
             make_dfb(DFB_GAMMA, param_num_entries),
             make_dfb(DFB_BETA, param_num_entries),
             make_dfb(DFB_MASK, param_num_entries),
             make_dfb(DFB_NEGATIVE_MASK, param_num_entries),
             make_dfb(DFB_OUT, data_num_entries)},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = GAMMA_TENSOR, .spec = gamma_tensor.tensor_spec()},
                {.unique_id = BETA_TENSOR, .spec = beta_tensor.tensor_spec()},
                {.unique_id = MASK_TENSOR, .spec = mask_tensor.tensor_spec()},
                {.unique_id = NEGATIVE_MASK_TENSOR, .spec = negative_mask_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(this->device(), spec);

    const m2::NodeCoord node{0, 0};
    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs compute_args{.kernel = COMPUTE};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    for (auto* args : {&reader_args, &compute_args, &writer_args}) {
        m2::AddRuntimeArgsForNode(
            args->runtime_arg_values,
            node,
            {{"start_spatial_tile", 0},
             {"num_spatial_tiles", spatial_tiles},
             {"start_channel_tile", 0},
             {"num_channel_tiles", channel_tiles}});
    }

    m2::ProgramRunArgs params;
    params.kernel_run_args = {reader_args, compute_args, writer_args};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)},
        {GAMMA_TENSOR, std::cref(gamma_tensor)},
        {BETA_TENSOR, std::cref(beta_tensor)},
        {MASK_TENSOR, std::cref(mask_tensor)},
        {NEGATIVE_MASK_TENSOR, std::cref(negative_mask_tensor)},
        {OUT_TENSOR, std::cref(out_tensor)},
    };
    m2::SetProgramRunArgs(program, params);

    write_tensor(this->device(), in_tensor, tilize(input, p.spatial, p.channels));
    write_tensor(this->device(), gamma_tensor, tilize(gamma, tile_dim, p.channels));
    write_tensor(this->device(), beta_tensor, tilize(beta, tile_dim, p.channels));
    write_tensor(this->device(), mask_tensor, tilize(input_mask, num_groups * tile_dim, mask_width));
    write_tensor(this->device(), negative_mask_tensor, tilize(negative_mask, num_groups * tile_dim, mask_width));
    fill_with_sentinel(this->device(), out_tensor);
    LaunchProgram(this->device(), std::move(program));

    const auto got_bits = untilize(read_tensor(out_tensor), p.spatial, p.channels);
    std::vector<float> got(got_bits.size());
    std::uint64_t non_finite = 0;
    for (std::size_t i = 0; i < got_bits.size(); ++i) {
        got[i] = from_bf16_bits(got_bits[i]);
        non_finite += std::isfinite(got[i]) ? 0 : 1;
    }
    EXPECT_EQ(non_finite, 0u) << "non-finite outputs (sentinel " << hex(sentinel) << " = never written)";
    const double out_pcc = pcc(golden, got);
    EXPECT_GE(out_pcc, min_pcc) << "first values: golden " << golden[0] << ", " << golden[1] << " got " << got[0]
                                << ", " << got[1];
}

INSTANTIATE_TEST_SUITE_P(
    Sdxl,
    Experiment5_GroupNorm,
    ::testing::Values(
        GroupNormCase{"00_1x1x16384x320", 16384, 320, 1e-5f, false},
        GroupNormCase{"01_1x1x4096x320", 4096, 320, 1e-5f, false},
        GroupNormCase{"02_1x1x4096x640", 4096, 640, 1e-5f, false},
        GroupNormCase{"03_1x1x4096x640", 4096, 640, 1e-6f, false},
        GroupNormCase{"04_1x1x1024x640", 1024, 640, 1e-5f, false},
        GroupNormCase{"05_1x1x1024x1280", 1024, 1280, 1e-5f, false},
        GroupNormCase{"06_1x1x1024x1280", 1024, 1280, 1e-6f, false},
        GroupNormCase{"07_1x1x1024x2560", 1024, 2560, 1e-5f, false},
        GroupNormCase{"08_1x1x1024x1920", 1024, 1920, 1e-5f, false},
        GroupNormCase{"09_1x1x4096x1920", 4096, 1920, 1e-5f, false},
        GroupNormCase{"10_1x1x4096x1280", 4096, 1280, 1e-5f, false},
        GroupNormCase{"11_1x1x4096x960", 4096, 960, 1e-5f, false},
        GroupNormCase{"12_1x1x16384x960", 16384, 960, 1e-5f, true},
        GroupNormCase{"13_1x1x16384x640", 16384, 640, 1e-5f, true}),
    case_name<GroupNormCase>);

}  // namespace tt::tt_metal
