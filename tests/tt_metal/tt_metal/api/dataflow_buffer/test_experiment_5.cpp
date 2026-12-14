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

// Runs the whole group_norm pipeline on num_columns x 4 nodes: cluster column x owns channels
// [x * C / num_columns, (x + 1) * C / num_columns), node row r a quarter of the rows. Each column's channels are
// laid out padded to a multiple of 64 (an even number of tiles, so every Neo owns a cluster tile per chunk), which is
// what tilizing a row-major block shard on device would give. Returns y as row-major [spatial, channels].
std::vector<float> run_group_norm_grid(
    distributed::MeshDevice& device,
    std::uint32_t num_columns,
    std::uint32_t spatial,
    std::uint32_t total_channels,
    float epsilon,
    const std::vector<std::uint16_t>& x_in,
    const std::vector<float>& gamma_in,
    const std::vector<float>& beta_in) {
    constexpr std::uint32_t num_nodes = 4;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    constexpr std::uint32_t num_groups_total = 32;
    static_assert(num_stats * chunk_cols == num_neos);
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);
    TT_FATAL(num_groups_total % num_columns == 0, "groups must split evenly over the cluster columns");
    const std::uint32_t num_groups = num_groups_total / num_columns;
    TT_FATAL(num_stats * num_groups <= tile_dim, "the group tile holds [sum x | sum x^2] for every group");
    const std::uint32_t channels = total_channels / num_columns;
    const std::uint32_t rows = spatial / num_nodes;
    const std::uint32_t chunk_width = chunk_cols * tile_dim;
    const std::uint32_t cols = (channels + chunk_width - 1) / chunk_width * chunk_width;
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    const std::uint32_t tensor_tile_cols = num_columns * tile_cols;
    const std::uint32_t channels_per_group = channels / num_groups;
    const std::uint32_t num_cluster_tiles = num_stats * tile_cols;
    TT_FATAL(rows % (tile_dim * num_neos) == 0, "every Neo needs whole tile-rows");
    const auto grid = device.compute_with_storage_grid_size();
    TT_FATAL(grid.x >= num_columns && grid.y >= num_nodes, "grid {}x{} too small", grid.x, grid.y);

    constexpr std::uint32_t consts_per_col = 5;
    const std::uint32_t num_fold_tiles = num_cluster_tiles + consts_per_col * tile_cols;
    const std::uint32_t num_ab_tiles = 2 * tile_cols;
    MeshTensor in_tensor = allocate_tiled_tensor(device, num_nodes * tile_rows * tensor_tile_cols);
    MeshTensor fold_tensor = allocate_tiled_tensor(device, num_columns * num_fold_tiles);
    MeshTensor out_tensor = allocate_tiled_tensor(device, num_nodes * tile_rows * tensor_tile_cols);

    const std::uint32_t width = num_columns * cols;
    std::vector<std::uint16_t> input(spatial * width, 0);
    for (std::uint32_t r = 0; r < spatial; ++r) {
        for (std::uint32_t x = 0; x < num_columns; ++x) {
            for (std::uint32_t c = 0; c < channels; ++c) {
                input[r * width + x * cols + c] = x_in[r * total_channels + x * channels + c];
            }
        }
    }

    // Per cluster column: the F tiles, then per column tile k [E_mean_k, E_sq_k, eps, gamma_k, beta_k].
    const std::uint16_t one = to_bf16_bits(1.0f);
    const std::uint32_t fold_width = num_columns * num_fold_tiles * tile_dim;
    std::vector<std::uint16_t> fold_rm(tile_dim * fold_width, 0);
    for (std::uint32_t x = 0; x < num_columns; ++x) {
        auto fold_at = [&](std::uint32_t tile, std::uint32_t r, std::uint32_t c) -> std::uint16_t& {
            return fold_rm[r * fold_width + (x * num_fold_tiles + tile) * tile_dim + c];
        };
        for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
            const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
            for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
                for (std::uint32_t k = 0; k < num_cols; ++k) {
                    const std::uint32_t page = num_stats * first_col + stat * num_cols + k;
                    for (std::uint32_t c = 0; c < tile_dim; ++c) {
                        const std::uint32_t channel = (first_col + k) * tile_dim + c;
                        if (channel < channels) {
                            fold_at(page, c, stat * num_groups + channel / channels_per_group) = one;
                        }
                    }
                }
            }
        }
        for (std::uint32_t k = 0; k < tile_cols; ++k) {
            const std::uint32_t base = num_cluster_tiles + consts_per_col * k;
            for (std::uint32_t c = 0; c < tile_dim; ++c) {
                const std::uint32_t channel = k * tile_dim + c;
                fold_at(base + 2, 0, c) = to_bf16_bits(epsilon);
                if (channel < channels) {
                    const std::uint32_t group = channel / channels_per_group;
                    fold_at(base, group, c) = one;
                    fold_at(base + 1, num_groups + group, c) = one;
                    fold_at(base + 3, 0, c) = to_bf16_bits(gamma_in[x * channels + channel]);
                    fold_at(base + 4, 0, c) = to_bf16_bits(beta_in[x * channels + channel]);
                }
            }
        }
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_PARTIAL{"dfb_partial"};
    const m2::DFBSpecName DFB_BCAST{"dfb_bcast"};
    const m2::DFBSpecName DFB_CLUSTER{"dfb_cluster"};
    const m2::DFBSpecName DFB_FOLD{"dfb_fold"};
    const m2::DFBSpecName DFB_FOLD_MATRIX{"dfb_fold_matrix"};
    const m2::DFBSpecName DFB_GROUP{"dfb_group"};
    const m2::DFBSpecName DFB_XC{"dfb_xc"};
    const m2::DFBSpecName DFB_AB{"dfb_ab"};
    const m2::DFBSpecName DFB_ABX{"dfb_abx"};
    const m2::DFBSpecName DFB_OUT{"dfb_out"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName FOLD_READER{"fold_reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName PARTIAL_RELAY{"partial_relay"};
    const m2::KernelSpecName CLUSTER_RELAY{"cluster_relay"};
    const m2::KernelSpecName EXCHANGE{"exchange"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::SemaphoreSpecName ARRIVED{"arrived"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName FOLD_TENSOR{"fold_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_partial{
        .unique_id = DFB_PARTIAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_bcast{
        .unique_id = DFB_BCAST,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_cluster{
        .unique_id = DFB_CLUSTER,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    // The Neos fold only after the last chunk, so this must hold every cluster tile or S2 stalls.
    m2::DataflowBufferSpec dfb_fold{
        .unique_id = DFB_FOLD,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_cluster_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_fold_matrix{
        .unique_id = DFB_FOLD_MATRIX,
        .entry_size = tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_group{
        .unique_id = DFB_GROUP,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_xc{
        .unique_id = DFB_XC,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_nodes,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_ab{
        .unique_id = DFB_AB,
        .entry_size = fp32_tile_bytes,
        .num_entries = 8,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_abx{
        .unique_id = DFB_ABX,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_ab_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float16_b};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
        {"num_nodes", num_nodes},
    };

    auto reader = make_dm_kernel(
        READER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_reader.cpp", 1, {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.compile_time_args["tensor_tile_cols"] = tensor_tile_cols;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row", "first_tile_col"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto fold_reader = make_dm_kernel(
        FOLD_READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_fold_matrix_reader.cpp",
        1,
        {DFB_FOLD_MATRIX});
    fold_reader.compile_time_args = {{"num_tiles", num_fold_tiles}};
    fold_reader.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    fold_reader.dfb_bindings = {
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    fold_reader.tensor_bindings = {{.tensor_parameter_name = FOLD_TENSOR, .accessor_name = "fold"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{
        .enable_32_bit_dest = true,
        .unpack_modes = {
            {DFB_BCAST, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_FOLD, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_XC, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_ABX, tt::tt_metal::UnpackMode::UnpackToSrc}}};
    const float inv_n = 1.0f / static_cast<float>(spatial * channels_per_group);
    compute.compile_time_args = shape_args;
    compute.compile_time_args["inv_n_bits"] = std::bit_cast<std::uint32_t>(inv_n);
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "partial",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "bcast",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "cluster",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_FOLD,
         .accessor_name = "fold",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "consts",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_AB,
         .accessor_name = "ab",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_ABX,
         .accessor_name = "abx",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto make_relay = [](const m2::KernelSpecName& name,
                         const m2::DFBSpecName& src,
                         const m2::DFBSpecName& dst,
                         std::uint32_t num_tiles) {
        auto relay = make_dm_kernel(
            name, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_relay.cpp", 1, {src, dst});
        relay.compile_time_args = {{"num_tiles", num_tiles}};
        relay.dfb_bindings = {
            {.dfb_spec_name = src,
             .accessor_name = "src",
             .endpoint_type = m2::DFBEndpointType::CONSUMER,
             .access_pattern = m2::DFBAccessPattern::STRIDED},
            {.dfb_spec_name = dst,
             .accessor_name = "dst",
             .endpoint_type = m2::DFBEndpointType::PRODUCER,
             .access_pattern = m2::DFBAccessPattern::STRIDED}};
        return relay;
    };
    auto partial_relay = make_relay(PARTIAL_RELAY, DFB_PARTIAL, DFB_BCAST, num_cluster_tiles * num_neos);
    auto cluster_relay = make_relay(CLUSTER_RELAY, DFB_CLUSTER, DFB_FOLD, num_cluster_tiles);

    auto exchange = make_dm_kernel(
        EXCHANGE,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_exchange_affine.cpp",
        1,
        {DFB_GROUP, DFB_XC, DFB_AB, DFB_ABX});
    exchange.compile_time_args = {{"num_nodes", num_nodes}, {"num_neos", num_neos}, {"num_ab_tiles", num_ab_tiles}};
    exchange.runtime_arg_schema = {.runtime_arg_names = {"my_row", "column_x", "row_y0", "row_y1", "row_y2", "row_y3"}};
    exchange.semaphore_bindings = {{.semaphore_spec_name = ARRIVED, .accessor_name = "arrived"}};
    exchange.dfb_bindings = {
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_AB,
         .accessor_name = "ab",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_ABX,
         .accessor_name = "abx",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer =
        make_dm_kernel(WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_writer.cpp", 1);
    writer.compile_time_args = shape_args;
    writer.compile_time_args["tensor_tile_cols"] = tensor_tile_cols;
    writer.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row", "first_tile_col"}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    const m2::NodeRange nodes(m2::NodeCoord{0, 0}, m2::NodeCoord{num_columns - 1, num_nodes - 1});
    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, FOLD_READER, COMPUTE, PARTIAL_RELAY, CLUSTER_RELAY, EXCHANGE, WRITER},
        .target_nodes = nodes,
    };
    const m2::SemaphoreSpec arrived{.unique_id = ARRIVED, .target_nodes = nodes};
    m2::ProgramSpec spec{
        .name = "exp5_gn_grid",
        .kernels = {reader, fold_reader, compute, partial_relay, cluster_relay, exchange, writer},
        .dataflow_buffers =
            {dfb_in,
             dfb_scaler,
             dfb_partial,
             dfb_bcast,
             dfb_cluster,
             dfb_fold,
             dfb_fold_matrix,
             dfb_group,
             dfb_xc,
             dfb_ab,
             dfb_abx,
             dfb_out},
        .semaphores = {arrived},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = FOLD_TENSOR, .spec = fold_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs fold_reader_args{.kernel = FOLD_READER};
    m2::ProgramRunArgs::KernelRunArgs exchange_args{.kernel = EXCHANGE};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    for (std::uint32_t x = 0; x < num_columns; ++x) {
        std::vector<CoreCoord> row_coords;
        for (std::uint32_t row = 0; row < num_nodes; ++row) {
            row_coords.push_back(device.worker_core_from_logical_core(CoreCoord(x, row)));
        }
        for (std::uint32_t row = 0; row < num_nodes; ++row) {
            const m2::NodeCoord node{x, row};
            m2::AddRuntimeArgsForNode(
                reader_args.runtime_arg_values,
                node,
                {{"first_tile_row", row * tile_rows}, {"first_tile_col", x * tile_cols}});
            m2::AddRuntimeArgsForNode(fold_reader_args.runtime_arg_values, node, {{"first_page", x * num_fold_tiles}});
            m2::AddRuntimeArgsForNode(
                exchange_args.runtime_arg_values,
                node,
                {{"my_row", row},
                 {"column_x", static_cast<std::uint32_t>(row_coords[0].x)},
                 {"row_y0", static_cast<std::uint32_t>(row_coords[0].y)},
                 {"row_y1", static_cast<std::uint32_t>(row_coords[1].y)},
                 {"row_y2", static_cast<std::uint32_t>(row_coords[2].y)},
                 {"row_y3", static_cast<std::uint32_t>(row_coords[3].y)}});
            m2::AddRuntimeArgsForNode(
                writer_args.runtime_arg_values,
                node,
                {{"first_tile_row", row * tile_rows}, {"first_tile_col", x * tile_cols}});
        }
    }
    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        reader_args,
        fold_reader_args,
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = PARTIAL_RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = CLUSTER_RELAY},
        exchange_args,
        writer_args};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)}, {FOLD_TENSOR, std::cref(fold_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, spatial, width));
    write_tensor(device, fold_tensor, tilize(fold_rm, tile_dim, fold_width));
    fill_with_sentinel(device, out_tensor);
    LaunchProgram(device, std::move(program));

    const auto got_bits = untilize(read_tensor(out_tensor), spatial, width);
    std::vector<float> y(spatial * total_channels);
    for (std::uint32_t r = 0; r < spatial; ++r) {
        for (std::uint32_t x = 0; x < num_columns; ++x) {
            for (std::uint32_t c = 0; c < channels; ++c) {
                y[r * total_channels + x * channels + c] = from_bf16_bits(got_bits[r * width + x * cols + c]);
            }
        }
    }
    return y;
}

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

    // The 8x4 grid: 8 cluster columns of 4 groups each, 4 node rows.
    std::vector<float> gamma_row(p.channels);
    std::vector<float> beta_row(p.channels);
    for (std::uint32_t c = 0; c < p.channels; ++c) {
        gamma_row[c] = from_bf16_bits(gamma[c]);
        beta_row[c] = from_bf16_bits(beta[c]);
    }
    constexpr std::uint32_t num_columns = 8;
    const std::vector<float> got =
        run_group_norm_grid(this->device(), num_columns, p.spatial, p.channels, p.epsilon, input, gamma_row, beta_row);
    std::uint64_t non_finite = 0;
    for (const float value : got) {
        non_finite += std::isfinite(value) ? 0 : 1;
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

m2::ProgramRunArgs::KernelRunArgs single_node_reader_args(const m2::KernelSpecName& reader) {
    m2::ProgramRunArgs::KernelRunArgs args{.kernel = reader};
    m2::AddRuntimeArgsForNode(args.runtime_arg_values, m2::NodeCoord{0, 0}, {{"first_tile_row", 0}});
    return args;
}

m2::ProgramRunArgs::KernelRunArgs column_args(
    const m2::KernelSpecName& kernel,
    std::uint32_t num_nodes,
    const std::vector<std::pair<std::string, std::uint32_t>>& values) {
    m2::ProgramRunArgs::KernelRunArgs args{.kernel = kernel};
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        for (const auto& [name, value] : values) {
            args.runtime_arg_values[name][m2::NodeCoord{0, row}] = value;
        }
    }
    return args;
}

void run_group_norm_column_sums(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 4;
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);

    MeshTensor in_tensor = allocate_tiled_tensor(device, tile_rows * tile_cols);
    const TensorLayout out_layout(
        DataType::FLOAT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    MeshTensor out_tensor =
        MeshTensor::allocate_on_device(device, TensorSpec(Shape{tile_cols * num_neos, tile_elements}, out_layout));

    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_OUT{"dfb_out"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_reader.cpp",
        1,
        {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_colsum_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{.enable_32_bit_dest = true};
    compute.compile_time_args = shape_args;
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer = make_dm_kernel(
        WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_writer.cpp", 1);
    writer.compile_time_args = shape_args;
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, COMPUTE, WRITER},
        .target_nodes = m2::NodeCoord{0, 0},
    };
    m2::ProgramSpec spec{
        .name = "exp5_gn_colsum",
        .kernels = {reader, compute, writer},
        .dataflow_buffers = {dfb_in, dfb_scaler, dfb_out},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        single_node_reader_args(READER),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = WRITER}};
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, rows, cols));
    // A finite sentinel far outside any column sum: the write barrier compares the readback, which NaN never passes.
    const std::vector<float> sentinel_fill(tile_cols * num_neos * tile_elements, 1e30f);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), sentinel_fill);
    m2_writeshard_barrier_uint32(device, out_tensor, sentinel_fill);
    LaunchProgram(device, std::move(program));

    std::vector<float> got;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), got);

    // Row 0 of a 32x32 tile is face 0 row 0 (columns 0..15) followed by face 1 row 0 (columns 16..31).
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_elements = face_dim * face_dim;
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    for (std::uint32_t tile_col = 0; tile_col < tile_cols; ++tile_col) {
        for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
            const std::uint32_t page = tile_col * num_neos + neo;
            for (std::uint32_t c = 0; c < tile_dim; ++c) {
                double expected = 0.0;
                double magnitude = 0.0;
                for (std::uint32_t tile_row = neo; tile_row < tile_rows; tile_row += num_neos) {
                    for (std::uint32_t r = 0; r < tile_dim; ++r) {
                        const float x =
                            from_bf16_bits(input[(tile_row * tile_dim + r) * cols + tile_col * tile_dim + c]);
                        expected += x;
                        magnitude += std::abs(x);
                    }
                }
                const std::uint32_t in_tile = c < face_dim ? c : face_elements + c - face_dim;
                const float value = got[page * tile_elements + in_tile];
                if (!(std::abs(value - expected) <= 1e-3 * magnitude)) {
                    if (mismatches < max_reported_mismatches) {
                        details << "neo " << neo << " column " << tile_col * tile_dim + c << ": expected " << expected
                                << " got " << value << "\n";
                    }
                    ++mismatches;
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormColumnSums) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    // One cluster's shard on the 8x4 grid, padded to whole tiles: case 00 [4096, 40] and case 07 [256, 320].
    {
        SCOPED_TRACE("case 00 shard [4096, 64]");
        run_group_norm_column_sums(this->device(), 4096, 64);
    }
    {
        SCOPED_TRACE("case 07 shard [256, 320]");
        run_group_norm_column_sums(this->device(), 256, 320);
    }
}

void run_group_norm_stats(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);

    MeshTensor in_tensor = allocate_tiled_tensor(device, tile_rows * tile_cols);
    const TensorLayout out_layout(
        DataType::FLOAT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    MeshTensor out_tensor = MeshTensor::allocate_on_device(
        device, TensorSpec(Shape{num_stats * tile_cols * num_neos, tile_elements}, out_layout));

    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_OUT{"dfb_out"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
        {"num_stats", num_stats},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_reader.cpp",
        1,
        {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_stats_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{.enable_32_bit_dest = true};
    compute.compile_time_args = shape_args;
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer = make_dm_kernel(
        WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_stats_writer.cpp", 1);
    writer.compile_time_args = shape_args;
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, COMPUTE, WRITER},
        .target_nodes = m2::NodeCoord{0, 0},
    };
    m2::ProgramSpec spec{
        .name = "exp5_gn_stats",
        .kernels = {reader, compute, writer},
        .dataflow_buffers = {dfb_in, dfb_scaler, dfb_out},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        single_node_reader_args(READER),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = WRITER}};
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, rows, cols));
    // A finite sentinel far outside any column sum: the write barrier compares the readback, which NaN never passes.
    const std::vector<float> sentinel_fill(num_stats * tile_cols * num_neos * tile_elements, 1e30f);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), sentinel_fill);
    m2_writeshard_barrier_uint32(device, out_tensor, sentinel_fill);
    LaunchProgram(device, std::move(program));

    std::vector<float> got;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), got);

    // Row 0 of a 32x32 tile is face 0 row 0 (columns 0..15) followed by face 1 row 0 (columns 16..31).
    // Per chunk, each Neo emits [sum x per column | sum x^2 per column]; the writer interleaves the Neos per tile.
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_elements = face_dim * face_dim;
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
            for (std::uint32_t k = 0; k < num_cols; ++k) {
                const std::uint32_t tile_col = first_col + k;
                for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
                    const std::uint32_t page = (num_stats * first_col + stat * num_cols + k) * num_neos + neo;
                    for (std::uint32_t c = 0; c < tile_dim; ++c) {
                        double expected = 0.0;
                        double magnitude = 0.0;
                        for (std::uint32_t tile_row = neo; tile_row < tile_rows; tile_row += num_neos) {
                            for (std::uint32_t r = 0; r < tile_dim; ++r) {
                                const double x =
                                    from_bf16_bits(input[(tile_row * tile_dim + r) * cols + tile_col * tile_dim + c]);
                                const double term = stat == 0 ? x : x * x;
                                expected += term;
                                magnitude += std::abs(term);
                            }
                        }
                        // sum x: row 0 holds the column sums. sum x^2: an elementwise tile, so add up its 32 rows here.
                        double value = 0.0;
                        const std::uint32_t tile_rows_to_sum = stat == 0 ? 1 : tile_dim;
                        for (std::uint32_t r = 0; r < tile_rows_to_sum; ++r) {
                            const std::uint32_t face = (r / face_dim) * (tile_dim / face_dim) + c / face_dim;
                            value +=
                                got[page * tile_elements + face * face_elements + (r % face_dim) * face_dim +
                                    c % face_dim];
                        }
                        // sum x^2 accumulates elementwise in Dest; craq-sim runs that multiply-accumulate at ~10-bit
                        // precision (-0.2% over 32 tile-rows), so it gets a looser bound than the reduce-based sum x.
                        const double tolerance = stat == 0 ? 1e-3 : 5e-3;
                        if (!(std::abs(value - expected) <= tolerance * magnitude)) {
                            if (mismatches < max_reported_mismatches) {
                                details << (stat == 0 ? "sum x" : "sum x^2") << " neo " << neo << " column "
                                        << tile_col * tile_dim + c << ": expected " << expected << " got " << value
                                        << "\n";
                            }
                            ++mismatches;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormStats) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    // One cluster's shard on the 8x4 grid, padded to whole tiles: case 00 [4096, 40] and case 07 [256, 320].
    {
        SCOPED_TRACE("case 00 shard [4096, 64]");
        run_group_norm_stats(this->device(), 4096, 64);
    }
    {
        SCOPED_TRACE("case 07 shard [256, 320]");
        run_group_norm_stats(this->device(), 256, 320);
    }
}

void run_group_norm_cluster_stats(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t cols) {
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    // Neo k packs the cluster tile t = k mod 4 of each chunk; with one per Neo, STRIDED hands them to the writer in t
    // order.
    static_assert(num_stats * chunk_cols == num_neos);
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);
    const std::uint32_t num_cluster_tiles = num_stats * tile_cols;

    MeshTensor in_tensor = allocate_tiled_tensor(device, tile_rows * tile_cols);
    const TensorLayout out_layout(
        DataType::FLOAT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    MeshTensor out_tensor =
        MeshTensor::allocate_on_device(device, TensorSpec(Shape{num_cluster_tiles, tile_elements}, out_layout));

    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_PARTIAL{"dfb_partial"};
    const m2::DFBSpecName DFB_BCAST{"dfb_bcast"};
    const m2::DFBSpecName DFB_CLUSTER{"dfb_cluster"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName RELAY{"relay"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_partial{
        .unique_id = DFB_PARTIAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_bcast{
        .unique_id = DFB_BCAST,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_cluster{
        .unique_id = DFB_CLUSTER,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_reader.cpp",
        1,
        {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_cluster_compute.cpp", num_neos);
    // The partials go through SrcA (19 bits) for the combine; that truncation is accepted.
    compute.hw_config = m2::ComputeHardwareConfig{
        .enable_32_bit_dest = true, .unpack_modes = {{DFB_BCAST, tt::tt_metal::UnpackMode::UnpackToSrc}}};
    compute.compile_time_args = shape_args;
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "partial",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "bcast",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "cluster",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto relay = make_dm_kernel(
        RELAY,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_relay.cpp",
        1,
        {DFB_PARTIAL, DFB_BCAST});
    relay.compile_time_args = {{"num_tiles", num_cluster_tiles * num_neos}};
    relay.dfb_bindings = {
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "src",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "dst",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer = make_dm_kernel(
        WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_stats_writer.cpp", 1);
    writer.compile_time_args = {{"tile_cols", tile_cols}, {"num_neos", 1}, {"num_stats", num_stats}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, COMPUTE, RELAY, WRITER},
        .target_nodes = m2::NodeCoord{0, 0},
    };
    m2::ProgramSpec spec{
        .name = "exp5_gn_cluster_stats",
        .kernels = {reader, compute, relay, writer},
        .dataflow_buffers = {dfb_in, dfb_scaler, dfb_partial, dfb_bcast, dfb_cluster},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        single_node_reader_args(READER),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = WRITER}};
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, rows, cols));
    const std::vector<float> sentinel_fill(num_cluster_tiles * tile_elements, 1e30f);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), sentinel_fill);
    m2_writeshard_barrier_uint32(device, out_tensor, sentinel_fill);
    LaunchProgram(device, std::move(program));

    std::vector<float> got;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), got);

    // Both statistics are fully column-reduced, so row 0 (face 0 then face 1) holds the 32 column values.
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_elements = face_dim * face_dim;
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
            for (std::uint32_t k = 0; k < num_cols; ++k) {
                const std::uint32_t tile_col = first_col + k;
                const std::uint32_t page = num_stats * first_col + stat * num_cols + k;
                for (std::uint32_t c = 0; c < tile_dim; ++c) {
                    double expected = 0.0;
                    double magnitude = 0.0;
                    for (std::uint32_t r = 0; r < rows; ++r) {
                        const double x = from_bf16_bits(input[r * cols + tile_col * tile_dim + c]);
                        const double term = stat == 0 ? x : x * x;
                        expected += term;
                        magnitude += std::abs(term);
                    }
                    const double value = got[page * tile_elements + (c / face_dim) * face_elements + c % face_dim];
                    const double tolerance = stat == 0 ? 1e-3 : 5e-3;
                    if (!(std::abs(value - expected) <= tolerance * magnitude)) {
                        if (mismatches < max_reported_mismatches) {
                            details << (stat == 0 ? "sum x" : "sum x^2") << " column " << tile_col * tile_dim + c
                                    << ": expected " << expected << " got " << value << "\n";
                        }
                        ++mismatches;
                    }
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormClusterStats) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    {
        SCOPED_TRACE("case 00 shard [4096, 64]");
        run_group_norm_cluster_stats(this->device(), 4096, 64);
    }
    {
        SCOPED_TRACE("case 07 shard [256, 320]");
        run_group_norm_cluster_stats(this->device(), 256, 320);
    }
}

void run_group_norm_fold(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t channels) {
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    constexpr std::uint32_t num_groups = 4;
    static_assert(num_stats * chunk_cols == num_neos);
    static_assert(num_stats * num_groups <= tile_dim);
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);
    const std::uint32_t cols = (channels + tile_dim - 1) / tile_dim * tile_dim;
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    const std::uint32_t channels_per_group = channels / num_groups;
    const std::uint32_t num_cluster_tiles = num_stats * tile_cols;

    MeshTensor in_tensor = allocate_tiled_tensor(device, tile_rows * tile_cols);
    MeshTensor fold_tensor = allocate_tiled_tensor(device, num_cluster_tiles);
    const TensorLayout out_layout(
        DataType::FLOAT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    MeshTensor out_tensor =
        MeshTensor::allocate_on_device(device, TensorSpec(Shape{num_neos, tile_elements}, out_layout));

    // Padding columns hold data too: F must drop them.
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }

    // F tile p pairs with cluster tile p, which the S2 writer order puts at 2 * first_col + stat * num_cols + k.
    const std::uint16_t one = to_bf16_bits(1.0f);
    std::vector<std::uint16_t> fold_rm(tile_dim * num_cluster_tiles * tile_dim, 0);
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
            for (std::uint32_t k = 0; k < num_cols; ++k) {
                const std::uint32_t page = num_stats * first_col + stat * num_cols + k;
                for (std::uint32_t c = 0; c < tile_dim; ++c) {
                    const std::uint32_t channel = (first_col + k) * tile_dim + c;
                    if (channel < channels) {
                        const std::uint32_t out_col = stat * num_groups + channel / channels_per_group;
                        fold_rm[c * num_cluster_tiles * tile_dim + page * tile_dim + out_col] = one;
                    }
                }
            }
        }
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_PARTIAL{"dfb_partial"};
    const m2::DFBSpecName DFB_BCAST{"dfb_bcast"};
    const m2::DFBSpecName DFB_CLUSTER{"dfb_cluster"};
    const m2::DFBSpecName DFB_FOLD{"dfb_fold"};
    const m2::DFBSpecName DFB_FOLD_MATRIX{"dfb_fold_matrix"};
    const m2::DFBSpecName DFB_GROUP{"dfb_group"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName FOLD_READER{"fold_reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName PARTIAL_RELAY{"partial_relay"};
    const m2::KernelSpecName CLUSTER_RELAY{"cluster_relay"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName FOLD_TENSOR{"fold_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_partial{
        .unique_id = DFB_PARTIAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_bcast{
        .unique_id = DFB_BCAST,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_cluster{
        .unique_id = DFB_CLUSTER,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    // The Neos fold only after the last chunk, so this must hold every cluster tile or S2 stalls.
    m2::DataflowBufferSpec dfb_fold{
        .unique_id = DFB_FOLD,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_cluster_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_fold_matrix{
        .unique_id = DFB_FOLD_MATRIX,
        .entry_size = tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_group{
        .unique_id = DFB_GROUP,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_reader.cpp",
        1,
        {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto fold_reader = make_dm_kernel(
        FOLD_READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_fold_matrix_reader.cpp",
        1,
        {DFB_FOLD_MATRIX});
    fold_reader.compile_time_args = {{"num_tiles", num_cluster_tiles}};
    fold_reader.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    fold_reader.dfb_bindings = {
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    fold_reader.tensor_bindings = {{.tensor_parameter_name = FOLD_TENSOR, .accessor_name = "fold"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_fold_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{
        .enable_32_bit_dest = true,
        .unpack_modes = {
            {DFB_BCAST, tt::tt_metal::UnpackMode::UnpackToSrc}, {DFB_FOLD, tt::tt_metal::UnpackMode::UnpackToSrc}}};
    compute.compile_time_args = shape_args;
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "partial",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "bcast",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "cluster",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_FOLD,
         .accessor_name = "fold",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto make_relay = [](const m2::KernelSpecName& name,
                         const m2::DFBSpecName& src,
                         const m2::DFBSpecName& dst,
                         std::uint32_t num_tiles) {
        auto relay = make_dm_kernel(
            name, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_relay.cpp", 1, {src, dst});
        relay.compile_time_args = {{"num_tiles", num_tiles}};
        relay.dfb_bindings = {
            {.dfb_spec_name = src,
             .accessor_name = "src",
             .endpoint_type = m2::DFBEndpointType::CONSUMER,
             .access_pattern = m2::DFBAccessPattern::STRIDED},
            {.dfb_spec_name = dst,
             .accessor_name = "dst",
             .endpoint_type = m2::DFBEndpointType::PRODUCER,
             .access_pattern = m2::DFBAccessPattern::STRIDED}};
        return relay;
    };
    auto partial_relay = make_relay(PARTIAL_RELAY, DFB_PARTIAL, DFB_BCAST, num_cluster_tiles * num_neos);
    auto cluster_relay = make_relay(CLUSTER_RELAY, DFB_CLUSTER, DFB_FOLD, num_cluster_tiles);

    auto writer = make_dm_kernel(
        WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_stats_writer.cpp", 1);
    writer.compile_time_args = {{"tile_cols", 1}, {"num_neos", num_neos}, {"num_stats", 1}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, FOLD_READER, COMPUTE, PARTIAL_RELAY, CLUSTER_RELAY, WRITER},
        .target_nodes = m2::NodeCoord{0, 0},
    };
    m2::ProgramSpec spec{
        .name = "exp5_gn_fold",
        .kernels = {reader, fold_reader, compute, partial_relay, cluster_relay, writer},
        .dataflow_buffers =
            {dfb_in, dfb_scaler, dfb_partial, dfb_bcast, dfb_cluster, dfb_fold, dfb_fold_matrix, dfb_group},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = FOLD_TENSOR, .spec = fold_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        single_node_reader_args(READER),
        column_args(FOLD_READER, 1, {{"first_page", 0}}),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = PARTIAL_RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = CLUSTER_RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = WRITER}};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)}, {FOLD_TENSOR, std::cref(fold_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, rows, cols));
    write_tensor(device, fold_tensor, tilize(fold_rm, tile_dim, num_cluster_tiles * tile_dim));
    const std::vector<float> sentinel_fill(num_neos * tile_elements, 1e30f);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), sentinel_fill);
    m2_writeshard_barrier_uint32(device, out_tensor, sentinel_fill);
    LaunchProgram(device, std::move(program));

    std::vector<float> got;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), got);

    // Every Neo folds the same tiles: each page's row 0 is [sum x per group | sum x^2 per group | zeros].
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_elements = face_dim * face_dim;
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
        for (std::uint32_t out_col = 0; out_col < tile_dim; ++out_col) {
            const std::uint32_t stat = out_col / num_groups;
            double expected = 0.0;
            double magnitude = 0.0;
            if (stat < num_stats) {
                const std::uint32_t group = out_col % num_groups;
                for (std::uint32_t r = 0; r < rows; ++r) {
                    for (std::uint32_t ch = group * channels_per_group; ch < (group + 1) * channels_per_group; ++ch) {
                        const double x = from_bf16_bits(input[r * cols + ch]);
                        const double term = stat == 0 ? x : x * x;
                        expected += term;
                        magnitude += std::abs(term);
                    }
                }
            }
            const double value = got[neo * tile_elements + (out_col / face_dim) * face_elements + out_col % face_dim];
            const double tolerance = stat == 0 ? 1e-3 : 5e-3;
            if (!(std::abs(value - expected) <= tolerance * magnitude)) {
                if (mismatches < max_reported_mismatches) {
                    details << "neo " << neo << " output column " << out_col << ": expected " << expected << " got "
                            << value << "\n";
                }
                ++mismatches;
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormFold) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    {
        SCOPED_TRACE("case 00 shard [4096, 40]");
        run_group_norm_fold(this->device(), 4096, 40);
    }
    {
        SCOPED_TRACE("case 07 shard [256, 320]");
        run_group_norm_fold(this->device(), 256, 320);
    }
}

void run_group_norm_global(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t channels) {
    constexpr std::uint32_t num_nodes = 4;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    constexpr std::uint32_t num_groups = 4;
    static_assert(num_stats * chunk_cols == num_neos);
    static_assert(num_stats * num_groups <= tile_dim);
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);
    const std::uint32_t cols = (channels + tile_dim - 1) / tile_dim * tile_dim;
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    const std::uint32_t channels_per_group = channels / num_groups;
    const std::uint32_t num_cluster_tiles = num_stats * tile_cols;
    const auto grid = device.compute_with_storage_grid_size();
    ASSERT_GE(grid.y, num_nodes);

    // Node r of the cluster column owns rows [r * rows, (r + 1) * rows) of the column's input.
    MeshTensor in_tensor = allocate_tiled_tensor(device, num_nodes * tile_rows * tile_cols);
    MeshTensor fold_tensor = allocate_tiled_tensor(device, num_cluster_tiles + 1);
    const TensorLayout out_layout(
        DataType::FLOAT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    MeshTensor out_tensor =
        MeshTensor::allocate_on_device(device, TensorSpec(Shape{num_nodes * num_neos, tile_elements}, out_layout));

    // Padding columns hold data too: F must drop them.
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(num_nodes * rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }

    // F tile p pairs with cluster tile p, which the S2 writer order puts at 2 * first_col + stat * num_cols + k.
    // The last tile is the identity, used by S4 to add the nodes' group tiles.
    const std::uint32_t num_fold_tiles = num_cluster_tiles + 1;
    const std::uint16_t one = to_bf16_bits(1.0f);
    std::vector<std::uint16_t> fold_rm(tile_dim * num_fold_tiles * tile_dim, 0);
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
            for (std::uint32_t k = 0; k < num_cols; ++k) {
                const std::uint32_t page = num_stats * first_col + stat * num_cols + k;
                for (std::uint32_t c = 0; c < tile_dim; ++c) {
                    const std::uint32_t channel = (first_col + k) * tile_dim + c;
                    if (channel < channels) {
                        const std::uint32_t out_col = stat * num_groups + channel / channels_per_group;
                        fold_rm[c * num_fold_tiles * tile_dim + page * tile_dim + out_col] = one;
                    }
                }
            }
        }
    }
    for (std::uint32_t c = 0; c < tile_dim; ++c) {
        fold_rm[c * num_fold_tiles * tile_dim + num_cluster_tiles * tile_dim + c] = one;
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_PARTIAL{"dfb_partial"};
    const m2::DFBSpecName DFB_BCAST{"dfb_bcast"};
    const m2::DFBSpecName DFB_CLUSTER{"dfb_cluster"};
    const m2::DFBSpecName DFB_FOLD{"dfb_fold"};
    const m2::DFBSpecName DFB_FOLD_MATRIX{"dfb_fold_matrix"};
    const m2::DFBSpecName DFB_GROUP{"dfb_group"};
    const m2::DFBSpecName DFB_XC{"dfb_xc"};
    const m2::DFBSpecName DFB_GLOBAL{"dfb_global"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName FOLD_READER{"fold_reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName PARTIAL_RELAY{"partial_relay"};
    const m2::KernelSpecName CLUSTER_RELAY{"cluster_relay"};
    const m2::KernelSpecName EXCHANGE{"exchange"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::SemaphoreSpecName ARRIVED{"arrived"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName FOLD_TENSOR{"fold_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_partial{
        .unique_id = DFB_PARTIAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_bcast{
        .unique_id = DFB_BCAST,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_cluster{
        .unique_id = DFB_CLUSTER,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    // The Neos fold only after the last chunk, so this must hold every cluster tile or S2 stalls.
    m2::DataflowBufferSpec dfb_fold{
        .unique_id = DFB_FOLD,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_cluster_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_fold_matrix{
        .unique_id = DFB_FOLD_MATRIX,
        .entry_size = tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_group{
        .unique_id = DFB_GROUP,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_xc{
        .unique_id = DFB_XC,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_nodes,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_global{
        .unique_id = DFB_GLOBAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
        {"num_nodes", num_nodes},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_reader.cpp",
        1,
        {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto fold_reader = make_dm_kernel(
        FOLD_READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_fold_matrix_reader.cpp",
        1,
        {DFB_FOLD_MATRIX});
    fold_reader.compile_time_args = {{"num_tiles", num_fold_tiles}};
    fold_reader.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    fold_reader.dfb_bindings = {
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    fold_reader.tensor_bindings = {{.tensor_parameter_name = FOLD_TENSOR, .accessor_name = "fold"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_global_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{
        .enable_32_bit_dest = true,
        .unpack_modes = {
            {DFB_BCAST, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_FOLD, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_XC, tt::tt_metal::UnpackMode::UnpackToSrc}}};
    compute.compile_time_args = shape_args;
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "partial",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "bcast",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "cluster",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_FOLD,
         .accessor_name = "fold",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_GLOBAL,
         .accessor_name = "global",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto make_relay = [](const m2::KernelSpecName& name,
                         const m2::DFBSpecName& src,
                         const m2::DFBSpecName& dst,
                         std::uint32_t num_tiles) {
        auto relay = make_dm_kernel(
            name, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_relay.cpp", 1, {src, dst});
        relay.compile_time_args = {{"num_tiles", num_tiles}};
        relay.dfb_bindings = {
            {.dfb_spec_name = src,
             .accessor_name = "src",
             .endpoint_type = m2::DFBEndpointType::CONSUMER,
             .access_pattern = m2::DFBAccessPattern::STRIDED},
            {.dfb_spec_name = dst,
             .accessor_name = "dst",
             .endpoint_type = m2::DFBEndpointType::PRODUCER,
             .access_pattern = m2::DFBAccessPattern::STRIDED}};
        return relay;
    };
    auto partial_relay = make_relay(PARTIAL_RELAY, DFB_PARTIAL, DFB_BCAST, num_cluster_tiles * num_neos);
    auto cluster_relay = make_relay(CLUSTER_RELAY, DFB_CLUSTER, DFB_FOLD, num_cluster_tiles);

    auto exchange = make_dm_kernel(
        EXCHANGE,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_exchange.cpp",
        1,
        {DFB_GROUP, DFB_XC});
    exchange.compile_time_args = {{"num_nodes", num_nodes}, {"num_neos", num_neos}};
    exchange.runtime_arg_schema = {.runtime_arg_names = {"my_row", "column_x", "row_y0", "row_y1", "row_y2", "row_y3"}};
    exchange.semaphore_bindings = {{.semaphore_spec_name = ARRIVED, .accessor_name = "arrived"}};
    exchange.dfb_bindings = {
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer =
        make_dm_kernel(WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_page_writer.cpp", 1);
    writer.compile_time_args = {{"num_pages", num_neos}};
    writer.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_GLOBAL,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    const m2::NodeRange column(m2::NodeCoord{0, 0}, m2::NodeCoord{0, num_nodes - 1});
    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, FOLD_READER, COMPUTE, PARTIAL_RELAY, CLUSTER_RELAY, EXCHANGE, WRITER},
        .target_nodes = column,
    };
    const m2::SemaphoreSpec arrived{.unique_id = ARRIVED, .target_nodes = column};
    m2::ProgramSpec spec{
        .name = "exp5_gn_global",
        .kernels = {reader, fold_reader, compute, partial_relay, cluster_relay, exchange, writer},
        .dataflow_buffers =
            {dfb_in,
             dfb_scaler,
             dfb_partial,
             dfb_bcast,
             dfb_cluster,
             dfb_fold,
             dfb_fold_matrix,
             dfb_group,
             dfb_xc,
             dfb_global},
        .semaphores = {arrived},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = FOLD_TENSOR, .spec = fold_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    std::vector<CoreCoord> row_coords;
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        row_coords.push_back(device.worker_core_from_logical_core(CoreCoord(0, row)));
    }
    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs exchange_args{.kernel = EXCHANGE};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        const m2::NodeCoord node{0, row};
        m2::AddRuntimeArgsForNode(reader_args.runtime_arg_values, node, {{"first_tile_row", row * tile_rows}});
        m2::AddRuntimeArgsForNode(
            exchange_args.runtime_arg_values,
            node,
            {{"my_row", row},
             {"column_x", static_cast<std::uint32_t>(row_coords[0].x)},
             {"row_y0", static_cast<std::uint32_t>(row_coords[0].y)},
             {"row_y1", static_cast<std::uint32_t>(row_coords[1].y)},
             {"row_y2", static_cast<std::uint32_t>(row_coords[2].y)},
             {"row_y3", static_cast<std::uint32_t>(row_coords[3].y)}});
        m2::AddRuntimeArgsForNode(writer_args.runtime_arg_values, node, {{"first_page", row * num_neos}});
    }
    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        reader_args,
        column_args(FOLD_READER, num_nodes, {{"first_page", 0}}),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = PARTIAL_RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = CLUSTER_RELAY},
        exchange_args,
        writer_args};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)}, {FOLD_TENSOR, std::cref(fold_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, num_nodes * rows, cols));
    write_tensor(device, fold_tensor, tilize(fold_rm, tile_dim, num_fold_tiles * tile_dim));
    const std::vector<float> sentinel_fill(num_nodes * num_neos * tile_elements, 1e30f);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), sentinel_fill);
    m2_writeshard_barrier_uint32(device, out_tensor, sentinel_fill);
    LaunchProgram(device, std::move(program));

    std::vector<float> got;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), got);

    // Every Neo of every node holds the column's totals: row 0 is [sum x per group | sum x^2 per group | zeros].
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_elements = face_dim * face_dim;
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    for (std::uint32_t page = 0; page < num_nodes * num_neos; ++page) {
        for (std::uint32_t out_col = 0; out_col < tile_dim; ++out_col) {
            const std::uint32_t stat = out_col / num_groups;
            double expected = 0.0;
            double magnitude = 0.0;
            if (stat < num_stats) {
                const std::uint32_t group = out_col % num_groups;
                for (std::uint32_t r = 0; r < num_nodes * rows; ++r) {
                    for (std::uint32_t ch = group * channels_per_group; ch < (group + 1) * channels_per_group; ++ch) {
                        const double x = from_bf16_bits(input[r * cols + ch]);
                        const double term = stat == 0 ? x : x * x;
                        expected += term;
                        magnitude += std::abs(term);
                    }
                }
            }
            const double value = got[page * tile_elements + (out_col / face_dim) * face_elements + out_col % face_dim];
            const double tolerance = stat == 0 ? 1e-3 : 5e-3;
            if (!(std::abs(value - expected) <= tolerance * magnitude)) {
                if (mismatches < max_reported_mismatches) {
                    details << "node " << page / num_neos << " neo " << page % num_neos << " output column " << out_col
                            << ": expected " << expected << " got " << value << "\n";
                }
                ++mismatches;
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormGlobal) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    // One cluster column of the 8x4 grid: 4 nodes, each with its shard of rows.
    {
        SCOPED_TRACE("case 00 column [4 x 4096, 40]");
        run_group_norm_global(this->device(), 4096, 40);
    }
    {
        SCOPED_TRACE("case 07 column [4 x 256, 320]");
        run_group_norm_global(this->device(), 256, 320);
    }
}

void run_group_norm_affine(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t channels, float epsilon) {
    constexpr std::uint32_t num_nodes = 4;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    constexpr std::uint32_t num_groups = 4;
    static_assert(num_stats * chunk_cols == num_neos);
    static_assert(num_stats * num_groups <= tile_dim);
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);
    const std::uint32_t cols = (channels + tile_dim - 1) / tile_dim * tile_dim;
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    const std::uint32_t channels_per_group = channels / num_groups;
    const std::uint32_t num_cluster_tiles = num_stats * tile_cols;
    const auto grid = device.compute_with_storage_grid_size();
    ASSERT_GE(grid.y, num_nodes);

    // Node r of the cluster column owns rows [r * rows, (r + 1) * rows) of the column's input.
    MeshTensor in_tensor = allocate_tiled_tensor(device, num_nodes * tile_rows * tile_cols);
    // Constants, in the order the Neos consume them: the F tiles, then per column tile k
    // [E_mean_k, E_sq_k, eps, gamma_k, beta_k].
    constexpr std::uint32_t consts_per_col = 5;
    const std::uint32_t num_fold_tiles = num_cluster_tiles + consts_per_col * tile_cols;
    const std::uint32_t num_ab_tiles = 2 * tile_cols;
    MeshTensor fold_tensor = allocate_tiled_tensor(device, num_fold_tiles);
    const TensorLayout out_layout(
        DataType::FLOAT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::L1});
    MeshTensor out_tensor = MeshTensor::allocate_on_device(
        device, TensorSpec(Shape{num_nodes * num_neos * num_ab_tiles, tile_elements}, out_layout));

    // Padding columns hold data too: F must drop them.
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(num_nodes * rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }
    std::normal_distribution<float> gamma_dist(1.0f, 0.25f);
    std::vector<float> gamma(cols, 0.0f);
    std::vector<float> beta(cols, 0.0f);
    for (std::uint32_t ch = 0; ch < channels; ++ch) {
        gamma[ch] = from_bf16_bits(to_bf16_bits(gamma_dist(rng)));
        beta[ch] = from_bf16_bits(to_bf16_bits(dist(rng)));
    }

    // F tile p pairs with cluster tile p, which the S2 writer order puts at 2 * first_col + stat * num_cols + k.
    const std::uint16_t one = to_bf16_bits(1.0f);
    std::vector<std::uint16_t> fold_rm(tile_dim * num_fold_tiles * tile_dim, 0);
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
            for (std::uint32_t k = 0; k < num_cols; ++k) {
                const std::uint32_t page = num_stats * first_col + stat * num_cols + k;
                for (std::uint32_t c = 0; c < tile_dim; ++c) {
                    const std::uint32_t channel = (first_col + k) * tile_dim + c;
                    if (channel < channels) {
                        const std::uint32_t out_col = stat * num_groups + channel / channels_per_group;
                        fold_rm[c * num_fold_tiles * tile_dim + page * tile_dim + out_col] = one;
                    }
                }
            }
        }
    }
    // E_mean_k / E_sq_k copy group g's sum x / sum x^2 (columns g / 4 + g of the group tile) to its channels;
    // gamma, beta and eps only need row 0.
    auto fold_at = [&](std::uint32_t tile, std::uint32_t r, std::uint32_t c) -> std::uint16_t& {
        return fold_rm[r * num_fold_tiles * tile_dim + tile * tile_dim + c];
    };
    for (std::uint32_t k = 0; k < tile_cols; ++k) {
        const std::uint32_t base = num_cluster_tiles + consts_per_col * k;
        for (std::uint32_t c = 0; c < tile_dim; ++c) {
            const std::uint32_t channel = k * tile_dim + c;
            if (channel < channels) {
                const std::uint32_t group = channel / channels_per_group;
                fold_at(base, group, c) = one;
                fold_at(base + 1, num_groups + group, c) = one;
            }
            fold_at(base + 2, 0, c) = to_bf16_bits(epsilon);
            fold_at(base + 3, 0, c) = to_bf16_bits(gamma[channel]);
            fold_at(base + 4, 0, c) = to_bf16_bits(beta[channel]);
        }
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_PARTIAL{"dfb_partial"};
    const m2::DFBSpecName DFB_BCAST{"dfb_bcast"};
    const m2::DFBSpecName DFB_CLUSTER{"dfb_cluster"};
    const m2::DFBSpecName DFB_FOLD{"dfb_fold"};
    const m2::DFBSpecName DFB_FOLD_MATRIX{"dfb_fold_matrix"};
    const m2::DFBSpecName DFB_GROUP{"dfb_group"};
    const m2::DFBSpecName DFB_XC{"dfb_xc"};
    const m2::DFBSpecName DFB_AB{"dfb_ab"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName FOLD_READER{"fold_reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName PARTIAL_RELAY{"partial_relay"};
    const m2::KernelSpecName CLUSTER_RELAY{"cluster_relay"};
    const m2::KernelSpecName EXCHANGE{"exchange"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::SemaphoreSpecName ARRIVED{"arrived"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName FOLD_TENSOR{"fold_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_partial{
        .unique_id = DFB_PARTIAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_bcast{
        .unique_id = DFB_BCAST,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_cluster{
        .unique_id = DFB_CLUSTER,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    // The Neos fold only after the last chunk, so this must hold every cluster tile or S2 stalls.
    m2::DataflowBufferSpec dfb_fold{
        .unique_id = DFB_FOLD,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_cluster_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_fold_matrix{
        .unique_id = DFB_FOLD_MATRIX,
        .entry_size = tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_group{
        .unique_id = DFB_GROUP,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_xc{
        .unique_id = DFB_XC,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_nodes,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_ab{
        .unique_id = DFB_AB,
        .entry_size = fp32_tile_bytes,
        .num_entries = 8,
        .data_format_metadata = tt::DataFormat::Float32};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
        {"num_nodes", num_nodes},
    };

    auto reader = make_dm_kernel(
        READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_colsum_reader.cpp",
        1,
        {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto fold_reader = make_dm_kernel(
        FOLD_READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_fold_matrix_reader.cpp",
        1,
        {DFB_FOLD_MATRIX});
    fold_reader.compile_time_args = {{"num_tiles", num_fold_tiles}};
    fold_reader.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    fold_reader.dfb_bindings = {
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    fold_reader.tensor_bindings = {{.tensor_parameter_name = FOLD_TENSOR, .accessor_name = "fold"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_affine_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{
        .enable_32_bit_dest = true,
        .unpack_modes = {
            {DFB_BCAST, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_FOLD, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_XC, tt::tt_metal::UnpackMode::UnpackToSrc}}};
    const float inv_n = 1.0f / static_cast<float>(num_nodes * rows * channels_per_group);
    compute.compile_time_args = shape_args;
    compute.compile_time_args["inv_n_bits"] = std::bit_cast<std::uint32_t>(inv_n);
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "partial",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "bcast",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "cluster",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_FOLD,
         .accessor_name = "fold",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "consts",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_AB,
         .accessor_name = "ab",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto make_relay = [](const m2::KernelSpecName& name,
                         const m2::DFBSpecName& src,
                         const m2::DFBSpecName& dst,
                         std::uint32_t num_tiles) {
        auto relay = make_dm_kernel(
            name, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_relay.cpp", 1, {src, dst});
        relay.compile_time_args = {{"num_tiles", num_tiles}};
        relay.dfb_bindings = {
            {.dfb_spec_name = src,
             .accessor_name = "src",
             .endpoint_type = m2::DFBEndpointType::CONSUMER,
             .access_pattern = m2::DFBAccessPattern::STRIDED},
            {.dfb_spec_name = dst,
             .accessor_name = "dst",
             .endpoint_type = m2::DFBEndpointType::PRODUCER,
             .access_pattern = m2::DFBAccessPattern::STRIDED}};
        return relay;
    };
    auto partial_relay = make_relay(PARTIAL_RELAY, DFB_PARTIAL, DFB_BCAST, num_cluster_tiles * num_neos);
    auto cluster_relay = make_relay(CLUSTER_RELAY, DFB_CLUSTER, DFB_FOLD, num_cluster_tiles);

    auto exchange = make_dm_kernel(
        EXCHANGE,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_exchange.cpp",
        1,
        {DFB_GROUP, DFB_XC});
    exchange.compile_time_args = {{"num_nodes", num_nodes}, {"num_neos", num_neos}};
    exchange.runtime_arg_schema = {.runtime_arg_names = {"my_row", "column_x", "row_y0", "row_y1", "row_y2", "row_y3"}};
    exchange.semaphore_bindings = {{.semaphore_spec_name = ARRIVED, .accessor_name = "arrived"}};
    exchange.dfb_bindings = {
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer =
        make_dm_kernel(WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_page_writer.cpp", 1);
    writer.compile_time_args = {{"num_pages", num_neos * num_ab_tiles}};
    writer.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_AB,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    const m2::NodeRange column(m2::NodeCoord{0, 0}, m2::NodeCoord{0, num_nodes - 1});
    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, FOLD_READER, COMPUTE, PARTIAL_RELAY, CLUSTER_RELAY, EXCHANGE, WRITER},
        .target_nodes = column,
    };
    const m2::SemaphoreSpec arrived{.unique_id = ARRIVED, .target_nodes = column};
    m2::ProgramSpec spec{
        .name = "exp5_gn_affine",
        .kernels = {reader, fold_reader, compute, partial_relay, cluster_relay, exchange, writer},
        .dataflow_buffers =
            {dfb_in,
             dfb_scaler,
             dfb_partial,
             dfb_bcast,
             dfb_cluster,
             dfb_fold,
             dfb_fold_matrix,
             dfb_group,
             dfb_xc,
             dfb_ab},
        .semaphores = {arrived},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = FOLD_TENSOR, .spec = fold_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    std::vector<CoreCoord> row_coords;
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        row_coords.push_back(device.worker_core_from_logical_core(CoreCoord(0, row)));
    }
    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs exchange_args{.kernel = EXCHANGE};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        const m2::NodeCoord node{0, row};
        m2::AddRuntimeArgsForNode(reader_args.runtime_arg_values, node, {{"first_tile_row", row * tile_rows}});
        m2::AddRuntimeArgsForNode(
            exchange_args.runtime_arg_values,
            node,
            {{"my_row", row},
             {"column_x", static_cast<std::uint32_t>(row_coords[0].x)},
             {"row_y0", static_cast<std::uint32_t>(row_coords[0].y)},
             {"row_y1", static_cast<std::uint32_t>(row_coords[1].y)},
             {"row_y2", static_cast<std::uint32_t>(row_coords[2].y)},
             {"row_y3", static_cast<std::uint32_t>(row_coords[3].y)}});
        m2::AddRuntimeArgsForNode(
            writer_args.runtime_arg_values, node, {{"first_page", row * num_neos * num_ab_tiles}});
    }
    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        reader_args,
        column_args(FOLD_READER, num_nodes, {{"first_page", 0}}),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = PARTIAL_RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = CLUSTER_RELAY},
        exchange_args,
        writer_args};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)}, {FOLD_TENSOR, std::cref(fold_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, num_nodes * rows, cols));
    write_tensor(device, fold_tensor, tilize(fold_rm, tile_dim, num_fold_tiles * tile_dim));
    const std::vector<float> sentinel_fill(num_nodes * num_neos * num_ab_tiles * tile_elements, 1e30f);
    slow_dispatch::WriteToBuffer(out_tensor.mesh_buffer(), sentinel_fill);
    m2_writeshard_barrier_uint32(device, out_tensor, sentinel_fill);
    LaunchProgram(device, std::move(program));

    std::vector<float> got;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), got);

    // Reference per real channel, in double. Each Neo emits [a_k, b_k] per column tile; the writer interleaves
    // the Neos per tile, so page = node * 4 * num_ab_tiles + (2 * k + stat) * 4 + neo.
    const double n = static_cast<double>(num_nodes) * rows * channels_per_group;
    std::vector<double> group_sum(num_groups, 0.0);
    std::vector<double> group_sum_sq(num_groups, 0.0);
    for (std::uint32_t r = 0; r < num_nodes * rows; ++r) {
        for (std::uint32_t ch = 0; ch < channels; ++ch) {
            const double x = from_bf16_bits(input[r * cols + ch]);
            group_sum[ch / channels_per_group] += x;
            group_sum_sq[ch / channels_per_group] += x * x;
        }
    }
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_elements = face_dim * face_dim;
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    for (std::uint32_t node = 0; node < num_nodes; ++node) {
        for (std::uint32_t neo = 0; neo < num_neos; ++neo) {
            for (std::uint32_t ch = 0; ch < channels; ++ch) {
                const std::uint32_t g_idx = ch / channels_per_group;
                const double mean = group_sum[g_idx] / n;
                const double var = group_sum_sq[g_idx] / n - mean * mean;
                const double a =
                    gamma[ch] / std::sqrt(var + static_cast<double>(from_bf16_bits(to_bf16_bits(epsilon))));
                const double b = beta[ch] - mean * a;
                const std::uint32_t k = ch / tile_dim;
                const std::uint32_t c = ch % tile_dim;
                for (std::uint32_t stat = 0; stat < 2; ++stat) {
                    const std::uint32_t page = node * num_neos * num_ab_tiles + (2 * k + stat) * num_neos + neo;
                    const double value = got[page * tile_elements + (c / face_dim) * face_elements + c % face_dim];
                    const double expected = stat == 0 ? a : b;
                    // Sum x^2 is ~0.2-0.4% low on craq-sim (see findings), which moves rstd by about half that.
                    const double bound = 5e-3 * (stat == 0 ? std::abs(a) : std::abs(beta[ch]) + std::abs(mean * a));
                    if (!(std::abs(value - expected) <= bound)) {
                        if (mismatches < max_reported_mismatches) {
                            details << (stat == 0 ? "a" : "b") << " node " << node << " neo " << neo << " channel "
                                    << ch << ": expected " << expected << " got " << value << "\n";
                        }
                        ++mismatches;
                    }
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormAffine) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    {
        SCOPED_TRACE("case 00 column [4 x 4096, 40]");
        run_group_norm_affine(this->device(), 4096, 40, 1e-5f);
    }
    {
        SCOPED_TRACE("case 07 column [4 x 256, 320]");
        run_group_norm_affine(this->device(), 256, 320, 1e-5f);
    }
}

void run_group_norm_full(distributed::MeshDevice& device, std::uint32_t rows, std::uint32_t channels, float epsilon) {
    constexpr std::uint32_t num_nodes = 4;
    constexpr std::uint32_t num_neos = 4;
    constexpr std::uint32_t chunk_cols = 2;
    constexpr std::uint32_t num_stats = 2;
    constexpr std::uint32_t num_groups = 4;
    static_assert(num_stats * chunk_cols == num_neos);
    static_assert(num_stats * num_groups <= tile_dim);
    constexpr std::uint32_t fp32_tile_bytes = tile_elements * sizeof(float);
    const std::uint32_t cols = (channels + tile_dim - 1) / tile_dim * tile_dim;
    const std::uint32_t tile_rows = rows / tile_dim;
    const std::uint32_t tile_cols = cols / tile_dim;
    const std::uint32_t channels_per_group = channels / num_groups;
    const std::uint32_t num_cluster_tiles = num_stats * tile_cols;
    const auto grid = device.compute_with_storage_grid_size();
    ASSERT_GE(grid.y, num_nodes);

    // Node r of the cluster column owns rows [r * rows, (r + 1) * rows) of the column's input.
    MeshTensor in_tensor = allocate_tiled_tensor(device, num_nodes * tile_rows * tile_cols);
    // Constants, in the order the Neos consume them: the F tiles, then per column tile k
    // [E_mean_k, E_sq_k, eps, gamma_k, beta_k].
    constexpr std::uint32_t consts_per_col = 5;
    const std::uint32_t num_fold_tiles = num_cluster_tiles + consts_per_col * tile_cols;
    const std::uint32_t num_ab_tiles = 2 * tile_cols;
    MeshTensor fold_tensor = allocate_tiled_tensor(device, num_fold_tiles);
    MeshTensor out_tensor = allocate_tiled_tensor(device, num_nodes * tile_rows * tile_cols);

    // Padding columns hold data too: F must drop them.
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::uint16_t> input(num_nodes * rows * cols);
    for (auto& value : input) {
        value = to_bf16_bits(dist(rng));
    }
    std::normal_distribution<float> gamma_dist(1.0f, 0.25f);
    std::vector<float> gamma(cols, 0.0f);
    std::vector<float> beta(cols, 0.0f);
    for (std::uint32_t ch = 0; ch < channels; ++ch) {
        gamma[ch] = from_bf16_bits(to_bf16_bits(gamma_dist(rng)));
        beta[ch] = from_bf16_bits(to_bf16_bits(dist(rng)));
    }

    // F tile p pairs with cluster tile p, which the S2 writer order puts at 2 * first_col + stat * num_cols + k.
    const std::uint16_t one = to_bf16_bits(1.0f);
    std::vector<std::uint16_t> fold_rm(tile_dim * num_fold_tiles * tile_dim, 0);
    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);
        for (std::uint32_t stat = 0; stat < num_stats; ++stat) {
            for (std::uint32_t k = 0; k < num_cols; ++k) {
                const std::uint32_t page = num_stats * first_col + stat * num_cols + k;
                for (std::uint32_t c = 0; c < tile_dim; ++c) {
                    const std::uint32_t channel = (first_col + k) * tile_dim + c;
                    if (channel < channels) {
                        const std::uint32_t out_col = stat * num_groups + channel / channels_per_group;
                        fold_rm[c * num_fold_tiles * tile_dim + page * tile_dim + out_col] = one;
                    }
                }
            }
        }
    }
    // E_mean_k / E_sq_k copy group g's sum x / sum x^2 (columns g / 4 + g of the group tile) to its channels;
    // gamma, beta and eps only need row 0.
    auto fold_at = [&](std::uint32_t tile, std::uint32_t r, std::uint32_t c) -> std::uint16_t& {
        return fold_rm[r * num_fold_tiles * tile_dim + tile * tile_dim + c];
    };
    for (std::uint32_t k = 0; k < tile_cols; ++k) {
        const std::uint32_t base = num_cluster_tiles + consts_per_col * k;
        for (std::uint32_t c = 0; c < tile_dim; ++c) {
            const std::uint32_t channel = k * tile_dim + c;
            if (channel < channels) {
                const std::uint32_t group = channel / channels_per_group;
                fold_at(base, group, c) = one;
                fold_at(base + 1, num_groups + group, c) = one;
            }
            fold_at(base + 2, 0, c) = to_bf16_bits(epsilon);
            fold_at(base + 3, 0, c) = to_bf16_bits(gamma[channel]);
            fold_at(base + 4, 0, c) = to_bf16_bits(beta[channel]);
        }
    }

    const m2::DFBSpecName DFB_IN{"dfb_in"};
    const m2::DFBSpecName DFB_SCALER{"dfb_scaler"};
    const m2::DFBSpecName DFB_PARTIAL{"dfb_partial"};
    const m2::DFBSpecName DFB_BCAST{"dfb_bcast"};
    const m2::DFBSpecName DFB_CLUSTER{"dfb_cluster"};
    const m2::DFBSpecName DFB_FOLD{"dfb_fold"};
    const m2::DFBSpecName DFB_FOLD_MATRIX{"dfb_fold_matrix"};
    const m2::DFBSpecName DFB_GROUP{"dfb_group"};
    const m2::DFBSpecName DFB_XC{"dfb_xc"};
    const m2::DFBSpecName DFB_AB{"dfb_ab"};
    const m2::DFBSpecName DFB_ABX{"dfb_abx"};
    const m2::DFBSpecName DFB_OUT{"dfb_out"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName FOLD_READER{"fold_reader"};
    const m2::KernelSpecName COMPUTE{"compute"};
    const m2::KernelSpecName PARTIAL_RELAY{"partial_relay"};
    const m2::KernelSpecName CLUSTER_RELAY{"cluster_relay"};
    const m2::KernelSpecName EXCHANGE{"exchange"};
    const m2::KernelSpecName WRITER{"writer"};
    const m2::SemaphoreSpecName ARRIVED{"arrived"};
    const m2::TensorParamName IN_TENSOR{"in_tensor"};
    const m2::TensorParamName FOLD_TENSOR{"fold_tensor"};
    const m2::TensorParamName OUT_TENSOR{"out_tensor"};

    m2::DataflowBufferSpec dfb_in{
        .unique_id = DFB_IN,
        .entry_size = tile_bytes,
        .num_entries = 32,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_scaler{
        .unique_id = DFB_SCALER,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_partial{
        .unique_id = DFB_PARTIAL,
        .entry_size = fp32_tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_bcast{
        .unique_id = DFB_BCAST,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_cluster{
        .unique_id = DFB_CLUSTER,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    // The Neos fold only after the last chunk, so this must hold every cluster tile or S2 stalls.
    m2::DataflowBufferSpec dfb_fold{
        .unique_id = DFB_FOLD,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_cluster_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_fold_matrix{
        .unique_id = DFB_FOLD_MATRIX,
        .entry_size = tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float16_b};
    m2::DataflowBufferSpec dfb_group{
        .unique_id = DFB_GROUP,
        .entry_size = fp32_tile_bytes,
        .num_entries = 4,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_xc{
        .unique_id = DFB_XC,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_nodes,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_ab{
        .unique_id = DFB_AB,
        .entry_size = fp32_tile_bytes,
        .num_entries = 8,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_abx{
        .unique_id = DFB_ABX,
        .entry_size = fp32_tile_bytes,
        .num_entries = num_ab_tiles,
        .data_format_metadata = tt::DataFormat::Float32};
    m2::DataflowBufferSpec dfb_out{
        .unique_id = DFB_OUT,
        .entry_size = tile_bytes,
        .num_entries = 16,
        .data_format_metadata = tt::DataFormat::Float16_b};

    const m2::KernelSpec::CompileTimeArgs shape_args = {
        {"tile_rows", tile_rows},
        {"tile_cols", tile_cols},
        {"chunk_cols", chunk_cols},
        {"num_neos", num_neos},
        {"num_nodes", num_nodes},
    };

    auto reader = make_dm_kernel(
        READER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_reader.cpp", 1, {DFB_SCALER});
    reader.compile_time_args = shape_args;
    reader.compile_time_args["tensor_tile_cols"] = tile_cols;
    reader.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row", "first_tile_col"}};
    reader.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    reader.tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "in"}};

    auto fold_reader = make_dm_kernel(
        FOLD_READER,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_fold_matrix_reader.cpp",
        1,
        {DFB_FOLD_MATRIX});
    fold_reader.compile_time_args = {{"num_tiles", num_fold_tiles}};
    fold_reader.runtime_arg_schema = {.runtime_arg_names = {"first_page"}};
    fold_reader.dfb_bindings = {
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "fold_matrix",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    fold_reader.tensor_bindings = {{.tensor_parameter_name = FOLD_TENSOR, .accessor_name = "fold"}};

    auto compute = make_compute_kernel(
        COMPUTE, "tests/tt_metal/tt_metal/test_kernels/compute/test_experiment_5_gn_compute.cpp", num_neos);
    compute.hw_config = m2::ComputeHardwareConfig{
        .enable_32_bit_dest = true,
        .unpack_modes = {
            {DFB_BCAST, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_FOLD, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_XC, tt::tt_metal::UnpackMode::UnpackToSrc},
            {DFB_ABX, tt::tt_metal::UnpackMode::UnpackToSrc}}};
    const float inv_n = 1.0f / static_cast<float>(num_nodes * rows * channels_per_group);
    compute.compile_time_args = shape_args;
    compute.compile_time_args["inv_n_bits"] = std::bit_cast<std::uint32_t>(inv_n);
    compute.dfb_bindings = {
        {.dfb_spec_name = DFB_IN,
         .accessor_name = "in",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_SCALER,
         .accessor_name = "scaler",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_PARTIAL,
         .accessor_name = "partial",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_BCAST,
         .accessor_name = "bcast",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_CLUSTER,
         .accessor_name = "cluster",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_FOLD,
         .accessor_name = "fold",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_FOLD_MATRIX,
         .accessor_name = "consts",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_AB,
         .accessor_name = "ab",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_ABX,
         .accessor_name = "abx",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::ALL},
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto make_relay = [](const m2::KernelSpecName& name,
                         const m2::DFBSpecName& src,
                         const m2::DFBSpecName& dst,
                         std::uint32_t num_tiles) {
        auto relay = make_dm_kernel(
            name, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_relay.cpp", 1, {src, dst});
        relay.compile_time_args = {{"num_tiles", num_tiles}};
        relay.dfb_bindings = {
            {.dfb_spec_name = src,
             .accessor_name = "src",
             .endpoint_type = m2::DFBEndpointType::CONSUMER,
             .access_pattern = m2::DFBAccessPattern::STRIDED},
            {.dfb_spec_name = dst,
             .accessor_name = "dst",
             .endpoint_type = m2::DFBEndpointType::PRODUCER,
             .access_pattern = m2::DFBAccessPattern::STRIDED}};
        return relay;
    };
    auto partial_relay = make_relay(PARTIAL_RELAY, DFB_PARTIAL, DFB_BCAST, num_cluster_tiles * num_neos);
    auto cluster_relay = make_relay(CLUSTER_RELAY, DFB_CLUSTER, DFB_FOLD, num_cluster_tiles);

    auto exchange = make_dm_kernel(
        EXCHANGE,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_exchange_affine.cpp",
        1,
        {DFB_GROUP, DFB_XC, DFB_AB, DFB_ABX});
    exchange.compile_time_args = {{"num_nodes", num_nodes}, {"num_neos", num_neos}, {"num_ab_tiles", num_ab_tiles}};
    exchange.runtime_arg_schema = {.runtime_arg_names = {"my_row", "column_x", "row_y0", "row_y1", "row_y2", "row_y3"}};
    exchange.semaphore_bindings = {{.semaphore_spec_name = ARRIVED, .accessor_name = "arrived"}};
    exchange.dfb_bindings = {
        {.dfb_spec_name = DFB_GROUP,
         .accessor_name = "group",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_XC,
         .accessor_name = "xc",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_AB,
         .accessor_name = "ab",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED},
        {.dfb_spec_name = DFB_ABX,
         .accessor_name = "abx",
         .endpoint_type = m2::DFBEndpointType::PRODUCER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};

    auto writer =
        make_dm_kernel(WRITER, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_gn_writer.cpp", 1);
    writer.compile_time_args = shape_args;
    writer.compile_time_args["tensor_tile_cols"] = tile_cols;
    writer.runtime_arg_schema = {.runtime_arg_names = {"first_tile_row", "first_tile_col"}};
    writer.dfb_bindings = {
        {.dfb_spec_name = DFB_OUT,
         .accessor_name = "out",
         .endpoint_type = m2::DFBEndpointType::CONSUMER,
         .access_pattern = m2::DFBAccessPattern::STRIDED}};
    writer.tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out"}};

    const m2::NodeRange column(m2::NodeCoord{0, 0}, m2::NodeCoord{0, num_nodes - 1});
    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {READER, FOLD_READER, COMPUTE, PARTIAL_RELAY, CLUSTER_RELAY, EXCHANGE, WRITER},
        .target_nodes = column,
    };
    const m2::SemaphoreSpec arrived{.unique_id = ARRIVED, .target_nodes = column};
    m2::ProgramSpec spec{
        .name = "exp5_gn_full",
        .kernels = {reader, fold_reader, compute, partial_relay, cluster_relay, exchange, writer},
        .dataflow_buffers =
            {dfb_in,
             dfb_scaler,
             dfb_partial,
             dfb_bcast,
             dfb_cluster,
             dfb_fold,
             dfb_fold_matrix,
             dfb_group,
             dfb_xc,
             dfb_ab,
             dfb_abx,
             dfb_out},
        .semaphores = {arrived},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = FOLD_TENSOR, .spec = fold_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = m2::MakeProgramFromSpec(device, spec);

    std::vector<CoreCoord> row_coords;
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        row_coords.push_back(device.worker_core_from_logical_core(CoreCoord(0, row)));
    }
    m2::ProgramRunArgs::KernelRunArgs reader_args{.kernel = READER};
    m2::ProgramRunArgs::KernelRunArgs exchange_args{.kernel = EXCHANGE};
    m2::ProgramRunArgs::KernelRunArgs writer_args{.kernel = WRITER};
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        const m2::NodeCoord node{0, row};
        m2::AddRuntimeArgsForNode(
            reader_args.runtime_arg_values, node, {{"first_tile_row", row * tile_rows}, {"first_tile_col", 0}});
        m2::AddRuntimeArgsForNode(
            exchange_args.runtime_arg_values,
            node,
            {{"my_row", row},
             {"column_x", static_cast<std::uint32_t>(row_coords[0].x)},
             {"row_y0", static_cast<std::uint32_t>(row_coords[0].y)},
             {"row_y1", static_cast<std::uint32_t>(row_coords[1].y)},
             {"row_y2", static_cast<std::uint32_t>(row_coords[2].y)},
             {"row_y3", static_cast<std::uint32_t>(row_coords[3].y)}});
        m2::AddRuntimeArgsForNode(
            writer_args.runtime_arg_values, node, {{"first_tile_row", row * tile_rows}, {"first_tile_col", 0}});
    }
    m2::ProgramRunArgs params;
    params.kernel_run_args = {
        reader_args,
        column_args(FOLD_READER, num_nodes, {{"first_page", 0}}),
        m2::ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = PARTIAL_RELAY},
        m2::ProgramRunArgs::KernelRunArgs{.kernel = CLUSTER_RELAY},
        exchange_args,
        writer_args};
    params.tensor_args = {
        {IN_TENSOR, std::cref(in_tensor)}, {FOLD_TENSOR, std::cref(fold_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    m2::SetProgramRunArgs(program, params);

    write_tensor(device, in_tensor, tilize(input, num_nodes * rows, cols));
    write_tensor(device, fold_tensor, tilize(fold_rm, tile_dim, num_fold_tiles * tile_dim));
    fill_with_sentinel(device, out_tensor);
    LaunchProgram(device, std::move(program));

    const auto got_bits = untilize(read_tensor(out_tensor), num_nodes * rows, cols);

    // Reference per real channel, in double. Each Neo emits [a_k, b_k] per column tile; the writer interleaves
    // the Neos per tile, so page = node * 4 * num_ab_tiles + (2 * k + stat) * 4 + neo.
    const double n = static_cast<double>(num_nodes) * rows * channels_per_group;
    std::vector<double> group_sum(num_groups, 0.0);
    std::vector<double> group_sum_sq(num_groups, 0.0);
    for (std::uint32_t r = 0; r < num_nodes * rows; ++r) {
        for (std::uint32_t ch = 0; ch < channels; ++ch) {
            const double x = from_bf16_bits(input[r * cols + ch]);
            group_sum[ch / channels_per_group] += x;
            group_sum_sq[ch / channels_per_group] += x * x;
        }
    }
    // y = (x - mean) * rstd * gamma + beta in double, against the bf16 output; padding channels are not checked.
    std::uint32_t mismatches = 0;
    std::ostringstream details;
    std::vector<double> golden;
    std::vector<double> result;
    for (std::uint32_t r = 0; r < num_nodes * rows; ++r) {
        for (std::uint32_t ch = 0; ch < channels; ++ch) {
            const std::uint32_t g_idx = ch / channels_per_group;
            const double mean = group_sum[g_idx] / n;
            const double var = group_sum_sq[g_idx] / n - mean * mean;
            const double a = gamma[ch] / std::sqrt(var + static_cast<double>(from_bf16_bits(to_bf16_bits(epsilon))));
            const double x = from_bf16_bits(input[r * cols + ch]);
            const double expected = x * a + beta[ch] - mean * a;
            const double value = from_bf16_bits(got_bits[r * cols + ch]);
            golden.push_back(expected);
            result.push_back(value);
            // bf16 output (2^-8 relative) on top of the ~0.2% craq-sim sum x^2 error in a.
            const double bound = 1e-2 * (std::abs(x * a) + std::abs(beta[ch]) + std::abs(mean * a)) + 1e-3;
            if (!std::isfinite(value) || !(std::abs(value - expected) <= bound)) {
                if (mismatches < max_reported_mismatches) {
                    details << "row " << r << " channel " << ch << ": expected " << expected << " got " << value
                            << "\n";
                }
                ++mismatches;
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << details.str();
    std::vector<float> golden_f(golden.begin(), golden.end());
    std::vector<float> result_f(result.begin(), result.end());
    EXPECT_GE(pcc(golden_f, result_f), 0.9999);
}

TEST_F(UnitMeshFixture, Experiment5_GroupNormFull) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    {
        SCOPED_TRACE("case 00 column [4 x 4096, 40]");
        run_group_norm_full(this->device(), 4096, 40, 1e-5f);
    }
    {
        SCOPED_TRACE("case 07 column [4 x 256, 320]");
        run_group_norm_full(this->device(), 256, 320, 1e-5f);
    }
}

TEST_F(UnitMeshFixture, Experiment5_GridColumnMulticast) {
    if (this->device().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    auto& device = this->device();
    constexpr std::uint32_t num_nodes = 4;
    const auto grid = device.compute_with_storage_grid_size();
    ASSERT_GE(grid.y, num_nodes);

    // Each node's shard: page 0 = its own tile, pages 1..4 = slots for rows 0..3, page 5 = sum of the slots.
    constexpr std::uint32_t pages_per_node = 2 + num_nodes;
    constexpr std::uint32_t page_words = tt::constants::TILE_HW;
    constexpr std::uint32_t page_bytes = page_words * sizeof(std::uint32_t);
    const CoreRange column_range(CoreCoord(0, 0), CoreCoord(0, num_nodes - 1));
    const ShardSpecBuffer shard_spec(
        CoreRangeSet(column_range),
        {pages_per_node * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
        ShardOrientation::ROW_MAJOR,
        {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
        {num_nodes * pages_per_node, 1});
    distributed::DeviceLocalBufferConfig local_config{
        .page_size = page_bytes,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED)};
    auto buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = num_nodes * pages_per_node * page_bytes}, local_config, &device);
    const std::uint32_t base_addr = buffer->address();

    constexpr std::uint32_t row_tag = 0x10000;
    constexpr std::uint32_t empty_slot = 0xDEADBEEF;
    auto own_tile = [&](std::uint32_t row) {
        std::vector<std::uint32_t> tile(page_words);
        for (std::uint32_t i = 0; i < page_words; ++i) {
            tile[i] = (row + 1) * row_tag + i;
        }
        return tile;
    };
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        std::vector<std::uint32_t> shard = own_tile(row);
        shard.resize(pages_per_node * page_words, empty_slot);
        slow_dispatch::WriteToL1(device, CoreCoord(0, row), base_addr, shard);
    }

    const m2::KernelSpecName MCAST{"mcast"};
    auto mcast =
        make_dm_kernel(MCAST, "tests/tt_metal/tt_metal/test_kernels/dataflow/test_experiment_5_column_mcast.cpp", 1);
    mcast.compile_time_args = {{"base_addr", base_addr}, {"page_bytes", page_bytes}, {"num_nodes", num_nodes}};
    mcast.runtime_arg_schema = {.runtime_arg_names = {"my_row", "column_x", "row_y0", "row_y1", "row_y2", "row_y3"}};
    const m2::SemaphoreSpecName ARRIVED{"arrived"};
    mcast.semaphore_bindings = {{.semaphore_spec_name = ARRIVED, .accessor_name = "arrived"}};

    m2::WorkUnitSpec wu{
        .name = "wu",
        .kernels = {MCAST},
        .target_nodes = m2::NodeRange(m2::NodeCoord{0, 0}, m2::NodeCoord{0, num_nodes - 1}),
    };
    const m2::SemaphoreSpec arrived{
        .unique_id = ARRIVED, .target_nodes = m2::NodeRange(m2::NodeCoord{0, 0}, m2::NodeCoord{0, num_nodes - 1})};
    m2::ProgramSpec spec{.name = "exp5_column_mcast", .kernels = {mcast}, .semaphores = {arrived}, .work_units = {wu}};
    Program program = m2::MakeProgramFromSpec(device, spec);

    std::vector<CoreCoord> row_coords;
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        row_coords.push_back(device.worker_core_from_logical_core(CoreCoord(0, row)));
    }
    m2::ProgramRunArgs::KernelRunArgs mcast_args{.kernel = MCAST};
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        m2::AddRuntimeArgsForNode(
            mcast_args.runtime_arg_values,
            m2::NodeCoord{0, row},
            {{"my_row", row},
             {"column_x", static_cast<std::uint32_t>(row_coords[0].x)},
             {"row_y0", static_cast<std::uint32_t>(row_coords[0].y)},
             {"row_y1", static_cast<std::uint32_t>(row_coords[1].y)},
             {"row_y2", static_cast<std::uint32_t>(row_coords[2].y)},
             {"row_y3", static_cast<std::uint32_t>(row_coords[3].y)}});
    }
    m2::ProgramRunArgs params;
    params.kernel_run_args = {mcast_args};
    m2::SetProgramRunArgs(program, params);
    LaunchProgram(device, std::move(program));

    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        std::vector<std::uint32_t> shard;
        slow_dispatch::ReadFromL1(device, CoreCoord(0, row), base_addr, pages_per_node * page_bytes, shard);
        for (std::uint32_t sender = 0; sender < num_nodes; ++sender) {
            const std::vector<std::uint32_t> slot(
                shard.begin() + (1 + sender) * page_words, shard.begin() + (2 + sender) * page_words);
            EXPECT_EQ(slot, own_tile(sender)) << "node row " << row << ", slot for sender row " << sender;
        }
        // The sum is computed on device after the semaphore wait, so it only matches if all 4 tiles had landed.
        std::vector<std::uint32_t> expected_sum(page_words, 0);
        for (std::uint32_t sender = 0; sender < num_nodes; ++sender) {
            const auto tile = own_tile(sender);
            for (std::uint32_t i = 0; i < page_words; ++i) {
                expected_sum[i] += tile[i];
            }
        }
        const std::vector<std::uint32_t> sum(
            shard.begin() + (1 + num_nodes) * page_words, shard.begin() + (2 + num_nodes) * page_words);
        EXPECT_EQ(sum, expected_sum) << "node row " << row << ", sum after the handshake";
    }
}

}  // namespace tt::tt_metal
