// SPDX-FileCopyrightText: 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <functional>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <filesystem>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "debug_tools_fixture.hpp"
#include "debug_tools_test_utils.hpp"
#include "fmt/base.h"
#include "gtest/gtest.h"
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/mx_utils.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-umd/types/arch.hpp>

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace {
constexpr size_t ELEMENTS_PER_TILE = 1024;
constexpr size_t ELEMENTS_PER_TILE_FLOAT16 = 512;
constexpr size_t ELEMENTS_PER_LINE_FLOAT32 = 16;
constexpr size_t ELEMENTS_PER_LINE_INT32 = 16;
constexpr size_t ELEMENTS_PER_LINE_FLOAT16 = 8;
constexpr size_t ELEMENTS_PER_LINE_INT8 = 4;
constexpr size_t ELEMENTS_PER_TILE_INT8 = 256;
constexpr uint32_t DEFAULT_INPUT_CB_INDEX = 0;
constexpr uint32_t DEFAULT_OUTPUT_CB_INDEX = 16;

bool is_mx_format(tt::DataFormat format) {
    switch (format) {
        case tt::DataFormat::MxFp8R:
        case tt::DataFormat::MxFp8P:
        case tt::DataFormat::MxFp6R:
        case tt::DataFormat::MxFp6P:
        case tt::DataFormat::MxFp4:
        case tt::DataFormat::MxInt8:
        case tt::DataFormat::MxInt4:
        case tt::DataFormat::MxInt2: return true;
        default: return false;
    }
}
}  // namespace

namespace tt::test_utils::dp_df {
class int32 {
private:
    int32_t value;

public:
    int32(float f) : value(static_cast<int32_t>(f)) {}
    int32(uint32_t u) : value(static_cast<int32_t>(u)) {}

    float to_float() const { return static_cast<float>(value); }
    uint32_t to_packed() const { return static_cast<uint32_t>(value); }
};

// IEEE half-precision (1 sign / 5 exponent / 10 mantissa), DataFormat::Float16 (code 1).
// Distinct from Float16_b/bfloat16 (1 sign / 8 exponent / 7 mantissa). Stores standard
// IEEE-754 fp16 bits so pack_vector's bit_cast emits the layout the unpacker expects.
class float16 {
private:
    uint16_t bits;

public:
    static constexpr size_t SIZEOF = 2;

    float16(float f) : bits(float_to_fp16(f)) {}
    float16(uint32_t b) : bits(static_cast<uint16_t>(b)) {}

    float to_float() const {
        const uint32_t sign = (bits & 0x8000u) << 16;
        const uint32_t exp = (bits >> 10) & 0x1Fu;
        const uint32_t mant = bits & 0x3FFu;
        uint32_t f;
        if (exp == 0) {
            f = sign;  // zero / flush subnormals (unused by the increment stimulus range)
        } else if (exp == 0x1F) {
            f = sign | 0x7F800000u | (mant << 13);  // inf / nan
        } else {
            f = sign | ((exp - 15 + 127) << 23) | (mant << 13);  // normal
        }
        float v;
        memcpy(&v, &f, sizeof(v));
        return v;
    }
    uint32_t to_packed() const { return bits; }

private:
    // Round-to-nearest-even float -> IEEE fp16. The increment stimulus values are all
    // exactly representable, so rounding never actually loses bits here.
    static uint16_t float_to_fp16(float f) {
        uint32_t x;
        memcpy(&x, &f, sizeof(x));
        const uint32_t sign = (x >> 16) & 0x8000u;
        const int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu);
        const uint32_t m = x & 0x7FFFFFu;
        if (e == 0xFF) {
            return static_cast<uint16_t>(sign | 0x7C00u | (m ? 0x200u : 0u));  // inf / nan
        }
        int32_t exp = e - 127 + 15;
        if (exp >= 0x1F) {
            return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf
        }
        if (exp <= 0) {
            return static_cast<uint16_t>(sign);  // underflow -> zero
        }
        uint32_t mant = m >> 13;
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
            if (++mant == 0x400u) {
                mant = 0;
                if (++exp >= 0x1F) {
                    return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
    }
};

class DataFormatHandler {
public:
    virtual ~DataFormatHandler() = default;

    // Template method that defines the algorithm structure
    void print_data(std::stringstream& ss, const std::vector<uint32_t>& data) {
        for (uint32_t i = 0; i < data.size(); ++i) {
            if (i % get_elements_per_line() == 0) {
                print_new_line(ss, i);
            }
            print_datum(ss, data[i]);
        }
        ss << std::endl;
    }

    virtual size_t get_elements_per_line() const = 0;
    virtual size_t get_elements_per_tile() const = 0;

protected:
    // Hook method to be implemented by derived classes
    virtual void print_datum(std::stringstream& ss, uint32_t datum) = 0;

    void print_new_line(std::stringstream& ss, uint32_t i) const {
        if (i > 0) {
            ss << std::endl;
        }
        if (i % get_elements_per_tile() == 0) {
            ss << "Tile ID = " << i / get_elements_per_tile() << std::endl;
        }
    }
};

class Float32Handler : public DataFormatHandler {
public:
    size_t get_elements_per_line() const override { return ELEMENTS_PER_LINE_FLOAT32; }
    size_t get_elements_per_tile() const override { return ELEMENTS_PER_TILE; }

protected:
    void print_datum(std::stringstream& ss, uint32_t datum) override {
        float value;
        memcpy(&value, &datum, sizeof(float));
        ss << fmt::format("{} ", value);
    }
};

class Int32Handler : public DataFormatHandler {
public:
    size_t get_elements_per_line() const override { return ELEMENTS_PER_LINE_INT32; }
    size_t get_elements_per_tile() const override { return ELEMENTS_PER_TILE; }

protected:
    void print_datum(std::stringstream& ss, uint32_t datum) override { ss << static_cast<int32_t>(datum) << " "; }
};

class Float16bHandler : public DataFormatHandler {
public:
    size_t get_elements_per_line() const override { return ELEMENTS_PER_LINE_FLOAT16; }
    size_t get_elements_per_tile() const override { return ELEMENTS_PER_TILE_FLOAT16; }

protected:
    void print_datum(std::stringstream& ss, uint32_t datum) override {
        uint32_t shifted_value1 = (datum & 0x0000ffff) << 16;
        uint32_t shifted_value2 = datum & 0xffff0000;

        float value1, value2;
        memcpy(&value1, &shifted_value1, sizeof(float));
        memcpy(&value2, &shifted_value2, sizeof(float));

        ss << fmt::format("{} {} ", value1, value2);
    }
};

class Float16Handler : public DataFormatHandler {
public:
    size_t get_elements_per_line() const override { return ELEMENTS_PER_LINE_FLOAT16; }
    size_t get_elements_per_tile() const override { return ELEMENTS_PER_TILE_FLOAT16; }

protected:
    void print_datum(std::stringstream& ss, uint32_t datum) override {
        // Two IEEE fp16 values packed low/high. Decode to float and format identically
        // to the device path (parser make_float(5, 10) yields the exact value).
        const float value1 = float16(datum & 0xffffu).to_float();
        const float value2 = float16((datum >> 16) & 0xffffu).to_float();
        ss << fmt::format("{} {} ", value1, value2);
    }
};

// Four signed bytes per word, sixteen per DEST row.
class Int8Handler : public DataFormatHandler {
public:
    size_t get_elements_per_line() const override { return ELEMENTS_PER_LINE_INT8; }
    size_t get_elements_per_tile() const override { return ELEMENTS_PER_TILE_INT8; }

protected:
    void print_datum(std::stringstream& ss, uint32_t datum) override {
        for (int b = 0; b < 4; ++b) {
            ss << static_cast<int>(static_cast<int8_t>((datum >> (8 * b)) & 0xFFu)) << " ";
        }
    }
};

// Factory function to create the appropriate handler
static DataFormatHandler& get_handler(tt::DataFormat data_format) {
    static Float32Handler float32_handler;
    static Int32Handler int32_handler;
    static Float16bHandler float16b_handler;
    static Float16Handler float16_handler;
    static Int8Handler int8_handler;

    switch (data_format) {
        case tt::DataFormat::Float32: return float32_handler;
        case tt::DataFormat::Int32: return int32_handler;
        case tt::DataFormat::Float16_b: return float16b_handler;
        case tt::DataFormat::Float16: return float16_handler;
        case tt::DataFormat::Int8: return int8_handler;
        default:
            ADD_FAILURE() << "Data format (" << data_format << ") not implemented!";
            return float32_handler;  // Default case, should not be reached
    }
}
}  // namespace tt::test_utils::dp_df

//////////////////////////////////////////////////////////////////////////////////////////
// A test for checking dprint
//////////////////////////////////////////////////////////////////////////////////////////
using namespace tt;
using namespace tt::tt_metal;
using namespace tt::test_utils;
using namespace tt::test_utils::dp_df;

// Configuration for Data Flow Test involving Reader, Datacopy, and Writer
struct DevicePrintDestTestConfig {
    static constexpr size_t DEFAULT_NUM_TILES = 1;

    size_t num_tiles = DEFAULT_NUM_TILES;
    tt::DataFormat data_format = tt::DataFormat::Invalid;
    CoreCoord core;
    bool remap = false;
    bool swizzle = false;
    std::string reader_kernel;
    std::string writer_kernel;
    std::string compute_kernel;
    // Quasar only: read Int32 DEST through the RISC window's Int32 leg, which AIHWE-6061 breaks.
    bool int32_dest_leg = false;

    size_t get_num_elements() const { return ELEMENTS_PER_TILE * num_tiles; }
    // Block formats are expanded by the unpacker, so DEST holds them as Float16_b.
    tt::DataFormat get_dest_format() const {
        return is_mx_format(data_format) ? tt::DataFormat::Float16_b : data_format;
    }
    size_t get_tile_size() const { return tt::tile_size(data_format); }
    // Returns the size of the input buffer
    size_t get_input_buffer_size() const { return num_tiles * get_tile_size(); }
    // Returns the size of the output buffer
    size_t get_output_buffer_size() const { return num_tiles * get_tile_size(); }

    // Add validation method
    bool is_valid() const {
        return num_tiles > 0 && data_format != tt::DataFormat::Invalid && !reader_kernel.empty() &&
               !writer_kernel.empty() && !compute_kernel.empty();
    }
};

class DevicePrintDestTestConfigBuilder {
public:
    DevicePrintDestTestConfigBuilder() {
        config_.reader_kernel = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary.cpp";
        config_.writer_kernel = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary.cpp";
        config_.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_print_dest.cpp";
        config_.core = CoreCoord(0, 0);
    }

    DevicePrintDestTestConfigBuilder& set_num_tiles(size_t num_tiles) {
        config_.num_tiles = num_tiles;
        return *this;
    }

    DevicePrintDestTestConfigBuilder& set_data_format(tt::DataFormat format) {
        config_.data_format = format;
        return *this;
    }

    DevicePrintDestTestConfigBuilder& set_remap(bool remap) {
        config_.remap = remap;
        return *this;
    }

    DevicePrintDestTestConfigBuilder& set_swizzle(bool swizzle) {
        config_.swizzle = swizzle;
        return *this;
    }

    DevicePrintDestTestConfig build() const {
        if (!config_.is_valid()) {
            throw std::runtime_error("Invalid test configuration");
        }
        return config_;
    }

private:
    DevicePrintDestTestConfig config_;
};

// Type alias for a shared pointer to a Buffer in DRAM
using DramBuffer = std::shared_ptr<distributed::MeshBuffer>;

// Generates the runtime arguments for the DRAM kernel
static std::vector<uint32_t> get_dram_kernel_runtime_arguments(const DramBuffer& dram_buffer, size_t num_tiles) {
    // create_dram_mesh_buffer() configures page_size = byte_size (whole-buffer
    // single page), so page_size/aligned_page_size would over-return the
    // stride. Derive per-tile stride from total size / num_tiles instead.
    const uint32_t per_tile_stride =
        num_tiles == 0 ? 0 : static_cast<uint32_t>(dram_buffer->device_local_size() / num_tiles);
    return {
        static_cast<uint32_t>(dram_buffer->address()),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(num_tiles),
        per_tile_stride,
    };
}

// Creates a circular buffer (L1 cache) for the specified core and data format
static CBHandle create_circular_buffer(
    distributed::MeshWorkload& workload,
    const tt_metal::CoreCoord& core_coord,
    uint32_t cb_index,
    tt::DataFormat data_format,
    uint32_t buffer_size) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    tt_metal::CircularBufferConfig circular_buffer_config =
        tt_metal::CircularBufferConfig(buffer_size, {{cb_index, data_format}})
            .set_page_size(cb_index, tile_size(data_format));
    return tt_metal::CreateCircularBuffer(workload.get_programs().at(device_range), core_coord, circular_buffer_config);
}

// Creates a DRAM interleaved buffer configuration
static DramBuffer create_dram_mesh_buffer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, size_t byte_size) {
    distributed::DeviceLocalBufferConfig local_config = {
        .page_size = byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config = {.size = byte_size};
    return distributed::MeshBuffer::create(buffer_config, local_config, mesh_device.get());
}

// Prepares the reader kernel by setting up the DRAM buffer, circular buffer, and kernel
static DramBuffer prepare_reader(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshWorkload& workload,
    const DevicePrintDestTestConfig& config) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program_ = workload.get_programs().at(device_range);
    // Create input DRAM buffer
    auto input_dram_buffer = create_dram_mesh_buffer(mesh_device, config.get_input_buffer_size());

    // Create input circular buffer
    create_circular_buffer(
        workload, config.core, DEFAULT_INPUT_CB_INDEX, config.data_format, config.get_input_buffer_size());

    // Create reader kernel (second compile arg: use_dfbs = 0, use circular buffers)
    auto reader_kernel = tt_metal::CreateKernel(
        program_,
        config.reader_kernel,
        config.core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt_metal::NOC::RISCV_1_default,
            .compile_args = {DEFAULT_INPUT_CB_INDEX, /*use_dfbs=*/false}});

    // Set runtime arguments for the reader kernel
    tt_metal::SetRuntimeArgs(
        program_, reader_kernel, config.core, get_dram_kernel_runtime_arguments(input_dram_buffer, config.num_tiles));

    return input_dram_buffer;
}

// Prepares the writer kernel by setting up the DRAM buffer, circular buffer, and kernel
static DramBuffer prepare_writer(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshWorkload& workload,
    const DevicePrintDestTestConfig& config) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program_ = workload.get_programs().at(device_range);
    // Create output DRAM buffer
    auto output_dram_buffer = create_dram_mesh_buffer(mesh_device, config.get_output_buffer_size());

    // Create output circular buffer
    create_circular_buffer(
        workload, config.core, DEFAULT_OUTPUT_CB_INDEX, config.data_format, config.get_output_buffer_size());

    // Create writer kernel (second compile arg: use_dfbs = 0, use circular buffers)
    auto writer_kernel = tt_metal::CreateKernel(
        program_,
        config.writer_kernel,
        config.core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .compile_args = {DEFAULT_OUTPUT_CB_INDEX, /*use_dfbs=*/false}});

    // Set runtime arguments for the writer kernel
    tt_metal::SetRuntimeArgs(
        program_, writer_kernel, config.core, get_dram_kernel_runtime_arguments(output_dram_buffer, config.num_tiles));
    return output_dram_buffer;
}

// Prepares the compute kernel with the specified program and test configuration
static KernelHandle prepare_compute(distributed::MeshWorkload& workload, const DevicePrintDestTestConfig& config) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program_ = workload.get_programs().at(device_range);
    return tt_metal::CreateKernel(
        program_,
        config.compute_kernel,
        config.core,
        tt_metal::ComputeConfig{
            .fp32_dest_acc_en = config.data_format == tt::DataFormat::Float32,
            .compile_args = {
                static_cast<uint32_t>(config.num_tiles),
                static_cast<uint32_t>(config.remap),
                static_cast<uint32_t>(config.swizzle)}});
}

// Generates input data based on the test configuration. The architecture matters for Int32: Quasar gets a
// stimulus that exercises every bit of the word (see below), other architectures keep the plain ramp.
static std::vector<uint32_t> generate_inputs(const DevicePrintDestTestConfig& config, ARCH arch) {
    switch (config.data_format) {
        case tt::DataFormat::Float16_b:
            return tt::test_utils::generate_packed_increment_vector<uint32_t, bfloat16>(
                0.0f, config.get_num_elements(), 0.03125f, -1.1875f);
        case tt::DataFormat::Float16:
            return tt::test_utils::generate_packed_increment_vector<uint32_t, tt::test_utils::dp_df::float16>(
                0.0f, config.get_num_elements(), 0.03125f, -1.1875f);
        case tt::DataFormat::Float32:
            return tt::test_utils::generate_packed_increment_vector<uint32_t, tt::test_utils::df::float32>(
                0.0f, config.get_num_elements());
        case tt::DataFormat::Int32:
            if (arch == ARCH::QUASAR) {
                // The default ramp only holds small non-negative values, so it cannot catch a dropped or
                // scrambled bit. This one, built in integer math, varies every bit position and spans both
                // signs: a coarse step (bits 16 and 21) starting 40 steps below zero plus an odd fine step
                // for the low half. The first four datums are replaced by probes at the edges.
                constexpr int64_t coarse_step = (1 << 21) + (1 << 16);
                constexpr int64_t fine_step = 0x1235;
                std::vector<uint32_t> words(config.get_num_elements());
                for (size_t i = 0; i < words.size(); ++i) {
                    const int64_t index = static_cast<int64_t>(i);
                    words[i] = static_cast<uint32_t>((index - 40) * coarse_step + index * fine_step);
                }
                const uint32_t probes[] = {0x0000FFFFu, 0x80000000u, 0x7FFFFFFFu, 0xFFFFFFFFu};
                std::copy(std::begin(probes), std::end(probes), words.begin());
                return words;
            }
            return tt::test_utils::generate_packed_increment_vector<uint32_t, tt::test_utils::dp_df::int32>(
                0.0f, config.get_num_elements());
        case tt::DataFormat::Int8: {
            // Two's-complement bytes, four per word, ramping over -127..127. It stops short of -128: that byte
            // (0x80) is sign-magnitude -0 on Quasar and prints as 0 (see int8_tile_bits_from_dest_view).
            std::vector<uint32_t> words(config.get_num_elements() / 4, 0);
            for (size_t i = 0; i < config.get_num_elements(); ++i) {
                const int value = static_cast<int>(i % 255) - 127;
                words[i / 4] |= (static_cast<uint32_t>(value) & 0xFFu) << (8 * (i % 4));
            }
            return words;
        }
        default:
            if (is_mx_format(config.data_format)) {
                // Tile-order ramp through zero, packed into the block format; the packer's rounding does not
                // matter, since the golden decodes the packed tiles.
                std::vector<float> values(config.get_num_elements());
                for (size_t i = 0; i < values.size(); ++i) {
                    values[i] = -1.1875f + 0.03125f * static_cast<float>(i);
                }
                return tt::test_utils::pack_as_mx_tiles(
                    config.data_format, ttsl::make_const_span(values), /*row_major_input=*/false);
            }
            ADD_FAILURE() << "Data format (" << config.data_format << ") not implemented!";
            return {};
    }
}

static std::string generate_golden_output(const std::vector<uint32_t>& data, const DevicePrintDestTestConfig& config) {
    std::stringstream ss;

    auto& handler = get_handler(config.get_dest_format());
    if (is_mx_format(config.data_format)) {
        // DEST holds the unpacker's Float16_b expansion of each element, which is exact: no block format
        // carries more than bfloat16's 8 significand bits.
        const auto values = tt::test_utils::mx_to_floats(config.data_format, data, /*row_major_output=*/false);
        const std::vector<bfloat16> dest(values.begin(), values.end());
        handler.print_data(ss, pack_vector<uint32_t, bfloat16>(dest));
    } else {
        handler.print_data(ss, data);
    }
    return ss.str();
}

// Quasar rejects the legacy CreateKernel/CreateCircularBuffer host API, so the same three kernels are
// declared as a metal 2.0 ProgramSpec over dataflow buffers instead. The DFB ids reach the compute
// kernel as dfb::in / dfb::out, and its compile args are named rather than positional.
static Program build_quasar_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DevicePrintDestTestConfig& config,
    const DramBuffer& input_dram_buffer,
    const DramBuffer& output_dram_buffer) {
    constexpr NodeCoord node{0, 0};
    const DFBSpecName IN_DFB{"in_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    const auto tile_bytes = static_cast<uint32_t>(config.get_tile_size());
    const auto num_tiles = static_cast<uint32_t>(config.num_tiles);

    // The compute kernel waits on the whole batch at once, so the buffers hold every tile.
    DataflowBufferSpec in_dfb_spec{
        .unique_id = IN_DFB,
        .entry_size = tile_bytes,
        .num_entries = num_tiles,
        .data_format_metadata = config.data_format,
    };
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = tile_bytes,
        .num_entries = num_tiles,
        .data_format_metadata = config.data_format,
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN_DFB, "out")},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    // A 32-bit dest fed by a 32-bit buffer has to state how the unpacker routes it. Float32 and Int32
    // datacopy need UnpackToDest: SrcA cannot carry a full 32-bit datum, so going via Src would lose bits.
    const bool enable_32_bit_dest =
        config.data_format == tt::DataFormat::Float32 || config.data_format == tt::DataFormat::Int32;
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (enable_32_bit_dest) {
        unpack_modes = {{IN_DFB, tt::tt_metal::UnpackMode::UnpackToDest}};
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path{config.compute_kernel},
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = IN_DFB,
                 .accessor_name = "in",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args =
            {{"per_core_tile_cnt", num_tiles}, {"dest_data_format", static_cast<uint32_t>(config.get_dest_format())}},
        .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = enable_32_bit_dest, .unpack_modes = unpack_modes},
    };

    if (config.int32_dest_leg) {
        compute_spec.compiler_options.defines.emplace("DPRINT_TENSIX_DEST_INT32_LEG", "1");
    }

    ProgramSpec spec{
        .name = "dprint_tensix_dest",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {in_dfb_spec, out_dfb_spec},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node}},
    };

    Program program(*mesh_device, spec);

    const uint32_t per_tile_stride =
        num_tiles == 0 ? 0 : static_cast<uint32_t>(input_dram_buffer->device_local_size() / num_tiles);
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src_addr", static_cast<uint32_t>(input_dram_buffer->address())},
                 {"src_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"dram_page_stride", per_tile_stride}})},
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<uint32_t>(output_dram_buffer->address())},
                 {"dst_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"dram_page_stride", per_tile_stride}})},
    };
    program.set_program_run_args(run_args);
    return program;
}

// Performs DRAM --> Reader --> CB --> Datacopy --> CB --> Writer --> DRAM on a single core
static bool reader_datacopy_writer(
    DevicePrintFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DevicePrintDestTestConfig& config,
    ARCH arch) {
    // Create program
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& cq = mesh_device->mesh_command_queue(0);

    DramBuffer input_dram_buffer;
    DramBuffer output_dram_buffer;

    if (arch == ARCH::QUASAR) {
        input_dram_buffer = create_dram_mesh_buffer(mesh_device, config.get_input_buffer_size());
        output_dram_buffer = create_dram_mesh_buffer(mesh_device, config.get_output_buffer_size());
        workload.add_program(
            device_range, build_quasar_program(mesh_device, config, input_dram_buffer, output_dram_buffer));
    } else {
        tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
        workload.add_program(device_range, std::move(program));

        // Prepare reader kernel and get input DRAM buffer
        input_dram_buffer = prepare_reader(mesh_device, workload, config);

        // Prepare writer kernel and get output DRAM buffer
        output_dram_buffer = prepare_writer(mesh_device, workload, config);

        // Prepare compute kernel
        [[maybe_unused]] auto compute_kernel = prepare_compute(workload, config);
    }

    // Generate input data
    auto input_data = generate_inputs(config, arch);

    // Write input data to input DRAM buffer
    distributed::WriteShard(cq, input_dram_buffer, input_data, zero_coord);

    // Run the program
    fixture->RunProgram(mesh_device, workload);

    // Read output data from output DRAM buffer
    std::vector<uint32_t> output_data;
    distributed::ReadShard(cq, output_data, output_dram_buffer, zero_coord);

    auto golden_output = generate_golden_output(input_data, config);
    // Check the print log against golden output.
    if (config.data_format == tt::DataFormat::Float32 && arch == ARCH::WORMHOLE_B0) {
        // Skip all device-side warning lines added before each tile print
        DeleteLinesStartingWith(fixture->dprint_file_name, "WARNING: Float32 on Wormhole displays limited precision");
    }
    EXPECT_TRUE(FilesMatchesString(fixture->dprint_file_name, golden_output));

    // Compare input and output data
    return input_data == output_data;
}

// Helper function to run tests with proper error handling
static void run_test_with_config(
    DevicePrintFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DevicePrintDestTestConfig& config,
    ARCH arch) {
    try {
        EXPECT_TRUE(reader_datacopy_writer(fixture, mesh_device, config, arch)) << "output tile differs from input";
    } catch (const std::exception& e) {
        FAIL() << "Test failed with error: " << e.what();
    }
}

// Define test parameters
struct DevicePrintTestParams {
    tt::DataFormat data_format;
    size_t num_tiles;
    bool remap;
    bool swizzle;
    std::string test_name;
};

// Parameterized test fixture
class DevicePrintDestTest : public DevicePrintFixture, public ::testing::WithParamInterface<DevicePrintTestParams> {
protected:
    void SetUp() override { DevicePrintFixture::SetUp(); }

    void TearDown() override { DevicePrintFixture::TearDown(); }

    void RunDestPrintTest(const DevicePrintDestTestConfig& config) {
        if (config.data_format == tt::DataFormat::Int32 && this->arch_ == ARCH::WORMHOLE_B0) {
            GTEST_SKIP() << "Int32 dest is not supported on Wormhole.";
        }
        if (is_mx_format(config.data_format) && this->arch_ != ARCH::QUASAR) {
            GTEST_SKIP() << "MX block formats are Quasar-only.";
        }
        if (config.data_format == tt::DataFormat::Int8 && this->arch_ != ARCH::QUASAR) {
            GTEST_SKIP() << "Int8 dest print is covered on Quasar only.";
        }
        if (this->arch_ == ARCH::QUASAR) {
            if (config.remap || config.swizzle) {
                GTEST_SKIP() << "Dest remap/swizzle are Blackhole-only config fields.";
            }
            if (config.num_tiles > 1) {
                GTEST_SKIP() << "Multi-tile dest print is not yet validated on Quasar.";
            }
        }

        this->RunTestOnDevice(
            [&](DevicePrintFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                run_test_with_config(fixture, mesh_device, config, this->arch_);
            },
            this->devices_[0]);
    }

    DevicePrintDestTestConfig CreateTestConfig(const DevicePrintTestParams& params) {
        return DevicePrintDestTestConfigBuilder()
            .set_num_tiles(params.num_tiles)
            .set_data_format(params.data_format)
            .set_remap(params.remap)
            .set_swizzle(params.swizzle)
            .build();
    }
};

// Overload the output stream operator for DevicePrintTestParams
std::ostream& operator<<(std::ostream& os, const DevicePrintTestParams& params) {
    return os << "DestPrintTest: " << params.test_name << " [DataFormat: " << static_cast<int>(params.data_format)
              << ", NumTiles: " << params.num_tiles << ", Remap: " << (params.remap ? "true" : "false")
              << ", Swizzle: " << (params.swizzle ? "true" : "false") << "]";
}

// Define test parameters with more combinations
const std::vector<DevicePrintTestParams> kTestParams = {
    // Float16b tests
    {tt::DataFormat::Float16_b, 1, false, false, "Float16b_NoRemapNoSwizzle"},
    {tt::DataFormat::Float16_b, 1, true, false, "Float16b_RemapNoSwizzle"},
    {tt::DataFormat::Float16_b, 1, false, true, "Float16b_NoRemapSwizzle"},
    {tt::DataFormat::Float16_b, 1, true, true, "Float16b_RemapSwizzle"},

    // Float16 (IEEE fp16, code 1) tests
    {tt::DataFormat::Float16, 1, false, false, "Float16_NoRemapNoSwizzle"},
    {tt::DataFormat::Float16, 1, true, false, "Float16_RemapNoSwizzle"},
    {tt::DataFormat::Float16, 1, false, true, "Float16_NoRemapSwizzle"},
    {tt::DataFormat::Float16, 1, true, true, "Float16_RemapSwizzle"},

    // Float32 tests
    {tt::DataFormat::Float32, 1, false, false, "Float32_NoRemapNoSwizzle"},
    {tt::DataFormat::Float32, 1, true, false, "Float32_RemapNoSwizzle"},
    {tt::DataFormat::Float32, 1, false, true, "Float32_NoRemapSwizzle"},
    {tt::DataFormat::Float32, 1, true, true, "Float32_RemapSwizzle"},

    // Int32 tests
    {tt::DataFormat::Int32, 1, false, false, "Int32_NoRemapNoSwizzle"},
    {tt::DataFormat::Int32, 1, true, false, "Int32_RemapNoSwizzle"},
    {tt::DataFormat::Int32, 1, false, true, "Int32_NoRemapSwizzle"},
    {tt::DataFormat::Int32, 1, true, true, "Int32_RemapSwizzle"},

    // Int8 (Quasar only)
    {tt::DataFormat::Int8, 1, false, false, "Int8_NoRemapNoSwizzle"},

    // MX block-format inputs (Quasar only). DEST holds them as Float16_b; remap/swizzle are not Quasar fields.
    {tt::DataFormat::MxFp8R, 1, false, false, "MxFp8R_NoRemapNoSwizzle"},
    {tt::DataFormat::MxFp8P, 1, false, false, "MxFp8P_NoRemapNoSwizzle"},
    {tt::DataFormat::MxFp6R, 1, false, false, "MxFp6R_NoRemapNoSwizzle"},
    {tt::DataFormat::MxFp6P, 1, false, false, "MxFp6P_NoRemapNoSwizzle"},
    {tt::DataFormat::MxFp4, 1, false, false, "MxFp4_NoRemapNoSwizzle"},
    {tt::DataFormat::MxInt8, 1, false, false, "MxInt8_NoRemapNoSwizzle"},
    {tt::DataFormat::MxInt4, 1, false, false, "MxInt4_NoRemapNoSwizzle"},
    {tt::DataFormat::MxInt2, 1, false, false, "MxInt2_NoRemapNoSwizzle"},

    // Additional test cases with different tile counts
    {tt::DataFormat::Float32, 3, true, true, "Float32_MultiTile_RemapSwizzle"},
    {tt::DataFormat::Float16_b, 3, true, true, "Float16b_MultiTile_RemapSwizzle"},
    {tt::DataFormat::Float16, 3, true, true, "Float16_MultiTile_RemapSwizzle"},
    {tt::DataFormat::Int32, 3, true, true, "Int32_MultiTile_RemapSwizzle"}};

// Parameterized test
TEST_P(DevicePrintDestTest, RunTest) {
    const auto& params = GetParam();
    auto config = CreateTestConfig(params);
    RunDestPrintTest(config);
}

// AIHWE-6061: the DEST window's Int32 leg skips DEST's INT32 slice reorder and returns mag[30:16] byte-rotated.
// Checks that printing Int32 DEST through that leg disagrees with the golden above 0xFFFF on affected hardware;
// DevicePrintDestTests/DevicePrintDestTest.RunTest/Int32_NoRemapNoSwizzle is the workaround path. Disabled because it
// fails on Quasar A0 and Trinity B0 by design.
TEST_F(DevicePrintFixture, DISABLED_TensixQuasarDestPrintInt32LegAihwe6061) {
    if (this->arch_ != ARCH::QUASAR) {
        GTEST_SKIP() << "AIHWE-6061 is a Quasar RISC DEST window bug.";
    }
    auto config = DevicePrintDestTestConfigBuilder().set_data_format(tt::DataFormat::Int32).build();
    config.int32_dest_leg = true;
    this->RunTestOnDevice(
        [&](DevicePrintFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
            run_test_with_config(fixture, mesh_device, config, this->arch_);
        },
        this->devices_[0]);
}

// Register the test cases
INSTANTIATE_TEST_SUITE_P(
    DevicePrintDestTests,
    DevicePrintDestTest,
    ::testing::ValuesIn(kTestParams),
    [](const ::testing::TestParamInfo<DevicePrintTestParams>& info) { return info.param.test_name; });
