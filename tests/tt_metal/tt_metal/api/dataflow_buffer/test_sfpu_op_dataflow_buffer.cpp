// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuOp (api/compute/experimental/sfpu.h) end to end on Quasar: DM -> dfb_in -> compute kernel -> dfb_out -> DM,
// one tile per entry.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "dfb_test_common.hpp"
#include "mesh_dispatch_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/test_utils/int8.hpp"

namespace tt::tt_metal {

namespace {

enum class SfpuOpRoute {
    Dest,                // unpack, math and pack own the DFB ends; the SFPU op runs on Dest
    DestUnpackToDest,    // Dest, with in unpacked straight into Dest
    DestTwoInputs,       // Dest with a second input, in1
    Srcs,                // trisc3 owns both DFB ends; the SFPU op runs on SrcS
    SrcsTwoInputs,       // Srcs with a second input, in1
    FpuDestAndL1ToSrcs,  // unpack owns in; trisc3 owns in1 and out and reads input 0 straight from Dest
};

// How the elements of a tile are encoded in L1.
enum class SfpuOpFormat {
    Bfloat16,      // Float16_b
    Float16,       // Float16: 5-bit exponent, 10-bit mantissa
    Float32,       //
    Int8,          // sign-magnitude bytes
    Int32,         // two's-complement words, as a DFB holds Int32: the I32 layout in a 32-bit Dest and in SrcS
    Int32SignMag,  // sign-magnitude words: the SM32 layout once in a 32-bit Dest
};

struct SfpuOpData {
    SfpuOpFormat in;
    SfpuOpFormat in1;
    SfpuOpFormat out;
    bool dest_32bit;  // 32-bit Dest; a 32-bit input the unpacker reads is then unpacked straight to Dest
    bool in_to_fpu = false;  // an FPU op takes the input the unpacker reads: a 32-bit one goes to SrcA/SrcB instead

    static const SfpuOpData Bfloat16;      // bfloat16 tiles in and out, compared with a tolerance
    static const SfpuOpData Float32;       // Float32 tiles in and out through a 32-bit Dest, compared with a tolerance
    static const SfpuOpData Float32ToFpu;  // the same, with in unpacked to SrcA/SrcB for an FPU op
    static const SfpuOpData Int8ToInt32;   // Int8 tiles in, sign-magnitude Int32 in a 32-bit Dest, Int32 tiles out,
                                           // compared exactly
    static const SfpuOpData Int32;         // two's-complement Int32 tiles in and out (on Dest: unpacked straight into
                                           // Dest), compared exactly
};
inline constexpr SfpuOpData SfpuOpData::Bfloat16{
    SfpuOpFormat::Bfloat16, SfpuOpFormat::Bfloat16, SfpuOpFormat::Bfloat16, false};
inline constexpr SfpuOpData SfpuOpData::Float32{
    SfpuOpFormat::Float32, SfpuOpFormat::Float32, SfpuOpFormat::Float32, true};
inline constexpr SfpuOpData SfpuOpData::Float32ToFpu{
    SfpuOpFormat::Float32, SfpuOpFormat::Float32, SfpuOpFormat::Float32, true, true};
inline constexpr SfpuOpData SfpuOpData::Int8ToInt32{
    SfpuOpFormat::Int8, SfpuOpFormat::Int8, SfpuOpFormat::Int32SignMag, true};
inline constexpr SfpuOpData SfpuOpData::Int32{SfpuOpFormat::Int32, SfpuOpFormat::Int32, SfpuOpFormat::Int32, true};

// The values of one input: uniform in [lo, hi].
struct SfpuOpInput {
    double lo = 0.0;
    double hi = 1.0;
    double min_abs = 0.0;  // a smaller magnitude is moved out to this one: inputs of an op with a pole at 0
    double step = 0.0;     // above 0: multiples of step from lo, so equal inputs and zeros do occur
};

struct SfpuOpDfbCase {
    std::string kernel;
    SfpuOpRoute route;
    SfpuOpData data;
    double (*expected)(double in, double in1);  // in1 is 0 on the routes without a second input
    uint32_t ring_entries;                      // capacity of every DFB
    uint32_t total_entries;                     // tiles sent through
    uint32_t num_threads = 1;                   // engines that run the compute kernel: 1, 2 or 4
    // Text defines of the compute kernel: the op tag and its values.
    std::vector<std::pair<std::string, std::string>> defines;
    // Unset: the range of the tile format that the tests with a fixed kernel use (see make_input).
    std::optional<SfpuOpInput> in = std::nullopt;
    std::optional<SfpuOpInput> in1 = std::nullopt;
    double (*in1_of_in)(double in) = nullptr;  // set: in1 is this function of in (an op that takes a derived tile)
    bool inf_nan = false;                      // the first elements of every float input tile are +inf, -inf and NaN
    // Float results: |out - expected| <= atol, or <= rtol * the larger magnitude. Integer results compare exactly.
    float rtol = 0.05f;
    float atol = 0.05f;
    // Above 0: a result off by this much also passes. For an op that is a remainder or a rounded quotient, where a
    // quotient one ulp across an integer moves the result by a whole step.
    double step_slack = 0.0;
    bool step_slack_is_in1 = false;  // the step is |in1|
};

bool is_integer(SfpuOpFormat format) {
    return format == SfpuOpFormat::Int8 || format == SfpuOpFormat::Int32 || format == SfpuOpFormat::Int32SignMag;
}

uint32_t element_bits(SfpuOpFormat format) {
    switch (format) {
        case SfpuOpFormat::Int8: return 8;
        case SfpuOpFormat::Bfloat16:
        case SfpuOpFormat::Float16: return 16;
        default: return 32;
    }
}

tt::DataFormat data_format(SfpuOpFormat format) {
    switch (format) {
        case SfpuOpFormat::Bfloat16: return tt::DataFormat::Float16_b;
        case SfpuOpFormat::Float16: return tt::DataFormat::Float16;
        case SfpuOpFormat::Float32: return tt::DataFormat::Float32;
        case SfpuOpFormat::Int8: return tt::DataFormat::Int8;
        default: return tt::DataFormat::Int32;
    }
}

const char* format_name(SfpuOpFormat format) {
    switch (format) {
        case SfpuOpFormat::Bfloat16: return "Bfloat16";
        case SfpuOpFormat::Float16: return "Float16";
        case SfpuOpFormat::Float32: return "Float32";
        case SfpuOpFormat::Int8: return "Int8";
        case SfpuOpFormat::Int32: return "Int32";
        default: return "Int32SignMag";
    }
}

// Float16 is laid out as IEEE half precision. Rounds to nearest even; no subnormals.
uint32_t float_to_float16_bits(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exponent = static_cast<int>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFFu;
    if (((bits >> 23) & 0xFF) == 0xFF) {
        return sign | 0x7C00u | (mantissa != 0 ? 0x200u : 0u);
    }
    if (exponent <= 0) {
        return sign;
    }
    uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
    const uint32_t dropped = mantissa & 0x1FFFu;
    if (dropped > 0x1000u || (dropped == 0x1000u && (half & 1u) != 0)) {
        half++;  // a carry out of the mantissa moves to the exponent
    }
    return half >= 0x7C00u ? (sign | 0x7C00u) : (sign | half);
}

float float16_bits_to_float(uint32_t half) {
    const uint32_t sign = (half & 0x8000u) << 16;
    const uint32_t exponent = (half >> 10) & 0x1Fu;
    const uint32_t mantissa = half & 0x3FFu;
    if (exponent == 0) {
        return std::bit_cast<float>(sign);
    }
    if (exponent == 0x1F) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mantissa << 13));
    }
    return std::bit_cast<float>(sign | ((exponent - 15 + 127) << 23) | (mantissa << 13));
}

// The bits of one element holding value, and the value of the bits of one element.
uint32_t to_element(SfpuOpFormat format, double value) {
    switch (format) {
        case SfpuOpFormat::Bfloat16: return fp32_to_bf16_bits_round_to_nearest_even(static_cast<float>(value));
        case SfpuOpFormat::Float16: return float_to_float16_bits(static_cast<float>(value));
        case SfpuOpFormat::Float32: return std::bit_cast<uint32_t>(static_cast<float>(value));
        case SfpuOpFormat::Int8: {
            const int v = static_cast<int>(value);
            return v < 0 ? (0x80u | static_cast<uint32_t>(-v)) : static_cast<uint32_t>(v);
        }
        case SfpuOpFormat::Int32: return static_cast<uint32_t>(static_cast<int64_t>(value));
        default: {
            // Sign-magnitude has no -2^31: the SFPU stores it as the largest negative magnitude.
            const int32_t v = static_cast<int32_t>(value);
            return v == std::numeric_limits<int32_t>::min() ? 0xFFFFFFFFu : tt::test_utils::int32_to_sign_mag_word(v);
        }
    }
}

double from_element(SfpuOpFormat format, uint32_t element) {
    switch (format) {
        case SfpuOpFormat::Bfloat16: return std::bit_cast<float>(element << 16);
        case SfpuOpFormat::Float16: return float16_bits_to_float(element);
        case SfpuOpFormat::Float32: return std::bit_cast<float>(element);
        case SfpuOpFormat::Int8: return tt::test_utils::sign_mag_byte_to_int8(static_cast<uint8_t>(element));
        case SfpuOpFormat::Int32: return static_cast<int32_t>(element);
        default: {
            const double magnitude = element & 0x7FFFFFFFu;
            return (element >> 31) != 0 ? -magnitude : magnitude;
        }
    }
}

// Elements sit in the words low bits first.
uint32_t element_at(const std::vector<uint32_t>& words, SfpuOpFormat format, size_t i) {
    const uint32_t bits = element_bits(format);
    if (bits == 32) {
        return words[i];
    }
    const size_t per_word = 32 / bits;
    return (words[i / per_word] >> (bits * (i % per_word))) & ((1u << bits) - 1);
}

std::vector<double> element_values(const std::vector<uint32_t>& words, SfpuOpFormat format) {
    std::vector<double> values(words.size() * (32 / element_bits(format)));
    for (size_t i = 0; i < values.size(); i++) {
        values[i] = from_element(format, element_at(words, format, i));
    }
    return values;
}

std::vector<uint32_t> pack_elements(const std::vector<double>& values, SfpuOpFormat format) {
    const uint32_t bits = element_bits(format);
    const size_t per_word = 32 / bits;
    std::vector<uint32_t> words(values.size() / per_word, 0);
    for (size_t i = 0; i < values.size(); i++) {
        words[i / per_word] |= to_element(format, values[i]) << (bits * (i % per_word));
    }
    return words;
}

// num_elements values of one input, as the format holds them.
std::vector<double> make_input_values(
    const SfpuOpInput& input, SfpuOpFormat format, size_t num_elements, bool inf_nan, int seed) {
    std::mt19937 rng(seed);
    std::vector<double> values(num_elements);
    for (size_t i = 0; i < num_elements; i++) {
        double value;
        if (input.step > 0.0) {
            const auto steps = static_cast<int64_t>(std::floor((input.hi - input.lo) / input.step));
            value = input.lo + input.step * static_cast<double>(std::uniform_int_distribution<int64_t>(0, steps)(rng));
        } else if (is_integer(format)) {
            value = static_cast<double>(std::uniform_int_distribution<int64_t>(
                static_cast<int64_t>(input.lo), static_cast<int64_t>(input.hi))(rng));
        } else {
            value = std::uniform_real_distribution<double>(input.lo, input.hi)(rng);
        }
        if (std::abs(value) < input.min_abs) {
            value = std::signbit(value) ? -input.min_abs : input.min_abs;
        }
        values[i] = value;
    }
    if (inf_nan && !is_integer(format)) {
        constexpr size_t elements_per_tile = 32 * 32;
        for (size_t i = 0; i + 2 < num_elements; i += elements_per_tile) {
            values[i] = std::numeric_limits<double>::infinity();
            values[i + 1] = -std::numeric_limits<double>::infinity();
            values[i + 2] = std::numeric_limits<double>::quiet_NaN();
        }
    }
    return element_values(pack_elements(values, format), format);
}

bool float_result_matches(const SfpuOpDfbCase& test_case, double out, double expected, double in1) {
    if (std::isnan(expected)) {
        return std::isnan(out);
    }
    if (std::isinf(expected) || !std::isfinite(out)) {
        return out == expected;
    }
    if (is_close(static_cast<float>(out), static_cast<float>(expected), test_case.rtol, test_case.atol)) {
        return true;
    }
    const double step = test_case.step_slack_is_in1 ? std::abs(in1) : test_case.step_slack;
    if (step > 0.0) {
        const double off_by = std::abs(std::abs(out - expected) - step);
        return off_by <= test_case.atol || off_by <= test_case.rtol * step;
    }
    return false;
}

double exp_of_in(double in, double /*in1*/) { return std::exp(static_cast<float>(in)); }
double exp_of_2in(double in, double /*in1*/) { return std::exp(2.0f * static_cast<float>(in)); }
double square_of_in(double in, double /*in1*/) { return in * in; }
double in_plus_in1(double in, double in1) { return in + in1; }
double two_in_plus_in1(double in, double in1) { return 2.0 * in + in1; }
double exp_of_in_plus_in1(double in, double in1) { return std::exp(static_cast<float>(in)) + in1; }
double exp_of_in_minus_in1(double in, double in1) { return std::exp(static_cast<float>(in)) - in1; }

// Float tolerance of a test with a fixed kernel. A Float32 result keeps all of its bits, so one truncated to bfloat16
// precision fails the Float32 bound. On the route with an input from Dest the Float32 bound is absolute: an input
// that comes through the FPU is held in SrcA/SrcB as TF32, 10 mantissa bits, so 2 * in is off by up to 2^-10.
struct SfpuOpTolerance {
    float rtol;
    float atol;
};
constexpr SfpuOpTolerance fixed_kernel_tolerance(SfpuOpRoute route, const SfpuOpData& data) {
    if (data.out != SfpuOpFormat::Float32) {
        return {0.05f, 0.05f};
    }
    return route == SfpuOpRoute::FpuDestAndL1ToSrcs ? SfpuOpTolerance{0.0f, 1e-3f} : SfpuOpTolerance{1e-5f, 1e-6f};
}

void run_sfpu_op_dfb_case(distributed::MeshDevice& mesh_device, const SfpuOpDfbCase& test_case) {
    constexpr uint32_t elements_per_tile = 32 * 32;
    const SfpuOpData& data = test_case.data;
    const uint32_t total_entries = test_case.total_entries;
    // One DM producer engine per compute engine; 1, 1 or 2 DM consumer engines for 1, 2 or 4. A node has 6 DM cores
    // for kernels, so a route with two producers runs on at most 2 engines.
    const uint32_t num_threads = test_case.num_threads;
    const uint32_t consumer_threads = num_threads == 4 ? 2 : 1;
    ASSERT_EQ(total_entries % num_threads, 0u);
    const bool has_in1 = test_case.route == SfpuOpRoute::DestTwoInputs ||
                         test_case.route == SfpuOpRoute::SrcsTwoInputs ||
                         test_case.route == SfpuOpRoute::FpuDestAndL1ToSrcs;
    const NodeCoord node{0, 0};

    // One page per tile. Tiles of 16-bit elements are moved as bfloat16, the others as raw 32-bit words.
    const auto entry_size = [](SfpuOpFormat format) { return element_bits(format) / 8 * elements_per_tile; };
    const auto tensor_spec = [&](SfpuOpFormat format) {
        return make_flat_dram_tensor_spec(
            entry_size(format), total_entries, element_bits(format) == 16 ? DataType::BFLOAT16 : DataType::UINT32);
    };
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec(data.in));
    auto in1_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec(data.in1));
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, tensor_spec(data.out));

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_IN1{"dfb_in1"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName PRODUCER1{"producer1"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName IN1_TENSOR{"in1_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    auto make_spec = [&](const DFBSpecName& name, SfpuOpFormat format) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size(format),
            .num_entries = test_case.ring_entries,
            .data_format_metadata = data_format(format),
        };
    };
    constexpr auto CONSUME = DFBEndpointType::CONSUMER;
    constexpr auto PRODUCE = DFBEndpointType::PRODUCER;

    auto producer = make_dm_dfb_producer(
        PRODUCER,
        DFB_IN,
        IN_TENSOR,
        total_entries / num_threads,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(num_threads));
    auto producer1 = make_dm_dfb_producer(
        PRODUCER1,
        DFB_IN1,
        IN1_TENSOR,
        total_entries / num_threads,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(num_threads));
    auto consumer = make_dm_dfb_consumer(
        CONSUMER,
        DFB_OUT,
        OUT_TENSOR,
        total_entries / consumer_threads,
        /*blocked_consumer=*/false,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(consumer_threads));
    disable_implicit_sync_for(producer, DFB_IN);
    disable_implicit_sync_for(producer1, DFB_IN1);
    disable_implicit_sync_for(consumer, DFB_OUT);

    auto compute = make_compute_kernel(COMPUTE, test_case.kernel, static_cast<uint8_t>(num_threads));
    for (const auto& [name, value] : test_case.defines) {
        compute.compiler_options.defines.insert({name, value});
    }
    auto& compute_config = std::get<ComputeHardwareConfig>(compute.hw_config);
    // Int32 and Float32 need the 32-bit Dest.
    compute_config.enable_32_bit_dest = data.dest_32bit;
    // Bind one DFB end to the compute kernel; on_trisc3 hands that end to the SFPU pipeline.
    auto bind = [&](const DFBSpecName& dfb, const char* accessor, DFBEndpointType endpoint, bool on_trisc3) {
        compute.dfb_bindings.push_back(KernelSpec::DFBBinding{
            .dfb_spec_name = dfb,
            .accessor_name = accessor,
            .endpoint_type = endpoint,
            .access_pattern = DFBAccessPattern::STRIDED,
        });
        if (on_trisc3) {
            use_sfpu_pipeline_for(compute, dfb, endpoint);
        }
    };
    // An input the unpacker reads. It goes straight to Dest on the DestUnpackToDest route, and when it is 32-bit and
    // Dest is 32-bit, which keeps all its bits. A 32-bit input an FPU op takes is stated to go to SrcA/SrcB; the rest
    // have the default mode.
    auto bind_unpacked = [&](const DFBSpecName& dfb, const char* accessor, SfpuOpFormat format) {
        bind(dfb, accessor, CONSUME, /*on_trisc3=*/false);
        const bool is_32bit = element_bits(format) == 32;
        if (test_case.route == SfpuOpRoute::DestUnpackToDest || (data.dest_32bit && is_32bit && !data.in_to_fpu)) {
            compute_config.unpack_modes.insert({dfb, UnpackMode::UnpackToDest});
        } else if (is_32bit && data.in_to_fpu) {
            compute_config.unpack_modes.insert({dfb, UnpackMode::UnpackToSrc});
        }
    };
    std::vector<DataflowBufferSpec> dataflow_buffers = {make_spec(DFB_IN, data.in), make_spec(DFB_OUT, data.out)};
    switch (test_case.route) {
        case SfpuOpRoute::Dest:
        case SfpuOpRoute::DestUnpackToDest:
        case SfpuOpRoute::DestTwoInputs:
            bind_unpacked(DFB_IN, "in", data.in);
            bind(DFB_OUT, "out", PRODUCE, /*on_trisc3=*/false);
            break;
        case SfpuOpRoute::Srcs:
        case SfpuOpRoute::SrcsTwoInputs:
            bind(DFB_IN, "in", CONSUME, /*on_trisc3=*/true);
            bind(DFB_OUT, "out", PRODUCE, /*on_trisc3=*/true);
            break;
        case SfpuOpRoute::FpuDestAndL1ToSrcs:
            bind_unpacked(DFB_IN, "in", data.in);
            bind(DFB_OUT, "out", PRODUCE, /*on_trisc3=*/true);
            break;
    }
    if (has_in1) {
        if (test_case.route == SfpuOpRoute::DestTwoInputs) {
            bind_unpacked(DFB_IN1, "in1", data.in1);
        } else {
            bind(DFB_IN1, "in1", CONSUME, /*on_trisc3=*/true);
        }
        dataflow_buffers.push_back(make_spec(DFB_IN1, data.in1));
    }
    // Every kernel here reads a subset of these. The counts are per engine.
    compute.compile_time_args = {
        {"num_entries", total_entries / num_threads},
        {"per_core_block_cnt", total_entries / num_threads},
        {"per_core_block_size", 1u},
    };

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "sfpu_op_dfb",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = dataflow_buffers,
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
    };
    if (has_in1) {
        wu.kernels.push_back(PRODUCER1);
        spec.kernels.push_back(producer1);
        spec.tensor_parameters.push_back({.unique_id = IN1_TENSOR, .spec = in1_tensor.tensor_spec()});
    }
    spec.work_units = {wu};
    Program program(mesh_device, spec);

    const auto dm_run_args = [&](const KernelSpecName& kernel) {
        return ProgramRunArgs::KernelRunArgs{
            .kernel = kernel,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", total_entries}})};
    };
    ProgramRunArgs params;
    params.kernel_run_args = {
        dm_run_args(PRODUCER), dm_run_args(CONSUMER), ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE}};
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    if (has_in1) {
        params.kernel_run_args.push_back(dm_run_args(PRODUCER1));
        params.tensor_args.emplace(IN1_TENSOR, std::cref(in1_tensor));
    }
    program.set_program_run_args(params);

    // Without a stated range: bfloat16 inputs in [0, 1), so every expected value stays well inside bfloat16 range.
    // Int8 inputs in [-127, 127], both signs, so the sign-magnitude encoding is exercised. Float32 inputs in [-1, 1):
    // both signs and a full 24-bit mantissa, so a recycled input or output slot shows up as a different float. Int32
    // inputs in [-2^20, 2^20], both signs; a float holds these and their sums exactly.
    const size_t num_elements = static_cast<size_t>(elements_per_tile) * total_entries;
    const auto default_range = [](SfpuOpFormat format) {
        switch (format) {
            case SfpuOpFormat::Float32: return SfpuOpInput{-1.0, 1.0};
            case SfpuOpFormat::Int32: return SfpuOpInput{-1048576.0, 1048576.0};
            case SfpuOpFormat::Int8:
            case SfpuOpFormat::Int32SignMag: return SfpuOpInput{-127.0, 127.0};
            default: return SfpuOpInput{};
        }
    };
    const auto make_input = [&](const std::optional<SfpuOpInput>& input, SfpuOpFormat format, int seed) {
        const uint32_t input_bytes = entry_size(format) * total_entries;
        if (!input && format == SfpuOpFormat::Bfloat16 && !test_case.inf_nan) {
            return create_random_vector_of_bfloat16(input_bytes, 1.0f, seed);
        }
        if (!input && format == SfpuOpFormat::Int8) {
            return tt::test_utils::create_random_vector_of_int8(input_bytes, seed);
        }
        const SfpuOpInput range = input.value_or(default_range(format));
        return pack_elements(make_input_values(range, format, num_elements, test_case.inf_nan, seed), format);
    };
    const auto input = make_input(test_case.in, data.in, 0x5F9E);
    const auto in_values = element_values(input, data.in);
    auto input1 = make_input(test_case.in1, data.in1, 0x1D2B);
    if (test_case.in1_of_in != nullptr) {
        std::vector<double> derived(num_elements);
        std::transform(in_values.begin(), in_values.end(), derived.begin(), test_case.in1_of_in);
        input1 = pack_elements(derived, data.in1);
    }
    const auto in1_values = element_values(input1, data.in1);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);
    if (has_in1) {
        slow_dispatch::WriteToBuffer(in1_tensor.mesh_buffer(), input1);
        m2_writeshard_barrier_uint32(mesh_device, in1_tensor, input1);
    }

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);
    ASSERT_EQ(output.size() * (32 / element_bits(data.out)), num_elements);

    // An integer result is compared as the element the packer writes (Int32 from a sign-magnitude Dest is a
    // sign-magnitude word), a float result with the tolerance of the case.
    size_t mismatches = 0;
    for (size_t i = 0; i < num_elements; i++) {
        const double in_value = in_values[i];
        const double in1_value = has_in1 ? in1_values[i] : 0.0;
        const double expected = test_case.expected(in_value, in1_value);
        const uint32_t out_element = element_at(output, data.out, i);
        const double out_value = from_element(data.out, out_element);
        // Sign-magnitude has two zeros, +0 and -0 (the sign bit alone): both match an expected zero.
        const bool matches = is_integer(data.out) ? out_element == to_element(data.out, expected) ||
                                                        (out_value == 0.0 && expected == 0.0)
                                                  : float_result_matches(test_case, out_value, expected, in1_value);
        if (!matches && mismatches++ < 8) {
            ADD_FAILURE() << "tile " << i / elements_per_tile << " element " << i % elements_per_tile << ": in "
                          << in_value << " in1 " << in1_value << " out " << out_value << " expected " << expected
                          << std::hex << " (out 0x" << out_element << " expected 0x" << to_element(data.out, expected)
                          << ")";
        }
    }
    EXPECT_EQ(mismatches, 0u) << test_case.kernel;
}

}  // namespace

#define SFPU_OP_DFB_TEST_THREADS(name, kernel_file, op_route, op_data, expected_fn, ring, total, threads) \
    TEST_F(UnitMeshFixture, name) {                                                                       \
        if (this->device().arch() != ARCH::QUASAR) {                                                      \
            GTEST_SKIP() << "SfpuOp is Quasar-only";                                                      \
        }                                                                                                 \
        run_sfpu_op_dfb_case(                                                                             \
            this->device(),                                                                               \
            SfpuOpDfbCase{                                                                                \
                .kernel = "tests/tt_metal/tt_metal/test_kernels/compute/" kernel_file,                    \
                .route = SfpuOpRoute::op_route,                                                           \
                .data = SfpuOpData::op_data,                                                              \
                .expected = (expected_fn),                                                                \
                .ring_entries = (ring),                                                                   \
                .total_entries = (total),                                                                 \
                .num_threads = (threads),                                                                 \
                .rtol = fixed_kernel_tolerance(SfpuOpRoute::op_route, SfpuOpData::op_data).rtol,          \
                .atol = fixed_kernel_tolerance(SfpuOpRoute::op_route, SfpuOpData::op_data).atol});        \
    }
#define SFPU_OP_DFB_TEST_DATA(name, kernel_file, op_route, op_data, expected_fn, ring, total) \
    SFPU_OP_DFB_TEST_THREADS(name, kernel_file, op_route, op_data, expected_fn, ring, total, 1)
#define SFPU_OP_DFB_TEST(name, kernel_file, op_route, expected_fn, ring, total) \
    SFPU_OP_DFB_TEST_DATA(name, kernel_file, op_route, Bfloat16, expected_fn, ring, total)

// SFPU op alone on Dest: copy a tile to Dest, exp in place, pack. PACK lends Dest to trisc3 for the exp.
SFPU_OP_DFB_TEST(SfpuOpDestExp, "sfpu_exp_dest_quasar.cpp", Dest, exp_of_in, 8, 8)
// The same with the tile unpacked straight into Dest.
SFPU_OP_DFB_TEST(SfpuOpDestExpUnpackToDest, "sfpu_exp_dest_quasar.cpp", DestUnpackToDest, exp_of_in, 8, 8)
// The same with square, and MATH as the lender.
SFPU_OP_DFB_TEST(SfpuOpDestSquare, "sfpu_square_dest_quasar.cpp", Dest, square_of_in, 8, 8)
// Two-input SFPU op on Dest: copy in and in1 to two Dest tiles, add them into a third, pack.
SFPU_OP_DFB_TEST(SfpuOpDestAdd, "sfpu_add_dest_quasar.cpp", DestTwoInputs, in_plus_in1, 8, 8)
// The same on integers: two Int8 tiles copied through the FPU into a 32-bit Dest (sign-magnitude Int32), added with
// Dest<sfpi::DataLayout::SM32>, packed as Int32.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpDestAddInt32, "sfpu_add_int32_dest_quasar.cpp", DestTwoInputs, Int8ToInt32, in_plus_in1, 8, 8)
// And on two's-complement Int32 tiles unpacked straight into Dest, added with Dest<sfpi::DataLayout::I32>.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpDestAddInt32UnpackToDest, "sfpu_add_int32_unpack_to_dest_quasar.cpp", DestTwoInputs, Int32, in_plus_in1, 8, 8)
// FPU op, then SFPU op on Dest: the FPU adds the tile to itself, exp in place, pack.
SFPU_OP_DFB_TEST(SfpuOpDestExpAfterFpuAdd, "fpu_add_sfpu_exp_dest_quasar.cpp", Dest, exp_of_2in, 8, 8)
// SFPU op on SrcS: trisc3 pops dfb_in and pushes dfb_out around unpacker 2 -> exp -> packer 1.
SFPU_OP_DFB_TEST(SfpuOpSrcsExp, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, exp_of_in, 8, 8)
// The same with rings smaller than the run: a credit posted before unpacker 2 or packer 1 is done shows up as
// wrong data.
SFPU_OP_DFB_TEST(SfpuOpSrcsExpRingPressure, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, exp_of_in, 2, 16)
// The same on float32 tiles, a 32-bit SrcS.
SFPU_OP_DFB_TEST_DATA(SfpuOpSrcsExpFloat32, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, Float32, exp_of_in, 8, 8)
// The same with square.
SFPU_OP_DFB_TEST(SfpuOpSrcsSquare, "sfpu_square_srcs_dfb_quasar.cpp", Srcs, square_of_in, 8, 8)
// Two inputs from L1 on SrcS: trisc3 unpacks dfb_in and dfb_in1 and adds them.
SFPU_OP_DFB_TEST(SfpuOpSrcsAdd, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, in_plus_in1, 8, 8)
// The same on float32 tiles.
SFPU_OP_DFB_TEST_DATA(SfpuOpSrcsAddFloat32, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Float32, in_plus_in1, 8, 8)
// The same on Int32 tiles: the SrcS add takes the L1 words in two's complement, as a DFB holds them.
SFPU_OP_DFB_TEST_DATA(SfpuOpSrcsAddInt32, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Int32, in_plus_in1, 8, 8)
// The same two-input add on Float32 tiles (the 32-bit SrcS layout) with rings of two entries and 16 tiles, so both
// input slots and the output slot are recycled many times: a slot freed or posted early shows up as a wrong sum.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpSrcsAddFloat32RingPressure, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Float32, in_plus_in1, 2, 16)
// Two-input SrcS op: input 0 is the FPU result, read straight from Dest; input 1 is a tile trisc3 unpacks from L1.
SFPU_OP_DFB_TEST(
    SfpuOpSrcsAddDestAndL1Inputs, "fpu_add_sfpu_add_srcs_quasar.cpp", FpuDestAndL1ToSrcs, two_in_plus_in1, 8, 8)
// The same on float32 tiles, a 32-bit Dest and a 32-bit SrcS. The FPU takes in from SrcA/SrcB.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpSrcsAddDestAndL1InputsFloat32,
    "fpu_add_sfpu_add_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    Float32ToFpu,
    two_in_plus_in1,
    8,
    8)
// SFPU op on Dest tile 1, then the two-input SrcS op with that tile as input 0, in one Dest loan.
SFPU_OP_DFB_TEST(
    SfpuOpDestExpThenSrcsAdd, "sfpu_exp_dest_sfpu_add_srcs_quasar.cpp", FpuDestAndL1ToSrcs, exp_of_in_plus_in1, 8, 8)
// SFPU op on Dest, then a two-input SrcS op on its result: exp in place on the Dest tile, which is then input 0 of a
// sub whose input 1 trisc3 unpacks from L1. Sub is not commutative, so swapped inputs show up as wrong data.
SFPU_OP_DFB_TEST(
    SfpuOpDestExpThenSrcsSubDestAndL1Inputs,
    "sfpu_exp_dest_sfpu_sub_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    exp_of_in_minus_in1,
    8,
    8)
// The same on Float32 tiles: in is unpacked straight to a 32-bit Dest, in1 and out are Float32 in SrcS.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpDestExpThenSrcsSubDestAndL1InputsFloat32,
    "sfpu_exp_dest_sfpu_sub_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    Float32,
    exp_of_in_minus_in1,
    8,
    8)
// The same with rings smaller than the run: the Dest op and the SrcS op take turns on every tile.
SFPU_OP_DFB_TEST(
    SfpuOpDestExpThenSrcsSubDestAndL1InputsRingPressure,
    "sfpu_exp_dest_sfpu_sub_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    exp_of_in_minus_in1,
    2,
    8)
// Two and four engines, each with its share of the tiles. The route with two inputs runs on two engines only.
SFPU_OP_DFB_TEST_THREADS(
    SfpuOpDestSquare2Engines, "sfpu_square_dest_quasar.cpp", Dest, Bfloat16, square_of_in, 4, 16, 2)
SFPU_OP_DFB_TEST_THREADS(
    SfpuOpDestSquare4Engines, "sfpu_square_dest_quasar.cpp", Dest, Bfloat16, square_of_in, 8, 16, 4)
SFPU_OP_DFB_TEST_THREADS(SfpuOpSrcsExp2Engines, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, Bfloat16, exp_of_in, 4, 16, 2)
SFPU_OP_DFB_TEST_THREADS(SfpuOpSrcsExp4Engines, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, Bfloat16, exp_of_in, 8, 16, 4)
SFPU_OP_DFB_TEST_THREADS(
    SfpuOpSrcsAddDestAndL1Inputs2Engines,
    "fpu_add_sfpu_add_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    Bfloat16,
    two_in_plus_in1,
    4,
    16,
    2)

#undef SFPU_OP_DFB_TEST
#undef SFPU_OP_DFB_TEST_DATA
#undef SFPU_OP_DFB_TEST_THREADS

// ---------------------------------------------------------------------------------------------------------------
// Every op tag of ckernel_sfpu_ops.h through SfpuOp: one parametrized test over a table of op tags, expanded to the
// routes and tile layouts each tag takes. The compute kernels take the op tag and its values as text defines.
// ---------------------------------------------------------------------------------------------------------------

namespace {

// The layout of the tiles the op runs on (sfpi::DataLayout).
enum class SfpuOpLayout { F16b, F16a, F32, SM32, I32 };

const char* layout_name(SfpuOpLayout layout) {
    switch (layout) {
        case SfpuOpLayout::F16b: return "F16b";
        case SfpuOpLayout::F16a: return "F16a";
        case SfpuOpLayout::F32: return "F32";
        case SfpuOpLayout::SM32: return "SM32";
        default: return "I32";
    }
}

bool is_integer(SfpuOpLayout layout) { return layout == SfpuOpLayout::SM32 || layout == SfpuOpLayout::I32; }

// Where the op runs and where its inputs come from.
enum class SfpuOpPlace {
    Dest,      // every input is a Dest tile
    Srcs,      // SrcS, every input from L1
    DestSrcs,  // SrcS, input 0 a Dest tile and input 1 from L1
};

using SfpuOpGolden = double (*)(double in, double in1);

// One op tag with what a test of it needs. The setters return the spec, so a table row is one expression.
struct SfpuOpTagSpec {
    std::string op;  // the tag, as the kernel names it
    int inputs;      // 0 is a fill
    SfpuOpGolden expected;
    std::string tile_values;  // the run-time values tile() takes, as the kernel passes them
    std::string init_values;  // the values init() takes
    std::optional<SfpuOpInput> in_range = std::nullopt;
    std::optional<SfpuOpInput> in1_range = std::nullopt;
    double grid_step = 0.0;
    double (*in1_of_in)(double) = nullptr;
    bool with_inf_nan = false;
    // 0.05 on Float32 tiles too, as in the tt-llk tests: it does not judge an op's fp32 accuracy. The Float32 load and
    // store are checked exactly by op::Identity and op::CopyDestValue (stage d1).
    float rtol = 0.05f;
    float atol = 0.05f;
    double step_slack = 0.0;
    bool step_slack_is_in1 = false;
    std::optional<SfpuOpData> data = std::nullopt;          // the tile formats, where the layout does not give them
    std::optional<SfpuOpFormat> out_format = std::nullopt;  // the result format, where it is not the input one
    std::string out_tile;       // the Dest tile of the result of a two-input op, where it must be stated
    bool is_variant = false;    // another template argument of a tag that has a row already: Dest only, once
    bool is_dest_only = false;  // the tag has no SrcS op type
    bool is_sm32_only = false;  // an integer tag with no I32 math
    bool is_wide = false;       // sign-magnitude Dest tiles from Int32 tiles: magnitudes an Int8 tile cannot hold

    SfpuOpTagSpec values(std::string text) && {
        tile_values = std::move(text);
        return std::move(*this);
    }
    SfpuOpTagSpec init(std::string text) && {
        init_values = std::move(text);
        return std::move(*this);
    }
    SfpuOpTagSpec in(double lo, double hi, double min_abs = 0.0) && {
        in_range = SfpuOpInput{lo, hi, min_abs};
        return std::move(*this);
    }
    SfpuOpTagSpec in1(double lo, double hi, double min_abs = 0.0) && {
        in1_range = SfpuOpInput{lo, hi, min_abs};
        return std::move(*this);
    }
    // Inputs on a grid, so equal inputs and zeros do occur.
    SfpuOpTagSpec grid(double step) && {
        grid_step = step;
        return std::move(*this);
    }
    SfpuOpTagSpec in1_of(double (*function)(double)) && {
        in1_of_in = function;
        return std::move(*this);
    }
    SfpuOpTagSpec inf_nan() && {
        with_inf_nan = true;
        return std::move(*this);
    }
    // A predicate, a fill or a copy: the float result is exact.
    SfpuOpTagSpec exact() && {
        rtol = 0.0f;
        atol = 0.0f;
        return std::move(*this);
    }
    // An approximation mode of the op (hardware LUT alone, skipped Newton steps).
    SfpuOpTagSpec approximate() && {
        rtol = 0.1f;
        atol = 0.1f;
        return std::move(*this);
    }
    // The accuracy budget of an op whose approximation is coarser than that.
    SfpuOpTagSpec budget(float relative, float absolute) && {
        rtol = relative;
        atol = absolute;
        return std::move(*this);
    }
    SfpuOpTagSpec slack(double step) && {
        step_slack = step;
        return std::move(*this);
    }
    SfpuOpTagSpec slack_in1() && {
        step_slack_is_in1 = true;
        return std::move(*this);
    }
    SfpuOpTagSpec formats(SfpuOpFormat in, SfpuOpFormat in1, SfpuOpFormat out, bool dest_32bit) && {
        data = SfpuOpData{in, in1, out, dest_32bit};
        return std::move(*this);
    }
    SfpuOpTagSpec out(SfpuOpFormat format) && {
        out_format = format;
        return std::move(*this);
    }
    SfpuOpTagSpec result_tile(std::string tile) && {
        out_tile = std::move(tile);
        return std::move(*this);
    }
    SfpuOpTagSpec variant() && {
        is_variant = true;
        return std::move(*this);
    }
    SfpuOpTagSpec dest_only() && {
        is_dest_only = true;
        return std::move(*this);
    }
    SfpuOpTagSpec sm32_only() && {
        is_sm32_only = true;
        return std::move(*this);
    }
    SfpuOpTagSpec wide() && {
        is_wide = true;
        return std::move(*this);
    }
};

struct SfpuOpTagCase {
    std::string name;  // stage, op tag, place and layout
    SfpuOpDfbCase run;
};

// --gtest_list_tests prints this for every case: what a kernel build of the case needs.
void PrintTo(const SfpuOpTagCase& tag_case, std::ostream* os) {
    const SfpuOpDfbCase& run = tag_case.run;
    const bool has_in1 = run.route == SfpuOpRoute::DestTwoInputs || run.route == SfpuOpRoute::SrcsTwoInputs ||
                         run.route == SfpuOpRoute::FpuDestAndL1ToSrcs;
    const bool on_dest = run.route == SfpuOpRoute::Dest || run.route == SfpuOpRoute::DestTwoInputs;
    const auto to_dest = [&](SfpuOpFormat format) { return run.data.dest_32bit && element_bits(format) == 32; };
    *os << run.kernel.substr(run.kernel.rfind('/') + 1) << " | in=" << format_name(run.data.in)
        << " | in1=" << (has_in1 ? format_name(run.data.in1) : "-") << " | out=" << format_name(run.data.out)
        << " | dest32=" << run.data.dest_32bit
        << " | utd=" << ((on_dest || run.route == SfpuOpRoute::FpuDestAndL1ToSrcs) && to_dest(run.data.in))
        << " | utd1=" << (run.route == SfpuOpRoute::DestTwoInputs && to_dest(run.data.in1));
    for (const auto& [name, value] : run.defines) {
        *os << " | " << name << "=" << value;
    }
}

// "op::Rdiv<false, RoundingMode::Trunc>" -> "Rdiv_false_Trunc".
std::string op_name(const std::string& op) {
    std::string name;
    std::string word;
    const auto flush = [&] {
        if (!word.empty()) {
            name += (name.empty() ? "" : "_") + word;
        }
        word.clear();
    };
    for (size_t i = 0; i < op.size(); i++) {
        if (std::isalnum(static_cast<unsigned char>(op[i])) != 0) {
            word += op[i];
        } else {
            if (op.compare(i, 2, "::") == 0) {
                word.clear();  // a scope: op, sfpu, SfpuType, sfpi::DataLayout
            }
            flush();
        }
    }
    flush();
    return name;
}

SfpuOpTagCase make_tag_case(
    const std::string& stage, const SfpuOpTagSpec& spec, SfpuOpPlace place, SfpuOpLayout layout) {
    const std::string kernels = "tests/tt_metal/tt_metal/test_kernels/compute/";
    const bool two_inputs = spec.inputs == 2;
    SfpuOpDfbCase run{
        .kernel = "", .route = SfpuOpRoute::Dest, .data = SfpuOpData::Bfloat16, .expected = spec.expected};
    const char* place_name = "Dest";
    switch (place) {
        case SfpuOpPlace::Dest:
            run.kernel = kernels + (two_inputs ? "sfpu_op_dest_two_inputs_quasar.cpp" : "sfpu_op_dest_quasar.cpp");
            run.route = two_inputs ? SfpuOpRoute::DestTwoInputs : SfpuOpRoute::Dest;
            break;
        case SfpuOpPlace::Srcs:
            run.kernel = kernels + "sfpu_op_srcs_quasar.cpp";
            run.route = two_inputs ? SfpuOpRoute::SrcsTwoInputs : SfpuOpRoute::Srcs;
            place_name = "Srcs";
            break;
        case SfpuOpPlace::DestSrcs:
            run.kernel = kernels + "sfpu_op_dest_and_l1_srcs_quasar.cpp";
            run.route = SfpuOpRoute::FpuDestAndL1ToSrcs;
            place_name = "DestSrcs";
            break;
    }
    const bool on_srcs = place == SfpuOpPlace::Srcs;

    // The L1 formats that give the layout. Sign-magnitude Int32 in Dest is what the FPU copy of an Int8 tile leaves;
    // two's-complement Int32 tiles reach Dest (unpacked straight to it) and SrcS as L1 holds them.
    switch (layout) {
        case SfpuOpLayout::F16b: run.data = SfpuOpData::Bfloat16; break;
        case SfpuOpLayout::F16a:
            run.data = {SfpuOpFormat::Float16, SfpuOpFormat::Float16, SfpuOpFormat::Float16, false};
            break;
        case SfpuOpLayout::F32:
            run.data = {SfpuOpFormat::Float32, SfpuOpFormat::Float32, SfpuOpFormat::Float32, !on_srcs};
            break;
        case SfpuOpLayout::SM32:
            run.data =
                spec.is_wide
                    ? SfpuOpData{SfpuOpFormat::Int32SignMag, SfpuOpFormat::Int32SignMag, SfpuOpFormat::Int32SignMag, true}
                    : SfpuOpData::Int8ToInt32;
            break;
        case SfpuOpLayout::I32:
            run.data = {SfpuOpFormat::Int32, SfpuOpFormat::Int32, SfpuOpFormat::Int32, !on_srcs};
            break;
    }
    if (spec.data) {
        run.data = *spec.data;
        run.data.dest_32bit = run.data.dest_32bit && !on_srcs;
    }
    if (spec.out_format) {
        run.data.out = *spec.out_format;
    }

    run.defines.emplace_back("SFPU_TEST_OP", spec.op);
    if (place == SfpuOpPlace::Dest && is_integer(layout)) {
        run.defines.emplace_back("SFPU_TEST_DEST_LAYOUT", std::string("sfpi::DataLayout::") + layout_name(layout));
    }
    if (place == SfpuOpPlace::Dest && two_inputs && !spec.out_tile.empty()) {
        run.defines.emplace_back("SFPU_TEST_OUT_TILE", spec.out_tile);
    }
    if (on_srcs && two_inputs) {
        run.defines.emplace_back("SFPU_TEST_TWO_INPUTS", "1");
    }
    if (!spec.init_values.empty()) {
        run.defines.emplace_back("SFPU_TEST_INIT_VALUES", spec.init_values);
    }
    if (!spec.tile_values.empty()) {
        run.defines.emplace_back("SFPU_TEST_TILE_VALUES", spec.tile_values);
    }

    // Floats in [-4, 4] and integers in [-127, 127] unless the op needs another range.
    const SfpuOpInput default_range = is_integer(layout) ? SfpuOpInput{-127.0, 127.0} : SfpuOpInput{-4.0, 4.0};
    const auto range_of = [&](const std::optional<SfpuOpInput>& stated) {
        SfpuOpInput range = stated.value_or(default_range);
        range.step = spec.grid_step;
        return range;
    };
    run.in = range_of(spec.in_range);
    run.in1 = range_of(spec.in1_range);
    run.in1_of_in = spec.in1_of_in;
    run.inf_nan = spec.with_inf_nan;
    run.rtol = spec.rtol;
    run.atol = spec.atol;
    run.step_slack = spec.step_slack;
    run.step_slack_is_in1 = spec.step_slack_is_in1;
    // Two tiles through rings of two entries: the device time of a case is what the run of all of them costs.
    run.ring_entries = 2;
    run.total_entries = 2;
    return {stage + "_" + op_name(spec.op) + "_" + place_name + "_" + layout_name(layout), run};
}

// Host maths the goldens need and <cmath> does not have.

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double softcap(double x, double beta) { return beta * std::tanh(x / beta); }

double erfinv(double y) {
    // Winitzki's approximation, then Newton steps on erf.
    const double a = 0.147;
    const double ln = std::log(1.0 - y * y);
    const double term = 2.0 / (std::numbers::pi * a) + ln / 2.0;
    double x = std::copysign(std::sqrt(std::sqrt(term * term - ln / a) - term), y);
    for (int i = 0; i < 4; i++) {
        x -= (std::erf(x) - y) / (2.0 / std::sqrt(std::numbers::pi) * std::exp(-x * x));
    }
    return x;
}

// digamma and trigamma for x > 0: the recurrence up to x >= 6, then the asymptotic series.
double digamma(double x) {
    double result = 0.0;
    for (; x < 6.0; x += 1.0) {
        result -= 1.0 / x;
    }
    const double r = 1.0 / (x * x);
    return result + std::log(x) - 0.5 / x - r * (1.0 / 12.0 - r * (1.0 / 120.0 - r / 252.0));
}

double trigamma(double x) {
    double result = 0.0;
    for (; x < 6.0; x += 1.0) {
        result += 1.0 / (x * x);
    }
    const double r = 1.0 / (x * x);
    return result + 1.0 / x + r / 2.0 + (1.0 / x) * r * (1.0 / 6.0 - r * (1.0 / 30.0 - r / 42.0));
}

// Modified Bessel function of the first kind, order 0 or 1, by its power series.
double bessel_i(int order, double x) {
    double term = order == 0 ? 1.0 : x / 2.0;
    double sum = term;
    for (int k = 1; k < 40; k++) {
        term *= (x / 2.0) * (x / 2.0) / (static_cast<double>(k) * (k + order));
        sum += term;
    }
    return sum;
}

// Rounded to the 10-bit mantissa of Float16, nearest even, exponent untouched.
double round_to_fp16a_mantissa(double x) {
    uint32_t bits = std::bit_cast<uint32_t>(static_cast<float>(x));
    const uint32_t dropped = bits & 0x1FFFu;
    bits &= ~0x1FFFu;
    if (dropped > 0x1000u || (dropped == 0x1000u && ((bits >> 13) & 1u) != 0)) {
        bits += 0x2000u;
    }
    return std::bit_cast<float>(bits);
}

int64_t floor_div(int64_t a, int64_t b) {
    const int64_t quotient = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? quotient - 1 : quotient;
}

// The quotient rounded toward zero, as an integer division.
int64_t trunc_div(int64_t a, int64_t b) { return a / b; }

// The low 32 bits as a two's-complement value.
double wrap32(int64_t value) { return static_cast<int32_t>(static_cast<uint32_t>(value)); }

bool shift_in_range(int64_t amount) { return amount >= 0 && amount < 32; }

// round(value) to nearest even, saturated to int8: the quant family.
double saturate_int8(double value) { return std::clamp(value, -128.0, 127.0); }

// A golden over x = in and y = in1; an integer golden over a and b.
#define GOLDEN(expr) []([[maybe_unused]] double x, [[maybe_unused]] double y) -> double { return (expr); }
#define INT_GOLDEN(expr)                                         \
    [](double x, [[maybe_unused]] double y) -> double {          \
        [[maybe_unused]] const auto a = static_cast<int64_t>(x); \
        [[maybe_unused]] const auto b = static_cast<int64_t>(y); \
        return static_cast<double>(expr);                        \
    }

// The run-time values below are those of the tt-llk tests (sfpu_operations_quasar.h) unless a comment says why not.
// Floats are passed as fp32 bit patterns.

// Tags on float tiles. Each runs on F16b, F16a and F32.
std::vector<SfpuOpTagSpec> float_tag_specs() {
    using Spec = SfpuOpTagSpec;
    return {
        Spec{"op::Exp<false>", 1, GOLDEN(std::exp(x))},
        Spec{"op::Exp<true>", 1, GOLDEN(std::exp(x))}.approximate().variant(),
        Spec{"op::Square", 1, GOLDEN(x * x)},
        Spec{"op::Add<>", 2, GOLDEN(x + y)},
        Spec{"op::Add<DstRoundingMode::NearestEven>", 2, GOLDEN(x + y)}.variant(),
        Spec{"op::Sub", 2, GOLDEN(x - y)},
        Spec{"op::Rsub", 2, GOLDEN(y - x)},
        Spec{"op::Mul", 2, GOLDEN(x * y)},
        Spec{"op::Div", 2, GOLDEN(x / y)}.in1(-4, 4, 0.25),
        // scalar 2.0; DIV takes 1 / scalar and multiplies.
        Spec{"op::BinopWithScalar<sfpu::ADD>", 1, GOLDEN(x + 2.0)}.values("0x40000000u"),
        Spec{"op::BinopWithScalar<sfpu::SUB>", 1, GOLDEN(x - 2.0)}.values("0x40000000u").variant(),
        Spec{"op::BinopWithScalar<sfpu::MUL>", 1, GOLDEN(x * 2.0)}.values("0x40000000u").variant(),
        Spec{"op::BinopWithScalar<sfpu::DIV>", 1, GOLDEN(x * 0.5)}.values("0x3f000000u").variant(),
        Spec{"op::BinopWithScalar<sfpu::RSUB>", 1, GOLDEN(2.0 - x)}.values("0x40000000u").variant(),
        Spec{"op::Add1", 1, GOLDEN(x + 1.0)},
        Spec{"op::Negative", 1, GOLDEN(-x)},
        Spec{"op::Abs", 1, GOLDEN(std::abs(x))},
        Spec{"op::Recip<false>", 1, GOLDEN(1.0 / x)}.in(-4, 4, 0.25),
        Spec{"op::Recip<true>", 1, GOLDEN(1.0 / x)}.in(-4, 4, 0.25).approximate().variant(),
        // numerator 2.71828175, not the 2.0 of tt-llk: with it value / x is an integer for no bfloat16 x here, so
        // the Trunc and Floor variants have no input on a rounding edge.
        Spec{"op::Rdiv<false, RoundingMode::None>", 1, GOLDEN(2.71828175 / x)}.values("0x402df854u").in(-4, 4, 0.25),
        Spec{"op::Rdiv<true, RoundingMode::None>", 1, GOLDEN(2.71828175 / x)}
            .values("0x402df854u")
            .in(-4, 4, 0.25)
            .approximate()
            .variant(),
        Spec{"op::Rdiv<false, RoundingMode::Trunc>", 1, GOLDEN(std::trunc(2.71828175 / x))}
            .values("0x402df854u")
            .in(-4, 4, 0.25)
            .slack(1.0)
            .variant(),
        Spec{"op::Rdiv<false, RoundingMode::Floor>", 1, GOLDEN(std::floor(2.71828175 / x))}
            .values("0x402df854u")
            .in(-4, 4, 0.25)
            .slack(1.0)
            .variant(),
        Spec{"op::Sqrt", 1, GOLDEN(std::sqrt(x))}.in(0, 16),
        Spec{"op::Rsqrt<false>", 1, GOLDEN(1.0 / std::sqrt(x))}.in(0.25, 16),
        Spec{"op::Rsqrt<true>", 1, GOLDEN(1.0 / std::sqrt(x))}.in(0.25, 16).approximate().variant(),
        Spec{"op::Cbrt", 1, GOLDEN(std::cbrt(x))}.in(-8, 8),
        // divisor 0.7183 and its reciprocal: no multiple of it is a bfloat16 value in range.
        Spec{"op::Fmod", 1, GOLDEN(std::fmod(x, 0.7183))}.init("0x3f37e282u, 0x3fb232d3u").in(-8, 8).slack(0.7183),
        Spec{"op::Remainder", 1, GOLDEN(x - std::floor(x / 0.7183) * 0.7183)}
            .init("0x3f37e282u, 0x3fb232d3u")
            .in(-8, 8)
            .slack(0.7183),
        Spec{"op::BinaryFmod", 2, GOLDEN(std::fmod(x, y))}.in(-8, 8).in1(-2, 2, 0.5).slack_in1(),
        Spec{"op::BinaryRemainder", 2, GOLDEN(x - std::floor(x / y) * y)}.in(-8, 8).in1(-2, 2, 0.5).slack_in1(),

        Spec{"op::CompFloat<SfpuType::eq>", 2, GOLDEN(x == y ? 1.0 : 0.0)}.grid(1.0).exact(),
        Spec{"op::CompFloat<SfpuType::ne>", 2, GOLDEN(x != y ? 1.0 : 0.0)}.grid(1.0).exact().variant(),
        Spec{"op::CompFloat<SfpuType::lt>", 2, GOLDEN(x < y ? 1.0 : 0.0)}.grid(1.0).exact().variant(),
        Spec{"op::CompFloat<SfpuType::gt>", 2, GOLDEN(x > y ? 1.0 : 0.0)}.grid(1.0).exact().variant(),
        Spec{"op::CompFloat<SfpuType::le>", 2, GOLDEN(x <= y ? 1.0 : 0.0)}.grid(1.0).exact().variant(),
        Spec{"op::CompFloat<SfpuType::ge>", 2, GOLDEN(x >= y ? 1.0 : 0.0)}.grid(1.0).exact().variant(),
        Spec{"op::ZeroComp<SfpuType::equal_zero>", 1, GOLDEN(x == 0.0 ? 1.0 : 0.0)}.grid(0.5).exact(),
        Spec{"op::ZeroComp<SfpuType::not_equal_zero>", 1, GOLDEN(x != 0.0 ? 1.0 : 0.0)}.grid(0.5).exact().variant(),
        Spec{"op::ZeroComp<SfpuType::less_than_zero>", 1, GOLDEN(x < 0.0 ? 1.0 : 0.0)}.grid(0.5).exact().variant(),
        Spec{"op::ZeroComp<SfpuType::greater_than_zero>", 1, GOLDEN(x > 0.0 ? 1.0 : 0.0)}.grid(0.5).exact().variant(),
        Spec{"op::ZeroComp<SfpuType::less_than_equal_zero>", 1, GOLDEN(x <= 0.0 ? 1.0 : 0.0)}
            .grid(0.5)
            .exact()
            .variant(),
        Spec{"op::ZeroComp<SfpuType::greater_than_equal_zero>", 1, GOLDEN(x >= 0.0 ? 1.0 : 0.0)}
            .grid(0.5)
            .exact()
            .variant(),
        // scalar 0.5
        Spec{"op::UnaryCompFloat<SfpuType::unary_eq>", 1, GOLDEN(x == 0.5 ? 1.0 : 0.0)}
            .values("0x3f000000u")
            .grid(0.25)
            .exact(),
        Spec{"op::UnaryCompFloat<SfpuType::unary_ne>", 1, GOLDEN(x != 0.5 ? 1.0 : 0.0)}
            .values("0x3f000000u")
            .grid(0.25)
            .exact()
            .variant(),
        Spec{"op::UnaryCompFloat<SfpuType::unary_gt>", 1, GOLDEN(x > 0.5 ? 1.0 : 0.0)}
            .values("0x3f000000u")
            .grid(0.25)
            .exact()
            .variant(),
        Spec{"op::UnaryCompFloat<SfpuType::unary_lt>", 1, GOLDEN(x < 0.5 ? 1.0 : 0.0)}
            .values("0x3f000000u")
            .grid(0.25)
            .exact()
            .variant(),
        Spec{"op::UnaryCompFloat<SfpuType::unary_ge>", 1, GOLDEN(x >= 0.5 ? 1.0 : 0.0)}
            .values("0x3f000000u")
            .grid(0.25)
            .exact()
            .variant(),
        Spec{"op::UnaryCompFloat<SfpuType::unary_le>", 1, GOLDEN(x <= 0.5 ? 1.0 : 0.0)}
            .values("0x3f000000u")
            .grid(0.25)
            .exact()
            .variant(),
        // rtol 1e-5, atol 1e-8; on the grid in1 equals in for one element in nine.
        Spec{"op::Isclose<false>", 2, GOLDEN(std::abs(x - y) <= 1e-8 + 1e-5 * std::abs(y) ? 1.0 : 0.0)}
            .values("0x3727c5acu, 0x322bcc77u")
            .grid(1.0)
            .exact(),
        Spec{"op::Isclose<true>", 2, GOLDEN(std::abs(x - y) <= 1e-8 + 1e-5 * std::abs(y) ? 1.0 : 0.0)}
            .values("0x3727c5acu, 0x322bcc77u")
            .grid(1.0)
            .exact()
            .variant(),
        Spec{"op::IsinfIsnan<SfpuType::isinf>", 1, GOLDEN(std::isinf(x) ? 1.0 : 0.0)}.inf_nan().exact(),
        Spec{"op::IsinfIsnan<SfpuType::isposinf>", 1, GOLDEN(std::isinf(x) && x > 0 ? 1.0 : 0.0)}
            .inf_nan()
            .exact()
            .variant(),
        Spec{"op::IsinfIsnan<SfpuType::isneginf>", 1, GOLDEN(std::isinf(x) && x < 0 ? 1.0 : 0.0)}
            .inf_nan()
            .exact()
            .variant(),
        Spec{"op::IsinfIsnan<SfpuType::isnan>", 1, GOLDEN(std::isnan(x) ? 1.0 : 0.0)}.inf_nan().exact().variant(),
        Spec{"op::IsinfIsnan<SfpuType::isfinite>", 1, GOLDEN(std::isfinite(x) ? 1.0 : 0.0)}.inf_nan().exact().variant(),
        Spec{"op::LogicalNot", 1, GOLDEN(x == 0.0 ? 1.0 : 0.0)}.grid(0.5).exact(),
        Spec{"op::Sign", 1, GOLDEN(x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0))}.grid(0.5).exact(),
        Spec{"op::Signbit", 1, GOLDEN(std::signbit(x) ? 1.0 : 0.0)}.grid(0.5).exact(),
        // value 0.5 at x == 0
        Spec{"op::Heaviside", 1, GOLDEN(x == 0.0 ? 0.5 : (x < 0.0 ? 0.0 : 1.0))}
            .values("0x3f000000u")
            .grid(0.5)
            .exact(),

        Spec{"op::BinaryMax", 2, GOLDEN(std::max(x, y))},
        Spec{"op::BinaryMin", 2, GOLDEN(std::min(x, y))},
        // scalar 0.25, not the 0.0 of tt-llk: max(x, 0) is relu.
        Spec{"op::UnaryMax", 1, GOLDEN(std::max(x, 0.25))}.values("0x3e800000u"),
        Spec{"op::UnaryMin", 1, GOLDEN(std::min(x, 0.25))}.values("0x3e800000u"),
        Spec{"op::Clamp", 1, GOLDEN(std::clamp(x, -1.0, 1.0))}.values("0xBF800000u, 0x3F800000u"),
        // threshold 0.25, value 10: the tt-llk threshold 5 is above every input here.
        Spec{"op::Threshold", 1, GOLDEN(x <= 0.25 ? 10.0 : x)}.values("0x3e800000u, 0x41200000u"),
        Spec{"op::Floor", 1, GOLDEN(std::floor(x))}.in(-8, 8),
        Spec{"op::Ceil", 1, GOLDEN(std::ceil(x))}.in(-8, 8),
        Spec{"op::Trunc", 1, GOLDEN(std::trunc(x))}.in(-8, 8),
        Spec{"op::Frac", 1, GOLDEN(x - std::trunc(x))}.in(-8, 8),
        Spec{"op::Round", 1, GOLDEN(std::nearbyint(x))}.values("0").in(-8, 8),

        Spec{"op::Exp2", 1, GOLDEN(std::exp2(x))},
        Spec{"op::Expm1", 1, GOLDEN(std::expm1(x))}.in(-2, 2),
        Spec{"op::Log<false>", 1, GOLDEN(std::log(x))}.in(0.1, 16),
        Spec{"op::Log<true>", 1, GOLDEN(std::log(x))}.in(0.1, 16).variant(),
        // 1 / ln(10)
        Spec{"op::LogWithBase<false>", 1, GOLDEN(std::log10(x))}.values("0x3ede5bd9u").in(0.1, 16),
        Spec{"op::LogWithBase<true>", 1, GOLDEN(std::log10(x))}.values("0x3ede5bd9u").in(0.1, 16).variant(),
        // 1 / ln(2)
        Spec{"op::Log2<false>", 1, GOLDEN(std::log2(x))}.values("0x3fb8aa3bu").in(0.1, 16),
        Spec{"op::Log2<true>", 1, GOLDEN(std::log2(x))}.values("0x3fb8aa3bu").in(0.1, 16).variant(),
        Spec{"op::Log1p", 1, GOLDEN(std::log1p(x))}.in(-0.5, 8),
        Spec{"op::Logaddexp", 2, GOLDEN(std::log(std::exp(x) + std::exp(y)))},
        Spec{"op::Logaddexp2", 2, GOLDEN(std::log2(std::exp2(x) + std::exp2(y)))},
        Spec{"op::BinaryPow", 2, GOLDEN(std::pow(x, y))}.in(0.25, 4).in1(-2, 2),
        // base 2.0
        Spec{"op::Rpow", 1, GOLDEN(std::pow(2.0, x))}.values("0x40000000u"),
        // exponent 2.0, and -1.5 for the form that takes a negative one
        Spec{"op::UnaryPower<true>", 1, GOLDEN(std::pow(x, 2.0))}.values("0x40000000u").in(0.25, 4),
        Spec{"op::UnaryPower<false>", 1, GOLDEN(std::pow(x, -1.5))}.values("0xbfc00000u").in(0.25, 4).variant(),
        Spec{"op::UnaryPowerIterative", 1, GOLDEN(x * x * x)}.values("3"),

        Spec{"op::Sine", 1, GOLDEN(std::sin(x))}.in(-3.14, 3.14),
        Spec{"op::Cosine", 1, GOLDEN(std::cos(x))}.in(-3.14, 3.14),
        Spec{"op::Tangent", 1, GOLDEN(std::tan(x))}.in(-1, 1),
        Spec{"op::Asin", 1, GOLDEN(std::asin(x))}.in(-0.95, 0.95),
        Spec{"op::Acos", 1, GOLDEN(std::acos(x))}.in(-0.95, 0.95),
        Spec{"op::Atan", 1, GOLDEN(std::atan(x))}.in(-8, 8),
        Spec{"op::Atan2<false>", 2, GOLDEN(std::atan2(x, y))}.in(-4, 4, 0.25).in1(-4, 4, 0.25),
        Spec{"op::Atan2<true>", 2, GOLDEN(std::atan2(x, y))}.in(-4, 4, 0.25).in1(-4, 4, 0.25).approximate().variant(),
        Spec{"op::Sinh", 1, GOLDEN(std::sinh(x))}.in(-3, 3),
        Spec{"op::Cosh", 1, GOLDEN(std::cosh(x))}.in(-3, 3),
        Spec{"op::Tanh", 1, GOLDEN(std::tanh(x))},
        Spec{"op::Asinh", 1, GOLDEN(std::asinh(x))}.in(-8, 8),
        Spec{"op::Acosh", 1, GOLDEN(std::acosh(x))}.in(1.05, 16),
        Spec{"op::Atanh", 1, GOLDEN(std::atanh(x))}.in(-0.9, 0.9),
        Spec{"op::TanhDerivative", 1, GOLDEN(1.0 - std::tanh(x) * std::tanh(x))}.in(-3, 3),

        Spec{"op::Relu", 1, GOLDEN(std::max(x, 0.0))},
        // slope 0.1
        Spec{"op::LeakyRelu", 1, GOLDEN(x >= 0.0 ? x : 0.1 * x)}.values("0x3dcccccdu"),
        // threshold 1.0: the tt-llk threshold 5 is above every input here.
        Spec{"op::ReluMax", 1, GOLDEN(std::max(0.0, std::min(x, 1.0)))}.values("0x3f800000u"),
        // slope 1.0
        Spec{"op::Elu", 1, GOLDEN(x >= 0.0 ? x : std::expm1(x))}.values("0x3f800000u"),
        // alpha 1.0, 1 / alpha
        Spec{"op::Celu", 1, GOLDEN(x >= 0.0 ? x : std::expm1(x))}.values("0x3f800000u, 0x3f800000u"),
        // scale 1.0507, alpha 1.6733
        Spec{"op::Selu", 1, GOLDEN(1.0507009873554805 * (x >= 0.0 ? x : 1.6732632423543772 * std::expm1(x)))}.values(
            "0x3f867d5fu, 0x3fd62d7du"),
        Spec{"op::Gelu<false>", 1, GOLDEN(0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2)))},
        Spec{"op::Gelu<true>", 1, GOLDEN(0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2)))}.approximate().variant(),
        Spec{"op::Sigmoid", 1, GOLDEN(sigmoid(x))},
        // 3-segment LUT: the budget of tt-llk's sfpu_accuracy_budget_wh.yaml, the table its Quasar tests read.
        Spec{"op::SigmoidAppx", 1, GOLDEN(sigmoid(x))}.budget(0.05f, 0.13f),
        Spec{"op::Hardsigmoid", 1, GOLDEN(std::clamp(x / 6.0 + 0.5, 0.0, 1.0))},
        // in1 is the tile exp(-in).
        Spec{"op::Logsigmoid", 2, GOLDEN(-std::log1p(std::exp(-x)))}.in1_of([](double x) { return std::exp(-x); }),
        Spec{"op::Silu", 1, GOLDEN(x * sigmoid(x))},
        Spec{"op::Mish<false>", 1, GOLDEN(x * std::tanh(std::log1p(std::exp(x))))},
        Spec{"op::Mish<true>", 1, GOLDEN(x * std::tanh(std::log1p(std::exp(x))))}.approximate().variant(),
        Spec{"op::Hardmish", 1, GOLDEN(x * std::clamp(0.5 * x + 1.0, 0.0, 1.0))},
        // beta 1.0, 1 / beta, threshold 20
        Spec{"op::Softplus", 1, GOLDEN(std::log1p(std::exp(x)))}.values("0x3F800000u, 0x3F800000u, 0x41A00000u"),
        Spec{"op::Softsign<false>", 1, GOLDEN(x / (1.0 + std::abs(x)))},
        Spec{"op::Softsign<true>", 1, GOLDEN(x / (1.0 + std::abs(x)))}.approximate().variant(),
        // beta 5.0, 1 / beta
        Spec{"op::Softcap", 1, GOLDEN(softcap(x, 5.0))}.values("0x40A00000u, 0x3E4CCCCDu").in(-8, 8),
        // lambda 0.5
        Spec{"op::Softshrink", 1, GOLDEN(x > 0.5 ? x - 0.5 : (x < -0.5 ? x + 0.5 : 0.0))}.values("0x3f000000u"),
        Spec{"op::Hardshrink", 1, GOLDEN(std::abs(x) > 0.5 ? x : 0.0)}.values("0x3f000000u"),
        Spec{"op::Tanhshrink", 1, GOLDEN(x - std::tanh(x))},
        // alpha_p 1.0, alpha_n 1.0; beta is 0.5
        Spec{"op::Xielu", 1, GOLDEN(x > 0.0 ? x * x + 0.5 * x : (std::expm1(x) - x) + 0.5 * x)}.values(
            "0x3f800000u, 0x3f800000u"),
        // limit 10 of the default Config: no input here reaches it.
        Spec{
            "op::ClampedSiluGlu<>",
            2,
            GOLDEN(std::min(x, 10.0) * sigmoid(std::min(x, 10.0)) * std::clamp(y, -10.0, 10.0))},
        // beta_gate 4, beta_up 25 of the default Config
        Spec{"op::SituGlu<>", 2, GOLDEN(softcap(x, 4.0) * sigmoid(x) * softcap(y, 25.0))},

        Spec{"op::Erf<false>", 1, GOLDEN(std::erf(x))}.in(-3, 3),
        Spec{"op::Erf<true>", 1, GOLDEN(std::erf(x))}.in(-3, 3).approximate().variant(),
        Spec{"op::Erfc", 1, GOLDEN(std::erfc(x))}.in(-3, 3),
        Spec{"op::Erfinv", 1, GOLDEN(erfinv(x))}.in(-0.9, 0.9),
        Spec{"op::Digamma", 1, GOLDEN(digamma(x))}.in(1, 8),
        // n = 1 and (-1)^(n+1) * n! = 1: trigamma
        Spec{"op::Polygamma<false>", 1, GOLDEN(trigamma(x))}.values("0x3f800000u, 0x3f800000u").in(1, 8),
        Spec{"op::Polygamma<true>", 1, GOLDEN(trigamma(x))}
            .values("0x3f800000u, 0x3f800000u")
            .in(1, 8)
            .approximate()
            .variant(),
        Spec{"op::LgammaStirling", 1, GOLDEN(std::lgamma(x))}.in(1, 8),
        // in1 is the tile log(z), z = in for in >= 0.5.
        Spec{"op::LgammaStirlingFp32", 2, GOLDEN(std::lgamma(x))}.in(1, 8).in1_of([](double x) { return std::log(x); }),
        // The polynomial of the op is for |x| <= 3.75.
        Spec{"op::I0", 1, GOLDEN(bessel_i(0, x))}.in(-3.5, 3.5),
        Spec{"op::I1<false>", 1, GOLDEN(bessel_i(1, x))}.in(-3.5, 3.5),
        Spec{"op::I1<true>", 1, GOLDEN(bessel_i(1, x))}.in(-3.5, 3.5).approximate().variant(),

        Spec{"op::Fill", 0, GOLDEN(2.5)}.values("2.5f").exact().dest_only(),
        Spec{"op::FillBitcast", 0, GOLDEN(2.5)}.values("0x40200000u").exact().dest_only(),
        Spec{"op::CopyDestValue", 1, GOLDEN(x)}.exact(),
        Spec{"op::Identity", 1, GOLDEN(x)}.exact(),
        // The mask in1 is zero for one element in three; on Dest the result tile is that of in.
        Spec{"op::Mask", 2, GOLDEN(y != 0.0 ? x : 0.0)}.in1(-1, 1).grid(1.0).result_tile("0").exact(),
        Spec{"op::MaskPosinf", 2, GOLDEN(y != 0.0 ? x : std::numeric_limits<double>::infinity())}
            .in1(-1, 1)
            .grid(1.0)
            .result_tile("0")
            .exact(),
        Spec{"op::CastFp32ToFp16a", 1, GOLDEN(round_to_fp16a_mantissa(x))},
    };
}

// Tags on Int32 tiles. Each runs on SM32 (sign-magnitude) and I32 (two's complement); scalars are two's complement.
std::vector<SfpuOpTagSpec> int_tag_specs() {
    using Spec = SfpuOpTagSpec;
    return {
        Spec{"op::Add<>", 2, INT_GOLDEN(a + b)},
        Spec{"op::BinopWithScalar<sfpu::ADD>", 1, INT_GOLDEN(a + 1000)}.values("1000"),
        Spec{"op::BinopWithScalar<sfpu::SUB>", 1, INT_GOLDEN(a - 1000)}.values("1000").variant(),
        Spec{"op::Negative", 1, INT_GOLDEN(-a)},
        Spec{"op::Abs", 1, INT_GOLDEN(std::abs(a))},
        Spec{"op::BinaryFmod", 2, INT_GOLDEN(a % b)}.in1(-20, 20, 1),
        Spec{"op::BinaryRemainder", 2, INT_GOLDEN(a - floor_div(a, b) * b)}.in1(-20, 20, 1),
        Spec{"op::MulInt32", 2, INT_GOLDEN(wrap32(a * b))},
        // in1 is a Q0.23 scale: Int32 tiles with magnitudes an Int8 tile cannot hold.
        Spec{
            "op::MulInt32SmShift23", 2, INT_GOLDEN(((a < 0) != (b < 0) ? -1 : 1) * ((std::abs(a) * std::abs(b)) >> 23))}
            .in(-1000000, 1000000)
            .in1(-8388607, 8388607)
            .wide(),
        Spec{"op::DivInt32", 2, GOLDEN(x / y)}.in1(-20, 20, 1).out(SfpuOpFormat::Float32),
        Spec{"op::DivInt32Floor", 2, INT_GOLDEN(floor_div(a, b))}.in1(-20, 20, 1),
        Spec{"op::DivInt32Trunc", 2, INT_GOLDEN(trunc_div(a, b))}.in1(-20, 20, 1),
        Spec{"op::RsubInt", 2, INT_GOLDEN(b - a)},
        Spec{"op::RsubScalarInt", 1, INT_GOLDEN(1000 - a)}.values("1000"),
        Spec{"op::Gcd", 2, INT_GOLDEN(std::gcd(a, b))},
        Spec{"op::Lcm<>", 2, INT_GOLDEN(std::lcm(a, b))},
        Spec{"op::BinaryBitwise<sfpu::BinaryBitwiseOp::AND>", 2, INT_GOLDEN(a & b)},
        Spec{"op::BinaryBitwise<sfpu::BinaryBitwiseOp::OR>", 2, INT_GOLDEN(a | b)}.variant(),
        Spec{"op::BinaryBitwise<sfpu::BinaryBitwiseOp::XOR>", 2, INT_GOLDEN(a ^ b)}.variant(),
        Spec{"op::UnaryBitwise<sfpu::UnaryBitwiseOp::AND>", 1, INT_GOLDEN(a & 0x70FF00F5)}.values("0x70FF00F5u"),
        Spec{"op::UnaryBitwise<sfpu::UnaryBitwiseOp::OR>", 1, INT_GOLDEN(a | 0x70FF00F5)}
            .values("0x70FF00F5u")
            .variant(),
        Spec{"op::UnaryBitwise<sfpu::UnaryBitwiseOp::XOR>", 1, INT_GOLDEN(a ^ 0x70FF00F5)}
            .values("0x70FF00F5u")
            .variant(),
        Spec{"op::BitwiseNot", 1, INT_GOLDEN(~a)},
        Spec{"op::LeftShift", 1, INT_GOLDEN(wrap32(a << 3))}.values("3u"),
        Spec{"op::RightShift", 1, INT_GOLDEN(a >> 3)}.values("3u"),
        // Shift amounts on both sides of [0, 32).
        Spec{"op::BinaryLeftShift", 2, INT_GOLDEN(shift_in_range(b) ? wrap32(a << b) : 0)}.in1(-2, 34),
        Spec{"op::BinaryRightShift", 2, INT_GOLDEN(shift_in_range(b) ? (a >> b) : 0)}.in1(-2, 34),
        Spec{"op::LogicalRightShift", 2, INT_GOLDEN(shift_in_range(b) ? wrap32(static_cast<uint32_t>(a) >> b) : 0)}.in1(
            -2, 34),
        Spec{
            "op::ClampedLogicalRightShift",
            2,
            INT_GOLDEN(wrap32(static_cast<uint32_t>(a) >> (shift_in_range(b) ? b : 31)))}
            .in1(-2, 34),
        Spec{"op::BinaryCompInt<SfpuType::eq>", 2, INT_GOLDEN(a == b)}.in(-4, 4).in1(-4, 4),
        Spec{"op::BinaryCompInt<SfpuType::ne>", 2, INT_GOLDEN(a != b)}.in(-4, 4).in1(-4, 4).variant(),
        Spec{"op::BinaryCompInt<SfpuType::lt>", 2, INT_GOLDEN(a < b)}.in(-4, 4).in1(-4, 4).variant(),
        Spec{"op::BinaryCompInt<SfpuType::gt>", 2, INT_GOLDEN(a > b)}.in(-4, 4).in1(-4, 4).variant(),
        Spec{"op::BinaryCompInt<SfpuType::le>", 2, INT_GOLDEN(a <= b)}.in(-4, 4).in1(-4, 4).variant(),
        Spec{"op::BinaryCompInt<SfpuType::ge>", 2, INT_GOLDEN(a >= b)}.in(-4, 4).in1(-4, 4).variant(),
        Spec{"op::ZeroComp<SfpuType::equal_zero>", 1, INT_GOLDEN(a == 0)}.in(-3, 3),
        Spec{"op::ZeroComp<SfpuType::not_equal_zero>", 1, INT_GOLDEN(a != 0)}.in(-3, 3).variant(),
        Spec{"op::ZeroComp<SfpuType::less_than_zero>", 1, INT_GOLDEN(a < 0)}.in(-3, 3).variant(),
        Spec{"op::ZeroComp<SfpuType::greater_than_zero>", 1, INT_GOLDEN(a > 0)}.in(-3, 3).variant(),
        Spec{"op::ZeroComp<SfpuType::less_than_equal_zero>", 1, INT_GOLDEN(a <= 0)}.in(-3, 3).variant(),
        Spec{"op::ZeroComp<SfpuType::greater_than_equal_zero>", 1, INT_GOLDEN(a >= 0)}.in(-3, 3).variant(),
        // scalar 3
        Spec{"op::CompUnaryInt<SfpuType::unary_eq>", 1, INT_GOLDEN(a == 3)}.values("3").in(-8, 8),
        Spec{"op::CompUnaryInt<SfpuType::unary_ne>", 1, INT_GOLDEN(a != 3)}.values("3").in(-8, 8).variant(),
        Spec{"op::CompUnaryInt<SfpuType::unary_gt>", 1, INT_GOLDEN(a > 3)}.values("3").in(-8, 8).variant(),
        Spec{"op::CompUnaryInt<SfpuType::unary_lt>", 1, INT_GOLDEN(a < 3)}.values("3").in(-8, 8).variant(),
        Spec{"op::CompUnaryInt<SfpuType::unary_ge>", 1, INT_GOLDEN(a >= 3)}.values("3").in(-8, 8).variant(),
        Spec{"op::CompUnaryInt<SfpuType::unary_le>", 1, INT_GOLDEN(a <= 3)}.values("3").in(-8, 8).variant(),
        Spec{"op::CompIntZero<SfpuType::equal_zero>", 1, INT_GOLDEN(a == 0)}.in(-3, 3),
        Spec{"op::CompIntZero<SfpuType::not_equal_zero>", 1, INT_GOLDEN(a != 0)}.in(-3, 3).variant(),
        Spec{"op::CompIntZero<SfpuType::less_than_zero>", 1, INT_GOLDEN(a < 0)}.in(-3, 3).variant(),
        Spec{"op::CompIntZero<SfpuType::greater_than_zero>", 1, INT_GOLDEN(a > 0)}.in(-3, 3).variant(),
        Spec{"op::CompIntZero<SfpuType::less_than_equal_zero>", 1, INT_GOLDEN(a <= 0)}.in(-3, 3).variant(),
        Spec{"op::CompIntZero<SfpuType::greater_than_equal_zero>", 1, INT_GOLDEN(a >= 0)}.in(-3, 3).variant(),
        Spec{"op::LogicalNot", 1, INT_GOLDEN(a == 0)}.in(-3, 3),
        Spec{"op::Signbit", 1, INT_GOLDEN(a < 0)},
        Spec{"op::BinaryMax", 2, INT_GOLDEN(std::max(a, b))}.sm32_only(),
        Spec{"op::BinaryMin", 2, INT_GOLDEN(std::min(a, b))}.sm32_only(),
        Spec{"op::UnaryMax", 1, INT_GOLDEN(std::max<int64_t>(a, 10))}.values("10"),
        Spec{"op::UnaryMin", 1, INT_GOLDEN(std::min<int64_t>(a, -10))}.values("-10"),
        Spec{"op::Fill", 0, INT_GOLDEN(77)}.values("77").dest_only(),
        Spec{"op::CopyDestValue", 1, INT_GOLDEN(a)},
        // The mask in1 is zero for one element in three; on Dest the result tile is that of in.
        Spec{"op::Mask", 2, INT_GOLDEN(b != 0 ? a : 0)}.in1(-1, 1).result_tile("0"),
    };
}

// The quant family: an fp32 scale tile in1, the zero points through init(). Scales and zero points are test values.
SfpuOpTagSpec quant_spec(const std::string& to, SfpuOpFormat out) {
    // zero point 3
    return SfpuOpTagSpec{
        "op::Quant<sfpi::DataLayout::" + to + ">",
        2,
        GOLDEN(saturate_int8(std::nearbyint(static_cast<float>(x) * static_cast<float>(y)) + 3.0))}
        .init("0x40400000u")
        .in(-20, 20)
        .in1(0.5, 4)
        .out(out);
}

SfpuOpTagSpec requant_spec(SfpuOpFormat int32) {
    // zero point 3, output zero point 2
    return SfpuOpTagSpec{
        "op::Requant",
        2,
        GOLDEN(saturate_int8(std::nearbyint(static_cast<float>(x) * static_cast<float>(y) + 3.0f) + 2.0))}
        .init("0x40400000u, 0x40000000u")
        .in(-100, 100)
        .in1(0.25, 1.5)
        .formats(int32, SfpuOpFormat::Float32, int32, true)
        .dest_only();
}

SfpuOpTagSpec dequant_spec(SfpuOpFormat int32) {
    // -zero point = -3
    return SfpuOpTagSpec{"op::Dequant", 2, GOLDEN((x - 3.0) * y)}
        .init("0xc0400000u")
        .in(-100, 100)
        .in1(0.25, 1.5)
        .formats(int32, SfpuOpFormat::Float32, SfpuOpFormat::Float32, true)
        .dest_only();
}

// op::Typecast<TO> from the format of the input tile; a float becomes an integer rounded to nearest even.
SfpuOpTagSpec typecast_spec(const std::string& to, SfpuOpFormat from, SfpuOpFormat out, bool dest_32bit) {
    SfpuOpGolden expected = GOLDEN(x);
    if (is_integer(out)) {
        expected = GOLDEN(std::nearbyint(x));
    }
    SfpuOpTagSpec spec{"op::Typecast<sfpi::DataLayout::" + to + ">", 1, expected};
    spec.in_range = SfpuOpInput{-100.0, 1000.0};
    spec.data = SfpuOpData{from, from, out, dest_32bit};
    return spec;
}

// Stages, in the order they are meant to be run:
//   a   every op tag and every variant of it on Dest, on bfloat16 tiles or sign-magnitude Int32 tiles
//   b   every tag with a SrcS op type on SrcS, every input from L1
//   c   every two-input float tag on SrcS with a Dest tile as input 0
//   d1  the float tags on a 32-bit Dest (F32)          d2  the float tags on Float16 tiles (F16a)
//   d3  the integer tags on two's-complement Int32 (I32) tiles
//   d4  typecasts, the quant family on its other layout, SrcS on F32 and F16a tiles, and the mask tags on Dest with
//       the result in another tile than the data
std::vector<SfpuOpTagCase> sfpu_op_tag_cases() {
    using Place = SfpuOpPlace;
    using Layout = SfpuOpLayout;
    using Format = SfpuOpFormat;
    const auto float_specs = float_tag_specs();
    const auto int_specs = int_tag_specs();
    const auto quant = quant_spec("I32", Format::Int32);
    const auto int32_to_fp32 = SfpuOpTagSpec{"op::TypecastInt32ToFp32", 1, GOLDEN(x)}.out(Format::Float32);
    std::vector<SfpuOpTagCase> cases;
    const auto add = [&](const char* stage, const SfpuOpTagSpec& spec, Place place, Layout layout) {
        cases.push_back(make_tag_case(stage, spec, place, layout));
    };

    for (const auto& spec : float_specs) {
        add("a", spec, Place::Dest, Layout::F16b);
    }
    for (const auto& spec : int_specs) {
        add("a", spec, Place::Dest, Layout::SM32);
    }
    add("a", int32_to_fp32, Place::Dest, Layout::SM32);
    add("a", typecast_spec("I32", Format::Float32, Format::Int32, true), Place::Dest, Layout::F32);
    add("a", quant, Place::Dest, Layout::F32);
    add("a", requant_spec(Format::Int32SignMag), Place::Dest, Layout::SM32);
    add("a", dequant_spec(Format::Int32SignMag), Place::Dest, Layout::SM32);

    for (const auto& spec : float_specs) {
        if (!spec.is_variant && !spec.is_dest_only) {
            add("b", spec, Place::Srcs, Layout::F16b);
        }
    }
    // Int32 tiles reach SrcS as L1 holds them: two's complement. A tag with no I32 math has no SrcS form on them.
    for (const auto& spec : int_specs) {
        if (!spec.is_variant && !spec.is_dest_only && !spec.is_sm32_only) {
            add("b", spec, Place::Srcs, Layout::I32);
        }
    }
    add("b", typecast_spec("F32", Format::Int32, Format::Float32, false), Place::Srcs, Layout::I32);
    add("b", typecast_spec("I32", Format::Float32, Format::Int32, false), Place::Srcs, Layout::F32);
    add("b", quant, Place::Srcs, Layout::F32);

    for (const auto& spec : float_specs) {
        if (!spec.is_variant && !spec.is_dest_only && spec.inputs == 2) {
            add("c", spec, Place::DestSrcs, Layout::F16b);
        }
    }

    for (const auto& spec : float_specs) {
        if (!spec.is_variant) {
            add("d1", spec, Place::Dest, Layout::F32);
        }
    }
    for (const auto& spec : float_specs) {
        if (!spec.is_variant) {
            add("d2", spec, Place::Dest, Layout::F16a);
        }
    }
    for (const auto& spec : int_specs) {
        if (!spec.is_variant && !spec.is_sm32_only) {
            add("d3", spec, Place::Dest, Layout::I32);
        }
    }

    add("d4", typecast_spec("SM32", Format::Float32, Format::Int32SignMag, true), Place::Dest, Layout::F32);
    add("d4", typecast_spec("F32", Format::Int32, Format::Float32, true), Place::Dest, Layout::I32);
    add("d4", typecast_spec("F32", Format::Int32SignMag, Format::Float32, true), Place::Dest, Layout::SM32);
    // A bfloat16 result on a 32-bit Dest is stored as fp32; the packer converts it.
    add("d4", typecast_spec("F16b", Format::Float32, Format::Bfloat16, true), Place::Dest, Layout::F32);
    add("d4", typecast_spec("F16b", Format::Int32, Format::Bfloat16, true), Place::Dest, Layout::I32);
    add("d4", typecast_spec("F16b", Format::Int32SignMag, Format::Bfloat16, true), Place::Dest, Layout::SM32);
    add("d4", quant_spec("SM32", Format::Int32SignMag), Place::Dest, Layout::F32);
    add("d4", requant_spec(Format::Int32), Place::Dest, Layout::I32);
    add("d4", dequant_spec(Format::Int32), Place::Dest, Layout::I32);
    // SrcS takes its layout from the L1 format alone, so one one-input and one two-input tag stand for the rest.
    for (const Layout layout : {Layout::F32, Layout::F16a}) {
        add("d4", float_specs[0], Place::Srcs, layout);  // op::Exp<false>
        add("d4", float_specs[3], Place::Srcs, layout);  // op::Add<>
        add("d4", float_specs[3], Place::DestSrcs, layout);
    }
    // op::Mask and op::MaskPosinf state the result tile of in, which is the in-place branch of their Dest op type.
    // Once more with the default result tile, another tile than that of in: the copying branch.
    const auto add_default_result_tile = [&](const std::vector<SfpuOpTagSpec>& specs, Layout layout) {
        for (auto spec : specs) {
            if (!spec.out_tile.empty()) {
                spec.out_tile.clear();
                add("d4", spec, Place::Dest, layout);
            }
        }
    };
    add_default_result_tile(float_specs, Layout::F16b);
    add_default_result_tile(int_specs, Layout::I32);
    return cases;
}

#undef GOLDEN
#undef INT_GOLDEN

// One device for the whole suite: on the simulator opening it costs more than running a case.
class SfpuOpTag : public MeshDispatchFixture, public ::testing::WithParamInterface<SfpuOpTagCase> {
protected:
    void SetUp() override {
        if (getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr) {
            GTEST_SKIP() << "This suite can only be run with TT_METAL_SLOW_DISPATCH_MODE set";
        }
        MeshDispatchFixture::SetUp();
        if (arch_ != ARCH::QUASAR) {
            GTEST_SKIP() << "SfpuOp is Quasar-only";
        }
    }

    // A case that only miscompares leaves the device usable, so it stays open for the next one; a case that threw
    // (a kernel that did not finish) gets a fresh device.
    void TearDown() override { devices_.clear(); }
};

TEST_P(SfpuOpTag, Run) {
    try {
        run_sfpu_op_dfb_case(*devices_.front(), GetParam().run);
    } catch (const std::exception& e) {
        get_shared_devices().needs_recovery = true;
        FAIL() << GetParam().name << " threw: " << e.what();
    }
}

INSTANTIATE_TEST_SUITE_P(SfpuOpTags, SfpuOpTag, ::testing::ValuesIn(sfpu_op_tag_cases()), [](const auto& info) {
    return info.param.name;
});

}  // namespace

}  // namespace tt::tt_metal
