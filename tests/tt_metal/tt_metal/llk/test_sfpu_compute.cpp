// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/program/program_impl.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <memory>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/int8.hpp"
#include "tt_metal/test_utils/mx_utils.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using std::map;
using std::vector;
using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;

namespace unit_tests::sfpu_util {

const map<std::string, std::map<std::string, std::string>> sfpu_op_to_op_name = {
    // FIXME: #1157
    {"relu", {{"SFPU_OP_CHAIN_0", "relu_tile_init(); relu_tile(0);"}}},
    // No SFPU chain: copy_tile / copy_block then pack_tile only, golden = input. Used by the DEST-index tests, whose
    // tiles sit at non-zero DEST indices that the tile-0 chains above would not touch.
    {"datacopy", {}},
    {"relu_min", {{"SFPU_OP_CHAIN_0", "relu_min_tile_init(); relu_min_tile(0, 0x40A33333u);"}}},  // 5.1f
    {"relu_max", {{"SFPU_OP_CHAIN_0", "relu_max_tile_init(); relu_max_tile(0, 0x40A33333u);"}}},  // 5.1f
    {"exponential", {{"SFPU_OP_CHAIN_0", "exp_tile_init(); exp_tile(0);"}}},
    {"reciprocal", {{"SFPU_OP_CHAIN_0", "recip_tile_init(); recip_tile(0);"}}},
    {"gelu", {{"SFPU_OP_CHAIN_0", "gelu_tile_init(); gelu_tile(0);"}}},
    {"gelu_accurate", {{"SFPU_OP_CHAIN_0", "gelu_tile_init<false>(); gelu_tile<false>(0);"}}},
    {"sqrt", {{"SFPU_OP_CHAIN_0", "sqrt_tile_init(); sqrt_tile(0);"}}},
    {"sigmoid", {{"SFPU_OP_CHAIN_0", "sigmoid_tile_init(); sigmoid_tile(0);"}}},
    {"silu", {{"SFPU_OP_CHAIN_0", "silu_tile_init(); silu_tile(0);"}}},
    {"log", {{"SFPU_OP_CHAIN_0", "log_tile_init(); log_tile(0);"}}},
    {"tanh", {{"SFPU_OP_CHAIN_0", "tanh_tile_init(); tanh_tile(0);"}}},
    {"sign", {{"SFPU_OP_CHAIN_0", "sign_tile_init(); sign_tile(0);"}}},
    {"rsqrt", {{"SFPU_OP_CHAIN_0", "rsqrt_tile_init(); rsqrt_tile(0);"}}},
    {"mul_unary", {{"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); mul_unary_tile(0, 0x40000000u);"}}},  // 2.0f
    {"add_unary", {{"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); add_unary_tile(0, 0x3F800000u);"}}},  // 1.0f
    {"sub_unary", {{"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); sub_unary_tile(0, 0x3F000000u);"}}},  // 0.5f
    // The host passes the reciprocal: this divides by 4.
    {"div_unary", {{"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); div_unary_tile(0, 0x3E800000u);"}}},    // 0.25f
    {"rsub_unary", {{"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); rsub_unary_tile(0, 0x3F800000u);"}}},  // 1 - x
    // Same op, checked bit-exactly: on a 16-bit Dest rsub rounds to bf16 nearest-even, and the golden
    // bfloat16(1 - x) rounds the same way. A truncating kernel fails it.
    {"rsub_unary_rne",
     {{"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); rsub_unary_tile(0, 0x3F800000u);"}}},  // 1 - x
    {"rsub_tile",
     {{"SFPU_OP_RSUB_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "rsub_tile_init(); rsub_tile(0, 0x3F800000u);"}}},  // 1 - x
    {"square", {{"SFPU_OP_CHAIN_0", "square_tile_init(); square_tile(0);"}}},
    {"negative", {{"SFPU_OP_CHAIN_0", "negative_tile_init(); negative_tile(0);"}}},
    {"softplus",
     {{"SFPU_OP_CHAIN_0",
       "softplus_tile_init(); softplus_tile(0, /* beta */ 0x3F800000u, /* recip */0x3F800000u, /* threshold */ "
       "0x41A00000u);"}}},
    {"clamp", {{"SFPU_OP_CHAIN_0", "clamp_tile_init(); clamp_tile(0, 0xBF800000u, 0x3F800000u);"}}},  // [-1.0f, 1.0f]
    // Comparison-to-zero family (unary): result = 1.0f if predicate(x, 0) else 0.0f.
    {"eqz", {{"SFPU_OP_CHAIN_0", "eqz_tile_init(); eqz_tile(0);"}}},
    {"nez", {{"SFPU_OP_CHAIN_0", "nez_tile_init(); nez_tile(0);"}}},
    {"ltz", {{"SFPU_OP_CHAIN_0", "ltz_tile_init(); ltz_tile(0);"}}},
    {"gtz", {{"SFPU_OP_CHAIN_0", "gtz_tile_init(); gtz_tile(0);"}}},
    {"gez", {{"SFPU_OP_CHAIN_0", "gez_tile_init(); gez_tile(0);"}}},
    {"lez", {{"SFPU_OP_CHAIN_0", "lez_tile_init(); lez_tile(0);"}}},
    {"ceil", {{"SFPU_OP_CHAIN_0", "rounding_op_tile_init(); ceil_tile(0);"}}},
    {"floor", {{"SFPU_OP_CHAIN_0", "rounding_op_tile_init(); floor_tile(0);"}}},
    {"trunc", {{"SFPU_OP_CHAIN_0", "rounding_op_tile_init(); trunc_tile(0);"}}},
    {"frac", {{"SFPU_OP_CHAIN_0", "rounding_op_tile_init(); frac_tile(0);"}}},
    {"round", {{"SFPU_OP_CHAIN_0", "rounding_op_tile_init(); round_tile(0, 0 /* decimals */);"}}},
    // Scalars below match the tt-llk SFPU tests (tests/python_tests/helpers/sfpu_dispatch_constants.py).
    {"hardsigmoid",
     {{"SFPU_OP_ACTIVATIONS_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "hardsigmoid_tile_init(); hardsigmoid_tile(0);"}}},
    {"softsign",
     {{"SFPU_OP_ACTIVATIONS_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "softsign_tile_init(); softsign_tile(0);"}}},
    {"celu",
     {{"SFPU_OP_ACTIVATIONS_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "celu_tile_init(); celu_tile(0, 0x3F800000u, 0x3F800000u);"}}},  // alpha 1
    {"softshrink",
     {{"SFPU_OP_ACTIVATIONS_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "softshrink_tile_init(); softshrink_tile(0, 0x3F000000u);"}}},  // 0.5
    {"hardshrink",
     {{"SFPU_OP_ACTIVATIONS_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "hardshrink_tile_init(); hardshrink_tile(0, 0x3F000000u);"}}},  // 0.5
    {"elu", {{"SFPU_OP_CHAIN_0", "elu_tile_init(); elu_tile(0, 0x3F800000u);"}}},         // alpha 1
    {"selu",
     {{"SFPU_OP_SELU_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "selu_tile_init(); selu_tile(0, 0x3F867D5Fu, 0x3FD62D7Du);"}}},
    {"hardtanh",
     {{"SFPU_OP_HARDTANH_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "hardtanh_tile_init(); hardtanh_tile(0, 0xBF800000u, 0x3F800000u);"}}},
    {"erf", {{"SFPU_OP_CHAIN_0", "erf_tile_init(); erf_tile(0);"}}},
    {"erfc", {{"SFPU_OP_CHAIN_0", "erfc_tile_init(); erfc_tile(0);"}}},
    {"erfinv", {{"SFPU_OP_ERFINV_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "erfinv_tile_init(); erfinv_tile(0);"}}},
    {"cbrt", {{"SFPU_OP_CBRT_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "cbrt_tile_init(); cbrt_tile(0);"}}},
    {"i0", {{"SFPU_OP_I0_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "i0_tile_init(); i0_tile(0);"}}},
    {"i1", {{"SFPU_OP_I1_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "i1_tile_init(); i1_tile(0);"}}},
    {"identity", {{"SFPU_OP_IDENTITY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "identity_tile_init(); identity_tile(0);"}}},
    {"hardmish", {{"SFPU_OP_HARDMISH_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "hardmish_tile_init(); hardmish_tile(0);"}}},
    {"mish",
     {{"SFPU_OP_MISH_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "mish_tile_init<SFPU_OP_APPROX>(); mish_tile<SFPU_OP_APPROX>(0);"}}},
    {"isinf", {{"SFPU_OP_ISINF_ISNAN_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "isinf_tile_init(); isinf_tile(0);"}}},
    {"isposinf",
     {{"SFPU_OP_ISINF_ISNAN_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "isposinf_tile_init(); isposinf_tile(0);"}}},
    {"isneginf",
     {{"SFPU_OP_ISINF_ISNAN_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "isneginf_tile_init(); isneginf_tile(0);"}}},
    {"isnan", {{"SFPU_OP_ISINF_ISNAN_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "isnan_tile_init(); isnan_tile(0);"}}},
    {"isfinite",
     {{"SFPU_OP_ISINF_ISNAN_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "isfinite_tile_init(); isfinite_tile(0);"}}},
    {"lgamma_stirling",
     {{"SFPU_OP_LGAMMA_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "lgamma_stirling_tile_init(); lgamma_stirling_tile(0);"}}},
    {"digamma", {{"SFPU_OP_DIGAMMA_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "digamma_tile_init(); digamma_tile(0);"}}},
    // n = 1, scale = (-1)^(n+1) * n! = 1: trigamma.
    {"polygamma",
     {{"SFPU_OP_POLYGAMMA_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "polygamma_tile_init(); polygamma_tile(0, 0x3F800000u, 0x3F800000u);"}}},
    {"logical_not",
     {{"SFPU_OP_LOGICAL_NOT_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "logical_not_tile_init(); logical_not_tile<DataFormat::Float16_b>(0);"}}},
    {"prelu",
     {{"SFPU_OP_PRELU_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "prelu_tile_init(); prelu_tile(0, 0x3E800000u);"}}},  // slope 0.25
    {"rdiv",
     {{"SFPU_OP_RDIV_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "rdiv_tile_init(); rdiv_tile(0, 0x40000000u);"}}},  // 2 / x
    {"rpow",
     {{"SFPU_OP_RPOW_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "rpow_tile_init(); rpow_tile(0, 0x40000000u);"}}},  // 2 ** x
    {"fmod",
     {{"SFPU_OP_FMOD_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "fmod_tile_init(0x40000000u, 0x3F000000u); fmod_tile(0);"}}},  // fmod(x, 2)
    {"remainder",
     {{"SFPU_OP_REMAINDER_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "remainder_tile_init(0x40000000u, 0x3F000000u); remainder_tile(0);"}}},  // x mod 2
    {"tanh_derivative",
     {{"SFPU_OP_TANH_DERIVATIVE_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "tanh_derivative_tile_init(); tanh_derivative_tile(0);"}}},
    {"tanhshrink",
     {{"SFPU_OP_TANHSHRINK_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "tanhshrink_tile_init(); tanhshrink_tile(0);"}}},
    // x > 5 ? x : 10
    {"threshold",
     {{"SFPU_OP_THRESHOLD_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "threshold_tile_init(); threshold_tile(0, 0x40A00000u, 0x41200000u);"}}},
    {"xielu",
     {{"SFPU_OP_XIELU_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "xielu_tile_init(); xielu_tile(0, 0x3F800000u, 0x3F800000u);"}}},
    // beta = 5 and its reciprocal
    {"softcap",
     {{"SFPU_OP_SOFTCAP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "softcap_tile_init(); softcap_tile(0, 0x40A00000u, 0x3E4CCCCDu);"}}},
    {"unary_ne", {{"SFPU_OP_CHAIN_0", "unary_ne_tile_init(); unary_ne_tile(0, 0x3F000000u);"}}},  // vs 0.5
    {"unary_eq", {{"SFPU_OP_CHAIN_0", "unary_eq_tile_init(); unary_eq_tile(0, 0x3F000000u);"}}},
    {"unary_gt", {{"SFPU_OP_CHAIN_0", "unary_gt_tile_init(); unary_gt_tile(0, 0x3F000000u);"}}},
    {"unary_ge", {{"SFPU_OP_CHAIN_0", "unary_ge_tile_init(); unary_ge_tile(0, 0x3F000000u);"}}},
    {"unary_lt", {{"SFPU_OP_CHAIN_0", "unary_lt_tile_init(); unary_lt_tile(0, 0x3F000000u);"}}},
    {"unary_le", {{"SFPU_OP_CHAIN_0", "unary_le_tile_init(); unary_le_tile(0, 0x3F000000u);"}}},
    {"power", {{"SFPU_OP_CHAIN_0", "power_tile_init(); power_tile(0, 0x40000000u);"}}},  // x ** 2.0
    {"power_iterative", {{"SFPU_OP_CHAIN_0", "power_iterative_tile_init(); power_iterative_tile(0, 3u);"}}},
    {"exp2", {{"SFPU_OP_CHAIN_0", "exp2_tile_init(); exp2_tile(0);"}}},
    {"heaviside", {{"SFPU_OP_CHAIN_0", "heaviside_tile_init(); heaviside_tile(0, 0x3F000000u);"}}},  // 0.5 at 0
    {"expm1", {{"SFPU_OP_CHAIN_0", "expm1_tile_init(); expm1_tile(0);"}}},
    // expm1_tile's iteration count and vector mode; the lanes each writes are in sfpu_partial_tile_ops.
    {"expm1_r2", {{"SFPU_OP_CHAIN_0", "expm1_tile_init(); expm1_tile<false, DST_ACCUM_MODE, 2>(0, VectorMode::R);"}}},
    {"expm1_c8", {{"SFPU_OP_CHAIN_0", "expm1_tile_init(); expm1_tile<false, DST_ACCUM_MODE, 8>(0, VectorMode::C);"}}},
    {"expm1_r1", {{"SFPU_OP_CHAIN_0", "expm1_tile_init(); expm1_tile<false, DST_ACCUM_MODE, 1>(0, VectorMode::R);"}}},
    // rsqrt_tile and the binop-with-scalar ops with ITERATIONS and vector_mode: <op>_r2 is rows 0..3 of faces 0 and 1
    // (VectorMode::R, 2), <op>_n1 rows 0..3 of the even columns of face 0 (VectorMode::None, 1). They run their op's
    // golden and inputs (band_form_base); the lanes each writes are in sfpu_partial_tile_ops.
    {"rsqrt_r2",
     {{"SFPU_OP_CHAIN_0", "rsqrt_tile_init(); rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 2>(0, VectorMode::R);"}}},
    {"rsqrt_n1",
     {{"SFPU_OP_CHAIN_0",
       "rsqrt_tile_init(); rsqrt_tile<RsqrtMode::Default, DST_ACCUM_MODE, 1>(0, VectorMode::None);"}}},
    {"add_unary_r2",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); add_unary_tile<DST_ACCUM_MODE, 2>(0, 0x3F800000u, VectorMode::R);"}}},
    {"add_unary_n1",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); add_unary_tile<DST_ACCUM_MODE, 1>(0, 0x3F800000u, VectorMode::None);"}}},
    {"mul_unary_r2",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); mul_unary_tile<DST_ACCUM_MODE, 2>(0, 0x40000000u, VectorMode::R);"}}},
    {"mul_unary_n1",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); mul_unary_tile<DST_ACCUM_MODE, 1>(0, 0x40000000u, VectorMode::None);"}}},
    {"sub_unary_r2",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); sub_unary_tile<DST_ACCUM_MODE, 2>(0, 0x3F000000u, VectorMode::R);"}}},
    {"div_unary_r2",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); div_unary_tile<DST_ACCUM_MODE, 2>(0, 0x3E800000u, VectorMode::R);"}}},
    {"rsub_unary_r2",
     {{"SFPU_OP_CHAIN_0",
       "binop_with_scalar_tile_init(); rsub_unary_tile<DST_ACCUM_MODE, 2>(0, 0x3F800000u, VectorMode::R);"}}},
    // The rows forms of the binary and copy DEST ops (ITERATIONS and vector_mode, see eltwise_binary_sfpu.h): the
    // second operand is a copy of the input (add, mul) or its negation (sub, copy_dest) at DEST 1, the result goes
    // to DEST 0 in place; the lanes each form writes are in sfpu_partial_tile_ops, the rest keep the input. Names:
    // <op>_<rc|r|c><iterations>. copy_dest_int32_* runs the Int32 load/store path on the 32-bit DEST (a bit copy).
    {"add_binary_rc1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 1>(0, 1, 0, VectorMode::RC);"}}},
    {"add_binary_rc2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 2>(0, 1, 0, VectorMode::RC);"}}},
    {"add_binary_rc8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 8>(0, 1, 0, VectorMode::RC);"}}},
    {"add_binary_r1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 1>(0, 1, 0, VectorMode::R);"}}},
    {"add_binary_r2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 2>(0, 1, 0, VectorMode::R);"}}},
    {"add_binary_r8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 8>(0, 1, 0, VectorMode::R);"}}},
    {"add_binary_c1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 1>(0, 1, 0, VectorMode::C);"}}},
    {"add_binary_c2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 2>(0, 1, 0, VectorMode::C);"}}},
    {"add_binary_c8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); add_binary_tile_init(); add_binary_tile<ckernel::DstRoundingMode::Default, "
       "DST_ACCUM_MODE, 8>(0, 1, 0, VectorMode::C);"}}},
    {"sub_binary_rc1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 1>(0, 1, 0, VectorMode::RC);"}}},
    {"sub_binary_rc2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 2>(0, 1, 0, VectorMode::RC);"}}},
    {"sub_binary_rc8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 8>(0, 1, 0, VectorMode::RC);"}}},
    {"sub_binary_r1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 1>(0, 1, 0, VectorMode::R);"}}},
    {"sub_binary_r2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 2>(0, 1, 0, VectorMode::R);"}}},
    {"sub_binary_r8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 8>(0, 1, 0, VectorMode::R);"}}},
    {"sub_binary_c1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 1>(0, 1, 0, VectorMode::C);"}}},
    {"sub_binary_c2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 2>(0, 1, 0, VectorMode::C);"}}},
    {"sub_binary_c8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); sub_binary_tile_init(); "
       "sub_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 8>(0, 1, 0, VectorMode::C);"}}},
    {"mul_binary_rc1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 1>(0, 1, 0, "
       "VectorMode::RC);"}}},
    {"mul_binary_rc2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 2>(0, 1, 0, "
       "VectorMode::RC);"}}},
    {"mul_binary_rc8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 8>(0, 1, 0, "
       "VectorMode::RC);"}}},
    {"mul_binary_r1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 1>(0, 1, 0, "
       "VectorMode::R);"}}},
    {"mul_binary_r2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 2>(0, 1, 0, "
       "VectorMode::R);"}}},
    {"mul_binary_r8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 8>(0, 1, 0, "
       "VectorMode::R);"}}},
    {"mul_binary_c1",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 1>(0, 1, 0, "
       "VectorMode::C);"}}},
    {"mul_binary_c2",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 2>(0, 1, 0, "
       "VectorMode::C);"}}},
    {"mul_binary_c8",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); mul_binary_tile_init(); mul_binary_tile<DST_ACCUM_MODE, 8>(0, 1, 0, "
       "VectorMode::C);"}}},
    {"copy_dest_rc1",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 1>(1, 0, VectorMode::RC);"}}},
    {"copy_dest_rc2",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 2>(1, 0, VectorMode::RC);"}}},
    {"copy_dest_rc8",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 8>(1, 0, VectorMode::RC);"}}},
    {"copy_dest_r1",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 1>(1, 0, VectorMode::R);"}}},
    {"copy_dest_r2",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 2>(1, 0, VectorMode::R);"}}},
    {"copy_dest_r8",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 8>(1, 0, VectorMode::R);"}}},
    {"copy_dest_c1",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 1>(1, 0, VectorMode::C);"}}},
    {"copy_dest_c2",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 2>(1, 0, VectorMode::C);"}}},
    {"copy_dest_c8",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<(DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b), 8>(1, 0, VectorMode::C);"}}},
    {"copy_dest_int32_rc1",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 1>(1, 0, VectorMode::RC);"}}},
    {"copy_dest_int32_rc2",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 2>(1, 0, VectorMode::RC);"}}},
    {"copy_dest_int32_rc8",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 8>(1, 0, VectorMode::RC);"}}},
    {"copy_dest_int32_r1",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 1>(1, 0, VectorMode::R);"}}},
    {"copy_dest_int32_r2",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 2>(1, 0, VectorMode::R);"}}},
    {"copy_dest_int32_r8",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 8>(1, 0, VectorMode::R);"}}},
    {"copy_dest_int32_c1",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 1>(1, 0, VectorMode::C);"}}},
    {"copy_dest_int32_c2",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 2>(1, 0, VectorMode::C);"}}},
    {"copy_dest_int32_c8",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); negative_tile_init(); negative_tile(1); copy_dest_values_init(); "
       "copy_dest_values<DataFormat::Int32, 8>(1, 0, VectorMode::C);"}}},
    // Output at DEST 2, seeded with the input: rows 0..3 of faces 0 and 1 get 2x, everything else must stay the seed.
    {"add_binary_r2_seed",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_PACK_DST_INDEX", "2"},
      {"SFPU_OP_CHAIN_0",
       "copy_tile(in0_id, 0, 1); copy_tile(in0_id, 0, 2); add_binary_tile_init(); "
       "add_binary_tile<ckernel::DstRoundingMode::Default, DST_ACCUM_MODE, 2>(0, 1, 2, VectorMode::R);"}}},
    // The exact (fp32-accurate) exp on faces 0 and 2 only, the GDN decode kernel's form for a column tile.
    {"exp_exact_c", {{"SFPU_OP_CHAIN_0", "exp_tile_init<false>(); exp_tile<false>(0, VectorMode::C);"}}},
    // base_scale = 1 / ln(10): log10
    {"log_with_base", {{"SFPU_OP_CHAIN_0", "log_with_base_tile_init(); log_with_base_tile(0, 0x3EDE5BD9u);"}}},
    {"tiled_prod", {{"SFPU_OP_CHAIN_0", "tiled_prod_tile_init(); tiled_prod_tile(0);"}}},
    // tiled_prod must stay inside its tile: Dest tile 1 holds a second copy of the input while the op
    // runs on tile 0, and tile 1 is what gets packed, so it must come back unchanged.
    {"tiled_prod_next_tile",
     {{"SFPU_PACK_DST_INDEX", "1"},
      {"SFPU_OP_CHAIN_0", "copy_tile(in0_id, 0, 1); tiled_prod_tile_init(); tiled_prod_tile(0);"}}},
    {"alt_complex_rotate90", {{"SFPU_OP_CHAIN_0", "alt_complex_rotate90_tile_init(); alt_complex_rotate90_tile(0);"}}},
    {"abs", {{"SFPU_OP_CHAIN_0", "abs_tile_init(); abs_tile(0);"}}},
    {"signbit", {{"SFPU_OP_CHAIN_0", "signbit_tile_init(); signbit_tile(0);"}}},
    {"unary_max", {{"SFPU_OP_CHAIN_0", "unary_max_tile_init(); unary_max_tile(0, 0x3F000000u);"}}},  // max(x, 0.5)
    {"unary_min", {{"SFPU_OP_CHAIN_0", "unary_min_tile_init(); unary_min_tile(0, 0x3F000000u);"}}},  // min(x, 0.5)
    {"fill", {{"SFPU_OP_FILL_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "fill_tile_init(); fill_tile(0, 5.0f);"}}},
    // Trigonometry family (api/compute/eltwise_unary/trigonometry.h).
    {"sin", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "sin_tile_init(); sin_tile(0);"}}},
    {"cos", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "cos_tile_init(); cos_tile(0);"}}},
    {"tan", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "tan_tile_init(); tan_tile(0);"}}},
    {"asin", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "asin_tile_init(); asin_tile(0);"}}},
    {"acos", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "acos_tile_init(); acos_tile(0);"}}},
    {"atan", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "atan_tile_init(); atan_tile(0);"}}},
    {"sinh", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "sinh_tile_init(); sinh_tile(0);"}}},
    {"cosh", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "cosh_tile_init(); cosh_tile(0);"}}},
    {"asinh", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "asinh_tile_init(); asinh_tile(0);"}}},
    {"acosh", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "acosh_tile_init(); acosh_tile(0);"}}},
    {"atanh", {{"SFPU_OP_TRIG_FAMILY_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "atanh_tile_init(); atanh_tile(0);"}}},
};

// digamma / trigamma in double: recurrence up to x >= 6, then the asymptotic series.
double digamma(double x) {
    double result = 0.0;
    while (x < 6.0) {
        result -= 1.0 / x;
        x += 1.0;
    }
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    return result + std::log(x) - 0.5 * inv -
           inv2 * (1.0 / 12 - inv2 * (1.0 / 120 - inv2 * (1.0 / 252 - inv2 * (1.0 / 240 - inv2 / 132))));
}

double trigamma(double x) {
    double result = 0.0;
    while (x < 6.0) {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    return result + inv + 0.5 * inv2 + inv * inv2 * (1.0 / 6 - inv2 * (1.0 / 30 - inv2 * (1.0 / 42 - inv2 / 30)));
}

// Modified Bessel I_n(x) for n = 0, 1 by its power series; libc++ has no std::cyl_bessel_i.
double bessel_i(int order, double x) {
    const double q = 0.25 * x * x;
    double term = order == 0 ? 1.0 : 0.5 * x;
    double sum = term;
    for (int k = 1; k < 200 && std::fabs(term) > 1e-17 * std::fabs(sum); ++k) {
        term *= q / (k * (k + order));
        sum += term;
    }
    return sum;
}

// Ops whose result is exact (rounding, a 0 / 1 predicate, or a copied value), compared bit-exactly.
bool is_exact_unary_sfpu_op(const std::string& op_name) {
    return op_name == "ceil" || op_name == "floor" || op_name == "trunc" || op_name == "frac" || op_name == "round" ||
           op_name == "isinf" || op_name == "isposinf" || op_name == "isneginf" || op_name == "isnan" ||
           op_name == "isfinite" || op_name == "logical_not" || op_name == "heaviside" || op_name == "identity" ||
           op_name == "abs" || op_name == "fill" || op_name.starts_with("fill_rows_") ||
           op_name == "tiled_prod_next_tile" || op_name == "signbit" || op_name.starts_with("unary_") ||
           op_name.starts_with("add_binary") || op_name.starts_with("sub_binary") ||
           op_name.starts_with("mul_binary") || op_name.starts_with("copy_dest");
}

// Binary SFPU ops driven by `run_sfpu_binary_two_input_buffer`.
//
// Each entry maps an op name (the test parameter) to the kernel-side macro
// substitutions expanded by the SFPU binary compute kernel
// (`eltwise_sfpu_2_0.cpp`, Metal 2.0 dataflow-buffer based, SFPU_BINARY_OP):
//
//   * SFPU_OP_INIT_0  — runs once before the per-pair loop. Used to set up
//                       SFPU lookup tables / state (e.g. div reciprocal LUT).
//   * SFPU_OP_*_INCLUDE — the sfpu_split_includes.h define for the op's header.
//   * SFPU_OP_CHAIN_0 — runs once per (LHS, RHS) pair, inside an
//                       acquire/release section. By convention LHS lives at
//                       DST[0] and RHS at DST[1]; the result is written back
//                       to DST[0] so the packer reads from there.
//   * SFPU_PACK_DST_INDEX — optional; the DST index the packer reads instead of 0,
//                       for ops that write their result elsewhere (reshuffle_rows
//                       accumulates into DST[1]).
//
// To add a new binary SFPU op: add an entry here, add a matching arm in
// sfpu_binary_function() or get_binary_int_operation_result() for golden compute,
// and (if its valid input range differs from div) add an arm in generate_packed_sfpu_binary_inputs().
const map<std::string, std::map<std::string, std::string>> sfpu_binary_op_to_op_name = {
    {"div_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "div_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "div_binary_tile(0, 1, 0);"}}},
    {"mul_float",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "mul_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "mul_binary_tile(0, 1, 0);"}}},
    {"atan2",
     {{"SFPU_OP_BINARY_ATAN2_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "atan2_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "atan2_binary_tile(0, 1, 0);"}}},
    // add_int: Int8 L1 inputs are promoted to sign-magnitude Int32 in DEST via copy_tile + fp32_dest_acc;
    // add_int_tile<Int32> (sign-mag on Quasar via ARCH_QUASAR) then adds in sign-mag space. Result in DST[0].
    {"add_int",
     {{"SFPU_OP_BINARY_ADD_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "add_int_tile_init();"},
      {"SFPU_OP_CHAIN_0", "add_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"mul_int",
     {{"SFPU_OP_BINARY_MUL_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "mul_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "mul_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    // quant / requant / dequant: both operands are staged as raw 32-bit words in Int32 L1 tiles and
    // reach DEST unchanged through unpack-to-dest, which is what lets the kernel read operand A as
    // fp32 (quant) or int32 (requant / dequant) while operand B stays the fp32 scale. The zero point
    // is an fp32 bit pattern: 3.0f, which dequant takes negated per its init contract.
    {"quant",
     {{"SFPU_OP_BINARY_QUANT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "quant_tile_init(0x40400000u);"},
      {"SFPU_OP_CHAIN_0", "quant_tile(0, 1, 0);"}}},
    {"requant",
     {{"SFPU_OP_BINARY_QUANT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "requant_tile_init(0x40400000u);"},
      {"SFPU_OP_CHAIN_0", "requant_tile(0, 1, 0);"}}},
    // Same op with the second init argument in play: an output zero point of 2.0f, which the kernel
    // has to end up adding on top of the 3.0f zero point.
    {"requant_out_zero_point",
     {{"SFPU_OP_BINARY_QUANT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "requant_tile_init(0x40400000u, 0x40000000u);"},
      {"SFPU_OP_CHAIN_0", "requant_tile(0, 1, 0);"}}},
    {"dequant",
     {{"SFPU_OP_BINARY_QUANT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "dequant_tile_init(0xC0400000u);"},
      {"SFPU_OP_CHAIN_0", "dequant_tile(0, 1, 0);"}}},
    // mul_int_sm_shift23: sign * ((|a| * |b|) >> 23), the requant rescale. Its operands need more than 23 bits,
    // so they are Int32 L1 tiles unpacked to DEST (is_int32_binary_sfpu_op), in either DEST encoding.
    {"mul_int_sm_shift23",
     {{"SFPU_OP_BINARY_MUL_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "mul_int_tile_sm_and_shift23_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "mul_int_tile_sm_and_shift23<DataFormat::Int32>(0, 1, 0);"}}},
    {"mul_int_sm_shift23_smag",
     {{"SFPU_OP_BINARY_MUL_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "mul_int_tile_sm_and_shift23_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "mul_int_tile_sm_and_shift23<DataFormat::Int32, true>(0, 1, 0);"}}},
    {"gt_int",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "gt_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "gt_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    // Native Int32 compares: two's-complement Int32 L1 operands, negatives included, reach a 32-bit Dest through
    // unpack-to-dest (is_int32_binary_sfpu_op). Result 1 / 0 as Int32 in DST[0].
    {"lt_int32",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "lt_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "lt_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"le_int32",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "le_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "le_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"gt_int32",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "gt_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "gt_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"ge_int32",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "ge_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "ge_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"eq_int32",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "eq_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "eq_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"ne_int32",
     {{"SFPU_OP_BINARY_GT_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "ne_int_tile_init<DataFormat::Int32>();"},
      {"SFPU_OP_CHAIN_0", "ne_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    // Float compares and rsub (is_exact_float_binary_op), on a 16-bit and a 32-bit Dest: bf16 whole-number operands,
    // the compares with planted +-0, NaN and inf lanes; results are exact.
    {"eq_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "eq_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "eq_binary_tile(0, 1, 0);"}}},
    {"ne_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "ne_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "ne_binary_tile(0, 1, 0);"}}},
    {"lt_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "lt_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "lt_binary_tile(0, 1, 0);"}}},
    {"gt_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "gt_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "gt_binary_tile(0, 1, 0);"}}},
    {"le_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "le_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "le_binary_tile(0, 1, 0);"}}},
    {"ge_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "ge_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "ge_binary_tile(0, 1, 0);"}}},
    // DST[1] - DST[0]
    {"rsub_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "rsub_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "rsub_binary_tile(0, 1, 0);"}}},
    // The NearestEven form is the one binary_ng emits for bf16 ttnn.rsub.
    {"rsub_binary_rne",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "rsub_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "rsub_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);"}}},
    {"binary_max",
     {{"SFPU_OP_BINARY_MAX_MIN_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_max_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_max_tile(0, 1, 0);"}}},
    {"binary_min",
     {{"SFPU_OP_BINARY_MAX_MIN_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_min_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_min_tile(0, 1, 0);"}}},
    {"binary_max_int32",
     {{"SFPU_OP_BINARY_MAX_MIN_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_max_int32_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_max_int32_tile(0, 1, 0);"}}},
    {"binary_min_int32",
     {{"SFPU_OP_BINARY_MAX_MIN_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_min_int32_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_min_int32_tile(0, 1, 0);"}}},
    {"copy_dest",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "copy_dest_values_init();"},
      {"SFPU_OP_CHAIN_0", "copy_dest_values<DataFormat::Float16_b>(1, 0);"}}},
    {"copy_dest_int",
     {{"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "copy_dest_values_init();"},
      {"SFPU_OP_CHAIN_0", "copy_dest_values<DataFormat::Int32>(1, 0);"}}},
    // The integer ops below ride the Int8 -> sign-magnitude Int32 Dest path with non-negative operands,
    // where sign-magnitude and two's complement agree (their kernels assume two's complement).
    {"power_binary",
     {{"SFPU_OP_BINARY_DIV_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "power_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "power_binary_tile(0, 1, 0);"}}},
    {"fmod_binary",
     {{"SFPU_OP_BINARY_FMOD_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "fmod_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "fmod_binary_tile(0, 1, 0);"}}},
    {"remainder_binary",
     {{"SFPU_OP_BINARY_REMAINDER_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "remainder_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "remainder_binary_tile(0, 1, 0);"}}},
    // RHS carries exp(-x), computed on the host.
    {"logsigmoid",
     {{"SFPU_OP_LOGSIGMOID_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "logsigmoid_tile_init();"},
      {"SFPU_OP_CHAIN_0", "logsigmoid_tile(0, 1, 0);"}}},
    // torch defaults: rtol 1e-5, atol 1e-8
    {"isclose",
     {{"SFPU_OP_BINARY_ISCLOSE_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "isclose_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "isclose_binary_tile(0, 1, 0, 0x3727C5ACu, 0x322BCC77u);"}}},
    {"clamped_silu_glu",
     {{"SFPU_OP_CLAMPED_SILU_GLU_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "clamped_silu_glu_tile_init();"},
      {"SFPU_OP_CHAIN_0", "clamped_silu_glu_tile(0, 1, 0);"}}},
    {"situ_glu",
     {{"SFPU_OP_SITU_GLU_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "situ_glu_tile_init();"},
      {"SFPU_OP_CHAIN_0", "situ_glu_tile(0, 1, 0);"}}},
    // mask tile at DST[0] + 1
    {"mask",
     {{"SFPU_OP_MASK_INCLUDE", "1"}, {"SFPU_OP_INIT_0", "mask_tile_init();"}, {"SFPU_OP_CHAIN_0", "mask_tile(0, 1);"}}},
    {"mask_posinf",
     {{"SFPU_OP_MASK_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "mask_tile_init();"},
      {"SFPU_OP_CHAIN_0", "mask_posinf_tile(0, 1);"}}},
    // RHS carries log(x) (x >= 0.5 here), computed on the host.
    {"lgamma_stirling_float",
     {{"SFPU_OP_LGAMMA_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "lgamma_stirling_float_tile_init();"},
      {"SFPU_OP_CHAIN_0", "lgamma_stirling_float_tile(0, 1, 0);"}}},
    // Float32 in a 32-bit Dest, bf16 in L1.
    {"add_top_row",
     {{"SFPU_OP_COMPUTE_KERNEL_API_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_add_top_row_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_add_top_row<DataFormat::Float32>(0, 1, 0);"}}},
    // Integer ops.
    {"add_top_row_int32",
     {{"SFPU_OP_COMPUTE_KERNEL_API_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_add_top_row_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_add_top_row<DataFormat::Int32>(0, 1, 0);"}}},
    {"div_int32_floor",
     {{"SFPU_OP_BINARY_DIV_INT32_FLOOR_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "div_int32_floor_tile_init();"},
      {"SFPU_OP_CHAIN_0", "div_int32_floor_tile(0, 1, 0);"}}},
    {"div_int32_trunc",
     {{"SFPU_OP_BINARY_DIV_INT32_FLOOR_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "div_int32_trunc_tile_init();"},
      {"SFPU_OP_CHAIN_0", "div_int32_trunc_tile(0, 1, 0);"}}},
    // int32 / int32 -> Float32 result.
    {"div_int32",
     {{"SFPU_OP_BINARY_DIV_INT32_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "div_int32_tile_init();"},
      {"SFPU_OP_CHAIN_0", "div_int32_tile(0, 1, 0);"}}},
    {"fmod_int32",
     {{"SFPU_OP_BINARY_FMOD_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "fmod_int32_tile_init();"},
      {"SFPU_OP_CHAIN_0", "fmod_int32_tile(0, 1, 0);"}}},
    {"remainder_int32",
     {{"SFPU_OP_BINARY_REMAINDER_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "remainder_int32_tile_init();"},
      {"SFPU_OP_CHAIN_0", "remainder_int32_tile(0, 1, 0);"}}},
    {"bitwise_and_binary",
     {{"SFPU_OP_BINARY_BITWISE_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_bitwise_tile_init();"},
      {"SFPU_OP_CHAIN_0", "bitwise_and_binary_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"bitwise_or_binary",
     {{"SFPU_OP_BINARY_BITWISE_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_bitwise_tile_init();"},
      {"SFPU_OP_CHAIN_0", "bitwise_or_binary_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"bitwise_xor_binary",
     {{"SFPU_OP_BINARY_BITWISE_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_bitwise_tile_init();"},
      {"SFPU_OP_CHAIN_0", "bitwise_xor_binary_tile<DataFormat::Int32>(0, 1, 0);"}}},
    // DST[1] - DST[0]
    {"rsub_int",
     {{"SFPU_OP_BINARY_SUB_INT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "rsub_int_tile_init();"},
      {"SFPU_OP_CHAIN_0", "rsub_int_tile<DataFormat::Int32>(0, 1, 0);"}}},
    // DST[0] += DST[0 + 1]
    {"sfpu_add_int",
     {{"SFPU_OP_INT_SUM_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_sum_int_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_add_int(0, 1);"}}},
    {"int_mask",
     {{"SFPU_OP_MASK_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "mask_tile_init();"},
      {"SFPU_OP_CHAIN_0", "mask_tile(0, 1, DataFormat::Int32);"}}},
    // DST[0] shifted by DST[1]; an amount outside [0, 32) gives 0.
    {"left_shift_binary",
     {{"SFPU_OP_BINARY_SHIFT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_shift_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_left_shift_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"right_shift_binary",
     {{"SFPU_OP_BINARY_SHIFT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_shift_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_right_shift_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"logical_right_shift_binary",
     {{"SFPU_OP_BINARY_SHIFT_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "binary_shift_tile_init();"},
      {"SFPU_OP_CHAIN_0", "binary_logical_right_shift_tile<DataFormat::Int32>(0, 1, 0);"}}},
    {"logaddexp_binary",
     {{"SFPU_OP_BINARY_LOGADDEXP_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "logaddexp_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "logaddexp_binary_tile(0, 1, 0);"}}},
    {"logaddexp2_binary",
     {{"SFPU_OP_BINARY_LOGADDEXP_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "logaddexp2_binary_tile_init();"},
      {"SFPU_OP_CHAIN_0", "logaddexp2_binary_tile(0, 1, 0);"}}},
    // DST[1] += DST[0]'s rows, each scattered to the row its mask byte names; the chain, which carries
    // the mask's L1 address, is set in run_sfpu_binary_two_input_buffer.
    {"reshuffle_rows",
     {{"SFPU_OP_RESHUFFLE_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "reshuffle_rows_tile_init();"},
      {"SFPU_PACK_DST_INDEX", "1"}}},
    {"gcd",
     {{"SFPU_OP_BINARY_GCD_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "gcd_tile_init();"},
      {"SFPU_OP_CHAIN_0", "gcd_tile(0, 1, 0);"}}},
    {"lcm",
     {{"SFPU_OP_BINARY_LCM_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "lcm_tile_init();"},
      {"SFPU_OP_CHAIN_0", "lcm_tile(0, 1, 0);"}}},
    // DST[0] op= broadcast of DST[1]'s column 0 (col) or row 0 (row), in a 32-bit Dest.
    {"sfpu_add_bcast_col",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_add_bcast_col_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_add_bcast_col(0, 1);"}}},
    {"sfpu_sub_bcast_col",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_sub_bcast_col_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_sub_bcast_col(0, 1);"}}},
    {"sfpu_mul_bcast_col",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_mul_bcast_col_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_mul_bcast_col(0, 1);"}}},
    {"sfpu_add_bcast_row",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_add_bcast_row_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_add_bcast_row(0, 1);"}}},
    {"sfpu_sub_bcast_row",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_sub_bcast_row_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_sub_bcast_row(0, 1);"}}},
    {"sfpu_mul_bcast_row",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_mul_bcast_row_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_mul_bcast_row(0, 1);"}}},
    // The templated sfpu_bcast_init / sfpu_bcast front end.
    {"sfpu_bcast_col_sub",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_bcast_init<BroadcastType::COL>();"},
      {"SFPU_OP_CHAIN_0", "sfpu_bcast<BroadcastType::COL, EltwiseBinaryType::ELWSUB>(0, 1);"}}},
    // Chains. One init serves both binops, so a call that ran a stale recording of the previous binop fails.
    {"sfpu_bcast_col_add_mul",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_bcast_col_init();"},
      {"SFPU_OP_CHAIN_0", "sfpu_add_bcast_col(0, 1); sfpu_mul_bcast_col(0, 1);"}}},
    // ROW clobbers the LREG6 mask and replay slots that COL uses, so the dim switches re-init (BH/WH need it).
    {"sfpu_bcast_col_row_col_add",
     {{"SFPU_OP_BINARY_BCAST_INCLUDE", "1"},
      {"SFPU_OP_INIT_0", "sfpu_bcast_col_init();"},
      {"SFPU_OP_CHAIN_0",
       "sfpu_add_bcast_col(0, 1); sfpu_bcast_row_init(); sfpu_add_bcast_row(0, 1); sfpu_bcast_col_init(); "
       "sfpu_add_bcast_col(0, 1);"}}},
};

// ---- Tile-layout ops (goldens mirror the tt-llk SFPU tests' UnarySFPUGolden) --------------------
//
// L1 holds tiles in face order; these goldens are written in (row, col) of the 32x32 tile, as the
// tt-llk ones are, so map between the two.
inline size_t tile_order_index(size_t row, size_t col) {
    const size_t face = (row / 16) * 2 + (col / 16);
    return face * 256 + (row % 16) * 16 + (col % 16);
}

// SFPU binary broadcast ops: the steps each applies in order to the LHS, broadcasting the RHS's
// column 0 (COL) or row 0 (ROW).
enum class BcastBinop { ADD, SUB, MUL };
enum class BcastDim { COL, ROW };

struct SfpuBcastStep {
    BcastBinop binop;
    BcastDim dim;
};

const std::map<std::string, std::vector<SfpuBcastStep>> sfpu_bcast_op_steps = {
    {"sfpu_add_bcast_col", {{BcastBinop::ADD, BcastDim::COL}}},
    {"sfpu_sub_bcast_col", {{BcastBinop::SUB, BcastDim::COL}}},
    {"sfpu_mul_bcast_col", {{BcastBinop::MUL, BcastDim::COL}}},
    {"sfpu_add_bcast_row", {{BcastBinop::ADD, BcastDim::ROW}}},
    {"sfpu_sub_bcast_row", {{BcastBinop::SUB, BcastDim::ROW}}},
    {"sfpu_mul_bcast_row", {{BcastBinop::MUL, BcastDim::ROW}}},
    {"sfpu_bcast_col_sub", {{BcastBinop::SUB, BcastDim::COL}}},
    {"sfpu_bcast_col_add_mul", {{BcastBinop::ADD, BcastDim::COL}, {BcastBinop::MUL, BcastDim::COL}}},
    {"sfpu_bcast_col_row_col_add",
     {{BcastBinop::ADD, BcastDim::COL}, {BcastBinop::ADD, BcastDim::ROW}, {BcastBinop::ADD, BcastDim::COL}}},
};

bool is_sfpu_bcast_op(const std::string& op_name) { return sfpu_bcast_op_steps.contains(op_name); }

float sfpu_bcast_binop(BcastBinop binop, float lhs, float rhs) {
    switch (binop) {
        case BcastBinop::ADD: return lhs + rhs;
        case BcastBinop::SUB: return lhs - rhs;
        case BcastBinop::MUL: return lhs * rhs;
    }
    TT_THROW("Unsupported sfpu bcast binop in test");
}

// reshuffle_rows: byte r of the mask is the row that input row r is added to; 0xFF skips the row, and so does
// any other target past row 31 (row 10 here). Rows 1 and 2 share a target, so it accumulates both.
std::array<uint8_t, 32> reshuffle_rows_mask() {
    std::array<uint8_t, 32> mask{};
    for (size_t r = 0; r < mask.size(); ++r) {
        mask[r] = r % 5 == 4 ? 0xFF : static_cast<uint8_t>((r * 13 + 5) % 32);
    }
    mask[2] = mask[1];
    mask[10] = 40;
    return mask;
}

std::vector<bfloat16> reshuffle_rows_golden(const std::vector<bfloat16>& in, const std::vector<bfloat16>& acc) {
    const auto mask = reshuffle_rows_mask();
    std::vector<bfloat16> out = acc;
    for (size_t base = 0; base < in.size(); base += 1024) {
        for (size_t r = 0; r < 32; ++r) {
            if (mask[r] >= 32) {
                continue;
            }
            for (size_t c = 0; c < 32; ++c) {
                const size_t dst = base + tile_order_index(mask[r], c);
                out[dst] =
                    bfloat16(static_cast<float>(out[dst]) + static_cast<float>(in[base + tile_order_index(r, c)]));
            }
        }
    }
    return out;
}

// Ops that move values across the tile, so their golden works on whole tiles.
bool is_tile_layout_sfpu_op(const std::string& op_name) {
    return op_name == "tiled_prod" || op_name == "tiled_prod_next_tile" || op_name == "alt_complex_rotate90";
}

// One 1024-element tile, face order in and out. `store` rounds a value the way Dest holds it.
std::vector<float> tile_layout_golden(
    const std::string& op_name, const std::vector<float>& tile, const std::function<float(float)>& store) {
    std::vector<float> out = tile;
    const auto at = [&](size_t row, size_t col) -> float& { return out[tile_order_index(row, col)]; };
    if (op_name == "alt_complex_rotate90") {
        for (size_t row = 0; row < 32; ++row) {
            for (size_t col = 0; col < 32; col += 2) {
                const float re = tile[tile_order_index(row, col)], im = tile[tile_order_index(row, col + 1)];
                at(row, col) = -im;
                at(row, col + 1) = re;
            }
        }
        return out;
    }
    if (op_name == "tiled_prod") {
        // One call per tile: every SFPU lane (row r of each 4-row group, column 2c + parity) keeps one
        // running product over its 8 values per face through faces 0-3, storing each partial product.
        // The product is carried in a register across faces, so nothing is stored outside the tile.
        const auto position = [](size_t face, size_t step, size_t lane_row, size_t lane_col) {
            return std::pair{16 * (face / 2) + 4 * (step / 2) + lane_row, 16 * (face % 2) + 2 * lane_col + (step & 1)};
        };
        for (size_t lane_row = 0; lane_row < 4; ++lane_row) {
            for (size_t lane_col = 0; lane_col < 8; ++lane_col) {
                float product = 1.0f;
                for (size_t face = 0; face < 4; ++face) {
                    for (size_t step = 0; step < 8; ++step) {
                        const auto [row, col] = position(face, step, lane_row, lane_col);
                        product = product * at(row, col);
                        at(row, col) = store(product);
                    }
                }
            }
        }
        return out;
    }
    if (op_name == "tiled_prod_next_tile") {
        // The packed tile is the untouched neighbour (Dest tile 1), i.e. the input itself.
        return out;
    }
    TT_THROW("Unsupported layout op_name in test");
}

// Integer layout ops on Int32 in Dest.
std::vector<int32_t> int_tile_layout_golden(const std::string& op_name, const std::vector<int32_t>& tile) {
    std::vector<int32_t> out = tile;
    const auto in = [&](size_t row, size_t col) { return static_cast<int64_t>(tile[tile_order_index(row, col)]); };
    if (op_name == "sum_int_col") {
        // Row r = 0..3 of every column becomes the sum of rows r, r+4, ..., r+28.
        for (size_t row = 0; row < 4; ++row) {
            for (size_t col = 0; col < 32; ++col) {
                int64_t sum = 0;
                for (size_t r = row; r < 32; r += 4) {
                    sum += in(r, col);
                }
                out[tile_order_index(row, col)] = static_cast<int32_t>(sum);
            }
        }
        return out;
    }
    if (op_name == "sum_int_row") {
        // Even column 2c < 16 of every row becomes x[2c] + x[2c+1] + x[2c+16] + x[2c+17].
        for (size_t row = 0; row < 32; ++row) {
            for (size_t col = 0; col < 16; col += 2) {
                out[tile_order_index(row, col)] =
                    static_cast<int32_t>(in(row, col) + in(row, col + 1) + in(row, col + 16) + in(row, col + 17));
            }
        }
        return out;
    }
    TT_THROW("Unsupported int layout op_name in test");
}

// ---- Int32 unary ops ------------------------------------------------------------------------------
//
// Int8 L1 (non-negative, so sign-magnitude == two's complement) copied into a 32-bit Dest, Int32 out.
// Scalars match the tt-llk SFPU tests.
// The int32 max/min scalar, shared by the device chains and the golden. Inputs stay non-negative: Int8
// promotes to sign-magnitude in Dest, while unary_max/min_int32_tile expect two's complement (native Int32).
constexpr int32_t unary_max_min_int32_scalar = 64;
const std::string unary_max_min_int32_scalar_arg =
    std::to_string(static_cast<uint32_t>(unary_max_min_int32_scalar)) + "u";

// Negative comparand of the unary_*_int32 compares, passed as its two's-complement word.
constexpr int32_t unary_comp_int32_scalar = -3;
const std::string unary_comp_int32_scalar_arg = std::to_string(static_cast<uint32_t>(unary_comp_int32_scalar)) + "u";

const map<std::string, std::map<std::string, std::string>> sfpu_int32_unary_op_to_op_name = {
    {"bitwise_and",
     {{"SFPU_OP_BITWISE_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "bitwise_and_tile_init(); bitwise_and_tile<DataFormat::Int32>(0, 0x70FF00F5u);"}}},
    {"bitwise_or",
     {{"SFPU_OP_BITWISE_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "bitwise_or_tile_init(); bitwise_or_tile<DataFormat::Int32>(0, 0x70FF00F5u);"}}},
    {"bitwise_xor",
     {{"SFPU_OP_BITWISE_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "bitwise_xor_tile_init(); bitwise_xor_tile<DataFormat::Int32>(0, 0x70FF00F5u);"}}},
    {"left_shift",
     {{"SFPU_OP_SHIFT_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "left_shift_tile_init(); left_shift_tile<DataFormat::Int32>(0, 3u);"}}},
    {"right_shift",
     {{"SFPU_OP_SHIFT_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "right_shift_tile_init(); right_shift_tile<DataFormat::Int32>(0, 3u);"}}},
    {"rsub_unary_int32",
     {{"SFPU_OP_RSUB_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "rsub_unary_int32_tile_init(); rsub_unary_int32_tile(0, 0x7FFFFFFFu);"}}},
    // Inputs are non-negative and both results stay non-negative, so Dest's integer encoding does not matter.
    {"add_unary_int32",
     {{"SFPU_OP_BINOP_WITH_SCALAR_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); add_unary_tile_int32(0, 1000u);"}}},
    // x - (-5): a negative scalar keeps the result non-negative.
    {"sub_unary_int32",
     {{"SFPU_OP_BINOP_WITH_SCALAR_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "binop_with_scalar_tile_init(); sub_unary_tile_int32(0, 0xFFFFFFFBu);"}}},
    {"logical_not_int32",
     {{"SFPU_OP_LOGICAL_NOT_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "logical_not_tile_init(); logical_not_tile<DataFormat::Int32>(0);"}}},
    {"sum_int_col",
     {{"SFPU_OP_INT_SUM_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "sfpu_sum_int_init(); sfpu_sum_int_col(0);"}}},
    {"sum_int_row",
     {{"SFPU_OP_INT_SUM_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "sfpu_sum_int_init(); sfpu_sum_int_row(0);"}}},
    {"abs_int32",
     {{"SFPU_OP_COMPUTE_KERNEL_API_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "abs_tile_init(); abs_tile_int32(0);"}}},
    {"fill_int32",
     {{"SFPU_OP_FILL_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "fill_tile_init(); fill_tile_int<DataFormat::Int32>(0, 5u);"}}},
    {"signbit_int32",
     {{"SFPU_OP_COMPUTE_KERNEL_API_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "signbit_tile_int32_init(); signbit_tile_int32(0);"}}},
    {"unary_max_int32",
     {{"SFPU_OP_COMPUTE_KERNEL_API_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "unary_max_int32_tile_init(); unary_max_int32_tile(0, " + unary_max_min_int32_scalar_arg + ");"}}},
    {"unary_min_int32",
     {{"SFPU_OP_COMPUTE_KERNEL_API_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "unary_min_int32_tile_init(); unary_min_int32_tile(0, " + unary_max_min_int32_scalar_arg + ");"}}},
    // Native Int32 (two's complement, negatives included) through unpack-to-dest: is_native_int32_unary_op.
    {"eqz_int32", {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "eqz_tile_init(); eqz_tile_int32(0);"}}},
    {"nez_int32", {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "nez_tile_init(); nez_tile_int32(0);"}}},
    {"gtz_int32", {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "gtz_tile_init(); gtz_tile_int32(0);"}}},
    {"gez_int32", {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "gez_tile_init(); gez_tile_int32(0);"}}},
    {"ltz_int32", {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "ltz_tile_init(); ltz_tile_int32(0);"}}},
    {"lez_int32", {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "lez_tile_init(); lez_tile_int32(0);"}}},
    {"unary_eq_int32",
     {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "unary_eq_tile_init(); unary_eq_tile_int32(0, " + unary_comp_int32_scalar_arg + ");"}}},
    {"unary_ne_int32",
     {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "unary_ne_tile_init(); unary_ne_tile_int32(0, " + unary_comp_int32_scalar_arg + ");"}}},
    {"unary_gt_int32",
     {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "unary_gt_tile_init(); unary_gt_tile_int32(0, " + unary_comp_int32_scalar_arg + ");"}}},
    {"unary_ge_int32",
     {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "unary_ge_tile_init(); unary_ge_tile_int32(0, " + unary_comp_int32_scalar_arg + ");"}}},
    {"unary_lt_int32",
     {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "unary_lt_tile_init(); unary_lt_tile_int32(0, " + unary_comp_int32_scalar_arg + ");"}}},
    {"unary_le_int32",
     {{"SFPU_OP_UNARY_COMP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "unary_le_tile_init(); unary_le_tile_int32(0, " + unary_comp_int32_scalar_arg + ");"}}},
};

// Int32 unary ops that also see negative inputs: the sign bit sits at bit 31 in both
// sign-magnitude and two's complement, so the result does not depend on Dest's integer encoding.
bool is_signed_int32_unary_op(const std::string& op_name) { return op_name == "signbit_int32"; }

// Native Int32 unary ops: two's-complement Int32 L1 input with negative values, routed to a 32-bit Dest
// through unpack-to-dest, Int32 out.
bool is_native_int32_unary_op(const std::string& op_name) {
    return op_name == "eqz_int32" || op_name == "nez_int32" || op_name == "gtz_int32" || op_name == "gez_int32" ||
           op_name == "ltz_int32" || op_name == "lez_int32" || op_name == "unary_eq_int32" ||
           op_name == "unary_ne_int32" || op_name == "unary_gt_int32" || op_name == "unary_ge_int32" ||
           op_name == "unary_lt_int32" || op_name == "unary_le_int32";
}

// Two's-complement Int32 values on both sides of zero, with the extremes planted first and zero / the
// unary_*_int32 comparand recurring so every compare sees its tie.
vector<uint32_t> generate_int32_unary_inputs(const unsigned int numel, const int seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(-1000, 1000);
    constexpr int32_t planted[] = {
        std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int32_t>::max(),
        0,
        -1,
        1,
        unary_comp_int32_scalar,
        unary_comp_int32_scalar - 1,
        unary_comp_int32_scalar + 1};
    vector<uint32_t> out(numel);
    for (size_t i = 0; i < numel; ++i) {
        int32_t v = dist(rng);
        if (i < std::size(planted)) {
            v = planted[i];
        } else if (i % 8 == 3) {
            v = 0;
        } else if (i % 8 == 7) {
            v = unary_comp_int32_scalar;
        }
        out[i] = std::bit_cast<uint32_t>(v);
    }
    return out;
}

int32_t native_int32_unary_result(const std::string& op_name, int32_t x) {
    constexpr int32_t s = unary_comp_int32_scalar;
    if (op_name == "eqz_int32") {
        return x == 0 ? 1 : 0;
    }
    if (op_name == "nez_int32") {
        return x != 0 ? 1 : 0;
    }
    if (op_name == "gtz_int32") {
        return x > 0 ? 1 : 0;
    }
    if (op_name == "gez_int32") {
        return x >= 0 ? 1 : 0;
    }
    if (op_name == "ltz_int32") {
        return x < 0 ? 1 : 0;
    }
    if (op_name == "lez_int32") {
        return x <= 0 ? 1 : 0;
    }
    if (op_name == "unary_eq_int32") {
        return x == s ? 1 : 0;
    }
    if (op_name == "unary_ne_int32") {
        return x != s ? 1 : 0;
    }
    if (op_name == "unary_gt_int32") {
        return x > s ? 1 : 0;
    }
    if (op_name == "unary_ge_int32") {
        return x >= s ? 1 : 0;
    }
    if (op_name == "unary_lt_int32") {
        return x < s ? 1 : 0;
    }
    if (op_name == "unary_le_int32") {
        return x <= s ? 1 : 0;
    }
    TT_THROW("Unsupported native Int32 unary op_name in test");
}

int32_t int32_unary_result(const std::string& op_name, int32_t x) {
    if (op_name == "bitwise_and") {
        return x & 0x70FF00F5;
    }
    if (op_name == "bitwise_or") {
        return x | 0x70FF00F5;
    }
    if (op_name == "bitwise_xor") {
        return x ^ 0x70FF00F5;
    }
    if (op_name == "left_shift") {
        return x << 3;
    }
    if (op_name == "right_shift") {
        return x >> 3;
    }
    if (op_name == "rsub_unary_int32") {
        return 0x7FFFFFFF - x;
    }
    if (op_name == "add_unary_int32") {
        return x + 1000;
    }
    if (op_name == "sub_unary_int32") {
        return x + 5;
    }
    if (op_name == "logical_not_int32") {
        return x == 0 ? 1 : 0;
    }
    if (op_name == "abs_int32") {
        return x < 0 ? -x : x;
    }
    if (op_name == "fill_int32") {
        return 5;
    }
    if (op_name == "signbit_int32") {
        return x < 0 ? 1 : 0;
    }
    if (op_name == "unary_max_int32") {
        return std::max(x, unary_max_min_int32_scalar);
    }
    if (op_name == "unary_min_int32") {
        return std::min(x, unary_max_min_int32_scalar);
    }
    TT_THROW("Unsupported int unary op_name in test");
}

// Int8 binary ops whose operands stay non-negative (see generate_non_negative_int8_binary_inputs).
bool is_binary_shift_op(const std::string& op_name) {
    return op_name == "left_shift_binary" || op_name == "right_shift_binary" || op_name == "logical_right_shift_binary";
}

bool is_non_negative_int8_binary_op(const std::string& op_name) {
    return op_name == "add_top_row_int32" || op_name == "div_int32_floor" || op_name == "div_int32_trunc" ||
           op_name == "div_int32" || op_name == "fmod_int32" || op_name == "remainder_int32" ||
           op_name == "bitwise_and_binary" || op_name == "bitwise_or_binary" || op_name == "bitwise_xor_binary" ||
           op_name == "rsub_int" || op_name == "sfpu_add_int" || op_name == "int_mask" || op_name == "gcd" ||
           op_name == "lcm" || is_binary_shift_op(op_name);
}

// Rows 0-3 of faces 0 and 1 in tile order: what sfpu_add_top_row writes (see ckernel_sfpu_add_top_row.h).
bool is_add_top_row_element(size_t element_in_tile) {
    return element_in_tile < 64 || (element_in_tile >= 256 && element_in_tile < 320);
}

// Unary ops that write only part of the tile: the faces their vector mode visits (R: 0 and 1, C: 0 and 2)
// and the SFPU iterations they run per face.
// clang-format off
const std::map<std::string, std::pair<std::array<bool, 4>, size_t>> sfpu_partial_tile_ops = {
    {"expm1_r2", {{true, true, false, false}, 2}},
    {"expm1_c8", {{true, false, true, false}, 8}},
    {"expm1_r1", {{true, true, false, false}, 1}},
    {"rsqrt_r2", {{true, true, false, false}, 2}},
    {"add_unary_r2", {{true, true, false, false}, 2}},
    {"mul_unary_r2", {{true, true, false, false}, 2}},
    {"sub_unary_r2", {{true, true, false, false}, 2}},
    {"div_unary_r2", {{true, true, false, false}, 2}},
    {"rsub_unary_r2", {{true, true, false, false}, 2}},
    {"rsqrt_n1", {{true, false, false, false}, 1}},
    {"add_unary_n1", {{true, false, false, false}, 1}},
    {"mul_unary_n1", {{true, false, false, false}, 1}},
    {"add_binary_rc1", {{true, true, true, true}, 1}},
    {"add_binary_rc2", {{true, true, true, true}, 2}},
    {"add_binary_rc8", {{true, true, true, true}, 8}},
    {"add_binary_r1", {{true, true, false, false}, 1}},
    {"add_binary_r2", {{true, true, false, false}, 2}},
    {"add_binary_r8", {{true, true, false, false}, 8}},
    {"add_binary_c1", {{true, false, true, false}, 1}},
    {"add_binary_c2", {{true, false, true, false}, 2}},
    {"add_binary_c8", {{true, false, true, false}, 8}},
    {"sub_binary_rc1", {{true, true, true, true}, 1}},
    {"sub_binary_rc2", {{true, true, true, true}, 2}},
    {"sub_binary_rc8", {{true, true, true, true}, 8}},
    {"sub_binary_r1", {{true, true, false, false}, 1}},
    {"sub_binary_r2", {{true, true, false, false}, 2}},
    {"sub_binary_r8", {{true, true, false, false}, 8}},
    {"sub_binary_c1", {{true, false, true, false}, 1}},
    {"sub_binary_c2", {{true, false, true, false}, 2}},
    {"sub_binary_c8", {{true, false, true, false}, 8}},
    {"mul_binary_rc1", {{true, true, true, true}, 1}},
    {"mul_binary_rc2", {{true, true, true, true}, 2}},
    {"mul_binary_rc8", {{true, true, true, true}, 8}},
    {"mul_binary_r1", {{true, true, false, false}, 1}},
    {"mul_binary_r2", {{true, true, false, false}, 2}},
    {"mul_binary_r8", {{true, true, false, false}, 8}},
    {"mul_binary_c1", {{true, false, true, false}, 1}},
    {"mul_binary_c2", {{true, false, true, false}, 2}},
    {"mul_binary_c8", {{true, false, true, false}, 8}},
    {"copy_dest_rc1", {{true, true, true, true}, 1}},
    {"copy_dest_rc2", {{true, true, true, true}, 2}},
    {"copy_dest_rc8", {{true, true, true, true}, 8}},
    {"copy_dest_r1", {{true, true, false, false}, 1}},
    {"copy_dest_r2", {{true, true, false, false}, 2}},
    {"copy_dest_r8", {{true, true, false, false}, 8}},
    {"copy_dest_c1", {{true, false, true, false}, 1}},
    {"copy_dest_c2", {{true, false, true, false}, 2}},
    {"copy_dest_c8", {{true, false, true, false}, 8}},
    {"copy_dest_int32_rc1", {{true, true, true, true}, 1}},
    {"copy_dest_int32_rc2", {{true, true, true, true}, 2}},
    {"copy_dest_int32_rc8", {{true, true, true, true}, 8}},
    {"copy_dest_int32_r1", {{true, true, false, false}, 1}},
    {"copy_dest_int32_r2", {{true, true, false, false}, 2}},
    {"copy_dest_int32_r8", {{true, true, false, false}, 8}},
    {"copy_dest_int32_c1", {{true, false, true, false}, 1}},
    {"copy_dest_int32_c2", {{true, false, true, false}, 2}},
    {"copy_dest_int32_c8", {{true, false, true, false}, 8}},
    {"add_binary_r2_seed", {{true, true, false, false}, 2}},
    {"exp_exact_c", {{true, false, true, false}, 8}},
};
// clang-format on

bool is_partial_tile_sfpu_op(const std::string& op_name) { return sfpu_partial_tile_ops.contains(op_name); }

// Iteration k of a face writes face rows 4*(k/2)..4*(k/2)+3, even columns for even k and odd for odd k (the
// lane map of tiled_prod's golden), so face element (row, col) is written by iteration 2*(row/4) + col%2.
bool is_written_by_partial_tile_op(const std::string& op_name, size_t element_in_tile) {
    const auto& [faces, iterations] = sfpu_partial_tile_ops.at(op_name);
    const size_t row = (element_in_tile % 256) / 16, col = element_in_tile % 16;
    return faces[element_in_tile / 256] && 2 * (row / 4) + col % 2 < iterations;
}

// The op whose golden and inputs a band form of rsqrt_tile or a binop-with-scalar op (<op>_r2, <op>_n1) uses; any
// other name is its own base.
std::string band_form_base(const std::string& op_name) {
    for (const char* base : {"rsqrt", "add_unary", "sub_unary", "mul_unary", "div_unary", "rsub_unary"}) {
        if (op_name == std::string(base) + "_r2" || op_name == std::string(base) + "_n1") {
            return base;
        }
    }
    return op_name;
}

// fill_rows_tile: the chain fill_rows_{begin}_{end}_{tag} fills tile rows [begin, end) with the tag's value (v5 = 5.0,
// v0 = 0.0, vn0 = -0.0, vnan = the quiet NaN) and leaves every other row as the input. Begins and ends sit on and off
// the 4-row band edges; every ordered pair runs with 5.0, and the edge pairs of the tile and of a band also with the
// special values and through the compile-time form fill_rows_tile<begin, end> (tag v5ct). The chain's kernel defines
// come from sfpu_defines_of, not sfpu_op_to_op_name.
struct RowRangeCase {
    uint32_t begin, end;
    uint32_t value_bits;
    bool ct = false;  // the template form, the rows as constants
};
const std::map<std::string, RowRangeCase> sfpu_row_range_ops = [] {
    std::map<std::string, RowRangeCase> cases;
    constexpr uint32_t kFive = 0x40a00000u;
    const auto name = [](uint32_t b, uint32_t e, const char* tag) {
        return "fill_rows_" + std::to_string(b) + "_" + std::to_string(e) + "_" + tag;
    };
    for (uint32_t b : {0u, 1u, 2u, 3u, 4u, 15u, 16u, 17u, 31u, 32u}) {
        for (uint32_t e : {0u, 1u, 2u, 3u, 4u, 15u, 16u, 17u, 31u, 32u}) {
            if (b < e) {
                cases[name(b, e, "v5")] = {b, e, kFive};
            }
        }
    }
    const std::vector<std::pair<uint32_t, uint32_t>> edge_pairs = {
        {0u, 32u}, {1u, 16u}, {3u, 17u}, {15u, 32u}, {0u, 1u}, {31u, 32u}};
    for (const auto& [b, e] : edge_pairs) {
        cases[name(b, e, "v0")] = {b, e, 0u};
        cases[name(b, e, "vn0")] = {b, e, 0x80000000u};
        cases[name(b, e, "vnan")] = {b, e, 0x7fc00000u};
        cases[name(b, e, "v5ct")] = {b, e, kFive, true};
    }
    return cases;
}();
bool is_row_range_sfpu_op(const std::string& op_name) { return sfpu_row_range_ops.contains(op_name); }
// The tile row of a face-ordered element: faces 0 and 1 hold rows 0..15, faces 2 and 3 rows 16..31.
bool is_written_by_row_range_op(const std::string& op_name, size_t element_in_tile) {
    const auto& c = sfpu_row_range_ops.at(op_name);
    const size_t row = (element_in_tile / 512) * 16 + (element_in_tile % 256) / 16;
    return c.begin <= row && row < c.end;
}
// The kernel defines of a chain: generated for the fill_rows cases, sfpu_op_to_op_name for everything else.
std::map<std::string, std::string> sfpu_defines_of(const std::string& op_name) {
    if (const auto it = sfpu_row_range_ops.find(op_name); it != sfpu_row_range_ops.end()) {
        const auto& c = it->second;
        const std::string value = "__builtin_bit_cast(float, " + std::to_string(c.value_bits) + "u)";
        const std::string call =
            c.ct ? "fill_rows_tile<" + std::to_string(c.begin) + ", " + std::to_string(c.end) + ">(0, " + value + ");"
                 : "fill_rows_tile(0, " + std::to_string(c.begin) + ", " + std::to_string(c.end) + ", " + value + ");";
        return {{"SFPU_OP_FILL_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "fill_tile_init(); " + call}};
    }
    return sfpu_op_to_op_name.at(op_name);
}
// The whole-tile fill of the same value: what the device writes for it (through the SFPU store and the packer a NaN
// arrives in L1 as +inf and -0.0 as +0.0, on a 16-bit and a 32-bit Dest alike), the golden of the filled rows.
std::map<std::string, std::string> fill_rows_reference_defines(const std::string& op_name) {
    const auto& c = sfpu_row_range_ops.at(op_name);
    return {
        {"SFPU_OP_FILL_INCLUDE", "1"},
        {"SFPU_OP_CHAIN_0", "fill_tile_init(); fill_tile_bitcast(0, " + std::to_string(c.value_bits) + "u);"}};
}
std::vector<std::tuple<size_t, std::string>> fill_rows_test_params() {
    std::vector<std::tuple<size_t, std::string>> params;
    params.reserve(sfpu_row_range_ops.size());
    for (const auto& [op_name, c] : sfpu_row_range_ops) {
        params.emplace_back(1, op_name);
    }
    return params;
}

// Non-negative Int8 operands, packed four per word (sign bit clear, so sign-magnitude == value).
// Divisors stay >= 1; rsub_int keeps RHS >= LHS so the result is non-negative too.
std::pair<vector<uint32_t>, vector<uint32_t>> generate_non_negative_int8_binary_inputs(
    const unsigned int numel, const std::string& op_name, const int seed) {
    std::mt19937 rng(seed);
    const bool divides = op_name.starts_with("div_int32") || op_name == "fmod_int32" || op_name == "remainder_int32";
    const bool masks = op_name == "int_mask";
    const bool is_rsub = op_name == "rsub_int";
    int rhs_min = is_rsub ? 64 : 0;
    if (divides) {
        rhs_min = 1;
    }
    std::uniform_int_distribution<int> lhs_dist(0, is_rsub ? 63 : 127);
    std::uniform_int_distribution<int> rhs_dist(rhs_min, masks ? 1 : 127);
    // Shift amounts: [0, 24] keeps 127 << amount below 2**31, so the result stays non-negative; one
    // lane in eight takes an out-of-range amount in [32, 127], which gives 0.
    std::uniform_int_distribution<int> shift_dist(0, 24);
    std::uniform_int_distribution<int> out_of_range_shift_dist(32, 127);
    const bool shifts = is_binary_shift_op(op_name);
    const size_t words = (numel + 3) / 4;
    vector<uint32_t> lhs(words, 0), rhs(words, 0);
    for (size_t i = 0; i < numel; ++i) {
        lhs[i / 4] |= static_cast<uint32_t>(lhs_dist(rng)) << (8 * (i % 4));
        int rhs_value = 0;
        if (!shifts) {
            rhs_value = rhs_dist(rng);
        } else if (i % 8 == 7) {
            rhs_value = out_of_range_shift_dist(rng);
        } else {
            rhs_value = shift_dist(rng);
        }
        rhs[i / 4] |= static_cast<uint32_t>(rhs_value) << (8 * (i % 4));
    }
    return {lhs, rhs};
}

bool is_int8_binary_sfpu_op(const std::string& op_name) {
    return is_non_negative_int8_binary_op(op_name) or (op_name == "add_int") or (op_name == "mul_int") or
           (op_name == "gt_int") or (op_name == "binary_max_int32") or (op_name == "binary_min_int32") or
           (op_name == "copy_dest_int");
}

// mul_int_sm_shift23 in its two DEST encodings. The _smag variant stages sign-magnitude words in L1, which
// unpack-to-dest copies through unchanged.
bool is_int32_sm_shift23_op(const std::string& op_name) {
    return op_name == "mul_int_sm_shift23" || op_name == "mul_int_sm_shift23_smag";
}

// Native Int32 binary ops: two's-complement Int32 L1 operands with negative values, routed to a 32-bit Dest
// through unpack-to-dest, Int32 out. Golden: int32_binary_result, or the sm_shift23 golden for that op.
bool is_int32_binary_sfpu_op(const std::string& op_name) {
    return op_name == "lt_int32" || op_name == "le_int32" || op_name == "gt_int32" || op_name == "ge_int32" ||
           op_name == "eq_int32" || op_name == "ne_int32" || is_int32_sm_shift23_op(op_name);
}

bool is_float_compare_binary_op(const std::string& op_name) {
    return op_name == "eq_binary" || op_name == "ne_binary" || op_name == "lt_binary" || op_name == "gt_binary" ||
           op_name == "le_binary" || op_name == "ge_binary";
}

// bf16 ops with whole-number operands: their goldens are exact on a 16-bit and a 32-bit Dest.
bool is_exact_float_binary_op(const std::string& op_name) {
    return is_float_compare_binary_op(op_name) || op_name == "rsub_binary";
}

// Whole numbers in [-8, 8] with ties on every fourth lane; the compares also get +-0, NaN and inf lanes.
std::pair<vector<uint32_t>, vector<uint32_t>> generate_fp32_dest_float_binary_inputs(
    const unsigned int numel, const std::string& op_name, const int seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(-8, 8);
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr std::pair<float, float> specials[] = {
        {0.0f, -0.0f}, {-0.0f, 0.0f}, {nan, 1.0f}, {1.0f, nan}, {nan, nan}, {inf, inf}, {-inf, inf}, {inf, -inf}};
    vector<bfloat16> lhs(numel), rhs(numel);
    for (size_t i = 0; i < numel; ++i) {
        float a = static_cast<float>(dist(rng));
        float b = static_cast<float>(dist(rng));
        if (is_float_compare_binary_op(op_name) && i < std::size(specials)) {
            a = specials[i].first;
            b = specials[i].second;
        } else if (i % 4 == 3) {
            b = a;
        }
        lhs[i] = bfloat16(a);
        rhs[i] = bfloat16(b);
    }
    return {pack_vector<uint32_t, bfloat16>(lhs), pack_vector<uint32_t, bfloat16>(rhs)};
}

// Two's-complement Int32 operand pairs: a band on both sides of zero, with the extremes, zero and equal pairs
// planted first so every compare sees ties, sign changes and the differences that overflow.
std::pair<vector<uint32_t>, vector<uint32_t>> generate_int32_binary_inputs(const unsigned int numel, const int seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(-1000, 1000);
    constexpr int32_t int_min = std::numeric_limits<int32_t>::min();
    constexpr int32_t int_max = std::numeric_limits<int32_t>::max();
    constexpr std::pair<int32_t, int32_t> planted[] = {
        {int_min, int_max},
        {int_max, int_min},
        {int_min, int_min},
        {int_max, int_max},
        {int_min, 0},
        {0, int_min},
        {int_min, -1},
        {-1, int_min},
        {-1, 0},
        {0, -1},
        {-1, -1},
        {0, 0},
        {-1, 1},
        {1, -1}};
    vector<uint32_t> lhs(numel), rhs(numel);
    for (size_t i = 0; i < numel; ++i) {
        int32_t a = dist(rng);
        int32_t b = dist(rng);
        if (i < std::size(planted)) {
            a = planted[i].first;
            b = planted[i].second;
        } else if (i % 4 == 3) {
            b = a;
        }
        lhs[i] = std::bit_cast<uint32_t>(a);
        rhs[i] = std::bit_cast<uint32_t>(b);
    }
    return {lhs, rhs};
}

int32_t int32_binary_result(const std::string& op_name, int32_t lhs, int32_t rhs) {
    if (op_name == "lt_int32") {
        return lhs < rhs ? 1 : 0;
    }
    if (op_name == "le_int32") {
        return lhs <= rhs ? 1 : 0;
    }
    if (op_name == "gt_int32") {
        return lhs > rhs ? 1 : 0;
    }
    if (op_name == "ge_int32") {
        return lhs >= rhs ? 1 : 0;
    }
    if (op_name == "eq_int32") {
        return lhs == rhs ? 1 : 0;
    }
    if (op_name == "ne_int32") {
        return lhs != rhs ? 1 : 0;
    }
    TT_THROW("Unsupported int32 binary op_name in test");
}

// mul_int_sm_shift23 operands and results as (negative, magnitude), in the op's DEST encoding.
struct SignMagnitude {
    bool negative;
    uint32_t magnitude;
};

SignMagnitude decode_int32(uint32_t word, bool sign_magnitude) {
    if (sign_magnitude) {
        return {(word >> 31) != 0, word & 0x7FFFFFFFu};
    }
    const auto value = std::bit_cast<int32_t>(word);
    return {value < 0, static_cast<uint32_t>(std::abs(static_cast<int64_t>(value)))};
}

uint32_t encode_int32(SignMagnitude v, bool sign_magnitude) {
    if (sign_magnitude) {
        return (v.negative ? 0x80000000u : 0u) | v.magnitude;
    }
    const auto magnitude = static_cast<int64_t>(v.magnitude);
    return std::bit_cast<uint32_t>(static_cast<int32_t>(v.negative ? -magnitude : magnitude));
}

// Exact sign * ((|a| * |b|) >> 23) wherever the contract holds (|y| < 2^23). Outside it, the kernel's own sum of
// 23-bit partial products, which never forms a_hi * b_hi and keeps only the low 23 bits of each cross product.
std::vector<uint32_t> compute_packed_int32_sm_shift23_golden(
    const std::vector<uint32_t>& packed_lhs, const std::vector<uint32_t>& packed_rhs, bool sign_magnitude) {
    constexpr uint64_t low23 = (1u << 23) - 1;
    std::vector<uint32_t> packed_golden(packed_lhs.size());
    for (size_t i = 0; i < packed_lhs.size(); ++i) {
        const SignMagnitude a = decode_int32(packed_lhs[i], sign_magnitude);
        const SignMagnitude b = decode_int32(packed_rhs[i], sign_magnitude);
        const uint64_t ma = a.magnitude;
        const uint64_t mb = b.magnitude;
        uint64_t magnitude = (ma * mb) >> 23;
        if (magnitude >= (1u << 23)) {
            magnitude = (((ma & low23) * (mb & low23)) >> 23) + (((ma >> 23) * (mb & low23)) & low23) +
                        (((ma & low23) * (mb >> 23)) & low23);
        }
        const bool negative = (a.negative != b.negative) && magnitude != 0;
        packed_golden[i] = encode_int32({negative, static_cast<uint32_t>(magnitude)}, sign_magnitude);
    }
    return packed_golden;
}

// Random lanes cycle through the three regimes that stay inside the contract: both magnitudes below 2^23, then a
// wide LHS against an RHS below 2^15 (exercises a_hi * b_lo), then the mirror (a_lo * b_hi). Planted lanes come first.
std::pair<vector<uint32_t>, vector<uint32_t>> generate_int32_sm_shift23_inputs(
    const unsigned int numel, bool sign_magnitude, const int seed) {
    constexpr uint32_t int_max = std::numeric_limits<int32_t>::max();
    constexpr uint32_t below_2_23 = (1u << 23) - 1;
    constexpr uint32_t below_2_15 = (1u << 15) - 1;
    // {negative, magnitude} pairs. Zero results with mixed signs must come back +0; a negative zero operand only
    // exists in sign-magnitude and decays to 0 in two's complement. The last two are deliberately out of range.
    constexpr std::pair<SignMagnitude, SignMagnitude> planted[] = {
        {{false, 0}, {false, 5}},
        {{false, 0}, {true, 5}},
        {{true, 0}, {false, 5}},
        {{true, 0}, {true, 0}},
        {{true, 1}, {false, 1}},
        {{true, 1u << 12}, {false, 1u << 10}},
        {{false, below_2_23}, {true, below_2_23}},
        {{true, below_2_23}, {true, below_2_23}},
        {{false, int_max}, {true, 1}},
        {{true, int_max}, {false, below_2_15}},
        {{false, below_2_15}, {true, int_max}},
        {{false, int_max}, {false, int_max}},
        {{true, int_max}, {false, int_max}},
    };
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> narrow(0, below_2_23);
    std::uniform_int_distribution<uint32_t> wide(1u << 23, int_max);
    std::uniform_int_distribution<uint32_t> small(0, below_2_15);
    std::bernoulli_distribution negative(0.5);

    vector<uint32_t> lhs(numel), rhs(numel);
    for (unsigned int i = 0; i < numel; ++i) {
        SignMagnitude a{negative(rng), 0};
        SignMagnitude b{negative(rng), 0};
        switch (i % 3) {
            case 0:
                a.magnitude = narrow(rng);
                b.magnitude = narrow(rng);
                break;
            case 1:
                a.magnitude = wide(rng);
                b.magnitude = small(rng);
                break;
            default:
                a.magnitude = small(rng);
                b.magnitude = wide(rng);
                break;
        }
        if (i < std::size(planted)) {
            std::tie(a, b) = planted[i];
        }
        lhs[i] = encode_int32(a, sign_magnitude);
        rhs[i] = encode_int32(b, sign_magnitude);
    }
    return {lhs, rhs};
}

std::vector<uint32_t> compute_packed_int32_binary_golden(
    const std::vector<uint32_t>& packed_lhs, const std::vector<uint32_t>& packed_rhs, const std::string& op_name) {
    TT_FATAL(packed_lhs.size() == packed_rhs.size(), "lhs/rhs packed size mismatch");
    if (is_int32_sm_shift23_op(op_name)) {
        return compute_packed_int32_sm_shift23_golden(packed_lhs, packed_rhs, op_name == "mul_int_sm_shift23_smag");
    }
    std::vector<uint32_t> packed_golden(packed_lhs.size());
    for (size_t i = 0; i < packed_lhs.size(); ++i) {
        packed_golden[i] = std::bit_cast<uint32_t>(
            int32_binary_result(op_name, std::bit_cast<int32_t>(packed_lhs[i]), std::bit_cast<int32_t>(packed_rhs[i])));
    }
    return packed_golden;
}

// Quant-family binary ops: both operands are raw 32-bit words that unpack-to-dest moves into a
// 32-bit DEST bit for bit, so the kernel sees the fp32 / int32 values the host staged.
bool is_quant_binary_sfpu_op(const std::string& op_name) {
    return op_name == "quant" || op_name == "requant" || op_name == "requant_out_zero_point" || op_name == "dequant";
}

// The zero point quant_tile_init / requant_tile_init / dequant_tile_init are given (3.0f).
// requant_out_zero_point also passes 2.0f, which the kernel adds after rounding.
float quant_zero_point(const std::string& /*op_name*/) { return 3.0f; }

float quant_out_zero_point(const std::string& op_name) { return op_name == "requant_out_zero_point" ? 2.0f : 0.0f; }

// Full int8 range. The kernel rounds to nearest even, then saturates.
constexpr int32_t quant_out_min = -128;
constexpr int32_t quant_out_max = 127;

// Values fed to the rounder that are worth pinning down: both ends of the clamp with the ties
// either side of them, the ties around zero, and the small negatives whose magnitude rounds to
// zero. Uniform sampling essentially never lands on an exact .5, so without these a kernel that
// rounded ties away from zero instead of to even would pass. The zero point shifts the final
// result off these bounds, so saturation itself is covered by the random bulk, whose products
// reach several hundred either way.
constexpr float quant_edge_case_values[] = {
    -129.0f, -128.5f, -128.25f, -128.0f, -127.75f, -127.5f, -127.25f, -127.0f, -126.5f, -1.5f,
    -1.0f,   -0.75f,  -0.5f,    -0.25f,  0.0f,     0.25f,   0.5f,     0.75f,   1.0f,    1.5f,
    126.5f,  127.0f,  127.25f,  127.5f,  127.75f,  128.0f,  128.25f,  128.5f,  129.0f,
};

// Scalar golden for the unary SFPU ops, computed in float. Both the bf16 and
// the Float32 paths share this: bf16 wraps the result in bfloat16,
// Float32 consumes it directly. Keeping the math in one place is what lets the
// two data-format paths stay in sync.
float sfpu_function(const std::string& op_name, float input) {
    if (const std::string base = band_form_base(op_name); base != op_name) {
        return sfpu_function(base, input);
    }
    const double d = input;  // for the goldens computed in double
    if (op_name == "datacopy") {
        return input;
    }
    // The rows forms of the binary / copy DEST ops: x + x, x - (-x), x * x (inputs with exact squares), -x copied.
    if (op_name.starts_with("add_binary") || op_name.starts_with("sub_binary")) {
        return input + input;
    }
    if (op_name.starts_with("mul_binary")) {
        return input * input;
    }
    if (op_name.starts_with("copy_dest")) {
        return -input;
    }
    if (op_name == "exp_exact_c") {
        return std::exp(input);
    }
    if (op_name == "relu") {
        return fmaxf(input, 0.0f);
    }
    if (op_name == "abs") {
        return std::fabs(input);
    }
    if (op_name == "fill") {
        return 5.0f;
    }
    if (op_name.starts_with("fill_rows_")) {
        return std::bit_cast<float>(sfpu_row_range_ops.at(op_name).value_bits);
    }
    if (op_name == "relu_min") {
        return fmaxf(input, 5.1f);
    }
    if (op_name == "relu_max") {
        return fmaxf(0.0f, fminf(input, 5.1f));
    }
    if (op_name == "exponential") {
        return std::exp(input);
    }
    if (op_name == "reciprocal") {
        return 1 / input;
    }
    if (op_name == "gelu") {
        static constexpr float alpha = M_2_SQRTPI * M_SQRT1_2;
        auto x3 = input * input * input;
        return input * 0.5 * (1.0 + tanhf(alpha * (input + 0.044715 * x3)));
    }
    if (op_name == "gelu_accurate") {
        // In double: erf(x/sqrt(2)) tends to -1 in the negative tail, so 1 + erf cancels. Computed
        // in float the golden is already 1.8% off at x = -4.84, past this op's 1% rtol.
        const double x = input;
        return static_cast<float>(0.5 * x * (1.0 + erf(x * M_SQRT1_2)));
    }
    if (op_name == "sqrt") {
        return sqrtf(input);
    }
    if (op_name == "sigmoid") {
        return 1 / (1 + std::exp(-input));
    }
    if (op_name == "silu") {
        return input / (1 + std::exp(-input));
    }
    if (op_name == "log") {
        return logf(input);
    }
    if (op_name == "tanh") {
        return std::tanh(input);
    }
    if (op_name == "rsqrt") {
        return 1.0f / sqrtf(input);
    }
    if (op_name == "sign") {
        return static_cast<float>((input > 0.0f) - (input < 0.0f));
    }
    if (op_name == "mul_unary") {
        return bfloat16(static_cast<float>(input) * 2.0f);
    }
    if (op_name == "add_unary") {
        return bfloat16(static_cast<float>(input) + 1.0f);
    }
    if (op_name == "sub_unary") {
        return bfloat16(static_cast<float>(input) - 0.5f);
    }
    if (op_name == "div_unary") {
        return bfloat16(static_cast<float>(input) / 4.0f);
    }
    if (op_name == "rsub_unary" || op_name == "rsub_unary_rne" || op_name == "rsub_tile") {
        // bfloat16(float) rounds to nearest even.
        return bfloat16(1.0f - static_cast<float>(input));
    }
    if (op_name == "square") {
        return bfloat16(static_cast<float>(input) * static_cast<float>(input));
    }
    if (op_name == "negative") {
        return -input;
    }
    if (op_name == "softplus") {
        return (input > 20.0f) ? input : std::log1p(std::exp(input));
    }
    if (op_name == "clamp") {
        return std::clamp(input, -1.0f, 1.0f);
    }
    if (op_name == "eqz") {
        return bfloat16(static_cast<float>(input) == 0.0f ? 1.0f : 0.0f);
    }
    if (op_name == "nez") {
        return bfloat16(static_cast<float>(input) != 0.0f ? 1.0f : 0.0f);
    }
    if (op_name == "ltz") {
        return bfloat16(static_cast<float>(input) < 0.0f ? 1.0f : 0.0f);
    }
    if (op_name == "gtz") {
        return bfloat16(static_cast<float>(input) > 0.0f ? 1.0f : 0.0f);
    }
    if (op_name == "gez") {
        return bfloat16(static_cast<float>(input) >= 0.0f ? 1.0f : 0.0f);
    }
    if (op_name == "lez") {
        return bfloat16(static_cast<float>(input) <= 0.0f ? 1.0f : 0.0f);
    }
    if (op_name == "ceil") {
        return std::ceil(input);
    }
    if (op_name == "floor") {
        return std::floor(input);
    }
    if (op_name == "trunc") {
        return std::trunc(input);
    }
    if (op_name == "frac") {
        return input - std::trunc(input);
    }
    if (op_name == "round") {
        // Round-half-to-even (matches _round_even_). std::round is away-from-zero.
        return std::nearbyint(input);
    }
    if (op_name == "hardsigmoid") {
        return std::clamp(input / 6.0f + 0.5f, 0.0f, 1.0f);
    }
    if (op_name == "softsign") {
        return input / (1.0f + std::fabs(input));
    }
    if (op_name == "celu" || op_name == "elu") {
        return input > 0.0f ? input : static_cast<float>(std::expm1(d));
    }
    if (op_name == "softshrink") {
        if (input > 0.5f) {
            return input - 0.5f;
        }
        return input < -0.5f ? input + 0.5f : 0.0f;
    }
    if (op_name == "hardshrink") {
        return std::fabs(input) > 0.5f ? input : 0.0f;
    }
    if (op_name == "selu") {
        constexpr double scale = 1.0507009873554805, alpha = 1.6732632423543772;
        return static_cast<float>(scale * (input > 0.0f ? d : alpha * std::expm1(d)));
    }
    if (op_name == "hardtanh") {
        return std::clamp(input, -1.0f, 1.0f);
    }
    if (op_name == "erf") {
        return static_cast<float>(std::erf(d));
    }
    if (op_name == "erfc") {
        return static_cast<float>(std::erfc(d));
    }
    if (op_name == "erfinv") {
        // Newton on erf(y) = x from a rough start; |x| < 1 here.
        double y = 0.0;
        for (int i = 0; i < 60; ++i) {
            y -= (std::erf(y) - d) / (M_2_SQRTPI * std::exp(-y * y));
        }
        return static_cast<float>(y);
    }
    if (op_name == "cbrt") {
        return std::cbrt(input);
    }
    if (op_name == "i0") {
        return static_cast<float>(bessel_i(0, std::fabs(d)));
    }
    if (op_name == "i1") {
        return static_cast<float>(bessel_i(1, d));
    }
    if (op_name == "identity") {
        return input;
    }
    if (op_name == "hardmish") {
        return input * std::clamp(0.5f * input + 1.0f, 0.0f, 1.0f);
    }
    if (op_name == "mish") {
        return static_cast<float>(d * std::tanh(std::log1p(std::exp(d))));
    }
    if (op_name == "isinf") {
        return std::isinf(input) ? 1.0f : 0.0f;
    }
    if (op_name == "isposinf") {
        return (std::isinf(input) && input > 0.0f) ? 1.0f : 0.0f;
    }
    if (op_name == "isneginf") {
        return (std::isinf(input) && input < 0.0f) ? 1.0f : 0.0f;
    }
    if (op_name == "isnan") {
        return std::isnan(input) ? 1.0f : 0.0f;
    }
    if (op_name == "isfinite") {
        return std::isfinite(input) ? 1.0f : 0.0f;
    }
    if (op_name == "lgamma_stirling") {
        return static_cast<float>(std::lgamma(d));
    }
    if (op_name == "digamma") {
        return static_cast<float>(digamma(d));
    }
    if (op_name == "polygamma") {
        return static_cast<float>(trigamma(d));
    }
    if (op_name == "logical_not") {
        return input == 0.0f ? 1.0f : 0.0f;
    }
    if (op_name == "prelu") {
        return input >= 0.0f ? input : 0.25f * input;
    }
    if (op_name == "rdiv") {
        return 2.0f / input;
    }
    if (op_name == "rpow") {
        return static_cast<float>(std::exp2(d));
    }
    if (op_name == "fmod") {
        return static_cast<float>(std::fmod(d, 2.0));
    }
    if (op_name == "remainder") {
        return static_cast<float>(d - 2.0 * std::floor(d / 2.0));
    }
    if (op_name == "tanh_derivative") {
        const double t = std::tanh(d);
        return static_cast<float>(1.0 - t * t);
    }
    if (op_name == "tanhshrink") {
        return static_cast<float>(d - std::tanh(d));
    }
    if (op_name == "threshold") {
        return input > 5.0f ? input : 10.0f;
    }
    if (op_name == "xielu") {
        // alpha_p = alpha_n = 1, beta = 0.5 (the kernel's fixed beta).
        return static_cast<float>(input > 0.0f ? d * d + 0.5 * d : std::expm1(d) - d + 0.5 * d);
    }
    if (op_name == "softcap") {
        return static_cast<float>(5.0 * std::tanh(d / 5.0));
    }
    if (op_name == "sin") {
        return static_cast<float>(std::sin(d));
    }
    if (op_name == "cos") {
        return static_cast<float>(std::cos(d));
    }
    if (op_name == "tan") {
        return static_cast<float>(std::tan(d));
    }
    if (op_name == "asin") {
        return static_cast<float>(std::asin(d));
    }
    if (op_name == "acos") {
        return static_cast<float>(std::acos(d));
    }
    if (op_name == "atan") {
        return static_cast<float>(std::atan(d));
    }
    if (op_name == "sinh") {
        return static_cast<float>(std::sinh(d));
    }
    if (op_name == "cosh") {
        return static_cast<float>(std::cosh(d));
    }
    if (op_name == "asinh") {
        return static_cast<float>(std::asinh(d));
    }
    if (op_name == "acosh") {
        return static_cast<float>(std::acosh(d));
    }
    if (op_name == "atanh") {
        return static_cast<float>(std::atanh(d));
    }
    if (op_name == "signbit") {
        return std::signbit(input) ? 1.0f : 0.0f;
    }
    if (op_name == "unary_max") {
        return std::max(input, 0.5f);
    }
    if (op_name == "unary_min") {
        return std::min(input, 0.5f);
    }
    if (op_name == "unary_ne") {
        return input != 0.5f ? 1.0f : 0.0f;
    }
    if (op_name == "unary_eq") {
        return input == 0.5f ? 1.0f : 0.0f;
    }
    if (op_name == "unary_gt") {
        return input > 0.5f ? 1.0f : 0.0f;
    }
    if (op_name == "unary_ge") {
        return input >= 0.5f ? 1.0f : 0.0f;
    }
    if (op_name == "unary_lt") {
        return input < 0.5f ? 1.0f : 0.0f;
    }
    if (op_name == "unary_le") {
        return input <= 0.5f ? 1.0f : 0.0f;
    }
    if (op_name == "power") {
        return input * input;
    }
    if (op_name == "power_iterative") {
        return input * input * input;
    }
    if (op_name == "exp2") {
        return static_cast<float>(std::exp2(d));
    }
    if (op_name == "heaviside") {
        if (input < 0.0f) {
            return 0.0f;
        }
        return input == 0.0f ? 0.5f : 1.0f;
    }
    if (op_name.starts_with("expm1")) {
        return static_cast<float>(std::expm1(d));
    }
    if (op_name == "log_with_base") {
        return static_cast<float>(std::log10(d));
    }
    TT_THROW("Unsupported op_name in test");
}

bfloat16 sfpu_function(const std::string& op_name, const bfloat16& input) {
    return bfloat16(sfpu_function(op_name, static_cast<float>(input)));
}

// Reference implementation for binary SFPU ops.
bfloat16 sfpu_binary_function(const std::string& op_name, const bfloat16& lhs_bf16, const bfloat16& rhs_bf16) {
    const float lhs = static_cast<float>(lhs_bf16), rhs = static_cast<float>(rhs_bf16);
    const double a = lhs, b = rhs;
    if (op_name == "div_binary") {
        return bfloat16(lhs / rhs);
    }
    if (op_name == "mul_float") {
        return bfloat16(lhs * rhs);
    }
    if (op_name == "rsub_binary" || op_name == "rsub_binary_rne") {
        return bfloat16(rhs - lhs);
    }
    if (op_name == "eq_binary") {
        return bfloat16(lhs == rhs ? 1.0f : 0.0f);
    }
    if (op_name == "ne_binary") {
        return bfloat16(lhs != rhs ? 1.0f : 0.0f);
    }
    if (op_name == "lt_binary") {
        return bfloat16(lhs < rhs ? 1.0f : 0.0f);
    }
    if (op_name == "gt_binary") {
        return bfloat16(lhs > rhs ? 1.0f : 0.0f);
    }
    if (op_name == "le_binary") {
        return bfloat16(lhs <= rhs ? 1.0f : 0.0f);
    }
    if (op_name == "ge_binary") {
        return bfloat16(lhs >= rhs ? 1.0f : 0.0f);
    }
    if (op_name == "atan2") {
        // Compute API convention: the first operand is y and the second is x.
        return bfloat16(std::atan2(lhs, rhs));
    }
    if (op_name == "binary_max") {
        return bfloat16(std::max(lhs, rhs));
    }
    if (op_name == "binary_min") {
        return bfloat16(std::min(lhs, rhs));
    }
    if (op_name == "copy_dest") {
        // copy_dest_values(1, 0) copies RHS onto DST[0].
        return rhs_bf16;
    }
    if (op_name == "power_binary") {
        return bfloat16(static_cast<float>(std::pow(a, b)));
    }
    if (op_name == "fmod_binary") {
        return bfloat16(static_cast<float>(std::fmod(a, b)));
    }
    if (op_name == "remainder_binary") {
        return bfloat16(static_cast<float>(a - b * std::floor(a / b)));
    }
    if (op_name == "logsigmoid") {
        return bfloat16(static_cast<float>(-std::log1p(std::exp(-a))));
    }
    if (op_name == "isclose") {
        return bfloat16(std::fabs(a - b) <= 1e-8 + 1e-5 * std::fabs(b) ? 1.0f : 0.0f);
    }
    if (op_name == "clamped_silu_glu") {
        const double gate = std::min(a, 10.0), up = std::clamp(b, -10.0, 10.0);
        return bfloat16(static_cast<float>(gate / (1.0 + std::exp(-gate)) * up));
    }
    if (op_name == "situ_glu") {
        const double sigmoid = 1.0 / (1.0 + std::exp(-a));
        return bfloat16(static_cast<float>(4.0 * std::tanh(a / 4.0) * sigmoid * 25.0 * std::tanh(b / 25.0)));
    }
    if (op_name == "mask") {
        return bfloat16(rhs == 0.0f ? 0.0f : lhs);
    }
    if (op_name == "mask_posinf") {
        return bfloat16(rhs == 0.0f ? std::numeric_limits<float>::infinity() : lhs);
    }
    if (op_name == "lgamma_stirling_float") {
        // The kernel's Stirling series takes log(x) from RHS, which is bf16-rounded: its
        // (x - 0.5) * log(x) term carries that rounding, so the golden does too.
        return bfloat16(static_cast<float>(std::lgamma(a) + (a - 0.5) * (b - std::log(a))));
    }
    if (op_name == "add_top_row") {
        return bfloat16(lhs + rhs);  // top rows only; the caller restores the rest
    }
    if (op_name == "logaddexp_binary") {
        return bfloat16(static_cast<float>(std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)))));
    }
    if (op_name == "logaddexp2_binary") {
        return bfloat16(static_cast<float>(std::max(a, b) + std::log2(1.0 + std::exp2(-std::fabs(a - b)))));
    }
    TT_THROW("Unsupported binary op_name in test");
}

// Ternary SFPU ops driven by `run_sfpu_ternary_three_input_buffer`.
//
// Each entry maps an op name to SFPU_OP_CHAIN_0 — the full per-tile body
// (init + compute) run once per (in0, in1, in2) triple inside an
// acquire/release section. Mirrors the unary pattern where init and compute
// are both part of the chain.
const map<std::string, std::map<std::string, std::string>> sfpu_ternary_op_to_op_name = {
    {"where",
     {{"SFPU_OP_WHERE_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "where_tile_init(); where_tile<DataFormat::Float16_b>(0, 1, 2, 3);"}}},
    // mac always writes DST[0], so its result is copied to DST[3], the tile this runner packs.
    {"mac",
     {{"SFPU_OP_MAC_INCLUDE", "1"},
      {"SFPU_OP_COPY_DEST_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0",
       "mac_tile_init<DataFormat::Float16_b>(); mac_tile<DataFormat::Float16_b>(0, 1, 2, 0); "
       "copy_dest_values_init(); copy_dest_values<DataFormat::Float16_b>(0, 3);"}}},
    {"lerp",
     {{"SFPU_OP_LERP_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "lerp_tile_init(); lerp_tile<DataFormat::Float16_b>(0, 1, 2, 3);"}}},
    // value = 0.5
    {"addcdiv",
     {{"SFPU_OP_ADDCDIV_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "addcdiv_tile_init(); addcdiv_tile<DataFormat::Float16_b>(0, 1, 2, 3, 0x3F000000u);"}}},
    {"addcmul",
     {{"SFPU_OP_ADDCMUL_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "addcmul_tile_init(); addcmul_tile<DataFormat::Float16_b>(0, 1, 2, 3, 0x3F000000u);"}}},
    {"snake_beta",
     {{"SFPU_OP_SNAKE_BETA_INCLUDE", "1"},
      {"SFPU_OP_CHAIN_0", "snake_beta_tile_init(); snake_beta_tile<DataFormat::Float16_b>(0, 1, 2, 3);"}}},
};

bfloat16 sfpu_ternary_function(
    const std::string& op_name, const bfloat16& in0, const bfloat16& in1, const bfloat16& in2) {
    const double a = static_cast<float>(in0), b = static_cast<float>(in1), c = static_cast<float>(in2);
    if (op_name == "mac") {
        return bfloat16(static_cast<float>(a * b + c));
    }
    if (op_name == "lerp") {
        return bfloat16(static_cast<float>(a + c * (b - a)));
    }
    if (op_name == "addcdiv") {
        return bfloat16(static_cast<float>(a + 0.5 * b / c));
    }
    if (op_name == "addcmul") {
        return bfloat16(static_cast<float>(a + 0.5 * b * c));
    }
    if (op_name == "snake_beta") {
        const double s = std::sin(b * a);
        return bfloat16(static_cast<float>(a + s * s / c));
    }
    if (op_name == "where") {
        // Condition selects in1 when "true"; treat a near-zero condition as "false".
        constexpr float condition_epsilon = 1e-3f;
        return (std::fabs(static_cast<float>(in0)) < condition_epsilon) ? in2 : in1;
    }
    TT_THROW("Unsupported ternary op_name in test");
}

// Reference for int8 binary SFPU ops after sign-magnitude decode.
int32_t get_binary_int_operation_result(const std::string& op_name, int lhs, int rhs) {
    if (op_name == "add_int") {
        return static_cast<int32_t>(lhs + rhs);
    }
    if (op_name == "mul_int") {
        return static_cast<int32_t>(lhs * rhs);
    }
    if (op_name == "gt_int") {
        return (lhs > rhs) ? 1 : 0;
    }
    if (op_name == "binary_max_int32") {
        return std::max(lhs, rhs);
    }
    if (op_name == "binary_min_int32") {
        return std::min(lhs, rhs);
    }
    if (op_name == "copy_dest_int") {
        return static_cast<int32_t>(rhs);
    }
    if (op_name == "add_top_row_int32" || op_name == "sfpu_add_int") {
        return lhs + rhs;
    }
    if (op_name == "div_int32_floor" || op_name == "div_int32_trunc") {
        return lhs / rhs;  // non-negative operands: floor == trunc
    }
    if (op_name == "fmod_int32" || op_name == "remainder_int32") {
        return lhs % rhs;
    }
    if (op_name == "bitwise_and_binary") {
        return lhs & rhs;
    }
    if (op_name == "bitwise_or_binary") {
        return lhs | rhs;
    }
    if (op_name == "bitwise_xor_binary") {
        return lhs ^ rhs;
    }
    if (op_name == "rsub_int") {
        return rhs - lhs;
    }
    if (op_name == "int_mask") {
        return rhs == 0 ? 0 : lhs;
    }
    if (op_name == "gcd") {
        return std::gcd(lhs, rhs);
    }
    if (op_name == "lcm") {
        return std::lcm(lhs, rhs);
    }
    if (is_binary_shift_op(op_name)) {
        // Non-negative operands: the arithmetic and logical right shifts agree.
        if (rhs < 0 || rhs >= 32) {
            return 0;
        }
        return op_name == "left_shift_binary" ? static_cast<int32_t>(static_cast<uint32_t>(lhs) << rhs) : lhs >> rhs;
    }
    TT_THROW("Unsupported int8 binary op_name in test");
}

// Builds packed sign-magnitude Int32 golden for int8 binary SFPU ops.
std::vector<uint32_t> compute_packed_int8_binary_golden(
    const std::vector<uint32_t>& packed_lhs, const std::vector<uint32_t>& packed_rhs, const std::string& op_name) {
    TT_FATAL(packed_lhs.size() == packed_rhs.size(), "lhs/rhs packed size mismatch");
    std::vector<uint32_t> packed_golden(packed_lhs.size() * 4);
    for (size_t w = 0; w < packed_lhs.size(); ++w) {
        for (int b = 0; b < 4; ++b) {
            const auto lhs_byte = static_cast<uint8_t>((packed_lhs[w] >> (b * 8)) & 0xFF);
            const auto rhs_byte = static_cast<uint8_t>((packed_rhs[w] >> (b * 8)) & 0xFF);
            const int lhs = sign_mag_byte_to_int8(lhs_byte);
            const int rhs = sign_mag_byte_to_int8(rhs_byte);
            const size_t element = w * 4 + b;
            if (op_name == "div_int32") {
                packed_golden[element] = std::bit_cast<uint32_t>(static_cast<float>(lhs) / static_cast<float>(rhs));
                continue;
            }
            const bool untouched = op_name == "add_top_row_int32" && !is_add_top_row_element(element % 1024);
            const int32_t result = untouched ? lhs : get_binary_int_operation_result(op_name, lhs, rhs);
            packed_golden[element] = int32_to_sign_mag_word(result);
        }
    }
    return packed_golden;
}

// Golden for the quant family, in the packed-word form the packer writes: an Int32 word per element
// for quant / requant, an fp32 bit pattern for dequant. One word in, one word out.
std::vector<uint32_t> compute_packed_quant_binary_golden(
    const std::vector<uint32_t>& packed_lhs, const std::vector<uint32_t>& packed_rhs, const std::string& op_name) {
    TT_FATAL(packed_lhs.size() == packed_rhs.size(), "lhs/rhs packed size mismatch");
    std::vector<uint32_t> packed_golden(packed_lhs.size());
    const float zero_point = quant_zero_point(op_name);
    const float out_zero_point = quant_out_zero_point(op_name);
    for (size_t i = 0; i < packed_lhs.size(); ++i) {
        const float scale = std::bit_cast<float>(packed_rhs[i]);
        // quant takes an fp32 operand A; requant and dequant take an int32 one.
        const float lhs = op_name == "quant" ? std::bit_cast<float>(packed_lhs[i])
                                             : static_cast<float>(std::bit_cast<int32_t>(packed_lhs[i]));
        if (op_name == "dequant") {
            packed_golden[i] = std::bit_cast<uint32_t>((lhs - zero_point) * scale);
            continue;
        }
        // The product is exact here so each expression rounds exactly once, matching the kernel.
        const double exact = static_cast<double>(lhs) * static_cast<double>(scale);
        int32_t rounded;
        if (op_name == "quant") {
            // One MAD adds the product to the bias unrounded, so the round sees the exact product
            // and the zero point lands after it.
            rounded = static_cast<int32_t>(std::nearbyint(exact)) + static_cast<int32_t>(zero_point);
        } else {
            // Requant's MAD leaves A * scale + zp in an fp32 register, and the magic-constant add
            // rounds that. The output zero point is added after the round.
            const auto biased = static_cast<double>(static_cast<float>(exact + zero_point));
            rounded = static_cast<int32_t>(std::nearbyint(biased)) + static_cast<int32_t>(out_zero_point);
        }
        const int32_t result = std::clamp(rounded, quant_out_min, quant_out_max);  // round half to even
        packed_golden[i] = std::bit_cast<uint32_t>(result);
    }
    return packed_golden;
}

vector<uint32_t> generate_packed_sfpu_input(const unsigned int numel, const std::string& op_name, const int seed) {
    if (const std::string base = band_form_base(op_name); base != op_name) {
        return generate_packed_sfpu_input(numel, base, seed);
    }
    const auto uniform = [&](float lo, float hi) {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(lo, hi, numel, seed);
    };
    const auto pick = [&](vector<bfloat16> values) {
        return generate_packed_random_vector_from_vector<uint32_t, bfloat16>(values, numel, seed);
    };
    if (op_name == "isinf" || op_name == "isposinf" || op_name == "isneginf" || op_name == "isnan" ||
        op_name == "isfinite") {
        constexpr float inf = std::numeric_limits<float>::infinity();
        return pick({-inf, inf, std::numeric_limits<float>::quiet_NaN(), -2.0f, -0.5f, 0.0f, 1.0f, 3.0f});
    }
    if (op_name.starts_with("unary_")) {
        // The comparisons are against 0.5: include it and its neighbours.
        return pick({-1.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 2.0f});
    }
    if (op_name == "signbit") {
        // No -0.0: whether it reaches Dest with its sign is an unpack property, not signbit's.
        return pick({-3.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 3.0f});
    }
    if (op_name == "logical_not" || op_name == "heaviside") {
        return pick({-2.0f, -0.5f, 0.0f, 0.0f, 0.5f, 1.0f, 3.0f});
    }
    if (op_name == "erfinv") {
        return uniform(-0.95f, 0.95f);
    }
    // Trigonometry: each op's domain, as in the tt-llk SFPU tests (helpers/sfpu_domains.py).
    if (op_name == "sin" || op_name == "cos") {
        return uniform(-3.14f, 3.14f);
    }
    if (op_name == "tan") {
        // Inside the poles at +-pi/2.
        return uniform(-1.3f, 1.3f);
    }
    if (op_name == "asin" || op_name == "acos" || op_name == "atanh") {
        return uniform(-0.95f, 0.95f);
    }
    if (op_name == "atan" || op_name == "asinh") {
        return uniform(-10.0f, 10.0f);
    }
    if (op_name == "sinh" || op_name == "cosh") {
        return uniform(-5.0f, 5.0f);
    }
    if (op_name == "acosh") {
        // x >= 1; clear of x ~ 1, where the result's slope is unbounded.
        return uniform(1.1f, 10.0f);
    }
    if (op_name == "lgamma_stirling" || op_name == "digamma" || op_name == "polygamma") {
        return uniform(0.5f, 8.0f);
    }
    if (op_name == "log_with_base") {
        return uniform(0.01f, 10.0f);
    }
    if (op_name == "rdiv") {
        auto packed = uniform(-4.0f, 4.0f);
        auto values = unpack_vector<bfloat16, uint32_t>(packed);
        for (auto& v : values) {
            const float f = static_cast<float>(v);
            v = bfloat16(std::copysign(std::max(std::fabs(f), 0.25f), f));
        }
        return pack_vector<uint32_t, bfloat16>(values);
    }
    if (op_name == "threshold") {
        return uniform(0.0f, 10.0f);
    }
    if (op_name == "softcap") {
        return uniform(-20.0f, 20.0f);
    }
    if (op_name == "fmod" || op_name == "remainder") {
        return uniform(-8.0f, 8.0f);
    }
    if (op_name == "cbrt") {
        return uniform(-8.0f, 8.0f);
    }
    if (op_name == "mish") {
        // Both branches (x < 0, x >= 0) and the x >= 8 saturation.
        return uniform(-10.0f, 10.0f);
    }
    if (op_name == "rpow" || op_name == "exp2" || op_name == "hardsigmoid" || op_name == "softsign" ||
        op_name == "tanh_derivative" || op_name == "i0" || op_name == "i1") {
        return uniform(-4.0f, 4.0f);
    }
    if (op_name == "power_iterative" || op_name.starts_with("expm1")) {
        return uniform(-2.0f, 2.0f);
    }
    if (op_name == "celu" || op_name == "elu" || op_name == "selu" || op_name == "softshrink" ||
        op_name == "hardshrink" || op_name == "hardtanh" || op_name == "erf" || op_name == "erfc" ||
        op_name == "identity" || op_name == "hardmish" || op_name == "prelu" || op_name == "tanhshrink" ||
        op_name == "xielu" || op_name == "power" || op_name == "abs" || op_name == "fill" ||
        op_name.starts_with("fill_rows_")) {
        return uniform(-3.0f, 3.0f);
    }
    if (op_name.starts_with("tiled_prod")) {
        // A lane's running product spans 32 values: keep them near 1.
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(0.9f, 1.1f, numel, seed);
    }
    if ((op_name == "sqrt") || (op_name == "log") || (op_name == "rsqrt")) {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(0.0001f, 4.0f, numel, seed);
    }
    if ((op_name == "exponential") || (op_name == "gelu") || (op_name == "reciprocal")) {
        auto possible_values = vector<bfloat16>({-1.0f, -0.5f, 0.5f, 1.0f});
        return generate_packed_random_vector_from_vector<uint32_t, bfloat16>(possible_values, numel, seed);
    }
    if (op_name == "gelu_accurate") {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(-5.0f, 5.0f, numel, seed);
    }
    if ((op_name == "eqz") || (op_name == "nez") || (op_name == "ltz") || (op_name == "gtz") || (op_name == "gez") ||
        (op_name == "lez")) {
        // Include exact zeros so the eqz/nez/lez/gez at-zero branches are exercised.
        auto possible_values = vector<bfloat16>({-1.0f, -0.5f, 0.0f, 0.5f, 1.0f});
        return generate_packed_random_vector_from_vector<uint32_t, bfloat16>(possible_values, numel, seed);
    }
    if (op_name == "softplus") {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(-5.0f, 30.0f, numel, seed);
    }
    if (op_name == "clamp") {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(-2.0f, 2.0f, numel, seed);
    }
    if ((op_name == "relu_min") || (op_name == "relu_max")) {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(-2.0f, 10.0f, numel, seed);
    }
    if ((op_name == "ceil") || (op_name == "floor") || (op_name == "trunc") || (op_name == "frac") ||
        (op_name == "round")) {
        // Half-integers distinguish floor/ceil from trunc and exercise round-half-to-even.
        auto possible_values =
            vector<bfloat16>({-2.5f, -1.5f, -0.5f, 0.0f, 0.5f, 1.5f, 2.5f, -2.0f, 2.0f, -0.25f, 3.75f});
        return generate_packed_random_vector_from_vector<uint32_t, bfloat16>(possible_values, numel, seed);
    }
    if (op_name.starts_with("mul_binary")) {
        // Squares exact in bf16 and different from the value, so x * x is compared bit-exactly and a lane the op
        // should not have written is told apart from one it did.
        return pick({-3.0f, -1.5f, -0.5f, 0.25f, 0.5f, 1.5f, 2.0f, 3.0f});
    }
    return generate_packed_uniform_random_vector<uint32_t, bfloat16>(-1.0f, 1.0f, numel, seed);
}

// Mirror the LLK `_prepare_div_inputs` helper: uniform in [-4, 4], then snap
// |x| < 0.25 to ±0.25 keeping the sign. Every element ends up in
// [-4, -0.25] ∪ [0.25, 4]. This exercises both halves of the sfpi `setsgn`
// path and avoids sub-normal divisors / spurious 0/0 -> NaN.
static vector<uint32_t> generate_div_operand(const unsigned int numel, const int seed) {
    auto packed = generate_packed_uniform_random_vector<uint32_t, bfloat16>(-4.0f, 4.0f, numel, seed);
    auto unpacked = unpack_vector<bfloat16, uint32_t>(packed);
    for (auto& v : unpacked) {
        float f = static_cast<float>(v);
        float sign = (f >= 0.0f) ? 1.0f : -1.0f;
        float magnitude = std::fabs(f);
        magnitude = std::max(magnitude, 0.25f);
        v = bfloat16(sign * magnitude);
    }
    return pack_vector<uint32_t, bfloat16>(unpacked);
}

// Per-operand stimuli for binary SFPU ops. LHS and RHS use independent seeds so
// their signs and magnitudes vary independently.
std::pair<vector<uint32_t>, vector<uint32_t>> generate_packed_sfpu_binary_inputs(
    const unsigned int numel, const std::string& op_name, const int seed) {
    if (is_non_negative_int8_binary_op(op_name)) {
        return generate_non_negative_int8_binary_inputs(numel, op_name, seed);
    }
    if (is_int32_sm_shift23_op(op_name)) {
        return generate_int32_sm_shift23_inputs(numel, op_name == "mul_int_sm_shift23_smag", seed);
    }
    if (is_int32_binary_sfpu_op(op_name)) {
        return generate_int32_binary_inputs(numel, seed);
    }
    if (is_exact_float_binary_op(op_name)) {
        return generate_fp32_dest_float_binary_inputs(numel, op_name, seed);
    }
    if (is_quant_binary_sfpu_op(op_name)) {
        // One raw 32-bit word per element. Operand A is fp32 for quant and int32 for requant /
        // dequant; operand B is always the fp32 scale, kept small and positive. The operand range
        // is wide enough that a good share of the products land past the output range on both
        // sides, so the saturating clamp is exercised and not just the linear region.
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> scale_dist(0.01f, 0.05f);
        std::uniform_real_distribution<float> float_lhs_dist(-6000.0f, 6000.0f);
        std::uniform_int_distribution<int32_t> int_lhs_dist(-6000, 6000);
        const bool lhs_is_int = op_name != "quant";
        vector<uint32_t> lhs(numel), rhs(numel);
        for (unsigned int i = 0; i < numel; ++i) {
            lhs[i] =
                lhs_is_int ? std::bit_cast<uint32_t>(int_lhs_dist(rng)) : std::bit_cast<uint32_t>(float_lhs_dist(rng));
            rhs[i] = std::bit_cast<uint32_t>(scale_dist(rng));
        }
        // Overwrite the front of the buffer with the quant / requant edge cases, chosen so the
        // value reaching the rounder is the table entry. Quant rounds the bare product and adds
        // its zero point afterwards; requant rounds the product plus the zero point. A scale of
        // 0.25 steps that value in quarters while keeping operand A an exact integer, which
        // requant and dequant need. Dequant computes a different expression and just sees these as
        // more input values.
        constexpr float edge_scale = 0.25f;
        constexpr size_t num_edge_cases = sizeof(quant_edge_case_values) / sizeof(quant_edge_case_values[0]);
        const float zero_point = op_name == "quant" ? 0.0f : quant_zero_point(op_name);
        for (size_t i = 0; i < num_edge_cases && i < numel; ++i) {
            const float operand_a = (quant_edge_case_values[i] - zero_point) / edge_scale;
            lhs[i] = lhs_is_int ? std::bit_cast<uint32_t>(static_cast<int32_t>(operand_a))
                                : std::bit_cast<uint32_t>(operand_a);
            rhs[i] = std::bit_cast<uint32_t>(edge_scale);
        }
        return {lhs, rhs};
    }
    const auto uniform = [&](float lo, float hi, int s) {
        return generate_packed_uniform_random_vector<uint32_t, bfloat16>(lo, hi, numel, s);
    };
    const auto map_lhs = [&](const vector<uint32_t>& packed_lhs, auto&& fn) {
        auto values = unpack_vector<bfloat16, uint32_t>(packed_lhs);
        for (auto& v : values) {
            v = bfloat16(fn(static_cast<float>(v)));
        }
        return pack_vector<uint32_t, bfloat16>(values);
    };
    if (op_name == "reshuffle_rows") {
        // Whole numbers, so the scattered sums are exact in bf16 and the golden is bit-exact.
        const auto round = [](float f) { return std::round(f); };
        return {map_lhs(uniform(-8.0f, 8.0f, seed), round), map_lhs(uniform(-8.0f, 8.0f, seed + 1), round)};
    }
    if (op_name == "power_binary") {
        return {uniform(0.5f, 4.0f, seed), uniform(-2.0f, 2.0f, seed + 1)};
    }
    if (op_name == "fmod_binary" || op_name == "remainder_binary") {
        auto rhs = map_lhs(
            uniform(-4.0f, 4.0f, seed + 1), [](float f) { return std::copysign(std::max(std::fabs(f), 0.5f), f); });
        return {uniform(-8.0f, 8.0f, seed), rhs};
    }
    if (op_name == "logsigmoid") {
        auto lhs = uniform(-6.0f, 6.0f, seed);
        return {lhs, map_lhs(lhs, [](float f) { return std::exp(-f); })};
    }
    if (op_name == "isclose") {
        // Half the lanes equal, half one bf16 step or more apart.
        auto lhs = uniform(-4.0f, 4.0f, seed);
        auto rhs = unpack_vector<bfloat16, uint32_t>(lhs);
        for (size_t i = 0; i < rhs.size(); i += 2) {
            rhs[i] = bfloat16(static_cast<float>(rhs[i]) * 1.01f + 0.01f);
        }
        return {lhs, pack_vector<uint32_t, bfloat16>(rhs)};
    }
    if (op_name == "clamped_silu_glu" || op_name == "situ_glu") {
        return {uniform(-12.0f, 12.0f, seed), uniform(-30.0f, 30.0f, seed + 1)};
    }
    if (op_name == "mask" || op_name == "mask_posinf") {
        auto mask_values = vector<bfloat16>({0.0f, 1.0f});
        return {
            uniform(-4.0f, 4.0f, seed),
            generate_packed_random_vector_from_vector<uint32_t, bfloat16>(mask_values, numel, seed + 1)};
    }
    if (op_name == "lgamma_stirling_float") {
        auto lhs = uniform(0.5f, 8.0f, seed);
        return {lhs, map_lhs(lhs, [](float f) { return std::log(f); })};
    }
    if (op_name == "add_top_row" || is_sfpu_bcast_op(op_name)) {
        return {uniform(-4.0f, 4.0f, seed), uniform(-4.0f, 4.0f, seed + 1)};
    }
    if (op_name == "logaddexp_binary" || op_name == "logaddexp2_binary") {
        // Past the point where the composed log(exp(a) + exp(b)) overflows (|x| > 88.7, resp. 127).
        // Every fourth RHS lane copies its LHS: equal inputs give max + ln 2, resp. + 1.
        auto lhs = uniform(-200.0f, 200.0f, seed);
        auto rhs = unpack_vector<bfloat16, uint32_t>(uniform(-200.0f, 200.0f, seed + 1));
        const auto lhs_values = unpack_vector<bfloat16, uint32_t>(lhs);
        for (size_t i = 0; i < rhs.size(); i += 4) {
            rhs[i] = lhs_values[i];
        }
        return {lhs, pack_vector<uint32_t, bfloat16>(rhs)};
    }
    if (op_name == "div_binary" || op_name == "mul_float") {
        // Reuse the div operand generator: values in [-4,-0.25] ∪ [0.25,4]. For mul this
        // is simply well-conditioned, finite bf16 input with independent lhs/rhs signs.
        auto lhs = generate_div_operand(numel, seed);
        auto rhs = generate_div_operand(numel, seed + 1);
        return {lhs, rhs};
    }
    if (op_name == "atan2") {
        return {
            generate_packed_uniform_random_vector<uint32_t, bfloat16>(-5.0f, 5.0f, numel, seed),
            generate_packed_uniform_random_vector<uint32_t, bfloat16>(-5.0f, 5.0f, numel, seed + 1)};
    }
    if (op_name == "binary_max" || op_name == "binary_min" || op_name == "copy_dest" || op_name == "rsub_binary_rne") {
        auto lhs = generate_packed_uniform_random_vector<uint32_t, bfloat16>(-4.0f, 4.0f, numel, seed);
        auto rhs = generate_packed_uniform_random_vector<uint32_t, bfloat16>(-4.0f, 4.0f, numel, seed + 1);
        return {lhs, rhs};
    }
    if (is_int8_binary_sfpu_op(op_name)) {
        auto lhs = tt::test_utils::create_random_vector_of_int8(numel, seed);
        auto rhs = tt::test_utils::create_random_vector_of_int8(numel, seed + 1);
        return {lhs, rhs};
    }
    TT_THROW("Unsupported binary op_name in test");
}

// Returns (in0, in1, in2) packed operand vectors for ternary SFPU ops.
std::tuple<vector<uint32_t>, vector<uint32_t>, vector<uint32_t>> generate_packed_sfpu_ternary_inputs(
    const unsigned int numel, const std::string& op_name, const int seed) {
    if (op_name == "mac" || op_name == "lerp" || op_name == "addcdiv" || op_name == "addcmul" ||
        op_name == "snake_beta") {
        // in2 is a divisor for addcdiv and snake_beta (beta): keep it in [0.5, 2].
        return {
            generate_packed_uniform_random_vector<uint32_t, bfloat16>(-2.0f, 2.0f, numel, seed),
            generate_packed_uniform_random_vector<uint32_t, bfloat16>(-2.0f, 2.0f, numel, seed + 1),
            generate_packed_uniform_random_vector<uint32_t, bfloat16>(0.5f, 2.0f, numel, seed + 2)};
    }
    if (op_name == "where") {
        auto possible_cond = vector<bfloat16>({-1.0f, 0.0f, 1.0f});
        auto packed_cond = generate_packed_random_vector_from_vector<uint32_t, bfloat16>(possible_cond, numel, seed);
        auto packed_true_val = generate_packed_uniform_random_vector<uint32_t, bfloat16>(-1.0f, 1.0f, numel, seed + 1);
        auto packed_false_val = generate_packed_uniform_random_vector<uint32_t, bfloat16>(-1.0f, 1.0f, numel, seed + 2);
        return {packed_cond, packed_true_val, packed_false_val};
    }
    TT_THROW("Unsupported ternary op_name in test");
}

// Per-op (rtol, atol) for the device-vs-golden comparison. Shared by the bf16
// and Float32 close-checks so the tolerances live in one place. Defaults match
// is_close()'s own defaults for the "everything else" bucket.
std::pair<float, float> sfpu_tolerance(const std::string& op_name, bool fp32_dest = false) {
    if (op_name == "lgamma_stirling_float") {
        // The kernel's Stirling series (four Bernoulli terms) is up to ~0.053 off for z just above 0.5,
        // outside its z ~ 1 and z ~ 2 Taylor windows. The tt-llk test gates it with torch.isclose at
        // rtol = atol = 0.05, i.e. atol + rtol * |golden| ~ 0.08 there; is_close takes the larger of
        // the two bounds instead, so atol carries that whole margin.
        return {0.05f, 0.08f};
    }
    if (op_name == "erfinv" || op_name == "lgamma_stirling" || op_name == "digamma" || op_name == "polygamma" ||
        op_name == "softcap" || op_name == "i0" || op_name == "i1" || op_name == "log_with_base") {
        return {0.06f, 0.02f};
    }
    if (op_name == "tanh") {
        return {0.175f, 0.1f};
    }
    if ((op_name == "gelu") || (op_name == "relu") || (op_name == "relu_min") || (op_name == "relu_max")) {
        return {0.15f, 0.001f};
    }
    if (op_name == "gelu_accurate") {
        return {0.01f, 0.001f};
    }
    if (op_name == "exp_exact_c") {
        // The fp32-accurate exp, then one rounding to bf16 on the way out.
        return {0.01f, 0.001f};
    }
    if (op_name == "exponential") {
        // 16-bit Dest runs the approximate (HW LUT) exp; 32-bit Dest runs the fp32-accurate
        // path, so hold it to a much tighter tolerance.
        return fp32_dest ? std::pair<float, float>{0.02f, 0.01f} : std::pair<float, float>{0.1f, 0.1f};
    }
    if (op_name == "log") {
        return {0.03f, 0.02f};
    }
    if (op_name == "softplus") {
        return {0.06f, 0.02f};
    }
    if (op_name == "rsub_unary_rne" && !fp32_dest) {
        return {0.0f, 0.0f};
    }
    return {0.06f, 0.006f};
}

bool is_close_packed_sfpu_output_f32(
    const std::vector<uint32_t>& vec_a, const std::vector<uint32_t>& vec_b, const std::string& op_name);

bool is_close_packed_sfpu_output(
    const std::vector<uint32_t>& vec_a, const std::vector<uint32_t>& vec_b, const std::string& op_name) {
    if (op_name == "div_int32" || op_name == "dequant") {
        return is_close_packed_sfpu_output_f32(vec_a, vec_b, op_name);
    }
    // quant / requant round to an integer, so their Int32 output words compare exactly.
    if (is_int8_binary_sfpu_op(op_name) || is_int32_binary_sfpu_op(op_name) || is_exact_float_binary_op(op_name) ||
        (is_quant_binary_sfpu_op(op_name) && op_name != "dequant") || op_name == "rsub_binary_rne" ||
        op_name == "binary_max" || op_name == "binary_min" || op_name == "reshuffle_rows" || op_name == "copy_dest" ||
        op_name == "mask" || op_name == "mask_posinf" || op_name == "isclose" || op_name.starts_with("fill_rows_")) {
        return vec_a == vec_b;
    }
    if (is_exact_unary_sfpu_op(op_name)) {
        return is_close_packed_vectors<bfloat16, uint32_t>(
            vec_a, vec_b, [](const bfloat16& a, const bfloat16& b) { return a == b; });
    }
    if (op_name == "where") {
        // Matches the LLK pytest's torch.isclose(rtol=0.05, atol=0.05) for
        // Float16 / Float16_b / Float32 (helpers/utils.py:tolerances).
        return is_close_packed_vectors<bfloat16, uint32_t>(
            vec_a, vec_b, [](const bfloat16& a, const bfloat16& b) { return is_close(a, b, 0.05f, 0.05f); });
    }
    const auto [rtol, atol] = sfpu_tolerance(op_name);
    return is_close_packed_vectors<bfloat16, uint32_t>(
        vec_a, vec_b, [&](const bfloat16& a, const bfloat16& b) { return is_close(a, b, rtol, atol); });
}

// Float32 close-check. Shares sfpu_function() / sfpu_tolerance() / the
// uniform-random input generator with the bf16 path; only this comparison stays
// separate because Float32 has 1:1 element-to-word packing and unpack_vector
// requires sizeof(PackType) > sizeof(ValueType), so the bf16-oriented
// is_close_packed_vectors helper won't instantiate. bit_cast per element
// instead, matching test_transpose.cpp:404-410.
// Units in the last place between two finite floats of the same sign (the ordered-integer distance).
int64_t float_ulp_distance(float a, float b) {
    const auto ordered = [](float x) {
        const auto i = std::bit_cast<int32_t>(x);
        return static_cast<int64_t>(i < 0 ? std::numeric_limits<int32_t>::min() - i : i);
    };
    return std::llabs(ordered(a) - ordered(b));
}

bool is_close_packed_sfpu_output_f32(
    const std::vector<uint32_t>& vec_a, const std::vector<uint32_t>& vec_b, const std::string& op_name) {
    if (vec_a.size() != vec_b.size()) {
        return false;
    }
    if (op_name == "exp_exact_c") {
        // The fp32-accurate exp body is within 2 ulp of std::exp (the GDN decode kernel's bound); the faces the
        // vector mode skips are the input bit for bit.
        for (size_t i = 0; i < vec_a.size(); ++i) {
            const float a = std::bit_cast<float>(vec_a[i]);
            const float b = std::bit_cast<float>(vec_b[i]);
            if (!(std::isfinite(a) && std::isfinite(b)) || float_ulp_distance(a, b) > 2) {
                log_error(tt::LogTest, "{}: element {} got {} want {}", op_name, i, a, b);
                return false;
            }
        }
        return true;
    }
    const auto [rtol, atol] = sfpu_tolerance(op_name, /*fp32_dest=*/true);
    for (size_t i = 0; i < vec_a.size(); ++i) {
        const float a = std::bit_cast<float>(vec_a[i]);
        const float b = std::bit_cast<float>(vec_b[i]);
        if (!is_close(a, b, rtol, atol)) {
            return false;
        }
    }
    return true;
}

// ---- Typecast (data-conversion) test helpers ----------------------------------------------------
//
// Pack each endpoint format, decode it back, and build a host golden so the metal test exercises each
// conversion symmetrically (mirrors the tt-llk typecast test).

inline bool typecast_is_mx(tt::DataFormat fmt) {
    return fmt == tt::DataFormat::MxFp8R || fmt == tt::DataFormat::MxFp8P;
}

// Integer endpoints whose value compares exactly (and that the SFPU round-to-nearest produces).
inline bool typecast_is_int(tt::DataFormat fmt) {
    return fmt == tt::DataFormat::Int32 || fmt == tt::DataFormat::Int16 || fmt == tt::DataFormat::Int8 ||
           fmt == tt::DataFormat::UInt8;
}

inline bool typecast_is_unsigned(tt::DataFormat fmt) { return fmt == tt::DataFormat::UInt8; }

// One-byte integer endpoints. Int8 and UInt8 share a datum width. The L1 encoding differs:
// sign-magnitude for Int8, raw unsigned bytes for UInt8.
inline bool typecast_is_8bit_int(tt::DataFormat fmt) {
    return fmt == tt::DataFormat::Int8 || fmt == tt::DataFormat::UInt8;
}

// Device-side ckernel::DataFormat enum NAME (the kernel chain references formats by name, since the
// compute kernel compiles against the device enum whose values differ from the host tt::DataFormat).
inline std::string typecast_device_format_name(tt::DataFormat fmt) {
    switch (fmt) {
        case tt::DataFormat::Float16_b: return "Float16_b";
        case tt::DataFormat::Float32: return "Float32";
        case tt::DataFormat::Int32: return "Int32";
        case tt::DataFormat::Int16: return "Int16";
        case tt::DataFormat::Int8: return "Int8";
        case tt::DataFormat::UInt8: return "UInt8";
        case tt::DataFormat::MxFp8R: return "MxFp8R";
        case tt::DataFormat::MxFp8P: return "MxFp8P";
        default: TT_THROW("typecast test: unsupported format {}", static_cast<int>(fmt));
    }
}

// -128 is the value Int8 cannot hold.
constexpr int32_t kInt8SmagMax = 127;
constexpr unsigned kInt8Bits = 8;
constexpr unsigned kInt16Bits = 16;

// Sign-magnitude pack/decode for a Bits-wide lane (8 or 16). Sign in the top bit, magnitude
// in the rest, lanes packed into a 32-bit word.
template <unsigned Bits>
uint32_t sign_mag_encode(int32_t s) {
    constexpr uint32_t mag_mask = (1u << (Bits - 1)) - 1u;
    constexpr uint32_t sign_bit = 1u << (Bits - 1);
    constexpr int32_t mag_max = static_cast<int32_t>(mag_mask);
    s = std::clamp(s, -mag_max, mag_max);
    return (s < 0 ? sign_bit : 0u) | (static_cast<uint32_t>(std::abs(s)) & mag_mask);
}

template <unsigned Bits>
std::vector<uint32_t> pack_sign_mag(const std::vector<float>& vals) {
    constexpr unsigned lanes = 32 / Bits;
    std::vector<uint32_t> out((vals.size() + lanes - 1) / lanes, 0);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint32_t enc = sign_mag_encode<Bits>(static_cast<int32_t>(std::lround(vals[i])));
        out[i / lanes] |= enc << (Bits * (i % lanes));
    }
    return out;
}

template <unsigned Bits>
std::vector<float> decode_sign_mag(const std::vector<uint32_t>& bytes) {
    constexpr unsigned lanes = 32 / Bits;
    constexpr uint32_t lane_mask = (1u << Bits) - 1u;
    constexpr uint32_t mag_mask = (1u << (Bits - 1)) - 1u;
    constexpr uint32_t sign_bit = 1u << (Bits - 1);
    std::vector<float> out(bytes.size() * lanes);
    for (size_t i = 0; i < out.size(); ++i) {
        const uint32_t b = (bytes[i / lanes] >> (Bits * (i % lanes))) & lane_mask;
        const int32_t mag = static_cast<int32_t>(b & mag_mask);
        out[i] = static_cast<float>((b & sign_bit) ? -mag : mag);
    }
    return out;
}

// Pack tile-ordered whole-number floats into `fmt`'s on-device L1 tile encoding.
inline std::vector<uint32_t> typecast_pack(tt::DataFormat fmt, const std::vector<float>& vals) {
    switch (fmt) {
        case tt::DataFormat::Float16_b: {
            std::vector<bfloat16> bf(vals.begin(), vals.end());
            return pack_vector<uint32_t, bfloat16>(bf);
        }
        case tt::DataFormat::Float32: {
            std::vector<uint32_t> out;
            out.reserve(vals.size());
            for (const float v : vals) {
                out.push_back(float32(v).to_packed());
            }
            return out;
        }
        case tt::DataFormat::Int32: {
            // Native Int32 in L1 (and in Dest through unpack-to-dest) is two's complement.
            std::vector<uint32_t> out;
            out.reserve(vals.size());
            for (const float v : vals) {
                out.push_back(std::bit_cast<uint32_t>(static_cast<int32_t>(std::lround(v))));
            }
            return out;
        }
        case tt::DataFormat::Int16:
            // Quasar Int16 in L1 is sign-magnitude 16-bit (SMAG16).
            return pack_sign_mag<kInt16Bits>(vals);
        case tt::DataFormat::Int8:
            // Quasar Int8 in L1 is sign-magnitude 8-bit (SMAG8), range [-kInt8SmagMax, kInt8SmagMax].
            // Wormhole/Blackhole store two's complement and declare the buffer UInt8.
            return pack_sign_mag<kInt8Bits>(vals);
        case tt::DataFormat::UInt8: {
            // UInt8 in L1 is raw unsigned bytes (four per 32-bit word).
            std::vector<uint32_t> out((vals.size() + 3) / 4, 0);
            for (size_t i = 0; i < vals.size(); ++i) {
                const int32_t s = std::clamp<int32_t>(static_cast<int32_t>(std::lround(vals[i])), 0, 255);
                out[i / 4] |= static_cast<uint32_t>(s & 0xff) << (8 * (i % 4));
            }
            return out;
        }
        case tt::DataFormat::MxFp8R:
        case tt::DataFormat::MxFp8P: return pack_as_mx_tiles(fmt, vals, /*row_major_input=*/false);
        default: TT_THROW("typecast test: unsupported pack format {}", static_cast<int>(fmt));
    }
}

// Decode `fmt`'s L1 tile bytes back into tile-ordered floats (inverse of typecast_pack).
inline std::vector<float> typecast_decode(tt::DataFormat fmt, const std::vector<uint32_t>& bytes) {
    switch (fmt) {
        case tt::DataFormat::Float16_b: {
            auto bf = unpack_vector<bfloat16, uint32_t>(bytes);
            std::vector<float> out(bf.size());
            for (size_t i = 0; i < bf.size(); ++i) {
                out[i] = static_cast<float>(bf[i]);
            }
            return out;
        }
        case tt::DataFormat::Float32: {
            std::vector<float> out(bytes.size());
            for (size_t i = 0; i < bytes.size(); ++i) {
                out[i] = float32(bytes[i]).to_float();
            }
            return out;
        }
        case tt::DataFormat::Int32: {
            std::vector<float> out(bytes.size());
            for (size_t i = 0; i < bytes.size(); ++i) {
                out[i] = static_cast<float>(std::bit_cast<int32_t>(bytes[i]));
            }
            return out;
        }
        case tt::DataFormat::Int16: return decode_sign_mag<kInt16Bits>(bytes);
        case tt::DataFormat::Int8: return decode_sign_mag<kInt8Bits>(bytes);
        case tt::DataFormat::UInt8: {
            std::vector<float> out(bytes.size() * 4);
            for (size_t i = 0; i < out.size(); ++i) {
                out[i] = static_cast<float>((bytes[i / 4] >> (8 * (i % 4))) & 0xffu);
            }
            return out;
        }
        case tt::DataFormat::MxFp8R:
        case tt::DataFormat::MxFp8P: return mx_to_floats(fmt, bytes, /*row_major_output=*/false);
        default: TT_THROW("typecast test: unsupported decode format {}", static_cast<int>(fmt));
    }
}

// Whole-number stimulus, range chosen so every endpoint represents it losslessly: small magnitudes
// for MX (block-float steps), non-negative for an unsigned endpoint (UInt8), wider signed otherwise.
// The signed +/-64 span stays inside Int8's sign-magnitude [-127, 127], so it needs no narrower case.
inline std::vector<float> generate_typecast_input(
    size_t numel, int seed, tt::DataFormat in_fmt, tt::DataFormat out_fmt) {
    const bool mx = typecast_is_mx(in_fmt) || typecast_is_mx(out_fmt);
    const bool has_unsigned = typecast_is_unsigned(in_fmt) || typecast_is_unsigned(out_fmt);
    const float lo = (mx || has_unsigned) ? 0.0f : -64.0f;
    float hi = 64.0f;
    if (mx) {
        hi = 8.0f;
    } else if (has_unsigned) {
        hi = 32.0f;
    }
    auto packed = generate_packed_uniform_random_vector<uint32_t, bfloat16>(lo, hi, numel, seed);
    auto bf = unpack_vector<bfloat16, uint32_t>(packed);
    std::vector<float> out(bf.size());
    for (size_t i = 0; i < bf.size(); ++i) {
        out[i] = std::round(static_cast<float>(bf[i]));
    }
    return out;
}

// Expected tile-ordered output values of a SRC->DST typecast of `vals` (packed_in is its SRC bytes).
inline std::vector<float> typecast_golden(
    tt::DataFormat in_fmt, tt::DataFormat out_fmt, const std::vector<uint32_t>& packed_in) {
    // Effective source = what the SRC encoding actually represents (after any input quantization).
    std::vector<float> golden = typecast_decode(in_fmt, packed_in);
    if (typecast_is_int(out_fmt)) {
        for (auto& v : golden) {
            v = static_cast<float>(std::lround(v));  // float->int rounds to nearest
            if (typecast_is_unsigned(out_fmt)) {
                v = std::clamp(v, 0.0f, 255.0f);
            } else if (out_fmt == tt::DataFormat::Int8) {
                // Sign-magnitude saturates at kInt8SmagMax and has no -128. This sweep stays inside
                // that range; saturation and nearest-even ties are test_typecast_fp32_to_int8_edge_cases_quasar.
                v = std::clamp(v, -static_cast<float>(kInt8SmagMax), static_cast<float>(kInt8SmagMax));
            }
        }
    }
    // Fold in the destination encoding's quantization so the golden matches what the packer emits.
    if (typecast_is_mx(out_fmt) || out_fmt == tt::DataFormat::Float16_b) {
        golden = typecast_decode(out_fmt, typecast_pack(out_fmt, golden));
    }
    return golden;
}

inline bool typecast_compare(tt::DataFormat out_fmt, const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) {
        return false;
    }
    const bool exact = typecast_is_int(out_fmt);
    const float rtol = typecast_is_mx(out_fmt) ? 0.1f : 0.05f;
    const float atol = typecast_is_mx(out_fmt) ? 0.1f : 0.05f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (exact) {
            if (got[i] != want[i]) {
                return false;
            }
        } else if (std::fabs(got[i] - want[i]) > atol + rtol * std::fabs(want[i])) {
            return false;
        }
    }
    return true;
}

// Int8 as the device INT8 tensor layout: raw two's complement bytes, four per 32-bit word, in a buffer the
// circular buffer declares as UInt8 (so the unpacker passes the byte through). -128 is representable.
inline std::vector<uint32_t> pack_int8_twos_complement(const std::vector<float>& vals) {
    std::vector<uint32_t> out((vals.size() + 3) / 4, 0);
    for (size_t i = 0; i < vals.size(); ++i) {
        const int32_t s = static_cast<int32_t>(std::lround(vals[i]));
        TT_FATAL(s >= -128 && s <= 127, "Int8 stimulus {} is outside [-128, 127]", s);
        out[i / 4] |= static_cast<uint32_t>(s & 0xff) << (8 * (i % 4));
    }
    return out;
}

inline std::vector<float> decode_int8_twos_complement(const std::vector<uint32_t>& bytes) {
    std::vector<float> out(bytes.size() * 4);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(static_cast<int8_t>((bytes[i / 4] >> (8 * (i % 4))) & 0xffu));
    }
    return out;
}

// Every value must equal its golden. The Int8 typecast goldens are whole numbers in [-128, 127] that Float16_b and
// Float32 hold exactly, so no tolerance is needed for any output format.
inline bool typecast_compare_exact(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) {
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace unit_tests::sfpu_util

namespace unit_tests::compute::sfpu {

// Stimulus seed, fixed so every run (and every Merge Gate failure) sees the same inputs.
constexpr int sfpu_test_seed = 42;

struct SfpuConfig {
    size_t num_tiles = 0;
    size_t tile_byte_size = 0;
    tt::DataFormat l1_input_data_format = tt::DataFormat::Invalid;
    tt::DataFormat l1_output_data_format = tt::DataFormat::Invalid;
    CoreRangeSet cores;
    std::string sfpu_op;
    bool approx_mode = true;
    bool dst_full_sync_en = true;  // SyncFull by default (matches today's implicit behavior)
    bool unpack_to_dest =
        false;  // route input DFB to Dest (unpack_modes=UnpackToDest); pair with en_32bit_dest for 32-bit Dest
    bool en_32bit_dest = false;
    // 0 = num_output_tiles if set, else num_tiles; fewer entries make the packer wait on the writer (pack
    // back-pressure)
    size_t out_dfb_entries = 0;
    // DEST placement (unary path of eltwise_sfpu_2_0.cpp). dst_tile_start: DEST index the tile(s) land at and are
    // packed back from. section_ntiles > 0: one DEST section of that many tiles per tile_regs_acquire instead of one
    // tile, placed with one copy_block, or with one copy_tile per tile when section_use_copy_tile is set. Section
    // mode needs sfpu_op = "datacopy": the SFPU chains all target DEST tile 0.
    size_t dst_tile_start = 0;
    size_t section_ntiles = 0;
    bool section_use_copy_tile = false;
    // A compute kernel other than eltwise_sfpu_2_0.cpp, and the number of tiles it produces (0 = num_tiles).
    std::string compute_kernel;
    size_t num_output_tiles = 0;
    // Tile shape of both DFBs; 32x32 when unset.
    std::optional<Tile> tile;
};

size_t tile_bytes(const SfpuConfig& cfg, tt::DataFormat fmt) {
    return cfg.tile ? cfg.tile->get_tile_size(fmt) : tt::tile_size(fmt);
}

// Builds a DataflowBufferSpec. `entry_size` is derived from `fmt` so that input and output
// DFBs are correctly sized even when their formats differ (e.g. Int8 in → Int32 out).
DataflowBufferSpec make_dfb_spec(const DFBSpecName& id, const SfpuConfig& cfg, tt::DataFormat fmt) {
    return {
        .unique_id = id,
        .entry_size = static_cast<uint32_t>(tile_bytes(cfg, fmt)),
        .num_entries = static_cast<uint32_t>(cfg.num_tiles),
        .data_format_metadata = fmt,
        .tile_format_metadata = cfg.tile,
    };
}

// Converts a string→string defines map to the CompilerOptions::Defines vector form.
KernelSpec::CompilerOptions::Defines to_kernel_defines(const std::map<std::string, std::string>& m) {
    KernelSpec::CompilerOptions::Defines defines;
    for (const auto& [k, v] : m) {
        defines.emplace(k, v);
    }
    return defines;
}

/// Builds and runs the single-input SFPU pipeline on one core and returns the raw DST bytes:
///
///   DRAM(in) -> reader_unary -> in DFB(in_fmt) -> eltwise_sfpu(`defines`) -> out DFB(out_fmt) -> writer_unary -> DRAM
///
/// Generic over the (input, output) data formats in `cfg`, so scalar-math unary ops (in == out) and
/// data-conversion ops like typecast (in != out, differing tile widths) share one harness. Cross-arch:
/// keeps the Gen1+Gen2 data-movement config and the MeshWorkload dispatch path. Callers supply the
/// compute `defines` (op selection / chain) and the packed SRC bytes, and verify the returned DST bytes.
/// `compute_kernel` swaps in another compute kernel, and `num_output_tiles` sets how many tiles it writes.
std::vector<uint32_t> run_sfpu_pipeline(
    distributed::MeshDevice& mesh_device,
    const SfpuConfig& test_config,
    const std::map<std::string, std::string>& defines,
    const std::vector<uint32_t>& packed_input) {
    auto& cq = mesh_device.mesh_command_queue(0);
    const size_t in_bytes = test_config.num_tiles * tile_bytes(test_config, test_config.l1_input_data_format);
    const size_t num_output_tiles =
        test_config.num_output_tiles != 0 ? test_config.num_output_tiles : test_config.num_tiles;
    const size_t out_bytes = num_output_tiles * tile_bytes(test_config, test_config.l1_output_data_format);

    auto input_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in_bytes},
        {.page_size = in_bytes, .buffer_type = BufferType::DRAM},
        &mesh_device);
    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = out_bytes},
        {.page_size = out_bytes, .buffer_type = BufferType::DRAM},
        &mesh_device);

    // Every parametrization of these tests uses a single-core CoreRangeSet of {0, 0};
    // The Program constructor models the kernel set per single-core WorkUnit.
    TT_FATAL(
        test_config.cores.ranges().size() == 1,
        "sfpu test expects a single CoreRange (got {})",
        test_config.cores.size());
    const CoreRange& core_range = *test_config.cores.ranges().begin();
    TT_FATAL(core_range.start_coord == core_range.end_coord, "sfpu test expects a single-core CoreRange");
    const CoreCoord core = core_range.start_coord;
    const NodeCoord node{core.x, core.y};

    const DFBSpecName IN_DFB{"in_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    const DataflowBufferSpec in_dfb_spec = make_dfb_spec(IN_DFB, test_config, test_config.l1_input_data_format);
    DataflowBufferSpec out_dfb_spec = make_dfb_spec(OUT_DFB, test_config, test_config.l1_output_data_format);
    out_dfb_spec.num_entries = static_cast<uint32_t>(num_output_tiles);
    if (test_config.out_dfb_entries != 0) {
        out_dfb_spec.num_entries = static_cast<uint32_t>(test_config.out_dfb_entries);
    }

    DataMovementHardwareConfig reader_hw_config;
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
        reader_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        reader_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                },
        };
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::PRODUCER,
            .access_pattern = DFBAccessPattern::STRIDED,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "bank_id", "num_tiles"}},
        .hw_config = reader_hw_config,
    };

    DataMovementHardwareConfig writer_hw_config;
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
        writer_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        writer_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
    }

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::CONSUMER,
            .access_pattern = DFBAccessPattern::STRIDED,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = writer_hw_config,
    };

    ComputeHardwareConfig compute_hw_config;
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (test_config.unpack_to_dest) {
        unpack_modes = {{IN_DFB, tt::tt_metal::UnpackMode::UnpackToDest}};
    }
    const bool fp32_dest_acc_en = test_config.en_32bit_dest;
    compute_hw_config = ComputeHardwareConfig{
        .sfpu_precision_mode =
            test_config.approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !test_config.dst_full_sync_en,
        .unpack_modes = unpack_modes,
    };

    // DEST placement knobs, see SfpuConfig. In section mode the compute kernel handles section_ntiles tiles per
    // tile_regs_acquire, so it loops num_tiles / section_ntiles times.
    std::map<std::string, std::string> compute_defines = defines;
    if (test_config.dst_tile_start != 0) {
        compute_defines["DST_TILE_START"] = std::to_string(test_config.dst_tile_start);
    }
    if (test_config.section_ntiles != 0) {
        TT_FATAL(
            test_config.num_tiles % test_config.section_ntiles == 0,
            "num_tiles ({}) must be a multiple of section_ntiles ({})",
            test_config.num_tiles,
            test_config.section_ntiles);
        compute_defines["SECTION_NTILES"] = std::to_string(test_config.section_ntiles);
        if (test_config.section_use_copy_tile) {
            compute_defines["SECTION_USE_COPY_TILE"] = "1";
        }
    }
    const uint32_t per_core_block_cnt = static_cast<uint32_t>(
        test_config.section_ntiles != 0 ? test_config.num_tiles / test_config.section_ntiles : test_config.num_tiles);

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = test_config.compute_kernel.empty()
                      ? "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu_2_0.cpp"
                      : test_config.compute_kernel,
        .num_threads = 1,
        .compiler_options = {.defines = to_kernel_defines(compute_defines)},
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
        .compile_time_args = {{"per_core_block_cnt", per_core_block_cnt}, {"per_core_block_size", 1u}},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "sfpu_compute",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {in_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src_addr", input_dram_buffer->address()},
                 {"bank_id", 0u},
                 {"num_tiles", static_cast<uint32_t>(test_config.num_tiles)}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", output_dram_buffer->address()},
                 {"bank_id", 0u},
                 {"num_tiles", static_cast<uint32_t>(num_output_tiles)}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program.set_program_run_args(params);

    distributed::EnqueueWriteMeshBuffer(cq, input_dram_buffer, packed_input, /*blocking=*/true);
    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> dest_buffer_data;
    distributed::EnqueueReadMeshBuffer(cq, dest_buffer_data, output_dram_buffer, /*blocking=*/true);
    return dest_buffer_data;
}

// Triage for an fp32 unpack-to-dest mismatch: per output tile, the fraction of words equal to every golden tile (g) and
// every input tile (in), plus the zero count. "tile t == g(t+1)" means the next section overwrote this one before pack
// read it; "== in(t)" means the SFPU did not touch it; all near 0 means garbage.
void log_fp32_tile_match_fractions(
    const std::vector<uint32_t>& dest_buffer_data,
    const std::vector<uint32_t>& packed_golden,
    const std::vector<uint32_t>& packed_input,
    size_t num_tiles) {
    constexpr size_t wpt = tt::constants::TILE_HW;
    for (size_t t = 0; t < num_tiles; ++t) {
        std::string line;
        for (size_t j = 0; j < num_tiles; ++j) {
            size_t eq_g = 0, eq_in = 0;
            for (size_t i = 0; i < wpt; ++i) {
                eq_g += (dest_buffer_data[t * wpt + i] == packed_golden[j * wpt + i]);
                eq_in += (dest_buffer_data[t * wpt + i] == packed_input[j * wpt + i]);
            }
            line += fmt::format(" g{}={:.2f} in{}={:.2f}", j, double(eq_g) / wpt, j, double(eq_in) / wpt);
        }
        size_t zeros = 0;
        for (size_t i = 0; i < wpt; ++i) {
            zeros += (dest_buffer_data[t * wpt + i] == 0);
        }
        log_info(tt::LogTest, "fp32 out tile {} match fractions:{} zeros={}/{}", t, line, zeros, wpt);
    }
}

/// @brief Does Dram --> Reader --> CB --> Sfpu Compute --> CB --> Writer --> Dram. So far, enqueue APIs only added to
/// grayskull
/// @param device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool run_sfpu_all_same_buffer(distributed::MeshDevice& mesh_device, const SfpuConfig& test_config) {
    const size_t byte_size = test_config.num_tiles * test_config.tile_byte_size;

    // Input
    const bool is_fp32 = (test_config.l1_input_data_format == tt::DataFormat::Float32);
    const bool is_relu_family =
        test_config.sfpu_op == "relu" || test_config.sfpu_op == "relu_min" || test_config.sfpu_op == "relu_max";
    TT_FATAL(
        !is_fp32 || is_relu_family || test_config.sfpu_op == "datacopy" || test_config.sfpu_op == "exp_exact_c" ||
            test_config.sfpu_op == "exponential",
        "Float32 SFPU path supports relu / relu_min / relu_max / datacopy / exp_exact_c / exponential only in v1");
    const size_t element_size = is_fp32 ? sizeof(float) : sizeof(bfloat16);
    const size_t numel = byte_size / element_size;
    const int seed = sfpu_test_seed;
    const bool relu_threshold_op = test_config.sfpu_op == "relu_min" || test_config.sfpu_op == "relu_max";
    std::vector<uint32_t> packed_input =
        is_fp32 ? generate_packed_uniform_random_vector<uint32_t, float>(
                      relu_threshold_op ? -2.0f : -1.0f, relu_threshold_op ? 10.0f : 1.0f, numel, seed)
                : sfpu_util::generate_packed_sfpu_input(numel, test_config.sfpu_op, seed);

    // The kernel defines of a chain: its own, plus every include the chain kernel may want.
    const auto kernel_defines = [&](std::map<std::string, std::string> sfpu_defines) {
        sfpu_defines["SFPU_UNARY_OP"] = "1";
        // For chains that take the approximation mode as a template argument (mish_tile): APPROX is
        // declared only on the math TRISC, so name the fixture's mode as a literal instead.
        sfpu_defines["SFPU_OP_APPROX"] = test_config.approx_mode ? "true" : "false";
        sfpu_defines["SFPU_OP_EXP_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_GELU_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_RECIP_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_SQRT_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_RSQRT_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_ERF_ERFC_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_ELU_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_NEG_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_SOFTPLUS_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_CLAMP_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_RELU_FAMILY_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_ROUND_FAMILY_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_COMPUTE_KERNEL_API_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_BINOP_WITH_SCALAR_INCLUDE"] = "1";
        sfpu_defines["SFPU_OP_UNARY_COMP_INCLUDE"] = "1";
        return sfpu_defines;
    };

    // Golden output
    std::vector<uint32_t> packed_golden;
    if (is_fp32) {
        // 1:1 element-to-word; bit_cast in/out per-element.
        packed_golden.resize(packed_input.size());
        for (size_t i = 0; i < packed_input.size(); ++i) {
            const float in = std::bit_cast<float>(packed_input[i]);
            packed_golden[i] = std::bit_cast<uint32_t>(sfpu_util::sfpu_function(test_config.sfpu_op, in));
        }
        if (sfpu_util::is_partial_tile_sfpu_op(test_config.sfpu_op)) {
            // Only the lanes the vector mode and iteration count reach are written; the rest keep the input.
            for (size_t i = 0; i < packed_golden.size(); ++i) {
                if (!sfpu_util::is_written_by_partial_tile_op(test_config.sfpu_op, i % 1024)) {
                    packed_golden[i] = packed_input[i];
                }
            }
        }
    } else {
        auto input = unpack_vector<bfloat16, uint32_t>(packed_input);
        std::vector<bfloat16> golden(input.size());
        if (sfpu_util::is_tile_layout_sfpu_op(test_config.sfpu_op)) {
            // Dest holds bf16 for a 16-bit Dest; with a 32-bit Dest the partial products stay fp32.
            const auto store = [&](float v) { return test_config.en_32bit_dest ? v : static_cast<float>(bfloat16(v)); };
            for (size_t base = 0; base < input.size(); base += 1024) {
                std::vector<float> tile(input.begin() + base, input.begin() + base + 1024);
                const auto out = sfpu_util::tile_layout_golden(test_config.sfpu_op, tile, store);
                std::transform(out.begin(), out.end(), golden.begin() + base, [](float v) { return bfloat16(v); });
            }
        } else {
            std::transform(input.begin(), input.end(), golden.begin(), [&](const bfloat16& val) {
                return sfpu_util::sfpu_function(test_config.sfpu_op, val);
            });
        }
        if (sfpu_util::is_partial_tile_sfpu_op(test_config.sfpu_op)) {
            // Only the lanes the vector mode and iteration count reach are written; the rest keep the input.
            for (size_t i = 0; i < golden.size(); ++i) {
                if (!sfpu_util::is_written_by_partial_tile_op(test_config.sfpu_op, i % 1024)) {
                    golden[i] = input[i];
                }
            }
        }
        if (sfpu_util::is_row_range_sfpu_op(test_config.sfpu_op)) {
            // The rows of the range carry the bits the whole-tile fill_tile writes for the value on this device
            // (a reference run: a NaN arrives in L1 as +inf and -0.0 as +0.0, which is the fill family's behaviour,
            // not this op's), every other row the input's bits.
            const auto ref = unpack_vector<bfloat16, uint32_t>(run_sfpu_pipeline(
                mesh_device,
                test_config,
                kernel_defines(sfpu_util::fill_rows_reference_defines(test_config.sfpu_op)),
                packed_input));
            for (size_t i = 0; i < golden.size(); ++i) {
                golden[i] = sfpu_util::is_written_by_row_range_op(test_config.sfpu_op, i % 1024) ? ref[i] : input[i];
            }
        }
        packed_golden = pack_vector<uint32_t, bfloat16>(golden);
    }

    const std::map<std::string, std::string> sfpu_defines =
        kernel_defines(sfpu_util::sfpu_defines_of(test_config.sfpu_op));

    const auto dest_buffer_data = run_sfpu_pipeline(mesh_device, test_config, sfpu_defines, packed_input);
    const bool ok =
        is_fp32 ? sfpu_util::is_close_packed_sfpu_output_f32(dest_buffer_data, packed_golden, test_config.sfpu_op)
                : sfpu_util::is_close_packed_sfpu_output(dest_buffer_data, packed_golden, test_config.sfpu_op);
    if (!ok && is_fp32) {
        log_fp32_tile_match_fractions(dest_buffer_data, packed_golden, packed_input, test_config.num_tiles);
    } else if (
        !ok && !is_fp32 &&
        (sfpu_util::is_tile_layout_sfpu_op(test_config.sfpu_op) ||
         sfpu_util::is_row_range_sfpu_op(test_config.sfpu_op)) &&
        sfpu_util::is_exact_unary_sfpu_op(test_config.sfpu_op)) {
        // Name the elements that differ in (tile, row, col) of the 32x32 tile, so a store that lands
        // outside its tile shows up as the positions it hit.
        const auto got = unpack_vector<bfloat16, uint32_t>(dest_buffer_data);
        const auto want = unpack_vector<bfloat16, uint32_t>(packed_golden);
        size_t mismatches = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::bit_cast<uint16_t>(got[i]) == std::bit_cast<uint16_t>(want[i])) {
                continue;
            }
            if (mismatches++ < 8) {
                const size_t in_tile = i % 1024, face = in_tile / 256;
                const size_t row = (face / 2) * 16 + (in_tile % 256) / 16, col = (face % 2) * 16 + in_tile % 16;
                log_error(
                    tt::LogTest,
                    "{}: tile {} row {} col {}: got {} (0x{:04x}) want {} (0x{:04x})",
                    test_config.sfpu_op,
                    i / 1024,
                    row,
                    col,
                    static_cast<float>(got[i]),
                    std::bit_cast<uint16_t>(got[i]),
                    static_cast<float>(want[i]),
                    std::bit_cast<uint16_t>(want[i]));
            }
        }
        log_error(tt::LogTest, "{}: {} of {} elements differ", test_config.sfpu_op, mismatches, got.size());
    }
    return ok;
}

/// Int32 unary SFPU ops: Int8 L1 -> 32-bit Dest -> Int32 L1, compared exactly. Inputs are non-negative,
/// except for the signed ops (is_signed_int32_unary_op), which get every other nonzero value negated, and the
/// native Int32 ops (is_native_int32_unary_op), which read two's-complement Int32 L1 through unpack-to-dest.
bool run_sfpu_int32_unary(distributed::MeshDevice& mesh_device, const SfpuConfig& test_config) {
    const size_t numel = test_config.num_tiles * 1024;
    const int seed = sfpu_test_seed;
    const bool native_int32 = sfpu_util::is_native_int32_unary_op(test_config.sfpu_op);
    std::vector<uint32_t> packed_input;
    std::vector<int32_t> values(numel);
    if (native_int32) {
        packed_input = sfpu_util::generate_int32_unary_inputs(numel, seed);
        for (size_t i = 0; i < numel; ++i) {
            values[i] = std::bit_cast<int32_t>(packed_input[i]);
        }
    } else {
        packed_input = sfpu_util::generate_non_negative_int8_binary_inputs(numel, test_config.sfpu_op, seed).first;
        if (sfpu_util::is_signed_int32_unary_op(test_config.sfpu_op)) {
            // Flip the sign of every other value; zeros stay +0 (0x80, a sign-magnitude -0, is not a value).
            for (size_t i = 0; i < numel; i += 2) {
                const uint32_t shift = 8 * (i % 4);
                if (((packed_input[i / 4] >> shift) & 0x7Fu) != 0) {
                    packed_input[i / 4] |= 0x80u << shift;
                }
            }
        }
        for (size_t i = 0; i < numel; ++i) {
            values[i] = sign_mag_byte_to_int8(static_cast<uint8_t>(packed_input[i / 4] >> (8 * (i % 4))));
        }
    }
    std::vector<int32_t> expected(numel);
    if (native_int32) {
        std::transform(values.begin(), values.end(), expected.begin(), [&](int32_t x) {
            return sfpu_util::native_int32_unary_result(test_config.sfpu_op, x);
        });
    } else if (test_config.sfpu_op == "sum_int_col" || test_config.sfpu_op == "sum_int_row") {
        for (size_t base = 0; base < numel; base += 1024) {
            const std::vector<int32_t> tile(values.begin() + base, values.begin() + base + 1024);
            const auto out = sfpu_util::int_tile_layout_golden(test_config.sfpu_op, tile);
            std::copy(out.begin(), out.end(), expected.begin() + base);
        }
    } else {
        std::transform(values.begin(), values.end(), expected.begin(), [&](int32_t x) {
            return sfpu_util::int32_unary_result(test_config.sfpu_op, x);
        });
    }
    std::vector<uint32_t> packed_golden(numel);
    // Native Int32 packs two's complement; the Int8-promoted path packs the sign-magnitude Dest encoding.
    std::transform(expected.begin(), expected.end(), packed_golden.begin(), [&](int32_t v) {
        return native_int32 ? std::bit_cast<uint32_t>(v) : int32_to_sign_mag_word(v);
    });

    std::map<std::string, std::string> sfpu_defines = sfpu_util::sfpu_int32_unary_op_to_op_name.at(test_config.sfpu_op);
    sfpu_defines["SFPU_UNARY_OP"] = "1";
    const auto dest_buffer_data = run_sfpu_pipeline(mesh_device, test_config, sfpu_defines, packed_input);
    return dest_buffer_data == packed_golden;
}

// ---- rand / dropout ------------------------------------------------------------------------------
//
// No element-wise golden, so these check the properties the tt-llk rand / dropout tests check: range
// and uniformity (rand), 0 or x * scale with a dropped fraction near p (dropout), and that a seed
// repeats its output exactly while another seed changes it.
namespace sfpu_random {

constexpr uint32_t seed = 0x12345678u;
constexpr uint32_t other_seed = 0x9E3779B9u;

// rand: from = -4, scale = 8, so every draw lies in [-4, 4].
constexpr float rand_from = -4.0f;
constexpr float rand_scale = 8.0f;
// dropout: p = 0.5 (passed as p * INT_MAX) and scale = 1 / (1 - p) = 2, exact in bf16.
constexpr uint32_t dropout_half_probability = 0x3FFFFFFFu;
constexpr float dropout_scale = 2.0f;

std::map<std::string, std::string> defines(const std::string& op_name, uint32_t prng_seed) {
    std::map<std::string, std::string> d{{"SFPU_UNARY_OP", "1"}};
    if (op_name == "rand") {
        d["SFPU_OP_RAND_INCLUDE"] = "1";
        d["SFPU_OP_INIT_0"] = fmt::format("rand_tile_init({:#x}u);", prng_seed);
        d["SFPU_OP_CHAIN_0"] = fmt::format(
            "rand_tile(0, {:#x}u, {:#x}u);", std::bit_cast<uint32_t>(rand_from), std::bit_cast<uint32_t>(rand_scale));
        return d;
    }
    const uint32_t probability = op_name == "dropout" ? dropout_half_probability : 0u;
    TT_FATAL(op_name == "dropout" || op_name == "dropout_p0", "Unsupported random op_name {}", op_name);
    d["SFPU_OP_DROPOUT_INCLUDE"] = "1";
    d["SFPU_OP_INIT_0"] = fmt::format("dropout_kernel_init({:#x}u);", prng_seed);
    d["SFPU_OP_CHAIN_0"] =
        fmt::format("dropout_tile(0, {:#x}u, {:#x}u);", probability, std::bit_cast<uint32_t>(dropout_scale));
    return d;
}

bool check_rand(const std::vector<bfloat16>& out) {
    const size_t n = out.size();
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const auto& v : out) {
        const float f = static_cast<float>(v);
        if (!std::isfinite(f) || f < rand_from || f > rand_from + rand_scale) {
            log_error(tt::LogTest, "rand: {} lies outside [{}, {}]", f, rand_from, rand_from + rand_scale);
            return false;
        }
        sum += f;
        sum_sq += static_cast<double>(f) * f;
    }
    // Uniform: mean within 6 sigma / sqrt(n) of the midpoint (plus one bf16 ulp at 4 for the truncating
    // store), and the standard deviation within 15% of scale / sqrt(12).
    const double sigma = rand_scale / std::sqrt(12.0);
    const double mean = sum / n;
    const double std_dev = std::sqrt(std::max(0.0, sum_sq / n - mean * mean));
    const double mean_tol = 6.0 * sigma / std::sqrt(static_cast<double>(n)) + 1.0 / 32;
    const std::set<float> distinct(out.begin(), out.end());
    if (std::fabs(mean - (rand_from + rand_scale / 2)) > mean_tol || std::fabs(std_dev - sigma) > 0.15 * sigma ||
        distinct.size() < 64) {
        log_error(
            tt::LogTest, "rand: mean {} std {} with {} distinct values is not uniform", mean, std_dev, distinct.size());
        return false;
    }
    return true;
}

bool check_dropout(const std::string& op_name, const std::vector<bfloat16>& in, const std::vector<bfloat16>& out) {
    size_t dropped = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const float got = static_cast<float>(out[i]);
        const float kept = static_cast<float>(in[i]) * dropout_scale;
        if (got == 0.0f) {
            ++dropped;
        } else if (got != kept) {
            log_error(tt::LogTest, "{}: element {} is {}, neither 0 nor {}", op_name, i, got, kept);
            return false;
        }
    }
    const double dropped_fraction = static_cast<double>(dropped) / out.size();
    // p = 0 keeps every element; p = 0.5 drops 0.5 +- 0.05 (over 4.5 sigma at 2048 elements).
    const bool ok = op_name == "dropout_p0" ? dropped == 0 : std::fabs(dropped_fraction - 0.5) <= 0.05;
    if (!ok) {
        log_error(tt::LogTest, "{}: dropped fraction {}", op_name, dropped_fraction);
    }
    return ok;
}

}  // namespace sfpu_random

/// rand / dropout: bf16 L1 through a 16- or 32-bit Dest. Runs seed A, seed B, then seed A again.
bool run_sfpu_random(distributed::MeshDevice& mesh_device, const SfpuConfig& test_config) {
    const size_t numel = test_config.num_tiles * 1024;
    // dropout scales its input, so keep it away from 0 (a kept 0 would read as dropped).
    const auto packed_input =
        generate_packed_uniform_random_vector<uint32_t, bfloat16>(0.5f, 2.0f, numel, sfpu_test_seed);
    const auto input = unpack_vector<bfloat16, uint32_t>(packed_input);

    const auto run = [&](uint32_t prng_seed) {
        return unpack_vector<bfloat16, uint32_t>(run_sfpu_pipeline(
            mesh_device, test_config, sfpu_random::defines(test_config.sfpu_op, prng_seed), packed_input));
    };
    const auto first = run(sfpu_random::seed);
    const auto other = run(sfpu_random::other_seed);
    const auto again = run(sfpu_random::seed);

    for (const auto* out : {&first, &other}) {
        const bool ok = test_config.sfpu_op == "rand" ? sfpu_random::check_rand(*out)
                                                      : sfpu_random::check_dropout(test_config.sfpu_op, input, *out);
        if (!ok) {
            return false;
        }
    }
    if (first != again) {
        log_error(tt::LogTest, "{}: the same seed gave a different output", test_config.sfpu_op);
        return false;
    }
    if (test_config.sfpu_op == "dropout_p0") {
        return first == other;  // nothing is drawn at p = 0
    }
    // rand: at least 90% of the draws change with the seed (as in the tt-llk test); dropout: the mask changes.
    size_t different = 0;
    for (size_t i = 0; i < first.size(); ++i) {
        different += first[i] != other[i];
    }
    const size_t min_different = test_config.sfpu_op == "rand" ? first.size() * 9 / 10 : 1;
    if (different < min_different) {
        log_error(
            tt::LogTest,
            "{}: another seed changed only {} of {} elements",
            test_config.sfpu_op,
            different,
            first.size());
        return false;
    }
    return true;
}

// ---- ema -----------------------------------------------------------------------------------------
//
// ema_tile(i) writes alpha * previous + beta * x down each column of tile i into tile i + 1. The carry
// continues into the next tile until ema_clear_previous_output, so a multi-tile run checks it too.
namespace sfpu_ema {

constexpr float alpha = 0.75f;
constexpr float beta = 0.25f;

}  // namespace sfpu_ema

bool run_sfpu_ema(distributed::MeshDevice& mesh_device, const SfpuConfig& test_config) {
    const size_t numel = test_config.num_tiles * 1024;
    const auto packed_input =
        generate_packed_uniform_random_vector<uint32_t, bfloat16>(-4.0f, 4.0f, numel, sfpu_test_seed);
    const auto input = unpack_vector<bfloat16, uint32_t>(packed_input);

    // Float32 carry, as the kernel keeps it in an LREG; only the stored output is rounded.
    std::vector<bfloat16> golden(numel);
    std::array<float, 32> previous{};
    for (size_t base = 0; base < numel; base += 1024) {
        for (size_t row = 0; row < 32; ++row) {
            for (size_t col = 0; col < 32; ++col) {
                const size_t i = base + sfpu_util::tile_order_index(row, col);
                previous[col] = sfpu_ema::alpha * previous[col] + sfpu_ema::beta * static_cast<float>(input[i]);
                golden[i] = bfloat16(previous[col]);
            }
        }
    }

    const std::map<std::string, std::string> defines{
        {"SFPU_UNARY_OP", "1"},
        {"SFPU_OP_EMA_INCLUDE", "1"},
        {"SFPU_OP_INIT_0",
         fmt::format(
             "ema_init({:#x}u, {:#x}u); ema_clear_previous_output();",
             std::bit_cast<uint32_t>(sfpu_ema::alpha),
             std::bit_cast<uint32_t>(sfpu_ema::beta))},
        {"SFPU_OP_CHAIN_0", "ema_tile(0);"},
        {"SFPU_PACK_DST_INDEX", "1"}};
    const auto out = run_sfpu_pipeline(mesh_device, test_config, defines, packed_input);
    // One bf16 ulp of the output (2^-7 relative), plus the 16-bit Dest's rounding of the input.
    return is_close_packed_vectors<bfloat16, uint32_t>(
        out, pack_vector<uint32_t, bfloat16>(golden), [](const bfloat16& a, const bfloat16& b) {
            return is_close(a, b, 0.02f /*rtol*/, 0.02f /*atol*/);
        });
}

// ---- welford ------------------------------------------------------------------------------------
//
// welford_sfpu_2_0.cpp: mean and population variance of each column over the rows of num_tiles stacked input
// tiles, in row 0 of two output tiles. sfpu_op "welford" runs Welford's online update, "welford_two_pass"
// the shifted two-pass kernels.
bool run_sfpu_welford(distributed::MeshDevice& mesh_device, SfpuConfig test_config) {
    const size_t num_tiles = test_config.num_tiles;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_HW;
    using tt::constants::TILE_WIDTH;
    const size_t numel = num_tiles * TILE_HW;
    // Non-zero mean, so the anchor add-back and the running mean are exercised away from zero.
    const auto packed_input =
        generate_packed_uniform_random_vector<uint32_t, bfloat16>(6.0f, 10.0f, numel, sfpu_test_seed);
    const auto input = unpack_vector<bfloat16, uint32_t>(packed_input);

    std::array<double, TILE_WIDTH> mean{};
    std::array<double, TILE_WIDTH> variance{};
    const double rows = static_cast<double>(TILE_HEIGHT * num_tiles);
    for (size_t col = 0; col < TILE_WIDTH; ++col) {
        for (size_t base = 0; base < numel; base += TILE_HW) {
            for (size_t row = 0; row < TILE_HEIGHT; ++row) {
                mean[col] += static_cast<float>(input[base + sfpu_util::tile_order_index(row, col)]);
            }
        }
        mean[col] /= rows;
        for (size_t base = 0; base < numel; base += TILE_HW) {
            for (size_t row = 0; row < TILE_HEIGHT; ++row) {
                const double d = static_cast<float>(input[base + sfpu_util::tile_order_index(row, col)]) - mean[col];
                variance[col] += d * d;
            }
        }
        variance[col] /= rows;
    }

    std::map<std::string, std::string> defines;
    if (test_config.sfpu_op == "welford_two_pass") {
        defines["WELFORD_TWO_PASS"] = "1";
        defines["WELFORD_TWO_PASS_RECIPROCAL_BITS"] =
            fmt::format("{:#x}u", std::bit_cast<uint32_t>(static_cast<float>(1.0 / rows)));
    }
    test_config.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/welford_sfpu_2_0.cpp";
    test_config.num_output_tiles = 2;
    const auto out =
        unpack_vector<bfloat16, uint32_t>(run_sfpu_pipeline(mesh_device, test_config, defines, packed_input));

    // Only row 0 of each output tile is written.
    bool ok = true;
    for (size_t col = 0; col < TILE_WIDTH; ++col) {
        const float got_mean = static_cast<float>(out[sfpu_util::tile_order_index(0 /*row*/, col)]);
        const float got_variance = static_cast<float>(out[TILE_HW + sfpu_util::tile_order_index(0 /*row*/, col)]);
        if (!is_close(got_mean, static_cast<float>(mean[col]), 0.01f /*rtol*/, 0.01f /*atol*/) ||
            !is_close(got_variance, static_cast<float>(variance[col]), 0.02f /*rtol*/, 0.01f /*atol*/)) {
            log_error(
                tt::LogTest,
                "{}: column {} mean {} (expected {}), variance {} (expected {})",
                test_config.sfpu_op,
                col,
                got_mean,
                mean[col],
                got_variance,
                variance[col]);
            ok = false;
        }
    }
    return ok;
}

namespace {

// Validates that cfg describes a single-core CoreRange and returns the Quasar NodeCoord.
NodeCoord extract_single_core_node(const SfpuConfig& cfg, const char* context) {
    TT_FATAL(cfg.cores.ranges().size() == 1, "{} expects a single CoreRange (got {})", context, cfg.cores.size());
    const CoreRange& cr = *cfg.cores.ranges().begin();
    TT_FATAL(cr.start_coord == cr.end_coord, "{} expects a single-core CoreRange", context);
    return {cr.start_coord.x, cr.start_coord.y};
}

// Builds a writer_unary KernelSpec bound to a single output DFB.
KernelSpec make_writer_unary_quasar_spec(const KernelSpecName& kernel_id, const DFBSpecName& out_dfb_id) {
    return {
        .unique_id = kernel_id,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {{
            .dfb_spec_name = out_dfb_id,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::CONSUMER,
            .access_pattern = DFBAccessPattern::STRIDED,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for_all = true,
                    },
            },
    };
}

// Creates a writer_unary kernel on the legacy (non-Quasar) path.
tt_metal::KernelHandle create_legacy_writer_kernel(tt_metal::Program& program, const SfpuConfig& cfg) {
    return tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        cfg.cores,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});
}

// Compiles `spec`, sets `params`, uploads each input buffer, launches on the device, and
// returns the raw output tile data. Shared by the binary and ternary Quasar SFPU runners.
std::vector<uint32_t> sfpu_quasar_run(
    distributed::MeshDevice& mesh_device,
    const ProgramSpec& spec,
    const ProgramRunArgs& params,
    const std::vector<std::pair<std::shared_ptr<distributed::MeshBuffer>, const std::vector<uint32_t>*>>& inputs,
    const std::shared_ptr<distributed::MeshBuffer>& out_buf) {
    Program program(mesh_device, spec);
    program.set_program_run_args(params);
    for (const auto& [buf, data] : inputs) {
        slow_dispatch::WriteToBuffer(*buf, *data);
    }
    LaunchProgram(mesh_device, std::move(program));
    std::vector<uint32_t> dest;
    slow_dispatch::ReadFromBuffer(*out_buf, dest);
    return dest;
}

}  // namespace

/// High-level flow:
///
///   DRAM(LHS) ─┐
///              ├─> Reader ─> in0/in1 DFB ─> SFPU Compute (eltwise_sfpu_2_0.cpp, SFPU_BINARY_OP) ─> out DFB ─> Writer
///              ─> DRAM(out)
///   DRAM(RHS) ─┘
///
/// @param mesh_device Device under test.
/// @param test_config - Configuration of the test -- see struct
/// @return
bool run_sfpu_binary_two_input_buffer(distributed::MeshDevice& mesh_device, const SfpuConfig& test_config) {
    const size_t per_buffer_byte_size_input = test_config.num_tiles * tt::tile_size(test_config.l1_input_data_format);
    const size_t per_buffer_byte_size_output = test_config.num_tiles * tt::tile_size(test_config.l1_output_data_format);

    auto input0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size_input},
        {.page_size = per_buffer_byte_size_input, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);
    auto input1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size_input},
        {.page_size = per_buffer_byte_size_input, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);
    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size_output},
        {.page_size = per_buffer_byte_size_output, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);

    const bool is_int8_op = sfpu_util::is_int8_binary_sfpu_op(test_config.sfpu_op);
    const bool is_int32_op = sfpu_util::is_int32_binary_sfpu_op(test_config.sfpu_op);
    const bool is_quant_op = sfpu_util::is_quant_binary_sfpu_op(test_config.sfpu_op);
    size_t element_size = sizeof(bfloat16);
    if (is_int8_op) {
        element_size = sizeof(int8_t);
    } else if (is_int32_op || is_quant_op) {
        element_size = sizeof(uint32_t);
    }
    const uint32_t numel = per_buffer_byte_size_input / element_size;
    const int seed = sfpu_test_seed;
    auto [packed_lhs, packed_rhs] = sfpu_util::generate_packed_sfpu_binary_inputs(numel, test_config.sfpu_op, seed);

    std::vector<uint32_t> packed_golden;
    if (is_quant_op) {
        packed_golden = sfpu_util::compute_packed_quant_binary_golden(packed_lhs, packed_rhs, test_config.sfpu_op);
    } else if (is_int8_op) {
        packed_golden = sfpu_util::compute_packed_int8_binary_golden(packed_lhs, packed_rhs, test_config.sfpu_op);
    } else if (is_int32_op) {
        packed_golden = sfpu_util::compute_packed_int32_binary_golden(packed_lhs, packed_rhs, test_config.sfpu_op);
    } else {
        auto lhs = unpack_vector<bfloat16, uint32_t>(packed_lhs);
        auto rhs = unpack_vector<bfloat16, uint32_t>(packed_rhs);
        std::vector<bfloat16> golden(lhs.size());
        if (test_config.sfpu_op == "reshuffle_rows") {
            golden = sfpu_util::reshuffle_rows_golden(lhs, rhs);
        } else if (!sfpu_util::is_sfpu_bcast_op(test_config.sfpu_op)) {
            std::transform(
                lhs.begin(), lhs.end(), rhs.begin(), golden.begin(), [&](const bfloat16& a, const bfloat16& b) {
                    return sfpu_util::sfpu_binary_function(test_config.sfpu_op, a, b);
                });
        }
        if (test_config.sfpu_op == "add_top_row") {
            // Only the top rows are written; the rest of DST[0] keeps the LHS tile.
            for (size_t i = 0; i < golden.size(); ++i) {
                if (!sfpu_util::is_add_top_row_element(i % 1024)) {
                    golden[i] = lhs[i];
                }
            }
        }
        if (sfpu_util::is_sfpu_bcast_op(test_config.sfpu_op)) {
            // Tiles are in face order: broadcast the RHS tile's column 0 (COL) or row 0 (ROW). Dest is
            // 32-bit, so the steps chain in fp32 and only the result is rounded.
            const auto& steps = sfpu_util::sfpu_bcast_op_steps.at(test_config.sfpu_op);
            for (size_t base = 0; base < golden.size(); base += 1024) {
                for (size_t row = 0; row < 32; ++row) {
                    for (size_t c = 0; c < 32; ++c) {
                        const size_t i = base + sfpu_util::tile_order_index(row, c);
                        float value = static_cast<float>(lhs[i]);
                        for (const auto& step : steps) {
                            const size_t b = base + (step.dim == sfpu_util::BcastDim::COL
                                                         ? sfpu_util::tile_order_index(row, 0 /*col*/)
                                                         : sfpu_util::tile_order_index(0 /*row*/, c));
                            value = sfpu_util::sfpu_bcast_binop(step.binop, value, static_cast<float>(rhs[b]));
                        }
                        golden[i] = bfloat16(value);
                    }
                }
            }
        }
        packed_golden = pack_vector<uint32_t, bfloat16>(golden);
    }

    std::map<std::string, std::string> sfpu_defines = sfpu_util::sfpu_binary_op_to_op_name.at(test_config.sfpu_op);
    sfpu_defines["SFPU_BINARY_OP"] = "1";
    std::shared_ptr<distributed::MeshBuffer> reshuffle_mask_buffer;
    if (test_config.sfpu_op == "reshuffle_rows") {
        // Mirrors RESHUFFLE_MASK_HEADER_BYTES in ckernel_sfpu_reshuffle_rows.h, which the host cannot include.
        constexpr uint32_t reshuffle_mask_header_bytes = 16;
        // The kernel reads its row mask from L1, at an address it takes as an argument: reserve L1 for it,
        // write the mask to this core's bank, and pass that address less the header the kernel skips.
        const auto mask = sfpu_util::reshuffle_rows_mask();
        std::vector<uint32_t> packed_mask(mask.size() / sizeof(uint32_t));
        std::memcpy(packed_mask.data(), mask.data(), mask.size());
        reshuffle_mask_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = mask.size()},
            {.page_size = mask.size(), .buffer_type = tt::tt_metal::BufferType::L1},
            &mesh_device);
        const CoreCoord core = test_config.cores.ranges().begin()->start_coord;
        const uint32_t bank_id = mesh_device.allocator()->get_bank_ids_from_logical_core(BufferType::L1, core).at(0);
        const uint32_t mask_addr =
            reshuffle_mask_buffer->address() + mesh_device.allocator()->get_bank_offset(BufferType::L1, bank_id);
        slow_dispatch::WriteToL1(mesh_device, core, mask_addr, packed_mask);
        sfpu_defines["SFPU_OP_CHAIN_0"] =
            fmt::format("reshuffle_rows_tile(0, {:#x}u);", mask_addr - reshuffle_mask_header_bytes);
    }

    const auto node = extract_single_core_node(test_config, "Metal 2.0 binary SFPU path");
    const DFBSpecName IN0_DFB{"in0_dfb"};
    const DFBSpecName IN1_DFB{"in1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = IN0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = IN1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for_all = true,
                    },
            },
    };

    // Native Int32 operands reach Dest through unpack-to-dest, not the FPU. The quant family needs
    // the same route for both operands, since routing one through an FPU datacopy would not leave it
    // as the raw 32-bit word the kernel reads.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (is_int32_op || test_config.unpack_to_dest) {
        unpack_modes = {
            {IN0_DFB, tt::tt_metal::UnpackMode::UnpackToDest}, {IN1_DFB, tt::tt_metal::UnpackMode::UnpackToDest}};
    }
    ComputeHardwareConfig compute_hw_config;
    compute_hw_config = ComputeHardwareConfig{
        .sfpu_precision_mode =
            test_config.approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        .enable_32_bit_dest = is_int8_op || is_int32_op || test_config.sfpu_op == "add_top_row" ||
                              sfpu_util::is_sfpu_bcast_op(test_config.sfpu_op) || test_config.en_32bit_dest,
        .unpack_modes = unpack_modes,
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = to_kernel_defines(sfpu_defines)},
        .dfb_bindings =
            {{
                 .dfb_spec_name = IN0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = IN1_DFB,
                 .accessor_name = "in1",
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
            {{"per_core_block_cnt", 1u}, {"per_core_block_size", static_cast<uint32_t>(test_config.num_tiles)}},
        .hw_config = compute_hw_config,
    };

    ProgramSpec spec{
        .name = "sfpu_binary_compute",
        .kernels = {reader_spec, make_writer_unary_quasar_spec(WRITER, OUT_DFB), compute_spec},
        .dataflow_buffers =
            {make_dfb_spec(IN0_DFB, test_config, test_config.l1_input_data_format),
             make_dfb_spec(IN1_DFB, test_config, test_config.l1_input_data_format),
             make_dfb_spec(OUT_DFB, test_config, test_config.l1_output_data_format)},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node}},
    };

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", input0_dram_buffer->address()},
                 {"src0_bank_id", 0u},
                 {"src1_addr", input1_dram_buffer->address()},
                 {"src1_bank_id", 0u},
                 {"num_tiles", static_cast<uint32_t>(test_config.num_tiles)}})},
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", output_dram_buffer->address()},
                 {"bank_id", 0u},
                 {"num_tiles", static_cast<uint32_t>(test_config.num_tiles)}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };

    const auto dest = sfpu_quasar_run(
        mesh_device,
        spec,
        params,
        {{input0_dram_buffer, &packed_lhs}, {input1_dram_buffer, &packed_rhs}},
        output_dram_buffer);
    return sfpu_util::is_close_packed_sfpu_output(dest, packed_golden, test_config.sfpu_op);
}

/// High-level flow:
///
///   DRAM(in0) ─┐
///   DRAM(in1) ─┼─> Reader ─> in0/in1/in2 DFB ─> SFPU Compute (eltwise_sfpu_2_0.cpp, SFPU_TERNARY_OP) ─> out DFB ─>
///   Writer ─> DRAM(out) DRAM(in2) ─┘
///
/// @param mesh_device Device under test.
/// @param test_config - Configuration of the test -- see struct
/// @return
bool run_sfpu_ternary_three_input_buffer(distributed::MeshDevice& mesh_device, const SfpuConfig& test_config) {
    const size_t per_buffer_byte_size = test_config.num_tiles * test_config.tile_byte_size;
    auto input0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size},
        {.page_size = per_buffer_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);
    auto input1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size},
        {.page_size = per_buffer_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);
    auto input2_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size},
        {.page_size = per_buffer_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);
    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = per_buffer_byte_size},
        {.page_size = per_buffer_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        &mesh_device);

    const size_t numel = per_buffer_byte_size / sizeof(bfloat16);
    const int seed = sfpu_test_seed;
    auto [packed_in0, packed_in1, packed_in2] =
        sfpu_util::generate_packed_sfpu_ternary_inputs(numel, test_config.sfpu_op, seed);

    auto in0 = unpack_vector<bfloat16, uint32_t>(packed_in0);
    auto in1 = unpack_vector<bfloat16, uint32_t>(packed_in1);
    auto in2 = unpack_vector<bfloat16, uint32_t>(packed_in2);
    std::vector<bfloat16> golden(in0.size());
    for (size_t i = 0; i < in0.size(); ++i) {
        golden[i] = sfpu_util::sfpu_ternary_function(test_config.sfpu_op, in0[i], in1[i], in2[i]);
    }
    std::vector<uint32_t> packed_golden = pack_vector<uint32_t, bfloat16>(golden);

    std::map<std::string, std::string> sfpu_defines = sfpu_util::sfpu_ternary_op_to_op_name.at(test_config.sfpu_op);
    sfpu_defines["SFPU_TERNARY_OP"] = "1";

    std::vector<uint32_t> dest_buffer_data;
    if (mesh_device.arch() == ARCH::QUASAR) {
        const DFBSpecName IN0_DFB{"in0_dfb"};
        const DFBSpecName IN1_DFB{"in1_dfb"};
        const DFBSpecName IN2_DFB{"in2_dfb"};
        const DFBSpecName OUT_DFB{"out_dfb"};
        const KernelSpecName READER{"reader"};
        const KernelSpecName WRITER{"writer"};
        const KernelSpecName COMPUTE{"compute"};

        const auto node = extract_single_core_node(test_config, "Metal 2.0 ternary SFPU path");

        KernelSpec reader_spec{
            .unique_id = READER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
            .num_threads = 1,
            .compiler_options = {.defines = {{"LOAD_BUF2_DATA", "1"}}},
            .dfb_bindings =
                {{
                     .dfb_spec_name = IN0_DFB,
                     .accessor_name = "in0",
                     .endpoint_type = DFBEndpointType::PRODUCER,
                     .access_pattern = DFBAccessPattern::STRIDED,
                 },
                 {
                     .dfb_spec_name = IN1_DFB,
                     .accessor_name = "in1",
                     .endpoint_type = DFBEndpointType::PRODUCER,
                     .access_pattern = DFBAccessPattern::STRIDED,
                 },
                 {
                     .dfb_spec_name = IN2_DFB,
                     .accessor_name = "in2",
                     .endpoint_type = DFBEndpointType::PRODUCER,
                     .access_pattern = DFBAccessPattern::STRIDED,
                 }},
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"src0_addr",
                      "src0_bank_id",
                      "src1_addr",
                      "src1_bank_id",
                      "num_tiles",
                      "src2_addr",
                      "src2_bank_id"}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_2xx =
                        DataMovementHardwareConfig::DataMovement2XXConfig{
                            .disable_dfb_implicit_sync_for_all = true,
                        },
                },
        };

        ComputeHardwareConfig compute_hw_config;
        compute_hw_config = ComputeHardwareConfig{
            .sfpu_precision_mode =
                test_config.approx_mode ? tt::tt_metal::Precision::Approximate : tt::tt_metal::Precision::Precise,
        };

        KernelSpec compute_spec{
            .unique_id = COMPUTE,
            .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu_2_0.cpp",
            .num_threads = 1,
            .compiler_options = {.defines = to_kernel_defines(sfpu_defines)},
            .dfb_bindings =
                {{
                     .dfb_spec_name = IN0_DFB,
                     .accessor_name = "in0",
                     .endpoint_type = DFBEndpointType::CONSUMER,
                     .access_pattern = DFBAccessPattern::STRIDED,
                 },
                 {
                     .dfb_spec_name = IN1_DFB,
                     .accessor_name = "in1",
                     .endpoint_type = DFBEndpointType::CONSUMER,
                     .access_pattern = DFBAccessPattern::STRIDED,
                 },
                 {
                     .dfb_spec_name = IN2_DFB,
                     .accessor_name = "in2",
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
                {{"per_core_block_cnt", 1u}, {"per_core_block_size", static_cast<uint32_t>(test_config.num_tiles)}},
            .hw_config = compute_hw_config,
        };

        ProgramSpec spec{
            .name = "sfpu_ternary_compute",
            .kernels = {reader_spec, make_writer_unary_quasar_spec(WRITER, OUT_DFB), compute_spec},
            .dataflow_buffers =
                {make_dfb_spec(IN0_DFB, test_config, test_config.l1_input_data_format),
                 make_dfb_spec(IN1_DFB, test_config, test_config.l1_input_data_format),
                 make_dfb_spec(IN2_DFB, test_config, test_config.l1_input_data_format),
                 make_dfb_spec(OUT_DFB, test_config, test_config.l1_output_data_format)},
            .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node}},
        };

        ProgramRunArgs params;
        params.kernel_run_args = {
            ProgramRunArgs::KernelRunArgs{
                .kernel = READER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"src0_addr", input0_dram_buffer->address()},
                     {"src0_bank_id", 0u},
                     {"src1_addr", input1_dram_buffer->address()},
                     {"src1_bank_id", 0u},
                     {"num_tiles", static_cast<uint32_t>(test_config.num_tiles)},
                     {"src2_addr", input2_dram_buffer->address()},
                     {"src2_bank_id", 0u}}),
            },
            ProgramRunArgs::KernelRunArgs{
                .kernel = WRITER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"dst_addr", output_dram_buffer->address()},
                     {"bank_id", 0u},
                     {"num_tiles", static_cast<uint32_t>(test_config.num_tiles)}}),
            },
            ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
        };
        dest_buffer_data = sfpu_quasar_run(
            mesh_device,
            spec,
            params,
            {{input0_dram_buffer, &packed_in0}, {input1_dram_buffer, &packed_in1}, {input2_dram_buffer, &packed_in2}},
            output_dram_buffer);
    } else {
        auto& cq = mesh_device.mesh_command_queue(0);
        tt_metal::Program program = tt_metal::CreateProgram(mesh_device);

        // reader_binary.cpp with LOAD_BUF2_DATA:
        //   {src0_addr, src0_bank, src1_addr, src1_bank, num_tiles, src2_addr, src2_bank}
        vector<uint32_t> reader_rt_args = {
            (uint32_t)input0_dram_buffer->address(),
            0u,
            (uint32_t)input1_dram_buffer->address(),
            0u,
            (uint32_t)test_config.num_tiles,
            (uint32_t)input2_dram_buffer->address(),
            0u,
        };
        vector<uint32_t> writer_rt_args = {
            (uint32_t)output_dram_buffer->address(), 0u, (uint32_t)test_config.num_tiles};
        // eltwise_sfpu.cpp ternary path reads {per_core_block_cnt, per_core_block_size} as compile-time args.
        vector<uint32_t> compute_kernel_args = {1u, (uint32_t)test_config.num_tiles};

        for (const CoreRange& core_range : test_config.cores.ranges()) {
            auto make_input_cb = [&](tt::CBIndex idx) {
                return tt_metal::CircularBufferConfig(per_buffer_byte_size, {{idx, test_config.l1_input_data_format}})
                    .set_page_size(idx, test_config.tile_byte_size);
            };
            tt_metal::CreateCircularBuffer(program, core_range, make_input_cb(tt::CBIndex::c_0));
            tt_metal::CreateCircularBuffer(program, core_range, make_input_cb(tt::CBIndex::c_1));
            tt_metal::CreateCircularBuffer(program, core_range, make_input_cb(tt::CBIndex::c_2));

            tt_metal::CircularBufferConfig l1_output_cb_config =
                tt_metal::CircularBufferConfig(
                    per_buffer_byte_size, {{tt::CBIndex::c_16, test_config.l1_output_data_format}})
                    .set_page_size(tt::CBIndex::c_16, test_config.tile_byte_size);
            tt_metal::CreateCircularBuffer(program, core_range, l1_output_cb_config);

            auto reader_kernel = tt_metal::CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
                test_config.cores,
                tt_metal::DataMovementConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                    .defines = {{"LOAD_BUF2_DATA", "1"}}});

            auto writer_kernel = create_legacy_writer_kernel(program, test_config);

            tt_metal::CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
                test_config.cores,
                tt_metal::ComputeConfig{
                    .dst_full_sync_en = true,
                    .math_approx_mode = test_config.approx_mode,
                    .compile_args = compute_kernel_args,
                    .defines = sfpu_defines});

            for (const CoreCoord& core_coord : core_range) {
                SetRuntimeArgs(program, reader_kernel, core_coord, reader_rt_args);
                SetRuntimeArgs(program, writer_kernel, core_coord, writer_rt_args);
            }
        }

        distributed::EnqueueWriteMeshBuffer(cq, input0_dram_buffer, packed_in0, /*blocking=*/true);
        distributed::EnqueueWriteMeshBuffer(cq, input1_dram_buffer, packed_in1, /*blocking=*/true);
        distributed::EnqueueWriteMeshBuffer(cq, input2_dram_buffer, packed_in2, /*blocking=*/true);
        LaunchProgram(mesh_device, std::move(program));
        distributed::EnqueueReadMeshBuffer(cq, dest_buffer_data, output_dram_buffer, /*blocking=*/true);
    }

    return sfpu_util::is_close_packed_sfpu_output(dest_buffer_data, packed_golden, test_config.sfpu_op);
}

/// High-level flow (single input, differing in/out formats):
///
///   DRAM(in, SRC) -> Reader -> in DFB(SRC) -> SFPU typecast(SRC->DST) -> out DFB(DST) -> Writer -> DRAM(out, DST)
///
/// MX <-> float pairs issue no SFPU op (the unpack/pack gasket performs the conversion); the kernel
/// chain still runs copy_tile + pack_tile, so the conversion happens symmetrically on both threads.
bool run_sfpu_typecast(
    distributed::MeshDevice& mesh_device, tt::DataFormat in_fmt, tt::DataFormat out_fmt, size_t num_tiles) {
    const size_t numel = num_tiles * tt::constants::TILE_HW;
    const int seed = sfpu_test_seed;
    auto vals = sfpu_util::generate_typecast_input(numel, seed, in_fmt, out_fmt);
    auto packed_in = sfpu_util::typecast_pack(in_fmt, vals);
    auto golden = sfpu_util::typecast_golden(in_fmt, out_fmt, packed_in);

    // Flag selection mirrors the typecast op / the tt-llk typecast test (see test_eltwise_unary_typecast.py:
    // _preserve_fp32_precision, _production_dest_acc, unpack_to_dest), so the compute-side datapath matches
    // the LLK reference these conversions pass under.
    const bool in_is_32bit = in_fmt == tt::DataFormat::Float32 || in_fmt == tt::DataFormat::Int32;
    const bool out_is_32bit = out_fmt == tt::DataFormat::Float32 || out_fmt == tt::DataFormat::Int32;

    // Narrow integer sources (Int8 / Int16 / UInt8) unpack to Dest.
    // See param_config.py:_resolve_quasar_typecast_variant.
    const bool narrow_int_source = sfpu_util::typecast_is_int(in_fmt) && !in_is_32bit;

    // preserve_fp32_precision: a Float32 input, or an 8-bit output promoted from a bf16/MX source.
    // An 8-bit input is neither, so it does not set this flag.
    const bool preserve_fp32 = in_fmt == tt::DataFormat::Float32 ||
                               (sfpu_util::typecast_is_8bit_int(out_fmt) &&
                                (in_fmt == tt::DataFormat::Float16_b || sfpu_util::typecast_is_mx(in_fmt)));

    // fp32_dest_acc_en: a 32-bit endpoint or preserve_fp32. A narrow source is neither, so this is out_is_32bit.
    // Production uses 32-bit Dest for an 8-bit input; this follows the LLK resolver.
    const bool fp32_dest_acc = preserve_fp32 || in_is_32bit || out_is_32bit;

    // 32-bit inputs and narrow integer sources unpack to Dest so the SFPU load sees the L1 bits.
    const bool unpack_to_dest = in_is_32bit || narrow_int_source;

    // typecast_tile_init<IN, OUT>() + typecast_tile<IN, OUT, DST_ACCUM_MODE, false>(0), with the format pair baked
    // into the template args via the device-side ckernel::DataFormat enum names. An Int8 endpoint here is
    // sign-magnitude in an Int8 circular buffer, so the call opts out of the two's complement default.
    std::map<std::string, std::string> defines;
    defines["SFPU_UNARY_OP"] = "1";
    defines["SFPU_OP_TYPECAST_INCLUDE"] = "1";
    const std::string tmpl = "<static_cast<uint32_t>(DataFormat::" + sfpu_util::typecast_device_format_name(in_fmt) +
                             "), static_cast<uint32_t>(DataFormat::" + sfpu_util::typecast_device_format_name(out_fmt) +
                             ")";
    defines["SFPU_OP_CHAIN_0"] = "typecast_tile_init" + tmpl + ">(); typecast_tile" + tmpl +
                                 ", DST_ACCUM_MODE, /*INT8_TWOS_COMPLEMENT=*/false>(0);";

    const CoreRange core_range({0, 0}, {0, 0});
    SfpuConfig cfg{
        .num_tiles = num_tiles,
        .l1_input_data_format = in_fmt,
        .l1_output_data_format = out_fmt,
        .cores = CoreRangeSet({core_range}),
        .approx_mode = false,
        .unpack_to_dest = unpack_to_dest,
        .en_32bit_dest = fp32_dest_acc,
    };

    const auto dest = run_sfpu_pipeline(mesh_device, cfg, defines, packed_in);
    const auto got = sfpu_util::typecast_decode(out_fmt, dest);
    return sfpu_util::typecast_compare(out_fmt, got, golden);
}

/// Typecast between Int8 and `other_fmt` with Int8 in the device INT8 layout: raw two's complement bytes in a UInt8
/// circular buffer. The call is typecast_tile<IN, OUT>(0) with the flag left at its default, the form the ttnn unary
/// TYPECAST chain and the Quasar binary typecast chain emit. Dest is 32-bit, as the INT8 typecast op sets it for
/// every 8-bit integer endpoint. `int8_is_input` picks the direction.
///
/// The Int8 input covers all of [-128, 127]. The Int8 output covers values past the range on both sides, and
/// the Float32 source covers halves, so the golden pins saturation to [-128, 127] and round-to-nearest-even.
bool run_sfpu_typecast_int8_twos_complement(
    distributed::MeshDevice& mesh_device, tt::DataFormat other_fmt, bool int8_is_input, size_t num_tiles) {
    const size_t numel = num_tiles * tt::constants::TILE_HW;
    const tt::DataFormat int8_fmt = tt::DataFormat::Int8;
    const tt::DataFormat in_fmt = int8_is_input ? int8_fmt : other_fmt;
    const tt::DataFormat out_fmt = int8_is_input ? other_fmt : int8_fmt;

    // Stimulus: the edges first, then a deterministic sweep of the range the source can hold.
    std::vector<float> edges;
    std::vector<std::pair<size_t, int32_t>> int32_exact;  // (index, exact Int32 value) the float stimulus cannot hold
    float lo = -128.0f, hi = 127.0f;
    if (int8_is_input) {
        edges = {
            -128.0f, -127.0f, -126.0f, -65.0f, -64.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 63.0f, 64.0f, 126.0f, 127.0f};
    } else if (other_fmt == tt::DataFormat::UInt8) {
        lo = 0.0f;
        hi = 255.0f;
        edges = {0.0f, 1.0f, 126.0f, 127.0f, 128.0f, 129.0f, 200.0f, 255.0f};
    } else {
        lo = -200.0f;
        hi = 200.0f;
        edges = {
            -200.0f, -129.0f, -128.0f, -127.0f, -126.0f, -1.0f, 0.0f, 1.0f, 126.0f, 127.0f, 128.0f, 129.0f, 200.0f};
        if (other_fmt == tt::DataFormat::Float32) {
            // Exact halves: nearest-even ties inside the range and across both saturation edges.
            for (const float v :
                 {-129.5f, -128.5f, -127.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 126.5f, 127.5f, 128.5f}) {
                edges.push_back(v);
            }
        }
        if (other_fmt == tt::DataFormat::Int32) {
            // Int32 limits: the 32-bit compare and the sign-magnitude load see values far outside the Int8 range.
            // INT32_MIN has no sign-magnitude form. The float stimulus only feeds the golden (it saturates all of
            // these), the exact Int32 words are written into the packed input below.
            for (const int32_t v :
                 {std::numeric_limits<int32_t>::min(),
                  std::numeric_limits<int32_t>::min() + 1,
                  std::numeric_limits<int32_t>::min() + 100,
                  std::numeric_limits<int32_t>::min() + 128,
                  std::numeric_limits<int32_t>::max()}) {
                int32_exact.emplace_back(edges.size(), v);
                edges.push_back(static_cast<float>(v));
            }
        }
    }
    std::vector<float> vals(numel);
    const int span = static_cast<int>(hi - lo) + 1;
    for (size_t i = 0; i < numel; ++i) {
        vals[i] = i < edges.size() ? edges[i]
                                   : lo + static_cast<float>((i * 37u + static_cast<size_t>(sfpu_test_seed)) % span);
    }

    auto packed_in =
        int8_is_input ? sfpu_util::pack_int8_twos_complement(vals) : sfpu_util::typecast_pack(in_fmt, vals);
    for (const auto& [idx, v] : int32_exact) {
        packed_in[idx] = std::bit_cast<uint32_t>(v);
    }

    std::vector<float> golden(numel);
    for (size_t i = 0; i < numel; ++i) {
        float v = std::nearbyint(vals[i]);  // round to nearest even
        if (!int8_is_input) {
            v = std::clamp(v, -128.0f, 127.0f);
        } else if (other_fmt == tt::DataFormat::UInt8) {
            v = std::max(v, 0.0f);
        }
        golden[i] = v;
    }

    const bool unpack_to_dest = in_fmt != tt::DataFormat::Float16_b;
    std::map<std::string, std::string> defines;
    defines["SFPU_UNARY_OP"] = "1";
    defines["SFPU_OP_TYPECAST_INCLUDE"] = "1";
    const std::string tmpl = "<static_cast<uint32_t>(DataFormat::" + sfpu_util::typecast_device_format_name(in_fmt) +
                             "), static_cast<uint32_t>(DataFormat::" + sfpu_util::typecast_device_format_name(out_fmt) +
                             ")>";
    defines["SFPU_OP_CHAIN_0"] = "typecast_tile_init" + tmpl + "(); typecast_tile" + tmpl + "(0);";

    // The Int8 side is a UInt8 circular buffer.
    const CoreRange core_range({0, 0}, {0, 0});
    SfpuConfig cfg{
        .num_tiles = num_tiles,
        .l1_input_data_format = int8_is_input ? tt::DataFormat::UInt8 : in_fmt,
        .l1_output_data_format = int8_is_input ? out_fmt : tt::DataFormat::UInt8,
        .cores = CoreRangeSet({core_range}),
        .approx_mode = false,
        .unpack_to_dest = unpack_to_dest,
        .en_32bit_dest = true,
    };

    const auto dest = run_sfpu_pipeline(mesh_device, cfg, defines, packed_in);
    const auto got =
        int8_is_input ? sfpu_util::typecast_decode(out_fmt, dest) : sfpu_util::decode_int8_twos_complement(dest);
    for (const auto& [idx, v] : int32_exact) {
        log_info(tt::LogTest, "Int32 {} -> Int8 {} (golden {})", v, got[idx], golden[idx]);
    }
    // Every output is a whole number in [-128, 127], exactly representable in each format, so all compare exactly.
    return sfpu_util::typecast_compare_exact(got, golden);
}

}  // namespace unit_tests::compute::sfpu

TEST_F(LLKBlackholeSingleCardFixture, SfpuExp21fRetainedCoefficients) {
    using namespace unit_tests::compute::sfpu;
    constexpr size_t num_tiles = 4;
    // Both sides of the exp21f clamps, plus ordinary values that must still match exp(x).
    const std::vector<float> samples = {
        -100.0f,
        -90.0f,
        -88.5f,
        -88.04f,
        -88.03f,
        -87.5f,
        -20.0f,
        -1.0f,
        -0.5f,
        0.0f,
        0.5f,
        1.0f,
        20.0f,
        88.0f,
        88.5f,
        88.72f,
        88.73f,
        89.0f,
        100.0f};
    std::vector<float> input(num_tiles * tt::constants::TILE_HW);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = samples[i % samples.size()];
    }

    // Reuse the unary pipeline; only the coefficient-loading policy differs between programs.
    std::map<std::string, std::string> defines = {
        {"SFPU_UNARY_OP", "1"},
        {"SFPU_OP_EXP_INCLUDE", "1"},
        {"SFPU_OP_CHAIN_0",
         "exp_tile_init<false>(); "
         "MATH(_llk_math_eltwise_unary_sfpu_params_([]() __attribute__((always_inline)) { "
         "const sfpi::vFloat c0 = sfpu::EXP_21F_BF16_C0; "
         "const sfpi::vFloat c1 = sfpu::EXP_21F_BF16_C1; "
         "const sfpi::vFloat c2 = sfpu::EXP_21F_BF16_C2; "
         "for (int i = 0; i < 8; ++i) { "
         "sfpi::vFloat x = sfpi::dst_reg[0]; "
         "if constexpr (RETAIN_EXP_COEFFICIENTS) { "
         "sfpi::dst_reg[0] = sfpu::_sfpu_exp_21f_bf16_<DST_ACCUM_MODE>(x, c0, c1, c2); "
         "} else { sfpi::dst_reg[0] = sfpu::_sfpu_exp_21f_bf16_<DST_ACCUM_MODE>(x); } "
         "sfpi::dst_reg++; } }, 0, VectorMode::RC);)"}};

    for (const bool fp32_dest : {false, true}) {
        SCOPED_TRACE(fp32_dest ? "FP32 destination" : "BF16 destination");
        const auto format = fp32_dest ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
        const SfpuConfig config{
            .num_tiles = num_tiles,
            .l1_input_data_format = format,
            .l1_output_data_format = format,
            .cores = CoreRangeSet({CoreRange({0, 0}, {0, 0})}),
            .approx_mode = false,
            .unpack_to_dest = fp32_dest,
            .en_32bit_dest = fp32_dest};
        const auto packed_input = unit_tests::sfpu_util::typecast_pack(format, input);
        const auto quantized_input = unit_tests::sfpu_util::typecast_decode(format, packed_input);
        for (const auto& device : devices_) {
            defines["RETAIN_EXP_COEFFICIENTS"] = "false";
            const auto scalar = run_sfpu_pipeline(*device, config, defines, packed_input);
            defines["RETAIN_EXP_COEFFICIENTS"] = "true";
            const auto retained = run_sfpu_pipeline(*device, config, defines, packed_input);
            ASSERT_EQ(retained, scalar);
            const auto output = unit_tests::sfpu_util::typecast_decode(format, retained);
            ASSERT_EQ(output.size(), input.size());
            // This is the BF16 exp approximation in both destination modes. FP32 DST retains
            // its approximation error (e.g. exp21f(0) = 1.0017248), rather than rounding it away.
            for (size_t i = 0; i < output.size(); ++i) {
                if (std::abs(quantized_input[i]) <= 20.0f) {
                    const float expected = std::exp(quantized_input[i]);
                    EXPECT_NEAR(output[i], expected, expected * 1e-2f) << "element " << i;
                }
            }
        }
    }
}

void run_quasar_sfpu_unpack_to_dest_fp32(
    distributed::MeshDevice& dev,
    size_t num_tiles,
    const std::string& sfpu_op,
    bool dst_full_sync_en,
    size_t out_dfb_entries = 0,
    const std::string& compute_kernel = {}) {
    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig cfg{
        .num_tiles = num_tiles,
        .tile_byte_size = 4 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float32,
        .l1_output_data_format = tt::DataFormat::Float32,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest = true,
        .en_32bit_dest = true,
        .out_dfb_entries = out_dfb_entries,
        .compute_kernel = compute_kernel,
    };
    log_info(
        tt::LogTest,
        "Quasar SFPU FP32: op={} num_tiles={} dst_full_sync_en={} out_dfb_entries={}",
        sfpu_op,
        num_tiles,
        dst_full_sync_en,
        out_dfb_entries);
    EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_all_same_buffer(dev, cfg));
}

void run_quasar_sfpu_unpack_to_dest_16b(
    distributed::MeshDevice& dev,
    size_t num_tiles,
    const std::string& sfpu_op,
    bool dst_full_sync_en,
    size_t out_dfb_entries = 0,
    const std::string& compute_kernel = {}) {
    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig cfg{
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest = true,  // 16-bit operand unpack-to-dest (fp32_dest_acc_en stays false)
        .out_dfb_entries = out_dfb_entries,
        .compute_kernel = compute_kernel,
    };
    log_info(
        tt::LogTest,
        "Quasar SFPU 16b->DEST: op={} num_tiles={} dst_full_sync_en={}",
        sfpu_op,
        num_tiles,
        dst_full_sync_en);
    EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_all_same_buffer(dev, cfg));
}

// DEST-index coverage for Quasar unpack-to-dest: pure datacopy (golden = input) with the tile(s) placed at
// dst_tile_start, one tile per acquire (section_ntiles = 0) or one section of section_ntiles tiles per acquire,
// placed with copy_block or, with section_use_copy_tile, with one copy_tile per tile.
void run_quasar_unpack_to_dest_dest_index(
    distributed::MeshDevice& dev,
    bool fp32_dest,
    size_t num_tiles,
    bool dst_full_sync_en,
    size_t dst_tile_start,
    size_t section_ntiles,
    bool section_use_copy_tile) {
    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    const tt::DataFormat fmt = fp32_dest ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    unit_tests::compute::sfpu::SfpuConfig cfg{
        .num_tiles = num_tiles,
        .tile_byte_size = (fp32_dest ? 4u : 2u) * 32 * 32,
        .l1_input_data_format = fmt,
        .l1_output_data_format = fmt,
        .cores = core_range_set,
        .sfpu_op = "datacopy",
        .approx_mode = false,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest = true,
        .en_32bit_dest = fp32_dest,
        .dst_tile_start = dst_tile_start,
        .section_ntiles = section_ntiles,
        .section_use_copy_tile = section_use_copy_tile,
    };
    log_info(
        tt::LogTest,
        "Quasar unpack-to-dest DEST index: {} num_tiles={} {} dst_tile_start={} section_ntiles={} copy_tile={}",
        fp32_dest ? "FP32" : "16b",
        num_tiles,
        dst_full_sync_en ? "SyncFull" : "SyncHalf",
        dst_tile_start,
        section_ntiles,
        section_use_copy_tile);
    EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_all_same_buffer(dev, cfg));
}

// Nx32 tiles copied to DEST 0..section_ntiles-1 and packed back, three sections per run; unique data, so any tile or
// face at the wrong DEST rows fails the bit-exact compare.
void run_quasar_unpack_to_dest_tiny_tile(
    distributed::MeshDevice& dev,
    tt::DataFormat fmt,
    std::uint32_t face_r_dim,
    bool dst_full_sync_en,
    std::uint32_t section_ntiles) {
    const bool fp32_dest = fmt != tt::DataFormat::Float16_b;
    unit_tests::compute::sfpu::SfpuConfig cfg{
        .num_tiles = 3 * section_ntiles,
        .l1_input_data_format = fmt,
        .l1_output_data_format = fmt,
        .cores = CoreRangeSet({CoreRange({0, 0}, {0, 0})}),
        .sfpu_op = "datacopy",
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest = true,
        .en_32bit_dest = fp32_dest,
        .section_ntiles = section_ntiles,
        .section_use_copy_tile = true,
        .tile = Tile::from_face_grid(1, 2, {face_r_dim, tt::constants::FACE_WIDTH}),
    };
    // Float32: small integers. Int32: the upper halfword set too. Float16_b: two finite normal bf16 per word.
    std::vector<uint32_t> input(cfg.num_tiles * unit_tests::compute::sfpu::tile_bytes(cfg, fmt) / sizeof(uint32_t));
    for (uint32_t i = 0; i < input.size(); i++) {
        if (fmt == tt::DataFormat::Float32) {
            input[i] = std::bit_cast<uint32_t>(static_cast<float>(i));
        } else if (fmt == tt::DataFormat::Int32) {
            input[i] = i * 0x00010001u;
        } else {
            const auto bf16 = [](uint32_t k) { return 0x3F80u + k % 0x3F00u; };
            input[i] = (bf16(2 * i + 1) << 16) | bf16(2 * i);
        }
    }
    log_info(
        tt::LogTest,
        "Quasar unpack-to-dest tiny tile: {} {}x32 {} section_ntiles={}",
        fp32_dest ? (fmt == tt::DataFormat::Int32 ? "Int32" : "Float32") : "Float16_b",
        face_r_dim,
        dst_full_sync_en ? "SyncFull" : "SyncHalf",
        section_ntiles);
    const auto output = unit_tests::compute::sfpu::run_sfpu_pipeline(dev, cfg, {}, input);
    ASSERT_EQ(output.size(), input.size());
    const size_t words_per_tile = input.size() / cfg.num_tiles;
    for (size_t i = 0; i < input.size(); i++) {
        ASSERT_EQ(output[i], input[i]) << "first mismatch at tile " << i / words_per_tile << " (section "
                                       << i / words_per_tile / section_ntiles << "), word " << i % words_per_tile;
    }
}

// Unary SFPU ops not tested on an arch. softcap has kernels on Blackhole and Quasar only (softcap.h);
// the special-value predicates are Quasar-only here.
inline bool is_unary_sfpu_op_unsupported(tt::ARCH arch, const std::string& sfpu_op) {
    if (arch == tt::ARCH::WORMHOLE_B0 && sfpu_op == "softcap") {
        return true;
    }
    // The bit-exact rsub rounding check is written for Quasar's kernel.
    if (arch != tt::ARCH::QUASAR && sfpu_op == "rsub_unary_rne") {
        return true;
    }
    // On Quasar, add/sub/mul_binary_tile, copy_dest_values, rsqrt_tile and the binop-with-scalar ops fix ITERATIONS at
    // 8 (a static_assert in the compute API): their partial-iteration forms are not ported, so the kernel would not
    // build. Their 8-iteration forms run.
    if (arch == tt::ARCH::QUASAR && (sfpu_op.starts_with("add_binary_") || sfpu_op.starts_with("sub_binary_") ||
                                     sfpu_op.starts_with("mul_binary_") || sfpu_op.starts_with("copy_dest_") ||
                                     unit_tests::sfpu_util::band_form_base(sfpu_op) != sfpu_op)) {
        const auto& partial_ops = unit_tests::sfpu_util::sfpu_partial_tile_ops;
        if (const auto it = partial_ops.find(sfpu_op); it != partial_ops.end() && it->second.second < 8) {
            return true;
        }
    }
    // fill_rows_tile is not ported to Quasar yet (#66973).
    if (arch == tt::ARCH::QUASAR && sfpu_op.starts_with("fill_rows_")) {
        return true;
    }
    return (arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE) &&
           (sfpu_op == "isinf" || sfpu_op == "isposinf" || sfpu_op == "isneginf" || sfpu_op == "isnan" ||
            sfpu_op == "isfinite");
}

class SingleCoreSingleMeshDeviceSfpuParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};
TEST_P(SingleCoreSingleMeshDeviceSfpuParameterizedFixture, TensixSfpuCompute) {
    size_t num_tiles = std::get<0>(GetParam());
    std::string sfpu_op = std::get<1>(GetParam());

    if (is_unary_sfpu_op_unsupported(arch_, sfpu_op)) {
        GTEST_SKIP() << "SFPU unary op '" << sfpu_op << "' is not tested on this arch";
    }

    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = false};
    log_info(tt::LogTest, "Testing SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(run_sfpu_all_same_buffer(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuParameterizedFixture,
    ::testing::Values(
        std::make_tuple(1, "eqz"),
        std::make_tuple(1, "nez"),
        std::make_tuple(1, "ltz"),
        std::make_tuple(1, "gtz"),
        std::make_tuple(1, "gez"),
        std::make_tuple(1, "lez"),
        std::make_tuple(1, "ceil"),
        std::make_tuple(4, "ceil"),
        std::make_tuple(1, "floor"),
        std::make_tuple(4, "floor"),
        std::make_tuple(1, "trunc"),
        std::make_tuple(4, "trunc"),
        std::make_tuple(1, "frac"),
        std::make_tuple(4, "frac"),
        std::make_tuple(1, "round"),
        std::make_tuple(4, "round"),
        std::make_tuple(4, "eqz"),
        std::make_tuple(4, "nez"),
        std::make_tuple(4, "ltz"),
        std::make_tuple(4, "gtz"),
        std::make_tuple(4, "gez"),
        std::make_tuple(4, "lez"),
        std::make_tuple(1, "square"),
        std::make_tuple(4, "square"),
        std::make_tuple(1, "negative"),
        std::make_tuple(4, "negative"),
        std::make_tuple(1, "softplus"),
        std::make_tuple(4, "softplus"),
        std::make_tuple(1, "clamp"),
        std::make_tuple(4, "clamp"),
        std::make_tuple(1, "relu"),
        std::make_tuple(1, "relu_min"),
        std::make_tuple(1, "relu_max"),
        std::make_tuple(1, "exponential"),
        std::make_tuple(1, "reciprocal"),
        std::make_tuple(1, "gelu"),
        std::make_tuple(1, "gelu_accurate"),
        std::make_tuple(1, "sqrt"),
        std::make_tuple(1, "sigmoid"),
        std::make_tuple(1, "silu"),
        std::make_tuple(1, "log"),
        std::make_tuple(1, "tanh"),
        std::make_tuple(1, "sign"),
        std::make_tuple(1, "rsqrt"),
        std::make_tuple(1, "mul_unary"),
        std::make_tuple(1, "add_unary"),
        std::make_tuple(1, "sub_unary"),
        std::make_tuple(1, "div_unary"),
        std::make_tuple(1, "rsub_unary"),
        std::make_tuple(1, "rsub_tile"),
        std::make_tuple(1, "rsub_unary_rne"),
        std::make_tuple(4, "rsub_unary_rne"),
        std::make_tuple(4, "relu"),
        std::make_tuple(4, "relu_min"),
        std::make_tuple(4, "relu_max"),
        std::make_tuple(4, "exponential"),
        std::make_tuple(4, "reciprocal"),
        std::make_tuple(4, "gelu"),
        std::make_tuple(4, "gelu_accurate"),
        std::make_tuple(4, "sqrt"),
        std::make_tuple(4, "sigmoid"),
        std::make_tuple(4, "silu"),
        std::make_tuple(4, "log"),
        std::make_tuple(4, "tanh"),
        std::make_tuple(4, "sign"),
        std::make_tuple(4, "rsqrt"),
        std::make_tuple(4, "mul_unary"),
        std::make_tuple(4, "add_unary"),
        std::make_tuple(4, "sub_unary"),
        std::make_tuple(4, "div_unary"),
        std::make_tuple(4, "rsub_unary"),
        std::make_tuple(4, "rsub_tile"),
        std::make_tuple(1, "hardsigmoid"),
        std::make_tuple(1, "softsign"),
        std::make_tuple(1, "celu"),
        std::make_tuple(1, "softshrink"),
        std::make_tuple(1, "hardshrink"),
        std::make_tuple(1, "elu"),
        std::make_tuple(1, "selu"),
        std::make_tuple(1, "hardtanh"),
        std::make_tuple(1, "erf"),
        std::make_tuple(1, "erfc"),
        std::make_tuple(1, "erfinv"),
        std::make_tuple(1, "cbrt"),
        std::make_tuple(1, "i0"),
        std::make_tuple(1, "i1"),
        std::make_tuple(1, "identity"),
        std::make_tuple(1, "hardmish"),
        std::make_tuple(1, "mish"),
        std::make_tuple(1, "isinf"),
        std::make_tuple(1, "isposinf"),
        std::make_tuple(1, "isneginf"),
        std::make_tuple(1, "isnan"),
        std::make_tuple(1, "isfinite"),
        std::make_tuple(1, "lgamma_stirling"),
        std::make_tuple(1, "digamma"),
        std::make_tuple(1, "polygamma"),
        std::make_tuple(1, "logical_not"),
        std::make_tuple(1, "prelu"),
        std::make_tuple(1, "rdiv"),
        std::make_tuple(1, "rpow"),
        std::make_tuple(1, "fmod"),
        std::make_tuple(1, "remainder"),
        std::make_tuple(1, "tanh_derivative"),
        std::make_tuple(1, "tanhshrink"),
        std::make_tuple(1, "threshold"),
        std::make_tuple(1, "xielu"),
        std::make_tuple(1, "softcap"),
        std::make_tuple(1, "unary_ne"),
        std::make_tuple(1, "unary_eq"),
        std::make_tuple(1, "unary_gt"),
        std::make_tuple(1, "unary_ge"),
        std::make_tuple(1, "unary_lt"),
        std::make_tuple(1, "unary_le"),
        std::make_tuple(1, "power"),
        std::make_tuple(1, "power_iterative"),
        std::make_tuple(1, "exp2"),
        std::make_tuple(1, "heaviside"),
        std::make_tuple(1, "expm1"),
        std::make_tuple(1, "expm1_r2"),
        std::make_tuple(1, "expm1_c8"),
        std::make_tuple(1, "expm1_r1"),
        std::make_tuple(1, "rsqrt_r2"),
        std::make_tuple(1, "rsqrt_n1"),
        std::make_tuple(1, "add_unary_r2"),
        std::make_tuple(1, "add_unary_n1"),
        std::make_tuple(1, "mul_unary_r2"),
        std::make_tuple(1, "mul_unary_n1"),
        std::make_tuple(1, "sub_unary_r2"),
        std::make_tuple(1, "div_unary_r2"),
        std::make_tuple(1, "rsub_unary_r2"),
        std::make_tuple(1, "add_binary_rc1"),
        std::make_tuple(1, "add_binary_rc2"),
        std::make_tuple(1, "add_binary_rc8"),
        std::make_tuple(1, "add_binary_r1"),
        std::make_tuple(1, "add_binary_r2"),
        std::make_tuple(1, "add_binary_r8"),
        std::make_tuple(1, "add_binary_c1"),
        std::make_tuple(1, "add_binary_c2"),
        std::make_tuple(1, "add_binary_c8"),
        std::make_tuple(1, "sub_binary_rc1"),
        std::make_tuple(1, "sub_binary_rc2"),
        std::make_tuple(1, "sub_binary_rc8"),
        std::make_tuple(1, "sub_binary_r1"),
        std::make_tuple(1, "sub_binary_r2"),
        std::make_tuple(1, "sub_binary_r8"),
        std::make_tuple(1, "sub_binary_c1"),
        std::make_tuple(1, "sub_binary_c2"),
        std::make_tuple(1, "sub_binary_c8"),
        std::make_tuple(1, "mul_binary_rc1"),
        std::make_tuple(1, "mul_binary_rc2"),
        std::make_tuple(1, "mul_binary_rc8"),
        std::make_tuple(1, "mul_binary_r1"),
        std::make_tuple(1, "mul_binary_r2"),
        std::make_tuple(1, "mul_binary_r8"),
        std::make_tuple(1, "mul_binary_c1"),
        std::make_tuple(1, "mul_binary_c2"),
        std::make_tuple(1, "mul_binary_c8"),
        std::make_tuple(1, "copy_dest_rc1"),
        std::make_tuple(1, "copy_dest_rc2"),
        std::make_tuple(1, "copy_dest_rc8"),
        std::make_tuple(1, "copy_dest_r1"),
        std::make_tuple(1, "copy_dest_r2"),
        std::make_tuple(1, "copy_dest_r8"),
        std::make_tuple(1, "copy_dest_c1"),
        std::make_tuple(1, "copy_dest_c2"),
        std::make_tuple(1, "copy_dest_c8"),
        std::make_tuple(1, "add_binary_r2_seed"),
        std::make_tuple(1, "log_with_base"),
        std::make_tuple(1, "tiled_prod"),
        std::make_tuple(1, "tiled_prod_next_tile"),
        std::make_tuple(1, "alt_complex_rotate90"),
        std::make_tuple(1, "signbit"),
        std::make_tuple(4, "signbit"),
        std::make_tuple(1, "unary_max"),
        std::make_tuple(1, "unary_min"),
        std::make_tuple(1, "abs"),
        std::make_tuple(1, "fill"),
        std::make_tuple(1, "sin"),
        std::make_tuple(4, "sin"),
        std::make_tuple(1, "cos"),
        std::make_tuple(4, "cos"),
        std::make_tuple(1, "tan"),
        std::make_tuple(1, "asin"),
        std::make_tuple(1, "acos"),
        std::make_tuple(1, "atan"),
        std::make_tuple(1, "sinh"),
        std::make_tuple(1, "cosh"),
        std::make_tuple(1, "asinh"),
        std::make_tuple(1, "acosh"),
        std::make_tuple(1, "atanh")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

// fill_rows_tile over a 16-bit Dest: see sfpu_util::sfpu_row_range_ops for the cases.
INSTANTIATE_TEST_SUITE_P(
    FillRows,
    SingleCoreSingleMeshDeviceSfpuParameterizedFixture,
    ::testing::ValuesIn(unit_tests::sfpu_util::fill_rows_test_params()),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

class SingleCoreSingleMeshDeviceSfpuParameterizedApproxFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuParameterizedApproxFixture, TensixSfpuCompute) {
    size_t num_tiles = std::get<0>(GetParam());
    std::string sfpu_op = std::get<1>(GetParam());

    if (is_unary_sfpu_op_unsupported(arch_, sfpu_op)) {
        GTEST_SKIP() << "SFPU unary op '" << sfpu_op << "' is not tested on this arch";
    }
    if (((arch_ == tt::ARCH::WORMHOLE_B0) && (sfpu_op == "relu" || sfpu_op == "relu_min" || sfpu_op == "relu_max")) ||
        ((arch_ == tt::ARCH::WORMHOLE_B0) && (sfpu_op == "exponential")) ||
        ((arch_ == tt::ARCH::WORMHOLE_B0) && (sfpu_op == "log"))) {
        GTEST_SKIP();
    }
    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = true};
    log_info(tt::LogTest, "Testing SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(run_sfpu_all_same_buffer(*device, test_config));
    }
}
INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuParameterizedApproxFixture,
    ::testing::Values(
        std::make_tuple(1, "relu"),
        std::make_tuple(1, "relu_min"),
        std::make_tuple(1, "relu_max"),
        std::make_tuple(1, "exponential"),
        std::make_tuple(1, "reciprocal"),
        std::make_tuple(1, "gelu"),
        std::make_tuple(1, "sqrt"),
        std::make_tuple(1, "sigmoid"),
        std::make_tuple(1, "silu"),
        std::make_tuple(1, "log"),
        std::make_tuple(1, "tanh"),
        std::make_tuple(1, "sign"),
        std::make_tuple(1, "rsqrt"),
        std::make_tuple(1, "mul_unary"),
        std::make_tuple(4, "relu"),
        std::make_tuple(4, "relu_min"),
        std::make_tuple(4, "relu_max"),
        std::make_tuple(4, "exponential"),
        std::make_tuple(4, "reciprocal"),
        std::make_tuple(4, "gelu"),
        std::make_tuple(4, "sqrt"),
        std::make_tuple(4, "sigmoid"),
        std::make_tuple(4, "silu"),
        std::make_tuple(4, "log"),
        std::make_tuple(4, "tanh"),
        std::make_tuple(4, "sign"),
        std::make_tuple(4, "rsqrt"),
        std::make_tuple(4, "mul_unary"),
        std::make_tuple(1, "hardsigmoid"),
        std::make_tuple(1, "softsign"),
        std::make_tuple(1, "celu"),
        std::make_tuple(1, "softshrink"),
        std::make_tuple(1, "hardshrink"),
        std::make_tuple(1, "elu"),
        std::make_tuple(1, "selu"),
        std::make_tuple(1, "hardtanh"),
        std::make_tuple(1, "erf"),
        std::make_tuple(1, "erfc"),
        std::make_tuple(1, "erfinv"),
        std::make_tuple(1, "cbrt"),
        std::make_tuple(1, "i0"),
        std::make_tuple(1, "i1"),
        std::make_tuple(1, "identity"),
        std::make_tuple(1, "hardmish"),
        std::make_tuple(1, "mish"),
        std::make_tuple(1, "isinf"),
        std::make_tuple(1, "isposinf"),
        std::make_tuple(1, "isneginf"),
        std::make_tuple(1, "isnan"),
        std::make_tuple(1, "isfinite"),
        std::make_tuple(1, "lgamma_stirling"),
        std::make_tuple(1, "digamma"),
        std::make_tuple(1, "polygamma"),
        std::make_tuple(1, "logical_not"),
        std::make_tuple(1, "prelu"),
        std::make_tuple(1, "rdiv"),
        std::make_tuple(1, "rpow"),
        std::make_tuple(1, "fmod"),
        std::make_tuple(1, "remainder"),
        std::make_tuple(1, "tanh_derivative"),
        std::make_tuple(1, "tanhshrink"),
        std::make_tuple(1, "threshold"),
        std::make_tuple(1, "xielu"),
        std::make_tuple(1, "softcap"),
        std::make_tuple(1, "unary_ne"),
        std::make_tuple(1, "unary_eq"),
        std::make_tuple(1, "unary_gt"),
        std::make_tuple(1, "unary_ge"),
        std::make_tuple(1, "unary_lt"),
        std::make_tuple(1, "unary_le"),
        std::make_tuple(1, "power"),
        std::make_tuple(1, "power_iterative"),
        std::make_tuple(1, "exp2"),
        std::make_tuple(1, "heaviside"),
        std::make_tuple(1, "expm1"),
        std::make_tuple(1, "log_with_base"),
        std::make_tuple(1, "tiled_prod"),
        std::make_tuple(1, "alt_complex_rotate90"),
        std::make_tuple(1, "signbit"),
        std::make_tuple(1, "unary_max"),
        std::make_tuple(1, "unary_min")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

class SingleCoreSingleMeshDeviceSfpuParameterized32BitDestFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};
TEST_P(SingleCoreSingleMeshDeviceSfpuParameterized32BitDestFixture, TensixSfpuCompute) {
    size_t num_tiles = std::get<0>(GetParam());
    std::string sfpu_op = std::get<1>(GetParam());

    if (is_unary_sfpu_op_unsupported(arch_, sfpu_op)) {
        GTEST_SKIP() << "SFPU unary op '" << sfpu_op << "' is not tested on this arch";
    }

    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .en_32bit_dest = true};
    log_info(tt::LogTest, "Testing SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(run_sfpu_all_same_buffer(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuParameterized32BitDestFixture,
    ::testing::Values(
        std::make_tuple(1, "add_unary"),
        std::make_tuple(1, "sub_unary"),
        std::make_tuple(1, "div_unary"),
        std::make_tuple(1, "rsub_unary"),
        std::make_tuple(1, "rsub_tile"),
        std::make_tuple(1, "ceil"),
        std::make_tuple(4, "ceil"),
        std::make_tuple(1, "floor"),
        std::make_tuple(4, "floor"),
        std::make_tuple(1, "trunc"),
        std::make_tuple(4, "trunc"),
        std::make_tuple(1, "frac"),
        std::make_tuple(4, "frac"),
        std::make_tuple(1, "round"),
        std::make_tuple(4, "round"),
        std::make_tuple(1, "negative"),
        std::make_tuple(4, "negative"),
        std::make_tuple(1, "softplus"),
        std::make_tuple(4, "softplus"),
        std::make_tuple(1, "clamp"),
        std::make_tuple(4, "clamp"),
        std::make_tuple(1, "relu"),
        std::make_tuple(1, "relu_min"),
        std::make_tuple(1, "relu_max"),
        std::make_tuple(1, "exponential"),
        std::make_tuple(1, "reciprocal"),
        std::make_tuple(1, "gelu"),
        std::make_tuple(1, "gelu_accurate"),
        std::make_tuple(1, "sqrt"),
        std::make_tuple(1, "sigmoid"),
        std::make_tuple(1, "silu"),
        std::make_tuple(1, "log"),
        std::make_tuple(1, "tanh"),
        std::make_tuple(1, "sign"),
        std::make_tuple(1, "rsqrt"),
        std::make_tuple(4, "relu"),
        std::make_tuple(4, "relu_min"),
        std::make_tuple(4, "relu_max"),
        std::make_tuple(4, "exponential"),
        std::make_tuple(4, "reciprocal"),
        std::make_tuple(4, "gelu"),
        std::make_tuple(4, "gelu_accurate"),
        std::make_tuple(4, "sqrt"),
        std::make_tuple(4, "sigmoid"),
        std::make_tuple(4, "silu"),
        std::make_tuple(4, "log"),
        std::make_tuple(4, "tanh"),
        std::make_tuple(4, "sign"),
        std::make_tuple(4, "rsqrt"),
        std::make_tuple(1, "hardsigmoid"),
        std::make_tuple(1, "softsign"),
        std::make_tuple(1, "celu"),
        std::make_tuple(1, "softshrink"),
        std::make_tuple(1, "hardshrink"),
        std::make_tuple(1, "elu"),
        std::make_tuple(1, "selu"),
        std::make_tuple(1, "hardtanh"),
        std::make_tuple(1, "erf"),
        std::make_tuple(1, "erfc"),
        std::make_tuple(1, "erfinv"),
        std::make_tuple(1, "cbrt"),
        std::make_tuple(1, "i0"),
        std::make_tuple(1, "i1"),
        std::make_tuple(1, "identity"),
        std::make_tuple(1, "hardmish"),
        std::make_tuple(1, "mish"),
        std::make_tuple(1, "isinf"),
        std::make_tuple(1, "isposinf"),
        std::make_tuple(1, "isneginf"),
        std::make_tuple(1, "isnan"),
        std::make_tuple(1, "isfinite"),
        std::make_tuple(1, "lgamma_stirling"),
        std::make_tuple(1, "digamma"),
        std::make_tuple(1, "polygamma"),
        std::make_tuple(1, "logical_not"),
        std::make_tuple(1, "prelu"),
        std::make_tuple(1, "rdiv"),
        std::make_tuple(1, "rpow"),
        std::make_tuple(1, "fmod"),
        std::make_tuple(1, "remainder"),
        std::make_tuple(1, "tanh_derivative"),
        std::make_tuple(1, "tanhshrink"),
        std::make_tuple(1, "threshold"),
        std::make_tuple(1, "xielu"),
        std::make_tuple(1, "softcap"),
        std::make_tuple(1, "unary_ne"),
        std::make_tuple(1, "unary_eq"),
        std::make_tuple(1, "unary_gt"),
        std::make_tuple(1, "unary_ge"),
        std::make_tuple(1, "unary_lt"),
        std::make_tuple(1, "unary_le"),
        std::make_tuple(1, "power"),
        std::make_tuple(1, "power_iterative"),
        std::make_tuple(1, "exp2"),
        std::make_tuple(1, "heaviside"),
        std::make_tuple(1, "expm1"),
        std::make_tuple(1, "expm1_r2"),
        std::make_tuple(1, "expm1_c8"),
        std::make_tuple(1, "expm1_r1"),
        std::make_tuple(1, "rsqrt_r2"),
        std::make_tuple(1, "rsqrt_n1"),
        std::make_tuple(1, "add_unary_r2"),
        std::make_tuple(1, "add_unary_n1"),
        std::make_tuple(1, "mul_unary_r2"),
        std::make_tuple(1, "mul_unary_n1"),
        std::make_tuple(1, "sub_unary_r2"),
        std::make_tuple(1, "div_unary_r2"),
        std::make_tuple(1, "rsub_unary_r2"),
        std::make_tuple(1, "add_binary_rc1"),
        std::make_tuple(1, "add_binary_rc2"),
        std::make_tuple(1, "add_binary_rc8"),
        std::make_tuple(1, "add_binary_r1"),
        std::make_tuple(1, "add_binary_r2"),
        std::make_tuple(1, "add_binary_r8"),
        std::make_tuple(1, "add_binary_c1"),
        std::make_tuple(1, "add_binary_c2"),
        std::make_tuple(1, "add_binary_c8"),
        std::make_tuple(1, "sub_binary_rc1"),
        std::make_tuple(1, "sub_binary_rc2"),
        std::make_tuple(1, "sub_binary_rc8"),
        std::make_tuple(1, "sub_binary_r1"),
        std::make_tuple(1, "sub_binary_r2"),
        std::make_tuple(1, "sub_binary_r8"),
        std::make_tuple(1, "sub_binary_c1"),
        std::make_tuple(1, "sub_binary_c2"),
        std::make_tuple(1, "sub_binary_c8"),
        std::make_tuple(1, "mul_binary_rc1"),
        std::make_tuple(1, "mul_binary_rc2"),
        std::make_tuple(1, "mul_binary_rc8"),
        std::make_tuple(1, "mul_binary_r1"),
        std::make_tuple(1, "mul_binary_r2"),
        std::make_tuple(1, "mul_binary_r8"),
        std::make_tuple(1, "mul_binary_c1"),
        std::make_tuple(1, "mul_binary_c2"),
        std::make_tuple(1, "mul_binary_c8"),
        std::make_tuple(1, "copy_dest_rc1"),
        std::make_tuple(1, "copy_dest_rc2"),
        std::make_tuple(1, "copy_dest_rc8"),
        std::make_tuple(1, "copy_dest_r1"),
        std::make_tuple(1, "copy_dest_r2"),
        std::make_tuple(1, "copy_dest_r8"),
        std::make_tuple(1, "copy_dest_c1"),
        std::make_tuple(1, "copy_dest_c2"),
        std::make_tuple(1, "copy_dest_c8"),
        std::make_tuple(1, "add_binary_r2_seed"),
        std::make_tuple(1, "log_with_base"),
        std::make_tuple(1, "tiled_prod"),
        std::make_tuple(1, "tiled_prod_next_tile"),
        std::make_tuple(1, "alt_complex_rotate90"),
        std::make_tuple(1, "signbit"),
        std::make_tuple(1, "unary_max"),
        std::make_tuple(1, "unary_min"),
        std::make_tuple(1, "abs"),
        std::make_tuple(1, "fill"),
        std::make_tuple(1, "sin"),
        std::make_tuple(4, "sin"),
        std::make_tuple(1, "cos"),
        std::make_tuple(4, "cos"),
        std::make_tuple(1, "tan"),
        std::make_tuple(1, "asin"),
        std::make_tuple(1, "acos"),
        std::make_tuple(1, "atan"),
        std::make_tuple(1, "sinh"),
        std::make_tuple(1, "cosh"),
        std::make_tuple(1, "asinh"),
        std::make_tuple(1, "acosh"),
        std::make_tuple(1, "copy_dest_int32_rc1"),
        std::make_tuple(1, "copy_dest_int32_rc2"),
        std::make_tuple(1, "copy_dest_int32_rc8"),
        std::make_tuple(1, "copy_dest_int32_r1"),
        std::make_tuple(1, "copy_dest_int32_r2"),
        std::make_tuple(1, "copy_dest_int32_r8"),
        std::make_tuple(1, "copy_dest_int32_c1"),
        std::make_tuple(1, "copy_dest_int32_c2"),
        std::make_tuple(1, "copy_dest_int32_c8"),
        std::make_tuple(1, "exp_exact_c"),
        std::make_tuple(1, "atanh")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

// exp_tile<false>(dst, VectorMode::C) with fp32 in and out on an fp32 DEST (the input unpacked straight into DEST):
// faces 0 and 2 within 2 ulp of std::exp, faces 1 and 3 the input bit for bit. The GDN decode kernel runs the exact
// exp on a column tile this way.
TEST_F(LLKMeshDeviceFixture, TensixSfpuExpExactColumnFp32) {
    if (arch_ != tt::ARCH::WORMHOLE_B0 && arch_ != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "fp32 unpack-to-DEST SFPU path: Wormhole and Blackhole";
    }
    CoreRange core_range({0, 0}, {0, 0});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = 1,
        .tile_byte_size = 4 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float32,
        .l1_output_data_format = tt::DataFormat::Float32,
        .cores = CoreRangeSet({core_range}),
        .sfpu_op = "exp_exact_c",
        .approx_mode = false,
        .unpack_to_dest = true,
        .en_32bit_dest = true};
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_all_same_buffer(*device, test_config));
    }
}
// fill_rows_tile over a 32-bit Dest: the same cases.
INSTANTIATE_TEST_SUITE_P(
    FillRows,
    SingleCoreSingleMeshDeviceSfpuParameterized32BitDestFixture,
    ::testing::ValuesIn(unit_tests::sfpu_util::fill_rows_test_params()),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

class SingleCoreSingleMeshDeviceSfpuParameterized32BitDestApproxFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuParameterized32BitDestApproxFixture, TensixSfpuCompute) {
    size_t num_tiles = std::get<0>(GetParam());
    std::string sfpu_op = std::get<1>(GetParam());

    if (is_unary_sfpu_op_unsupported(arch_, sfpu_op)) {
        GTEST_SKIP() << "SFPU unary op '" << sfpu_op << "' is not tested on this arch";
    }
    if (((arch_ == tt::ARCH::WORMHOLE_B0) && (sfpu_op == "relu" || sfpu_op == "relu_min" || sfpu_op == "relu_max")) ||
        ((arch_ == tt::ARCH::WORMHOLE_B0) && (sfpu_op == "exponential")) ||
        ((arch_ == tt::ARCH::WORMHOLE_B0) && (sfpu_op == "log"))) {
        GTEST_SKIP();
    }
    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = true,
        .en_32bit_dest = true};
    log_info(tt::LogTest, "Testing SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(run_sfpu_all_same_buffer(*device, test_config));
    }
}
INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuParameterized32BitDestApproxFixture,
    ::testing::Values(
        std::make_tuple(1, "relu"),
        std::make_tuple(1, "relu_min"),
        std::make_tuple(1, "relu_max"),
        std::make_tuple(1, "exponential"),
        std::make_tuple(1, "reciprocal"),
        std::make_tuple(1, "gelu"),
        std::make_tuple(1, "sqrt"),
        std::make_tuple(1, "sigmoid"),
        std::make_tuple(1, "silu"),
        std::make_tuple(1, "log"),
        std::make_tuple(1, "tanh"),
        std::make_tuple(1, "sign"),
        std::make_tuple(1, "rsqrt"),
        std::make_tuple(4, "relu"),
        std::make_tuple(4, "relu_min"),
        std::make_tuple(4, "relu_max"),
        std::make_tuple(4, "exponential"),
        std::make_tuple(4, "reciprocal"),
        std::make_tuple(4, "gelu"),
        std::make_tuple(4, "sqrt"),
        std::make_tuple(4, "sigmoid"),
        std::make_tuple(4, "silu"),
        std::make_tuple(4, "log"),
        std::make_tuple(4, "tanh"),
        std::make_tuple(4, "sign"),
        std::make_tuple(4, "rsqrt"),
        std::make_tuple(1, "hardsigmoid"),
        std::make_tuple(1, "softsign"),
        std::make_tuple(1, "celu"),
        std::make_tuple(1, "softshrink"),
        std::make_tuple(1, "hardshrink"),
        std::make_tuple(1, "elu"),
        std::make_tuple(1, "selu"),
        std::make_tuple(1, "hardtanh"),
        std::make_tuple(1, "erf"),
        std::make_tuple(1, "erfc"),
        std::make_tuple(1, "erfinv"),
        std::make_tuple(1, "cbrt"),
        std::make_tuple(1, "i0"),
        std::make_tuple(1, "i1"),
        std::make_tuple(1, "identity"),
        std::make_tuple(1, "hardmish"),
        std::make_tuple(1, "mish"),
        std::make_tuple(1, "isinf"),
        std::make_tuple(1, "isposinf"),
        std::make_tuple(1, "isneginf"),
        std::make_tuple(1, "isnan"),
        std::make_tuple(1, "isfinite"),
        std::make_tuple(1, "lgamma_stirling"),
        std::make_tuple(1, "digamma"),
        std::make_tuple(1, "polygamma"),
        std::make_tuple(1, "logical_not"),
        std::make_tuple(1, "prelu"),
        std::make_tuple(1, "rdiv"),
        std::make_tuple(1, "rpow"),
        std::make_tuple(1, "fmod"),
        std::make_tuple(1, "remainder"),
        std::make_tuple(1, "tanh_derivative"),
        std::make_tuple(1, "tanhshrink"),
        std::make_tuple(1, "threshold"),
        std::make_tuple(1, "xielu"),
        std::make_tuple(1, "softcap"),
        std::make_tuple(1, "unary_ne"),
        std::make_tuple(1, "unary_eq"),
        std::make_tuple(1, "unary_gt"),
        std::make_tuple(1, "unary_ge"),
        std::make_tuple(1, "unary_lt"),
        std::make_tuple(1, "unary_le"),
        std::make_tuple(1, "power"),
        std::make_tuple(1, "power_iterative"),
        std::make_tuple(1, "exp2"),
        std::make_tuple(1, "heaviside"),
        std::make_tuple(1, "expm1"),
        std::make_tuple(1, "log_with_base"),
        std::make_tuple(1, "tiled_prod"),
        std::make_tuple(1, "alt_complex_rotate90"),
        std::make_tuple(1, "signbit"),
        std::make_tuple(1, "unary_max"),
        std::make_tuple(1, "unary_min")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

// Binary SFPU parameterized test fixture (mirrors the unary fixture above).
//
// Each test instance is identified by (num_tiles, op_name). The op_name picks
// up macro substitutions from sfpu_binary_op_to_op_name and a host-side
// reference from sfpu_binary_function or get_binary_int_operation_result(). The name generator
// suffixes each instance with its op name (e.g. div_binary_1tiles) so a single op can be run standalone
// via --gtest_filter='*div_binary*' / '*add_int*' / '*mul_int*', while still sharing the single
// MeshDevice that LLKMeshDeviceFixture opens once per suite (no per-test device).
class SingleCoreSingleMeshDeviceSfpuBinaryParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};

namespace {
void run_binary_sfpu_case(
    const std::vector<std::shared_ptr<distributed::MeshDevice>>& devices,
    size_t num_tiles,
    const std::string& sfpu_op,
    bool en_32bit_dest) {
    if (MetalContext::instance().get_cluster().arch() == ARCH::WORMHOLE_B0 ||
        MetalContext::instance().get_cluster().arch() == ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Binary SFPU op test not fixed for WH/BH";
    }

    // add_int/mul_int: Int8 L1 inputs promoted to sign-mag Int32 output. The *_int32 compares take native
    // (two's-complement) Int32 L1 inputs. div_binary stays bfloat16.
    const bool is_int8_op = unit_tests::sfpu_util::is_int8_binary_sfpu_op(sfpu_op);
    const bool is_int32_op = unit_tests::sfpu_util::is_int32_binary_sfpu_op(sfpu_op);
    // quant family: raw 32-bit operands in Int32 L1 tiles, unpacked straight into a 32-bit DEST so
    // the kernel reads the exact fp32 / int32 words the host staged. dequant alone returns fp32.
    const bool is_quant_op = unit_tests::sfpu_util::is_quant_binary_sfpu_op(sfpu_op);
    tt::DataFormat data_format_input = tt::DataFormat::Float16_b;
    if (is_int8_op) {
        data_format_input = tt::DataFormat::Int8;
    } else if (is_int32_op || is_quant_op) {
        data_format_input = tt::DataFormat::Int32;
    }
    tt::DataFormat data_format_output =
        (is_int8_op || is_int32_op || is_quant_op) ? tt::DataFormat::Int32 : tt::DataFormat::Float16_b;
    if (sfpu_op == "div_int32" || sfpu_op == "dequant") {
        data_format_output = tt::DataFormat::Float32;
    }
    const size_t tile_byte_size = tt::tile_size(data_format_input);

    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = tile_byte_size,
        .l1_input_data_format = data_format_input,
        .l1_output_data_format = data_format_output,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .unpack_to_dest = is_quant_op,
        .en_32bit_dest = en_32bit_dest || is_quant_op};
    log_info(tt::LogTest, "Testing binary SFPU_OP={} num_tiles={} 32bit_dest={}", sfpu_op, num_tiles, en_32bit_dest);
    for (const auto& device : devices) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_binary_two_input_buffer(*device, test_config));
    }
}
}  // namespace

TEST_P(SingleCoreSingleMeshDeviceSfpuBinaryParameterizedFixture, TensixSfpuBinaryCompute) {
    run_binary_sfpu_case(this->devices_, std::get<0>(GetParam()), std::get<1>(GetParam()), false);
}

// The exact float binary ops again on a 32-bit Dest (the fixture above runs them on a 16-bit one).
class SingleCoreSingleMeshDeviceSfpuBinary32BitDestFixture
    : public SingleCoreSingleMeshDeviceSfpuBinaryParameterizedFixture {};

TEST_P(SingleCoreSingleMeshDeviceSfpuBinary32BitDestFixture, TensixSfpuBinaryCompute) {
    run_binary_sfpu_case(this->devices_, std::get<0>(GetParam()), std::get<1>(GetParam()), true);
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuBinaryCompute32BitDest,
    SingleCoreSingleMeshDeviceSfpuBinary32BitDestFixture,
    ::testing::Values(
        std::make_tuple(1, "eq_binary"),
        std::make_tuple(1, "ne_binary"),
        std::make_tuple(1, "lt_binary"),
        std::make_tuple(1, "gt_binary"),
        std::make_tuple(1, "le_binary"),
        std::make_tuple(1, "ge_binary"),
        std::make_tuple(1, "rsub_binary")));

// TODO: the binary chains hard-code DST indices (0, 1, 2), so each acquire holds a single tile pair;
// multi-tile cases loop one pair per acquire rather than packing several tiles into one DEST section.
INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuBinaryCompute,
    SingleCoreSingleMeshDeviceSfpuBinaryParameterizedFixture,
    ::testing::Values(
        std::make_tuple(1, "div_binary"),
        std::make_tuple(1, "mul_float"),
        std::make_tuple(1, "atan2"),
        std::make_tuple(1, "add_int"),
        std::make_tuple(1, "mul_int"),
        std::make_tuple(1, "quant"),
        std::make_tuple(1, "requant"),
        std::make_tuple(1, "requant_out_zero_point"),
        std::make_tuple(1, "dequant"),
        std::make_tuple(1, "mul_int_sm_shift23"),
        std::make_tuple(1, "mul_int_sm_shift23_smag"),
        std::make_tuple(1, "gt_int"),
        std::make_tuple(1, "lt_int32"),
        std::make_tuple(1, "le_int32"),
        std::make_tuple(1, "gt_int32"),
        std::make_tuple(1, "ge_int32"),
        std::make_tuple(1, "eq_int32"),
        std::make_tuple(1, "ne_int32"),
        std::make_tuple(1, "eq_binary"),
        std::make_tuple(1, "ne_binary"),
        std::make_tuple(1, "lt_binary"),
        std::make_tuple(1, "gt_binary"),
        std::make_tuple(1, "le_binary"),
        std::make_tuple(1, "ge_binary"),
        std::make_tuple(1, "rsub_binary"),
        std::make_tuple(1, "rsub_binary_rne"),
        std::make_tuple(1, "binary_max"),
        std::make_tuple(1, "binary_min"),
        std::make_tuple(1, "binary_max_int32"),
        std::make_tuple(1, "binary_min_int32"),
        std::make_tuple(1, "copy_dest"),
        std::make_tuple(1, "copy_dest_int"),
        std::make_tuple(1, "power_binary"),
        std::make_tuple(1, "fmod_binary"),
        std::make_tuple(1, "remainder_binary"),
        std::make_tuple(1, "logsigmoid"),
        std::make_tuple(1, "isclose"),
        std::make_tuple(1, "clamped_silu_glu"),
        std::make_tuple(1, "situ_glu"),
        std::make_tuple(1, "mask"),
        std::make_tuple(1, "mask_posinf"),
        std::make_tuple(1, "lgamma_stirling_float"),
        std::make_tuple(1, "add_top_row"),
        std::make_tuple(1, "add_top_row_int32"),
        std::make_tuple(1, "div_int32_floor"),
        std::make_tuple(1, "div_int32_trunc"),
        std::make_tuple(1, "div_int32"),
        std::make_tuple(1, "fmod_int32"),
        std::make_tuple(1, "remainder_int32"),
        std::make_tuple(1, "bitwise_and_binary"),
        std::make_tuple(1, "bitwise_or_binary"),
        std::make_tuple(1, "bitwise_xor_binary"),
        std::make_tuple(1, "rsub_int"),
        std::make_tuple(1, "sfpu_add_int"),
        std::make_tuple(1, "int_mask"),
        std::make_tuple(1, "left_shift_binary"),
        std::make_tuple(1, "right_shift_binary"),
        std::make_tuple(1, "logical_right_shift_binary"),
        std::make_tuple(1, "logaddexp_binary"),
        std::make_tuple(1, "logaddexp2_binary"),
        std::make_tuple(1, "gcd"),
        std::make_tuple(1, "lcm"),
        std::make_tuple(1, "reshuffle_rows"),
        std::make_tuple(2, "reshuffle_rows"),
        std::make_tuple(1, "sfpu_add_bcast_col"),
        std::make_tuple(1, "sfpu_sub_bcast_col"),
        std::make_tuple(1, "sfpu_mul_bcast_col"),
        std::make_tuple(1, "sfpu_add_bcast_row"),
        std::make_tuple(1, "sfpu_sub_bcast_row"),
        std::make_tuple(1, "sfpu_mul_bcast_row"),
        std::make_tuple(1, "sfpu_bcast_col_sub"),
        std::make_tuple(1, "sfpu_bcast_col_add_mul"),
        std::make_tuple(1, "sfpu_bcast_col_row_col_add")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

class SingleCoreSingleMeshDeviceSfpuTernaryParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuTernaryParameterizedFixture, TensixSfpuTernaryCompute) {
    size_t num_tiles = std::get<0>(GetParam());
    std::string sfpu_op = std::get<1>(GetParam());

    if (MetalContext::instance().get_cluster().arch() == ARCH::WORMHOLE_B0 ||
        MetalContext::instance().get_cluster().arch() == ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Ternary SFPU op test not fixed for WH/BH";
    }

    CoreRange core_range({0, 0}, {0, 0});
    CoreRangeSet core_range_set({core_range});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = core_range_set,
        .sfpu_op = sfpu_op,
        .approx_mode = false};
    log_info(tt::LogTest, "Testing ternary SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_ternary_three_input_buffer(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuTernaryCompute,
    SingleCoreSingleMeshDeviceSfpuTernaryParameterizedFixture,
    ::testing::Values(
        std::make_tuple(1, "where"),
        std::make_tuple(1, "mac"),
        std::make_tuple(1, "lerp"),
        std::make_tuple(1, "addcdiv"),
        std::make_tuple(1, "addcmul"),
        std::make_tuple(1, "snake_beta")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

// Int32 unary ops: Int8 L1 -> 32-bit Dest -> Int32 L1; 16-bit Dest cannot hold them, so there is no
// bf16 / approx split.
class SingleCoreSingleMeshDeviceSfpuInt32UnaryParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuInt32UnaryParameterizedFixture, TensixSfpuCompute) {
    const size_t num_tiles = std::get<0>(GetParam());
    const std::string sfpu_op = std::get<1>(GetParam());
    // Same Int8 -> sign-magnitude Int32 Dest path as the binary integer ops; the native Int32 ops read
    // two's-complement Int32 L1 through unpack-to-dest instead.
    if (arch_ == tt::ARCH::WORMHOLE_B0 || arch_ == tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Int32 unary SFPU op test not fixed for WH/BH";
    }
    const bool native_int32 = unit_tests::sfpu_util::is_native_int32_unary_op(sfpu_op);
    const tt::DataFormat input_format = native_int32 ? tt::DataFormat::Int32 : tt::DataFormat::Int8;
    CoreRange core_range({0, 0}, {0, 0});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = tt::tile_size(input_format),
        .l1_input_data_format = input_format,
        .l1_output_data_format = tt::DataFormat::Int32,
        .cores = CoreRangeSet({core_range}),
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .unpack_to_dest = native_int32,
        .en_32bit_dest = true};
    log_info(tt::LogTest, "Testing Int32 SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_int32_unary(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuInt32UnaryParameterizedFixture,
    ::testing::Values(
        std::make_tuple(1, "bitwise_and"),
        std::make_tuple(1, "bitwise_or"),
        std::make_tuple(1, "bitwise_xor"),
        std::make_tuple(1, "left_shift"),
        std::make_tuple(1, "right_shift"),
        std::make_tuple(1, "rsub_unary_int32"),
        std::make_tuple(1, "add_unary_int32"),
        std::make_tuple(1, "sub_unary_int32"),
        std::make_tuple(1, "logical_not_int32"),
        std::make_tuple(1, "sum_int_col"),
        std::make_tuple(1, "sum_int_row"),
        std::make_tuple(1, "abs_int32"),
        std::make_tuple(1, "fill_int32"),
        std::make_tuple(1, "signbit_int32"),
        std::make_tuple(1, "unary_max_int32"),
        std::make_tuple(1, "unary_min_int32"),
        std::make_tuple(1, "eqz_int32"),
        std::make_tuple(1, "nez_int32"),
        std::make_tuple(1, "gtz_int32"),
        std::make_tuple(1, "gez_int32"),
        std::make_tuple(1, "ltz_int32"),
        std::make_tuple(1, "lez_int32"),
        std::make_tuple(1, "unary_eq_int32"),
        std::make_tuple(1, "unary_ne_int32"),
        std::make_tuple(1, "unary_gt_int32"),
        std::make_tuple(1, "unary_ge_int32"),
        std::make_tuple(1, "unary_lt_int32"),
        std::make_tuple(1, "unary_le_int32")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

// rand / dropout: (num_tiles, op, 32-bit Dest). Checked by property and seed determinism, see
// run_sfpu_random.
class SingleCoreSingleMeshDeviceSfpuRandomParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string, bool>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuRandomParameterizedFixture, TensixSfpuCompute) {
    const auto& [num_tiles, sfpu_op, en_32bit_dest] = GetParam();
    if (sfpu_op == "rand" && !en_32bit_dest && (arch_ == tt::ARCH::WORMHOLE_B0 || arch_ == tt::ARCH::BLACKHOLE)) {
        GTEST_SKIP() << "The WH/BH rand kernel stores FP32, so it needs a 32-bit Dest (as the rand op sets)";
    }
    CoreRange core_range({0, 0}, {0, 0});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = CoreRangeSet({core_range}),
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .en_32bit_dest = en_32bit_dest};
    log_info(tt::LogTest, "Testing SFPU_OP={} num_tiles={} en_32bit_dest={}", sfpu_op, num_tiles, en_32bit_dest);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_random(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuRandomParameterizedFixture,
    ::testing::Values(
        std::make_tuple(2, "rand", false),
        std::make_tuple(2, "rand", true),
        std::make_tuple(2, "dropout", false),
        std::make_tuple(2, "dropout", true),
        std::make_tuple(2, "dropout_p0", false)),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string, bool>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles" +
               (std::get<2>(info.param) ? "_dest32" : "");
    });

// ema: (num_tiles, 32-bit Dest).
class SingleCoreSingleMeshDeviceSfpuEmaParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, bool>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuEmaParameterizedFixture, TensixSfpuCompute) {
    const auto& [num_tiles, en_32bit_dest] = GetParam();
    CoreRange core_range({0, 0}, {0, 0});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = CoreRangeSet({core_range}),
        .sfpu_op = "ema",
        .approx_mode = false,
        .en_32bit_dest = en_32bit_dest};
    log_info(tt::LogTest, "Testing SFPU_OP=ema num_tiles={} en_32bit_dest={}", num_tiles, en_32bit_dest);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_ema(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuEmaParameterizedFixture,
    ::testing::Values(std::make_tuple(1, false), std::make_tuple(3, false), std::make_tuple(3, true)),
    [](const testing::TestParamInfo<std::tuple<size_t, bool>>& info) {
        return "ema_" + std::to_string(std::get<0>(info.param)) + "tiles" + (std::get<1>(info.param) ? "_dest32" : "");
    });

// welford: (num_tiles, op), through a 32-bit Dest.
class SingleCoreSingleMeshDeviceSfpuWelfordParameterizedFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<size_t, std::string>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuWelfordParameterizedFixture, TensixSfpuCompute) {
    const auto& [num_tiles, sfpu_op] = GetParam();
    CoreRange core_range({0, 0}, {0, 0});
    unit_tests::compute::sfpu::SfpuConfig test_config = {
        .num_tiles = num_tiles,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .cores = CoreRangeSet({core_range}),
        .sfpu_op = sfpu_op,
        .approx_mode = false,
        .en_32bit_dest = true};
    log_info(tt::LogTest, "Testing SFPU_OP={} num_tiles={}", sfpu_op, num_tiles);
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_welford(*device, test_config));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuCompute,
    SingleCoreSingleMeshDeviceSfpuWelfordParameterizedFixture,
    ::testing::Values(
        std::make_tuple(1, "welford"),
        std::make_tuple(2, "welford"),
        std::make_tuple(1, "welford_two_pass"),
        std::make_tuple(2, "welford_two_pass")),
    [](const testing::TestParamInfo<std::tuple<size_t, std::string>>& info) {
        return std::get<1>(info.param) + "_" + std::to_string(std::get<0>(info.param)) + "tiles";
    });

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarSfpuRelu) {
    // 1 and 4-tile, SyncFull and SyncHalf
    for (const char* sfpu_op : {"relu", "relu_min", "relu_max"}) {
        for (const uint32_t num_tiles : {1u, 4u}) {
            for (const bool dst_full_sync_en : {true, false}) {
                SCOPED_TRACE(
                    std::string(sfpu_op) + " num_tiles=" + std::to_string(num_tiles) +
                    (dst_full_sync_en ? " SyncFull" : " SyncHalf"));
                run_quasar_sfpu_unpack_to_dest_fp32(this->device(), num_tiles, sfpu_op, dst_full_sync_en);
            }
        }
    }
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarSfpuReluPackBackpressure) {
    // 3 and 4 tiles through a ONE-entry output DFB: the packer waits on the writer every section, so the unpacker is
    // admitted to the next section only when the DEST occupancy count says a bank is free (tt-metal #58903): the
    // single bank in SyncFull, a third section into two banks in SyncHalf.
    for (const uint32_t num_tiles : {3u, 4u}) {
        for (const bool dst_full_sync_en : {true, false}) {
            SCOPED_TRACE(
                std::string("num_tiles=") + std::to_string(num_tiles) + (dst_full_sync_en ? " SyncFull" : " SyncHalf"));
            run_quasar_sfpu_unpack_to_dest_fp32(
                this->device(), num_tiles, "relu", dst_full_sync_en, /*out_dfb_entries=*/1);
        }
    }
    // Same in SyncHalf with a 16-bit DEST (bank-1 base at row 512 instead of 256): separates "flips inert" from "flip
    // size wrong".
    for (const uint32_t num_tiles : {2u, 3u, 4u}) {
        SCOPED_TRACE(std::string("16b num_tiles=") + std::to_string(num_tiles) + " SyncHalf");
        run_quasar_sfpu_unpack_to_dest_16b(
            this->device(), num_tiles, "relu", /*dst_full_sync_en=*/false, /*out_dfb_entries=*/1);
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarSfpuUnpackToDest16b) {
    // 16-bit operand explicitly unpacked to Dest
    for (const char* sfpu_op : {"relu", "relu_min", "relu_max"}) {
        for (const bool dst_full_sync_en : {true, false}) {
            for (uint32_t num_tiles : {1u, 4u}) {
                log_info(
                    tt::LogTest,
                    "Quasar SFPU 16b->DEST: op={} num_tiles={} {}",
                    sfpu_op,
                    num_tiles,
                    dst_full_sync_en ? "SyncFull" : "SyncHalf");
                run_quasar_sfpu_unpack_to_dest_16b(this->device(), num_tiles, sfpu_op, dst_full_sync_en);
            }
        }
    }
}

// SfpuOp on Dest takes the Dest layout from the DFB: the same kernel must give exp on a 16-bit and on a 32-bit Dest,
// in SyncFull and SyncHalf.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarSfpuOpTypeExpDest) {
    for (const bool en_32bit_dest : {false, true}) {
        for (const bool dst_full_sync_en : {true, false}) {
            for (const uint32_t num_tiles : {1u, 4u}) {
                SCOPED_TRACE(
                    std::string(en_32bit_dest ? "Float32" : "Float16_b") + " num_tiles=" + std::to_string(num_tiles) +
                    (dst_full_sync_en ? " SyncFull" : " SyncHalf"));
                const std::string kernel = "tests/tt_metal/tt_metal/test_kernels/compute/sfpu_exp_dest_quasar.cpp";
                if (en_32bit_dest) {
                    run_quasar_sfpu_unpack_to_dest_fp32(
                        this->device(), num_tiles, "exponential", dst_full_sync_en, 0, kernel);
                } else {
                    run_quasar_sfpu_unpack_to_dest_16b(
                        this->device(), num_tiles, "exponential", dst_full_sync_en, 0, kernel);
                }
            }
        }
    }
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarUnpackToDestDestIndex) {
    // Under unpack-to-dest the unpacker places the tiles, so the DEST index has to survive copy_tile / copy_block and
    // the packer has to read the tiles back from the same indices. Per DEST width and sync mode, within the section
    // capacity (get_dest_max_tiles: 16 / 8 tiles for a 16-bit DEST, 8 / 4 for a 32-bit DEST, SyncFull / SyncHalf):
    // one copy_tile per acquire at index 1 and at the last index; one copy_block of 2 and 4 tiles per acquire at
    // start 0 and at the top of the section; and several copy_tile per acquire, at start 0 and at the top.
    for (const bool fp32_dest : {false, true}) {
        for (const bool dst_full_sync_en : {true, false}) {
            const uint32_t capacity = (fp32_dest ? 8u : 16u) / (dst_full_sync_en ? 1u : 2u);
            const std::string mode =
                std::string(fp32_dest ? "FP32" : "16b") + (dst_full_sync_en ? " SyncFull" : " SyncHalf");
            for (const uint32_t dst : {1u, capacity - 1}) {
                SCOPED_TRACE(mode + " copy_tile dst=" + std::to_string(dst));
                run_quasar_unpack_to_dest_dest_index(
                    this->device(),
                    fp32_dest,
                    /*num_tiles=*/2,
                    dst_full_sync_en,
                    dst,
                    /*section_ntiles=*/0,
                    /*section_use_copy_tile=*/false);
            }
            for (const bool use_copy_tile : {false, true}) {
                for (const uint32_t ntiles : {2u, 4u}) {
                    for (const uint32_t start : std::set<uint32_t>{0u, capacity - ntiles}) {
                        SCOPED_TRACE(
                            mode + (use_copy_tile ? " copy_tile x" : " copy_block ") + std::to_string(ntiles) +
                            " start=" + std::to_string(start));
                        run_quasar_unpack_to_dest_dest_index(
                            this->device(),
                            fp32_dest,
                            /*num_tiles=*/2 * ntiles,
                            dst_full_sync_en,
                            start,
                            /*section_ntiles=*/ntiles,
                            /*section_use_copy_tile=*/use_copy_tile);
                    }
                }
            }
        }
    }
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarUnpackToDestTinyTile) {
    // Per sync mode: 4 tiles, and a full section so the last SyncHalf tile sits at the top of its bank.
    // 32-bit DEST: 16x32 Float32, 1x32 Int32; 16-bit DEST: 1x32 Float16_b.
    const std::array<std::pair<tt::DataFormat, std::uint32_t>, 3> cases = {
        {{tt::DataFormat::Float32, 16u}, {tt::DataFormat::Int32, 1u}, {tt::DataFormat::Float16_b, 1u}}};
    for (const auto& [fmt, face_r_dim] : cases) {
        for (const bool dst_full_sync_en : {false, true}) {
            const std::uint32_t section_rows =
                (fmt == tt::DataFormat::Float16_b ? 512u : 256u) * (dst_full_sync_en ? 2u : 1u);
            const std::uint32_t capacity = section_rows / (2 * std::max<std::uint32_t>(face_r_dim, 8));
            for (const std::uint32_t section_ntiles : {4u, capacity}) {
                run_quasar_unpack_to_dest_tiny_tile(this->device(), fmt, face_r_dim, dst_full_sync_en, section_ntiles);
            }
        }
    }
}

// Typecast test fixture: one (in_format -> out_format) pair per instance. The matrix is Float16_b,
// Float32, Int32, Int16, Int8, UInt8, and MxFp8P / MxFp8R. UInt16, UInt32, and MxFp4 are out of scope.
// UInt8 -> Int32 and UInt8 -> Int16 are not part of the matrix.
class SingleCoreSingleMeshDeviceSfpuTypecastFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<tt::DataFormat, tt::DataFormat>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuTypecastFixture, TensixSfpuTypecast) {
    const auto in_fmt = std::get<0>(GetParam());
    const auto out_fmt = std::get<1>(GetParam());

    if (MetalContext::instance().get_cluster().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "Typecast compute-API test is currently Quasar-only";
    }

    log_info(
        tt::LogTest,
        "Testing typecast {} -> {}",
        unit_tests::sfpu_util::typecast_device_format_name(in_fmt),
        unit_tests::sfpu_util::typecast_device_format_name(out_fmt));
    for (auto& device : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu::run_sfpu_typecast(*device, in_fmt, out_fmt, 4));
    }
}

// Every directed endpoint pair (in != out), minus pairs that are not real conversions: MxFp8P <-> MxFp8R
// (both arrive as Float16_b in Dest) and UInt8 -> Int32/Int16 (not part of the matrix).
static std::vector<std::tuple<tt::DataFormat, tt::DataFormat>> typecast_pairs() {
    const tt::DataFormat endpoints[] = {
        tt::DataFormat::Float16_b,
        tt::DataFormat::Float32,
        tt::DataFormat::Int32,
        tt::DataFormat::Int16,
        tt::DataFormat::Int8,
        tt::DataFormat::UInt8,
        tt::DataFormat::MxFp8P,
        tt::DataFormat::MxFp8R};
    std::vector<std::tuple<tt::DataFormat, tt::DataFormat>> pairs;
    for (const tt::DataFormat in : endpoints) {
        for (const tt::DataFormat out : endpoints) {
            if (in == out) {
                continue;
            }
            const bool mx_to_mx =
                unit_tests::sfpu_util::typecast_is_mx(in) && unit_tests::sfpu_util::typecast_is_mx(out);
            const bool uint8_to_wide_int =
                in == tt::DataFormat::UInt8 && (out == tt::DataFormat::Int32 || out == tt::DataFormat::Int16);
            if (!mx_to_mx && !uint8_to_wide_int) {
                pairs.emplace_back(in, out);
            }
        }
    }
    return pairs;
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuTypecast,
    SingleCoreSingleMeshDeviceSfpuTypecastFixture,
    ::testing::ValuesIn(typecast_pairs()),
    [](const testing::TestParamInfo<std::tuple<tt::DataFormat, tt::DataFormat>>& info) {
        return unit_tests::sfpu_util::typecast_device_format_name(std::get<0>(info.param)) + "_to_" +
               unit_tests::sfpu_util::typecast_device_format_name(std::get<1>(info.param));
    });

// Int8 in the device INT8 layout (two's complement bytes in a UInt8 buffer) to and from one other format.
// The bool is the direction: true casts Int8 -> other, false casts other -> Int8.
class SingleCoreSingleMeshDeviceSfpuTypecastInt8TwosComplementFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<std::tuple<tt::DataFormat, bool>> {};

TEST_P(SingleCoreSingleMeshDeviceSfpuTypecastInt8TwosComplementFixture, TensixSfpuTypecastInt8TwosComplement) {
    const auto other_fmt = std::get<0>(GetParam());
    const bool int8_is_input = std::get<1>(GetParam());

    if (MetalContext::instance().get_cluster().arch() != ARCH::QUASAR) {
        GTEST_SKIP() << "INT8_TWOS_COMPLEMENT is a Quasar typecast flag";
    }

    for (auto& device : this->devices_) {
        EXPECT_TRUE(
            unit_tests::compute::sfpu::run_sfpu_typecast_int8_twos_complement(*device, other_fmt, int8_is_input, 4));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SingleCoreSfpuTypecastInt8TwosComplement,
    SingleCoreSingleMeshDeviceSfpuTypecastInt8TwosComplementFixture,
    ::testing::Combine(
        ::testing::Values(
            tt::DataFormat::Float16_b, tt::DataFormat::Float32, tt::DataFormat::Int32, tt::DataFormat::UInt8),
        ::testing::Bool()),
    [](const testing::TestParamInfo<std::tuple<tt::DataFormat, bool>>& info) {
        const std::string other = unit_tests::sfpu_util::typecast_device_format_name(std::get<0>(info.param));
        return std::get<1>(info.param) ? "Int8_to_" + other : other + "_to_Int8";
    });

}  // namespace tt::tt_metal
