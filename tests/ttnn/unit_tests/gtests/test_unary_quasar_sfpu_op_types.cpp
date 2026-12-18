// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the Quasar SfpuOp of each unary op and of the SFPU_OP_CHAIN_0 text generated with them.

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <enchantum/enchantum.hpp>

#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::unary::test {
namespace {

using ::tt::tt_metal::DataType;

const EltwiseUnaryWithParam kExpFast{UnaryOpType::EXP, 1.0f};
const EltwiseUnaryWithParam kSquare{UnaryOpType::SQUARE};
const EltwiseUnaryWithParam kNeg{UnaryOpType::NEG};
const EltwiseUnaryWithParam kRelu{UnaryOpType::RELU};
const EltwiseUnaryWithParam kReluMax{UnaryOpType::RELU_MAX, 6.0f};
const EltwiseUnaryWithParam kFmod{UnaryOpType::FMOD, 3.0f};
// An op with no op tag.
const EltwiseUnaryWithParam kGeluTanh{UnaryOpType::GELU_TANH};
const EltwiseUnaryWithParam kCast{
    UnaryOpType::TYPECAST,
    std::vector<float>{static_cast<float>(DataType::BFLOAT16), static_cast<float>(DataType::FLOAT32)}};
const EltwiseUnaryWithParam kBitcast{
    UnaryOpType::BITCAST,
    std::vector<float>{static_cast<float>(DataType::FLOAT32), static_cast<float>(DataType::UINT32)}};

TEST(UnaryQuasarSfpuOpTypes, OpTag) {
    struct Case {
        EltwiseUnaryWithParam op;
        DataType dtype;
        std::optional<std::string> tag;
    };
    const Case cases[] = {
        {kExpFast, DataType::BFLOAT16, "op::Exp<true>"},
        {EltwiseUnaryWithParam{UnaryOpType::EXP}, DataType::FLOAT32, "op::Exp<false>"},
        // A flag that is neither 0 nor 1 names no variant of the tag.
        {EltwiseUnaryWithParam{UnaryOpType::EXP, 2.0f}, DataType::BFLOAT16, std::nullopt},
        {kSquare, DataType::MXFP8_E4M3, "op::Square"},
        {kSquare, DataType::INT32, std::nullopt},
        {kNeg, DataType::INT32, "op::Negative"},
        {kNeg, DataType::UINT32, std::nullopt},
        {kNeg, DataType::BFLOAT8_B, std::nullopt},
        {EltwiseUnaryWithParam{UnaryOpType::BITWISE_AND, std::vector<int32_t>{3}},
         DataType::INT32,
         "op::UnaryBitwise<sfpu::UnaryBitwiseOp::AND>"},
        // The rounding mode of RDIV is its second parameter.
        {EltwiseUnaryWithParam{UnaryOpType::RDIV, std::vector<float>{2.0f, 1.0f}},
         DataType::FLOAT32,
         "op::Rdiv<APPROX, ckernel::RoundingMode::Trunc>"},
        // The vector mode of SIGMOID is its first parameter.
        {EltwiseUnaryWithParam{UnaryOpType::SIGMOID, std::vector<float>{static_cast<float>(VecMode::RC), 0.0f}},
         DataType::BFLOAT16,
         "op::Sigmoid"},
        {EltwiseUnaryWithParam{UnaryOpType::SIGMOID, std::vector<float>{static_cast<float>(VecMode::C), 0.0f}},
         DataType::BFLOAT16,
         std::nullopt},
        {kGeluTanh, DataType::BFLOAT16, std::nullopt},
        {kCast, DataType::BFLOAT16, std::nullopt},
        {kBitcast, DataType::FLOAT32, std::nullopt},
        // No flag is the tag's false variant.
        {EltwiseUnaryWithParam{UnaryOpType::GELU}, DataType::BFLOAT16, "op::Gelu<false>"},
        {EltwiseUnaryWithParam{UnaryOpType::LOG, 1.0f}, DataType::FLOAT32, "op::Log<true>"},
        // The fast variants of SQRT and RSQRT have no tag.
        {EltwiseUnaryWithParam{UnaryOpType::SQRT}, DataType::BFLOAT16, "op::Sqrt"},
        {EltwiseUnaryWithParam{UnaryOpType::SQRT, 1.0f}, DataType::BFLOAT16, std::nullopt},
        {EltwiseUnaryWithParam{UnaryOpType::RSQRT, 1.0f}, DataType::FLOAT32, std::nullopt},
        // Ops that share a tag.
        {EltwiseUnaryWithParam{UnaryOpType::RELU6}, DataType::BFLOAT16, "op::ReluMax"},
        {EltwiseUnaryWithParam{UnaryOpType::PRELU_SFPU, 0.25f}, DataType::FLOAT32, "op::LeakyRelu"},
        {EltwiseUnaryWithParam{UnaryOpType::HARDTANH, std::vector<float>{-1.0f, 1.0f}},
         DataType::BFLOAT16,
         "op::Clamp"},
        // One tag on float tiles and another on INT32 tiles.
        {EltwiseUnaryWithParam{UnaryOpType::RSUB, 3.0f}, DataType::FLOAT32, "op::BinopWithScalar<sfpu::RSUB>"},
        {EltwiseUnaryWithParam{UnaryOpType::RSUB, 3.0f}, DataType::INT32, "op::RsubScalarInt"},
        {EltwiseUnaryWithParam{UnaryOpType::UNARY_EQ, 2.0f},
         DataType::BFLOAT16,
         "op::UnaryCompFloat<SfpuType::unary_eq>"},
        {EltwiseUnaryWithParam{UnaryOpType::UNARY_EQ, 2.0f}, DataType::INT32, "op::CompUnaryInt<SfpuType::unary_eq>"},
        {EltwiseUnaryWithParam{UnaryOpType::FILL, 2.5f}, DataType::FLOAT32, "op::FillBitcast"},
        {EltwiseUnaryWithParam{UnaryOpType::FILL, 7.0f}, DataType::INT32, "op::Fill"},
        // A tag on one kind of tile only.
        {EltwiseUnaryWithParam{UnaryOpType::ABS_INT32}, DataType::INT32, "op::Abs"},
        {EltwiseUnaryWithParam{UnaryOpType::ABS_INT32}, DataType::BFLOAT16, std::nullopt},
        {EltwiseUnaryWithParam{UnaryOpType::BITWISE_NOT}, DataType::FLOAT32, std::nullopt},
        {EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, 3.0f}, DataType::INT32, std::nullopt},
        // RDIV has three rounding modes.
        {EltwiseUnaryWithParam{UnaryOpType::RDIV, std::vector<float>{2.0f, 3.0f}}, DataType::FLOAT32, std::nullopt},
    };
    for (const auto& [op, dtype, tag] : cases) {
        const auto sfpu_op = utils::get_quasar_sfpu_op(op, dtype);
        EXPECT_EQ(sfpu_op ? std::optional(sfpu_op->tag) : std::nullopt, tag)
            << enchantum::to_string(op.type()) << " " << dtype;
    }
    // RELU is max(x, 0): the 0 is a value of the tag.
    EXPECT_EQ(utils::get_quasar_sfpu_op(kRelu, DataType::BFLOAT16)->tag, "op::UnaryMax");
    EXPECT_EQ(utils::get_quasar_sfpu_op(kRelu, DataType::BFLOAT16)->values, "0u");
}

const std::string kBorrow = "tile_regs_borrow<DstClient::MATH, DstClient::SFPU>(); ";
const std::string kReturn = " tile_regs_return<DstClient::MATH, DstClient::SFPU>();";

std::string float_op(const std::string& tag) { return "SfpuOp<" + tag + ", SfpuReg::Dest, Dest<in_id>>"; }
std::string int32_op(const std::string& tag) {
    return "SfpuOp<" + tag + ", SfpuReg::Dest, Dest<sfpi::DataLayout::I32>>";
}

const std::string kExpOp = float_op("op::Exp<true>");
const std::string kSquareOp = float_op("op::Square");
const std::string kReluMaxOp = float_op("op::ReluMax");
const std::string kFmodOp = float_op("op::Fmod");
const std::string kMaxOp = float_op("op::UnaryMax");
const std::string kNegInt32Op = int32_op("op::Negative");
const std::string kMaxInt32Op = int32_op("op::UnaryMax");

// The init and tile text of one op of a chain; empty: the op keeps its *_tile text.
struct OpText {
    std::string init;
    std::string tile;
};

struct ChainCase {
    std::string name;
    std::vector<EltwiseUnaryWithParam> chain;
    DataType dtype;
    std::vector<OpText> ops;
};

const ChainCase kChainCases[] = {
    {"op without values",
     {kExpFast},
     DataType::BFLOAT16,
     {{kBorrow + kExpOp + "::init();", kExpOp + "::tile(0);" + kReturn}}},
    {"op with a tile value",
     {kReluMax},
     DataType::FLOAT32,
     {{kBorrow + kReluMaxOp + "::init();",
       kReluMaxOp + "::tile(0, VectorMode::RC, get_arg(args::sfpu_scalar0));" + kReturn}}},
    {"op with init values",
     {kFmod},
     DataType::BFLOAT16,
     {{kBorrow + kFmodOp + "::init(get_arg(args::sfpu_scalar0), get_arg(args::sfpu_scalar1));",
       kFmodOp + "::tile(0);" + kReturn}}},
    {"RELU passes 0 to the max",
     {kRelu},
     DataType::BFLOAT16,
     {{kBorrow + kMaxOp + "::init();", kMaxOp + "::tile(0, VectorMode::RC, 0u);" + kReturn}}},
    {"INT32 ops state the Dest layout",
     {kNeg, kRelu},
     DataType::INT32,
     {{kBorrow + kNegInt32Op + "::init();", kNegInt32Op + "::tile(0);"},
      {kMaxInt32Op + "::init();", kMaxInt32Op + "::tile(0, VectorMode::RC, 0u);" + kReturn}}},
    {"ops in a row share one loan",
     {kExpFast, kSquare},
     DataType::FLOAT32,
     {{kBorrow + kExpOp + "::init();", kExpOp + "::tile(0);"},
      {kSquareOp + "::init();", kSquareOp + "::tile(0);" + kReturn}}},
    {"a *_tile op between two SfpuOps ends the loan",
     {kSquare, kGeluTanh, kExpFast},
     DataType::BFLOAT16,
     {{kBorrow + kSquareOp + "::init();", kSquareOp + "::tile(0);" + kReturn},
      {},
      {kBorrow + kExpOp + "::init();", kExpOp + "::tile(0);" + kReturn}}},
    {"no SfpuOp from a TYPECAST on",
     {kExpFast, kCast, kExpFast},
     DataType::BFLOAT16,
     {{kBorrow + kExpOp + "::init();", kExpOp + "::tile(0);" + kReturn}, {}, {}}},
    {"no SfpuOp from a BITCAST on",
     {kExpFast, kBitcast, kExpFast},
     DataType::FLOAT32,
     {{kBorrow + kExpOp + "::init();", kExpOp + "::tile(0);" + kReturn}, {}, {}}},
    {"INT32 SQUARE has no op tag", {kSquare}, DataType::INT32, {{}}},
    {"no op tag on an unsigned dtype", {kNeg}, DataType::UINT32, {{}}},
};

TEST(UnaryQuasarSfpuOpTypes, ChainText) {
    for (const auto& [name, chain, dtype, ops] : kChainCases) {
        SCOPED_TRACE(name);
        std::vector<uint32_t> tile_scalars;
        std::vector<uint32_t> scalars;
        auto expected = utils::get_unary_chain_defines(chain, dtype, tile_scalars);
        const auto defines = utils::get_unary_chain_defines(chain, dtype, scalars, true);
        ASSERT_EQ(ops.size(), chain.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            if (!ops[i].init.empty()) {
                expected.at("SFPU_OP_CHAIN_0_INIT_" + std::to_string(i)) = ops[i].init;
                expected.at("SFPU_OP_CHAIN_0_FUNC_" + std::to_string(i)) = ops[i].tile;
            }
        }
        // Every other define is the *_tile text, and the scalars are those of the *_tile text.
        for (const auto& [define, value] : expected) {
            EXPECT_EQ(defines.at(define), value) << define;
        }
        EXPECT_EQ(scalars, tile_scalars);
        // Only a chain of one SfpuOp has the three defines of the SrcS route.
        const bool lone_sfpu_op = chain.size() == 1 && !ops[0].init.empty();
        EXPECT_EQ(defines.size(), expected.size() + (lone_sfpu_op ? 3 : 0));
    }
}

TEST(UnaryQuasarSfpuOpTypes, TextWithoutTheFlagIsTheTileText) {
    std::vector<uint32_t> scalars;
    const auto defines = utils::get_unary_chain_defines({kExpFast, kSquare, kReluMax}, DataType::BFLOAT16, scalars);
    const std::map<std::string, std::string> expected = {
        {"SFPU_OP_CHAIN_0_INIT_0", "exp_tile_init<1u>();"},
        {"SFPU_OP_CHAIN_0_FUNC_0", "exp_tile<1u>(0);"},
        {"SFPU_OP_CHAIN_0_INIT_1", "square_tile_init();"},
        {"SFPU_OP_CHAIN_0_FUNC_1", "square_tile(0);"},
        {"SFPU_OP_CHAIN_0_INIT_2", "relu_max_tile_init();"},
        {"SFPU_OP_CHAIN_0_FUNC_2", "relu_max_tile(0, get_arg(args::sfpu_scalar0));"},
    };
    for (const auto& [define, value] : expected) {
        EXPECT_EQ(defines.at(define), value) << define;
    }
    EXPECT_EQ(scalars, std::vector<uint32_t>{0x40c00000u});
    EXPECT_FALSE(utils::get_unary_chain_defines({kExpFast}, DataType::BFLOAT16, scalars).contains("SFPU_OP_TAG_0"));
}

TEST(UnaryQuasarSfpuOpTypes, LoneOpDefinesNameTheOpAndItsValues) {
    struct Case {
        EltwiseUnaryWithParam op;
        std::string tag;
        std::string init_values;
        std::string values;
    };
    const Case cases[] = {
        {kExpFast, "op::Exp<true>", "", ""},
        {kReluMax, "op::ReluMax", "", "get_arg(args::sfpu_scalar0)"},
        {kFmod, "op::Fmod", "get_arg(args::sfpu_scalar0), get_arg(args::sfpu_scalar1)", ""},
        {kRelu, "op::UnaryMax", "", "0u"},
    };
    std::vector<uint32_t> scalars;
    for (const auto& [op, tag, init_values, values] : cases) {
        const auto defines = utils::get_unary_chain_defines({op}, DataType::BFLOAT16, scalars, true);
        EXPECT_EQ(defines.at("SFPU_OP_TAG_0"), tag);
        EXPECT_EQ(defines.at("SFPU_OP_INIT_VALUES_0"), init_values) << tag;
        EXPECT_EQ(defines.at("SFPU_OP_VALUES_0"), values) << tag;
    }
}

}  // namespace
}  // namespace ttnn::operations::unary::test
