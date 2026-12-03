// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only checks of the Quasar SFPU op tags of the unary ops, the SFPU_OP_CHAIN_0 text generated with them and
// the route get_quasar_sfpu_route gives a program.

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
using utils::get_quasar_sfpu_op_tag;
using utils::get_quasar_sfpu_route;
using utils::QuasarSfpuRoute;
using utils::QuasarSfpuRouteInputs;

const std::string kBorrow = "tile_regs_borrow<DstClient::MATH, DstClient::SFPU>(); ";
const std::string kReturn = " tile_regs_return<DstClient::MATH, DstClient::SFPU>();";

std::string dest_op(const std::string& tag) { return "SfpuOp<" + tag + ", SfpuReg::Dest, Dest<in_id>>"; }

std::map<std::string, std::string> chain_defines(
    const std::vector<EltwiseUnaryWithParam>& op_chain, DataType dtype, bool quasar_sfpu_op_types) {
    std::vector<uint32_t> scalars;
    return utils::get_unary_chain_defines(op_chain, dtype, scalars, quasar_sfpu_op_types);
}

const EltwiseUnaryWithParam kExpFast{UnaryOpType::EXP, 1.0f};
const EltwiseUnaryWithParam kExpAccurate{UnaryOpType::EXP, 0.0f};
const EltwiseUnaryWithParam kSquare{UnaryOpType::SQUARE};
const EltwiseUnaryWithParam kNeg{UnaryOpType::NEG};
const EltwiseUnaryWithParam kRecip{UnaryOpType::RECIP};

TEST(UnaryQuasarSfpuOpTypes, ExpTagFollowsTheApproximationMode) {
    EXPECT_EQ(get_quasar_sfpu_op_tag(kExpAccurate, DataType::BFLOAT16), "op::Exp<false>");
    EXPECT_EQ(get_quasar_sfpu_op_tag(kExpFast, DataType::BFLOAT16), "op::Exp<true>");
    EXPECT_EQ(get_quasar_sfpu_op_tag(kExpFast, DataType::FLOAT32), "op::Exp<true>");
    // No parameter: the accurate mode.
    EXPECT_EQ(get_quasar_sfpu_op_tag(EltwiseUnaryWithParam{UnaryOpType::EXP}, DataType::FLOAT32), "op::Exp<false>");
    // An integer-backed parameter names the same mode.
    EXPECT_EQ(
        get_quasar_sfpu_op_tag(EltwiseUnaryWithParam{UnaryOpType::EXP, std::vector<int32_t>{1}}, DataType::BFLOAT16),
        "op::Exp<true>");
    // Any other value names no variant of the tag.
    EXPECT_EQ(get_quasar_sfpu_op_tag(EltwiseUnaryWithParam{UnaryOpType::EXP, 2.0f}, DataType::BFLOAT16), std::nullopt);
    EXPECT_EQ(get_quasar_sfpu_op_tag(EltwiseUnaryWithParam{UnaryOpType::EXP, 0.5f}, DataType::BFLOAT16), std::nullopt);
}

TEST(UnaryQuasarSfpuOpTypes, TagOnlyForDtypesWithAFloatDestLayout) {
    for (const auto dtype : {DataType::BFLOAT16, DataType::FLOAT32, DataType::MXFP8_E4M3, DataType::MXFP4}) {
        EXPECT_EQ(get_quasar_sfpu_op_tag(kSquare, dtype), "op::Square") << dtype;
        EXPECT_EQ(get_quasar_sfpu_op_tag(kExpFast, dtype), "op::Exp<true>") << dtype;
    }
    for (const auto dtype :
         {DataType::INT32,
          DataType::UINT32,
          DataType::UINT16,
          DataType::UINT8,
          DataType::INT8,
          DataType::BFLOAT8_B,
          DataType::BFLOAT4_B,
          DataType::FP8_E4M3}) {
        EXPECT_EQ(get_quasar_sfpu_op_tag(kSquare, dtype), std::nullopt) << dtype;
        EXPECT_EQ(get_quasar_sfpu_op_tag(kExpFast, dtype), std::nullopt) << dtype;
    }
}

TEST(UnaryQuasarSfpuOpTypes, OtherOpsHaveNoTag) {
    for (const auto& op : {kNeg, kRecip, EltwiseUnaryWithParam{UnaryOpType::EXP2}}) {
        EXPECT_EQ(get_quasar_sfpu_op_tag(op, DataType::BFLOAT16), std::nullopt) << enchantum::to_string(op.type());
    }
}

TEST(UnaryQuasarSfpuOpTypes, ChainTextIsUnchangedWithoutTheFlag) {
    const auto defines = chain_defines({kNeg, kExpFast, kSquare}, DataType::BFLOAT16, false);
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_1"), "exp_tile_init<1u>();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_1"), "exp_tile<1u>(0);");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_2"), "square_tile_init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_2"), "square_tile(0);");
}

TEST(UnaryQuasarSfpuOpTypes, LoneOpTakesAndReturnsTheLoan) {
    const auto defines = chain_defines({kExpFast}, DataType::BFLOAT16, true);
    const std::string op = dest_op("op::Exp<true>");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0"), "SFPU_OP_CHAIN_0_INIT_0 SFPU_OP_CHAIN_0_FUNC_0 ");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_0"), kBorrow + op + "::init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_0"), op + "::tile(0);" + kReturn);
}

TEST(UnaryQuasarSfpuOpTypes, OpBetweenTileOpsHasItsOwnLoan) {
    // The sigmoid chain of ttnn.sigmoid in AccurateWithFastExp mode.
    const auto defines = chain_defines(
        {kNeg, kExpFast, EltwiseUnaryWithParam{UnaryOpType::ADD_UNARY_SFPU, 1.0f}, kRecip}, DataType::FLOAT32, true);
    const auto old_defines = chain_defines(
        {kNeg, kExpFast, EltwiseUnaryWithParam{UnaryOpType::ADD_UNARY_SFPU, 1.0f}, kRecip}, DataType::FLOAT32, false);
    const std::string op = dest_op("op::Exp<true>");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_1"), kBorrow + op + "::init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_1"), op + "::tile(0);" + kReturn);
    // Every other define is the *_tile text.
    for (const auto& [name, value] : old_defines) {
        if (name != "SFPU_OP_CHAIN_0_INIT_1" && name != "SFPU_OP_CHAIN_0_FUNC_1") {
            EXPECT_EQ(defines.at(name), value) << name;
        }
    }
    EXPECT_EQ(defines.size(), old_defines.size());
}

TEST(UnaryQuasarSfpuOpTypes, OpsInARowShareOneLoan) {
    const auto defines = chain_defines({kExpAccurate, kSquare, kRecip}, DataType::FLOAT32, true);
    const std::string exp = dest_op("op::Exp<false>");
    const std::string square = dest_op("op::Square");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_0"), kBorrow + exp + "::init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_0"), exp + "::tile(0);");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_1"), square + "::init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_1"), square + "::tile(0);" + kReturn);
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_2"), "recip_tile_init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_2"), "recip_tile(0);");
}

TEST(UnaryQuasarSfpuOpTypes, NoOpTypeAfterACast) {
    const EltwiseUnaryWithParam cast{
        UnaryOpType::TYPECAST,
        std::vector<float>{static_cast<float>(DataType::BFLOAT16), static_cast<float>(DataType::FLOAT32)}};
    const auto before = chain_defines({kExpFast, cast}, DataType::BFLOAT16, true);
    EXPECT_EQ(before.at("SFPU_OP_CHAIN_0_FUNC_0"), dest_op("op::Exp<true>") + "::tile(0);" + kReturn);
    const auto after = chain_defines({cast, kExpFast}, DataType::BFLOAT16, true);
    EXPECT_EQ(after.at("SFPU_OP_CHAIN_0_INIT_1"), "exp_tile_init<1u>();");
    EXPECT_EQ(after.at("SFPU_OP_CHAIN_0_FUNC_1"), "exp_tile<1u>(0);");
}

TEST(UnaryQuasarSfpuOpTypes, IntegerSquareKeepsItsTileText) {
    const auto defines = chain_defines({kSquare}, DataType::INT32, true);
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_0"), "mul_int_tile_init<DataFormat::Int32>();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_0"), "mul_int_tile<DataFormat::Int32>(0, 0, 0);");
}

TEST(UnaryQuasarSfpuOpTypes, OpsAroundATileOpHaveTwoLoans) {
    const auto defines = chain_defines({kSquare, kRecip, kExpFast}, DataType::BFLOAT16, true);
    const std::string square = dest_op("op::Square");
    const std::string exp = dest_op("op::Exp<true>");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_0"), kBorrow + square + "::init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_0"), square + "::tile(0);" + kReturn);
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_1"), "recip_tile_init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_1"), "recip_tile(0);");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_INIT_2"), kBorrow + exp + "::init();");
    EXPECT_EQ(defines.at("SFPU_OP_CHAIN_0_FUNC_2"), exp + "::tile(0);" + kReturn);
}

TEST(UnaryQuasarSfpuOpTypes, BitcastKeepsItsText) {
    const EltwiseUnaryWithParam bitcast{
        UnaryOpType::BITCAST,
        std::vector<float>{static_cast<float>(DataType::UINT32), static_cast<float>(DataType::FLOAT32)}};
    EXPECT_EQ(get_quasar_sfpu_op_tag(bitcast, DataType::FLOAT32), std::nullopt);
    EXPECT_EQ(chain_defines({bitcast}, DataType::UINT32, true), chain_defines({bitcast}, DataType::UINT32, false));
    EXPECT_EQ(
        get_quasar_sfpu_route(
            {bitcast}, {.input_dtype = DataType::UINT32, .output_dtype = DataType::FLOAT32, .fp32_dest_acc_en = true}),
        QuasarSfpuRoute::Dest);
}

// ---- the route ----

// A lone op on interleaved tensors of one dtype.
QuasarSfpuRouteInputs bf16_program() { return {.input_dtype = DataType::BFLOAT16, .output_dtype = DataType::BFLOAT16}; }
QuasarSfpuRouteInputs fp32_program() {
    return {
        .input_dtype = DataType::FLOAT32,
        .output_dtype = DataType::FLOAT32,
        .fp32_dest_acc_en = true,
        .preserve_fp32_precision = true};
}

TEST(UnaryQuasarSfpuRoute, LoneOpWithATagOnItsOwnDfbsIsSrcS) {
    for (const auto& op : {kExpFast, kExpAccurate, kSquare}) {
        EXPECT_EQ(get_quasar_sfpu_route({op}, bf16_program()), QuasarSfpuRoute::SrcS);
        EXPECT_EQ(get_quasar_sfpu_route({op}, fp32_program()), QuasarSfpuRoute::SrcS);
    }
    // Packer 1 narrows a 32-bit SrcS tile.
    auto narrowing = fp32_program();
    narrowing.output_dtype = DataType::BFLOAT16;
    EXPECT_EQ(get_quasar_sfpu_route({kSquare}, narrowing), QuasarSfpuRoute::SrcS);
}

TEST(UnaryQuasarSfpuRoute, ChainOrOpWithoutATagIsDest) {
    EXPECT_EQ(get_quasar_sfpu_route({kExpFast, kSquare}, bf16_program()), QuasarSfpuRoute::Dest);
    EXPECT_EQ(get_quasar_sfpu_route({kNeg, kExpFast}, fp32_program()), QuasarSfpuRoute::Dest);
    EXPECT_EQ(get_quasar_sfpu_route({kRecip}, bf16_program()), QuasarSfpuRoute::Dest);
    EXPECT_EQ(
        get_quasar_sfpu_route({EltwiseUnaryWithParam{UnaryOpType::EXP, 2.0f}}, bf16_program()), QuasarSfpuRoute::Dest);
}

TEST(UnaryQuasarSfpuRoute, FormatsSrcSDoesNotTakeAreDest) {
    // Packer 1 cannot widen a 16-bit SrcS tile.
    auto widening = bf16_program();
    widening.output_dtype = DataType::FLOAT32;
    widening.fp32_dest_acc_en = true;
    EXPECT_EQ(get_quasar_sfpu_route({kSquare}, widening), QuasarSfpuRoute::Dest);

    for (const auto dtype : {DataType::MXFP8_E4M3, DataType::MXFP4, DataType::MXINT8}) {
        auto mx = bf16_program();
        mx.input_dtype = dtype;
        mx.output_dtype = dtype;
        EXPECT_EQ(get_quasar_sfpu_route({kExpFast}, mx), QuasarSfpuRoute::Dest) << dtype;
        auto mx_output = bf16_program();
        mx_output.output_dtype = dtype;
        EXPECT_EQ(get_quasar_sfpu_route({kExpFast}, mx_output), QuasarSfpuRoute::Dest) << dtype;
    }

    auto int32 = fp32_program();
    int32.input_dtype = DataType::INT32;
    int32.output_dtype = DataType::INT32;
    int32.preserve_fp32_precision = false;
    EXPECT_EQ(get_quasar_sfpu_route({kSquare}, int32), QuasarSfpuRoute::Dest);
}

TEST(UnaryQuasarSfpuRoute, DestOfAnotherWidthThanTheInputIsDest) {
    auto wide_dest = bf16_program();
    wide_dest.fp32_dest_acc_en = true;
    EXPECT_EQ(get_quasar_sfpu_route({kExpFast}, wide_dest), QuasarSfpuRoute::Dest);

    auto narrow_dest = fp32_program();
    narrow_dest.fp32_dest_acc_en = false;
    EXPECT_EQ(get_quasar_sfpu_route({kExpFast}, narrow_dest), QuasarSfpuRoute::Dest);

    auto through_src = fp32_program();
    through_src.preserve_fp32_precision = false;
    EXPECT_EQ(get_quasar_sfpu_route({kExpFast}, through_src), QuasarSfpuRoute::Dest);
}

TEST(UnaryQuasarSfpuRoute, EachOtherUserOfTheTileIsDest) {
    for (const auto flag :
         {&QuasarSfpuRouteInputs::has_sharding,
          &QuasarSfpuRouteInputs::pack_relu,
          &QuasarSfpuRouteInputs::needs_tmp0,
          &QuasarSfpuRouteInputs::dram_flow}) {
        for (auto program : {bf16_program(), fp32_program()}) {
            program.*flag = true;
            EXPECT_EQ(get_quasar_sfpu_route({kSquare}, program), QuasarSfpuRoute::Dest);
        }
    }
}

}  // namespace
}  // namespace ttnn::operations::unary::test
