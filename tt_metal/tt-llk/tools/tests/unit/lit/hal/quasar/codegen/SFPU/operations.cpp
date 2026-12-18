// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// Base Quasar codegen parity + zero .rodata:
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// RUN: %{quasar_objdump} -h %t.o | FileCheck %s --check-prefix=NO_RODATA
//
// Trinity variant codegen parity + zero .rodata:
// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -iquote %{tt_llk_root}/tt_llk_quasar/arch/trinity -I %{tt_llk_root}/tt_llk_quasar -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.trinity.o
// RUN: %{quasar_objdump} -drz %t.trinity.o > %t.trinity.dump
// RUN: %{quasar_compare_codegen} %t.trinity.dump
// RUN: %{quasar_objdump} -h %t.trinity.o | FileCheck %s --check-prefix=NO_RODATA
//
// NO_RODATA-NOT: .rodata
// clang-format on

// Compare each hal::sfpu function with its adjacent reference_ function.
// Disable identical-code folding so both bodies are emitted independently.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/rwc.h"
#include "hal/sequence.h"
#include "hal/sfpu.h"

namespace sfpu = hal::sfpu;
namespace mop  = hal::mop;
namespace rwc  = hal::rwc;

using sfpu::Constant;
using sfpu::LReg;

// -----------------------------------------------------------------------------
// Register-file access (SFPLOAD, SFPSTORE, SFPLOADI, SFPNOP)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void memory_direct()
{
    sfpu::load<sfpu::Load {.dest = LReg::L0, .address_modifier = rwc::addr_mod<0>}>();
    sfpu::load<sfpu::Load {
        .dest             = LReg::L3,
        .format           = sfpu::MemoryFormat::Fp16b,
        .row_offset       = 1020u,
        .columns          = sfpu::Columns::Odd,
        .address_modifier = rwc::addr_mod<7>,
        .done             = true,
    }>();
    sfpu::load<sfpu::Load {
        .dest = LReg::L7, .format = sfpu::MemoryFormat::Fp32, .file = sfpu::RegisterFile::SrcS, .row_offset = 8u, .address_modifier = rwc::addr_mod<2>}>();
    sfpu::load<sfpu::Load {.dest = LReg::L1, .format = sfpu::MemoryFormat::Smag32, .row_offset = 508u, .address_modifier = rwc::addr_mod<1>}>();
    sfpu::load<sfpu::Load {
        .dest = LReg::L2, .format = sfpu::MemoryFormat::Lo16Only, .file = sfpu::RegisterFile::SrcS, .row_offset = 20u, .address_modifier = rwc::addr_mod<3>}>();

    sfpu::store<sfpu::Store {.source = LReg::L0, .address_modifier = rwc::addr_mod<0>}>();
    sfpu::store<sfpu::Store {
        .source           = Constant::Programmable2,
        .format           = sfpu::MemoryFormat::Uint8,
        .file             = sfpu::RegisterFile::SrcS,
        .row_offset       = 16u,
        .columns          = sfpu::Columns::Odd,
        .address_modifier = rwc::addr_mod<5>,
        .done             = true,
    }>();
    sfpu::store<sfpu::Store {.source = LReg::L6, .format = sfpu::MemoryFormat::Stack, .address_modifier = rwc::addr_mod<4>}>();

    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L0, .format = sfpu::ImmediateFormat::Fp16b, .value = 0x3f80u}>();
    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L1, .format = sfpu::ImmediateFormat::Fp16a, .value = 0x3c00u}>();
    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L2, .format = sfpu::ImmediateFormat::Uint16, .value = 0xffffu}>();
    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L3, .format = sfpu::ImmediateFormat::Int16, .value = 0x8000u}>();
    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L4, .format = sfpu::ImmediateFormat::Hi16Only, .value = 0x1234u}>();
    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L7, .format = sfpu::ImmediateFormat::Lo16Only, .value = 0x5678u}>();
    sfpu::load_constant32<LReg::L5, 0xdeadbeefu>();

    sfpu::nop<sfpu::Nop {.srcs_write_done = true}>();
    sfpu::nop<sfpu::Nop {.srcs_read_done = true}>();
    sfpu::nop<sfpu::Nop {.srcs_write_done = true, .srcs_read_done = true, .dest_done = true}>();
}

extern "C" __attribute__((noinline, used)) void reference_memory_direct()
{
    TTI_SFPLOAD(0u, 0u, 0u, 0u, 0u);
    TTI_SFPLOAD(3u, 2u, 7u, 1u, 1020u | 2u);
    TTI_SFPLOAD(7u, 3u, 2u, 0u, 0x400u | 8u);
    TTI_SFPLOAD(1u, 4u, 1u, 0u, 508u);
    TTI_SFPLOAD(2u, 14u, 3u, 0u, 0x400u | 20u);

    TTI_SFPSTORE(0u, 0u, 0u, 0u, 0u);
    TTI_SFPSTORE(11u, 11u, 5u, 1u, 0x400u | 16u | 2u);
    TTI_SFPSTORE(6u, 10u, 4u, 0u, 0u);

    TTI_SFPLOADI(0u, 0u, 0x3f80u);
    TTI_SFPLOADI(1u, 1u, 0x3c00u);
    TTI_SFPLOADI(2u, 2u, 0xffffu);
    TTI_SFPLOADI(3u, 4u, 0x8000u);
    TTI_SFPLOADI(4u, 8u, 0x1234u);
    TTI_SFPLOADI(7u, 10u, 0x5678u);
    TTI_SFPLOADI(5u, 10u, 0xbeefu);
    TTI_SFPLOADI(5u, 8u, 0xdeadu);

    TTI_SFPNOP(1u, 0u, 0u);
    TTI_SFPNOP(0u, 1u, 0u);
    TTI_SFPNOP(1u, 1u, 1u);
}

// -----------------------------------------------------------------------------
// Runtime immediates
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void memory_runtime(const std::uint32_t value)
{
    sfpu::load_immediate<sfpu::LoadImmediate {.dest = LReg::L4, .format = sfpu::ImmediateFormat::Fp16b}>(value);
}

extern "C" __attribute__((noinline, used)) void reference_memory_runtime(const std::uint32_t value)
{
    TT_SFPLOADI(4u, 0u, value);
}

// -----------------------------------------------------------------------------
// Lane predication (SFPENCC, SFPSETCC, SFPCOMPC, SFPPUSHC, SFPPOPC)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void condition_direct()
{
    sfpu::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Enable}>();
    sfpu::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Disable}>();
    sfpu::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Enable, .result = sfpu::CcResult::Clear}>();
    sfpu::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Keep}>();
    sfpu::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Toggle, .result = sfpu::CcResult::Clear}>();

    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Negative, .source = LReg::L1}>();
    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Immediate, .value = true}>();
    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Immediate}>();
    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::NonZero, .source = LReg::L2}>();
    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::NonNegative, .source = LReg::L3}>();
    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Zero, .source = LReg::L7, .format = sfpu::NumberFormat::Fp32}>();
    sfpu::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Invert}>();

    sfpu::complement_cc();
    sfpu::push_cc();
    sfpu::push_cc<sfpu::PushCc {.mode = sfpu::CcPushMode::ReplaceTop}>();
    sfpu::push_cc<sfpu::PushCc {.mode = sfpu::CcPushMode::ForceFalse}>();
    sfpu::pop_cc();
    sfpu::pop_cc<sfpu::PopCc {.mode = sfpu::CcPopMode::Peek}>();
    sfpu::pop_cc<sfpu::PopCc {.mode = sfpu::CcPopMode::ForceFalse}>();
}

extern "C" __attribute__((noinline, used)) void reference_condition_direct()
{
    TTI_SFPENCC(3u, 10u);
    TTI_SFPENCC(2u, 10u);
    TTI_SFPENCC(1u, 10u);
    TTI_SFPENCC(2u, 8u);
    TTI_SFPENCC(0u, 9u);

    TTI_SFPSETCC(0u, 1u, 0u);
    TTI_SFPSETCC(1u, 0u, 1u);
    TTI_SFPSETCC(0u, 0u, 1u);
    TTI_SFPSETCC(0u, 2u, 2u);
    TTI_SFPSETCC(0u, 3u, 4u);
    TTI_SFPSETCC(0x800u, 7u, 6u);
    TTI_SFPSETCC(0u, 0u, 8u);

    TTI_SFPCOMPC;
    TTI_SFPPUSHC(0u);
    TTI_SFPPUSHC(1u);
    TTI_SFPPUSHC(15u);
    TTI_SFPPOPC(0u);
    TTI_SFPPOPC(1u);
    TTI_SFPPOPC(15u);
}

// -----------------------------------------------------------------------------
// Integer and compare arithmetic (SFPABS, SFPIADD, SFPSHFT, SFPLE, SFPGT, SFPSWAP, SFPNONLINEAR)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void arithmetic_direct()
{
    sfpu::abs<sfpu::Abs {.dest = LReg::L1, .source = LReg::L2, .format = sfpu::NumberFormat::Int32}>();
    sfpu::abs<sfpu::Abs {.dest = LReg::L7, .source = Constant::LaneId, .format = sfpu::NumberFormat::Fp32}>();

    sfpu::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::Add, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::int_add<sfpu::IntAdd {
        .operation = sfpu::IntAddOperation::AddImmediate, .dest = LReg::L3, .source = LReg::L4, .immediate = -2048, .cc = sfpu::IntAddCc::SetIfNegative}>();
    sfpu::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::AddImmediate, .dest = LReg::L3, .source = LReg::L4, .immediate = 2047}>();
    sfpu::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::Subtract, .dest = LReg::L5, .source = LReg::L6, .cc = sfpu::IntAddCc::SetIfNonNegative}>();

    sfpu::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByRegister, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByImmediate, .dest = LReg::L3, .immediate = -5, .fill = sfpu::ShiftFill::Arithmetic}>();
    sfpu::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::SourceByImmediate, .dest = LReg::L4, .source = LReg::L5, .immediate = 9}>();

    sfpu::compare<sfpu::Compare {
        .comparison = sfpu::Comparison::LessEqual, .lhs = LReg::L1, .rhs = LReg::L2, .format = sfpu::NumberFormat::Fp32, .set_cc = true}>();
    sfpu::compare<sfpu::Compare {
        .comparison = sfpu::Comparison::Greater,
        .lhs        = LReg::L3,
        .rhs        = Constant::Zero,
        .format     = sfpu::NumberFormat::Int32,
        .stack      = sfpu::CompareStack::Or}>();
    sfpu::compare<sfpu::Compare {
        .comparison = sfpu::Comparison::Greater,
        .lhs        = LReg::L4,
        .rhs        = LReg::L5,
        .format     = sfpu::NumberFormat::Fp32,
        .set_cc     = true,
        .stack      = sfpu::CompareStack::And,
        .write_mask = true,
    }>();

    sfpu::swap<sfpu::Swap {.mode = sfpu::SwapMode::Unconditional, .dest = LReg::L0, .source = LReg::L1}>();
    sfpu::swap<sfpu::Swap {.mode = sfpu::SwapMode::MinAllRows, .dest = LReg::L2, .source = LReg::L3, .format = sfpu::NumberFormat::Fp32}>();
    sfpu::swap<sfpu::Swap {.mode = sfpu::SwapMode::MinRow3, .dest = LReg::L4, .source = LReg::L5, .format = sfpu::NumberFormat::Int32}>();

    sfpu::nonlinear<sfpu::Nonlinear {.function = sfpu::NonlinearFunction::Reciprocal, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::nonlinear<sfpu::Nonlinear {.function = sfpu::NonlinearFunction::Relu, .dest = LReg::L3, .source = LReg::L3}>();
    sfpu::nonlinear<sfpu::Nonlinear {.function = sfpu::NonlinearFunction::Tanh, .dest = LReg::L7, .source = LReg::L6}>();
}

extern "C" __attribute__((noinline, used)) void reference_arithmetic_direct()
{
    TTI_SFPABS(2u, 1u, 0u);
    TTI_SFPABS(15u, 7u, 1u);

    TTI_SFPIADD(0u, 2u, 1u, 4u);
    TTI_SFPIADD(0x800u, 4u, 3u, 1u);
    TTI_SFPIADD(0x7ffu, 4u, 3u, 5u);
    TTI_SFPIADD(0u, 6u, 5u, 10u);

    TTI_SFPSHFT(0u, 2u, 1u, 0u);
    TTI_SFPSHFT(0xffbu, 0u, 3u, 3u);
    TTI_SFPSHFT(9u, 5u, 4u, 5u);

    TTI_SFPLE(1u, 2u, 1u, 1u);
    TTI_SFPGT(0u, 9u, 3u, 6u);
    TTI_SFPGT(1u, 5u, 4u, 11u);

    TTI_SFPSWAP(0u, 1u, 0u, 0u);
    TTI_SFPSWAP(1u, 3u, 2u, 1u);
    TTI_SFPSWAP(0u, 5u, 4u, 8u);

    TTI_SFPNONLINEAR(2u, 1u, 0u);
    TTI_SFPNONLINEAR(3u, 3u, 2u);
    TTI_SFPNONLINEAR(6u, 7u, 5u);
}

// -----------------------------------------------------------------------------
// Bit and FP32 field manipulation
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void bits_direct()
{
    sfpu::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::And, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Or, .dest = LReg::L3, .source = Constant::One}>();
    sfpu::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Xor, .dest = LReg::L5, .source = LReg::L6}>();
    sfpu::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Not, .dest = LReg::L7, .source = LReg::L0}>();

    sfpu::count_leading_zeros<sfpu::CountLeadingZeros {.dest = LReg::L1, .source = LReg::L2}>();
    sfpu::count_leading_zeros<sfpu::CountLeadingZeros {.dest = LReg::L3, .source = LReg::L4, .mask_sign = true, .cc = sfpu::ZeroTestCc::SetIfZero}>();
    sfpu::count_leading_zeros<sfpu::CountLeadingZeros {.dest = LReg::L5, .source = LReg::L6, .cc = sfpu::ZeroTestCc::SetIfNonZero}>();

    sfpu::extract_exponent<sfpu::ExtractExponent {.dest = LReg::L1, .source = LReg::L2}>();
    sfpu::extract_exponent<sfpu::ExtractExponent {
        .dest = LReg::L3, .source = LReg::L4, .form = sfpu::ExponentForm::Biased, .cc = sfpu::ExponentCc::SetIfNonNegative}>();
    sfpu::extract_exponent<sfpu::ExtractExponent {.dest = LReg::L5, .source = LReg::L6, .cc = sfpu::ExponentCc::SetIfNegative}>();

    sfpu::extract_mantissa<sfpu::ExtractMantissa {.dest = LReg::L1, .source = LReg::L2}>();
    sfpu::extract_mantissa<sfpu::ExtractMantissa {.dest = LReg::L3, .source = LReg::L4, .hidden_bit = false}>();

    sfpu::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::DestLow8, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::Immediate, .dest = LReg::L3, .source = LReg::L4, .immediate = 127u}>();
    sfpu::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::DestExponent, .dest = LReg::L5, .source = LReg::L6}>();

    sfpu::set_mantissa<sfpu::SetMantissa {.from = sfpu::MantissaSource::DestMantissa, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::set_mantissa<sfpu::SetMantissa {.from = sfpu::MantissaSource::Immediate, .dest = LReg::L3, .source = LReg::L4, .immediate = 0xfffu}>();

    sfpu::set_sign<sfpu::SetSign {.from = sfpu::SignSource::DestSign, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::set_sign<sfpu::SetSign {.from = sfpu::SignSource::Immediate, .dest = LReg::L3, .source = LReg::L4, .negative = true}>();
    sfpu::set_sign<sfpu::SetSign {.from = sfpu::SignSource::Immediate, .dest = LReg::L5, .source = LReg::L5}>();

    sfpu::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Set, .dest = LReg::L1, .source = LReg::L2, .immediate = 255}>();
    sfpu::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = LReg::L3, .source = LReg::L4, .immediate = -256}>();
    sfpu::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = LReg::L5, .source = LReg::L6, .immediate = 255}>();
}

extern "C" __attribute__((noinline, used)) void reference_bits_direct()
{
    TTI_SFPAND(2u, 1u);
    TTI_SFPOR(10u, 3u);
    TTI_SFPXOR(6u, 5u);
    TTI_SFPNOT(0u, 7u);

    TTI_SFPLZ(2u, 1u, 0u);
    TTI_SFPLZ(4u, 3u, 14u);
    TTI_SFPLZ(6u, 5u, 2u);

    TTI_SFPEXEXP(2u, 1u, 0u);
    TTI_SFPEXEXP(4u, 3u, 11u);
    TTI_SFPEXEXP(6u, 5u, 2u);

    TTI_SFPEXMAN(2u, 1u, 0u);
    TTI_SFPEXMAN(4u, 3u, 1u);

    TTI_SFPSETEXP(0u, 2u, 1u, 0u);
    TTI_SFPSETEXP(127u, 4u, 3u, 1u);
    TTI_SFPSETEXP(0u, 6u, 5u, 2u);

    TTI_SFPSETMAN(0u, 2u, 1u, 0u);
    TTI_SFPSETMAN(0xfffu, 4u, 3u, 1u);

    TTI_SFPSETSGN(0u, 2u, 1u, 0u);
    TTI_SFPSETSGN(1u, 4u, 3u, 1u);
    TTI_SFPSETSGN(0u, 5u, 5u, 1u);

    TTI_SFPDIVP2(255u, 2u, 1u, 0u);
    TTI_SFPDIVP2(0xf00u, 4u, 3u, 1u);
    TTI_SFPDIVP2(255u, 6u, 5u, 1u);
}

// -----------------------------------------------------------------------------
// MAD unit (SFPMAD, SFPADD, SFPMUL, SFPADDI, SFPMULI, SFPMUL24, SFPLUT, SFPLUTFP32)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void mad_direct()
{
    sfpu::mul_add<sfpu::MulAdd {.dest = LReg::L0, .a = LReg::L1, .b = LReg::L2, .c = LReg::L3}>();
    sfpu::mul_add<sfpu::MulAdd {
        .dest = LReg::L4, .a = LReg::L5, .b = Constant::Programmable5, .c = Constant::One, .negate_product = true, .negate_addend = true}>();
    sfpu::mul_add<sfpu::MulAdd {.b = LReg::L2, .c = LReg::L3, .indirect_a = true, .indirect_dest = true}>();

    sfpu::add<sfpu::Add {.dest = LReg::L1, .lhs = LReg::L2, .rhs = LReg::L3}>();
    sfpu::add<sfpu::Add {.dest = LReg::L4, .lhs = LReg::L5, .rhs = LReg::L6, .negate_rhs = true}>();
    sfpu::add<sfpu::Add {.lhs = LReg::L5, .rhs = LReg::L6, .negate_lhs = true, .indirect_dest = true}>();

    sfpu::mul<sfpu::Mul {.dest = LReg::L1, .lhs = LReg::L2, .rhs = LReg::L3}>();
    sfpu::mul<sfpu::Mul {.dest = LReg::L4, .lhs = LReg::L5, .rhs = LReg::L6, .negate = true}>();
    sfpu::mul<sfpu::Mul {.dest = LReg::L4, .rhs = LReg::L6, .indirect_lhs = true}>();

    sfpu::add_immediate<sfpu::AddImmediate {.dest = LReg::L1, .value = 0x3f80u}>();
    sfpu::add_immediate<sfpu::AddImmediate {.value = 0xffffu, .indirect_source = true, .indirect_dest = true}>();
    sfpu::mul_immediate<sfpu::MulImmediate {.dest = LReg::L7, .value = 0x4000u}>();
    sfpu::mul_immediate<sfpu::MulImmediate {.dest = LReg::L2, .value = 0xbf80u, .indirect_dest = true}>();

    sfpu::mul24<sfpu::Mul24 {.dest = LReg::L1, .a = LReg::L2, .b = LReg::L3}>();
    sfpu::mul24<sfpu::Mul24 {.dest = LReg::L4, .a = LReg::L5, .b = LReg::L6, .half = sfpu::ProductHalf::High}>();

    sfpu::lut<sfpu::Lut {.dest = LReg::L3}>();
    sfpu::lut<sfpu::Lut {.dest = LReg::L1, .keep_input_sign = true}>();
    sfpu::lut<sfpu::Lut {.indirect_dest = true}>();

    sfpu::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp32, .dest = LReg::L1}>();
    sfpu::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp16SixEntryMode1, .dest = LReg::L2, .keep_input_sign = true}>();
    sfpu::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp16SixEntryMode2, .dest = LReg::L3}>();
    sfpu::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp16ThreeEntry}>();
}

extern "C" __attribute__((noinline, used)) void reference_mad_direct()
{
    TTI_SFPMAD(1u, 2u, 3u, 0u, 0u);
    TTI_SFPMAD(5u, 14u, 10u, 4u, 3u);
    TTI_SFPMAD(0u, 2u, 3u, 0u, 12u);

    TTI_SFPADD(10u, 2u, 3u, 1u, 0u);
    TTI_SFPADD(10u, 5u, 6u, 4u, 2u);
    TTI_SFPADD(10u, 5u, 6u, 0u, 9u);

    TTI_SFPMUL(2u, 3u, 9u, 1u, 0u);
    TTI_SFPMUL(5u, 6u, 9u, 4u, 1u);
    TTI_SFPMUL(0u, 6u, 9u, 4u, 4u);

    TTI_SFPADDI(0x3f80u, 1u, 0u);
    TTI_SFPADDI(0xffffu, 0u, 12u);
    TTI_SFPMULI(0x4000u, 7u, 0u);
    TTI_SFPMULI(0xbf80u, 2u, 8u);

    TTI_SFPMUL24(2u, 3u, 1u, 0u);
    TTI_SFPMUL24(5u, 6u, 4u, 1u);

    TTI_SFPLUT(3u, 0u);
    TTI_SFPLUT(1u, 4u);
    TTI_SFPLUT(0u, 8u);

    TTI_SFPLUTFP32(1u, 0u);
    TTI_SFPLUTFP32(2u, 6u);
    TTI_SFPLUTFP32(3u, 3u);
    TTI_SFPLUTFP32(0u, 10u);
}

// -----------------------------------------------------------------------------
// Conversion (SFPCAST, SFP_STOCH_RND) and moves (SFPMOV, SFPSHFT2, SFPTRANSP)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void convert_and_move_direct()
{
    sfpu::cast<sfpu::Cast {.mode = sfpu::CastMode::Smag32ToFp32Nearest, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::cast<sfpu::Cast {.mode = sfpu::CastMode::Int32ToSmag32, .dest = LReg::L3, .source = LReg::L4}>();
    sfpu::cast<sfpu::Cast {.mode = sfpu::CastMode::Fp32ToSmag32Stochastic, .dest = LReg::L5, .source = LReg::L6}>();

    sfpu::round<sfpu::Round {.target = sfpu::RoundTarget::Fp32ToFp16b, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::round<sfpu::Round {.target = sfpu::RoundTarget::Fp32ToSmag16, .rounding = sfpu::Rounding::Stochastic, .dest = LReg::L3, .source = LReg::L4}>();
    sfpu::round<sfpu::Round {
        .target = sfpu::RoundTarget::Smag32ToUint8, .rounding = sfpu::Rounding::TowardZero, .dest = LReg::L5, .source = LReg::L6, .descale = 31u}>();
    sfpu::round<sfpu::Round {.target = sfpu::RoundTarget::Smag32ToSmag8, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L5, .source = LReg::L6}>();
    sfpu::round<sfpu::Round {
        .target         = sfpu::RoundTarget::Smag32ToSmag8,
        .rounding       = sfpu::Rounding::Stochastic,
        .dest           = LReg::L7,
        .source         = LReg::L0,
        .descale_source = LReg::L1}>();

    sfpu::move<sfpu::Move {.dest = LReg::L1, .source = LReg::L2}>();
    sfpu::move<sfpu::Move {.dest = LReg::L3, .source = Constant::Fixed0, .mode = sfpu::MoveMode::Negate}>();
    sfpu::move<sfpu::Move {.dest = LReg::L5, .source = LReg::L6, .mode = sfpu::MoveMode::CopyAllLanes}>();
    sfpu::read_status<sfpu::ReadStatus {.dest = LReg::L0, .source = sfpu::StatusRegister::Prng}>();
    sfpu::read_status<sfpu::ReadStatus {.dest = LReg::L7, .source = sfpu::StatusRegister::Control}>();

    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::LocalParallelShift}>();
    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::LocalSerialShift}>();
    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::GlobalRotateWithLocalShift, .source = LReg::L2}>();
    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::GlobalRotate, .dest = LReg::L1, .source = LReg::L2}>();
    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::GlobalShift, .dest = LReg::L3, .source = LReg::L4}>();
    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::BitShiftByRegister, .dest = LReg::L5, .source = LReg::L6}>();
    sfpu::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::BitShiftByImmediate, .dest = LReg::L7, .immediate = -16}>();

    sfpu::transpose();
}

extern "C" __attribute__((noinline, used)) void reference_convert_and_move_direct()
{
    TTI_SFPCAST(2u, 1u, 0u);
    TTI_SFPCAST(4u, 3u, 3u);
    TTI_SFPCAST(6u, 5u, 5u);

    TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 1u, 1u);
    TTI_SFP_STOCH_RND(1u, 0u, 9u, 4u, 3u, 7u);
    TTI_SFP_STOCH_RND(2u, 31u, 0u, 6u, 5u, 12u);
    TTI_SFP_STOCH_RND(0u, 0u, 0u, 6u, 5u, 13u);
    TTI_SFP_STOCH_RND(1u, 0u, 1u, 0u, 7u, 5u);

    TTI_SFPMOV(2u, 1u, 0u);
    TTI_SFPMOV(8u, 3u, 1u);
    TTI_SFPMOV(6u, 5u, 2u);
    TTI_SFPMOV(9u, 0u, 8u);
    TTI_SFPMOV(15u, 7u, 8u);

    TTI_SFPSHFT2(0u, 0u, 0u, 0u);
    TTI_SFPSHFT2(0u, 0u, 0u, 1u);
    TTI_SFPSHFT2(0u, 2u, 0u, 2u);
    TTI_SFPSHFT2(0u, 2u, 1u, 3u);
    TTI_SFPSHFT2(0u, 4u, 3u, 4u);
    TTI_SFPSHFT2(0u, 6u, 5u, 5u);
    TTI_SFPSHFT2(0xff0u, 0u, 7u, 6u);

    TTI_SFPTRANSP;
}

// -----------------------------------------------------------------------------
// Configuration (SFPCONFIG)
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void config_direct()
{
    sfpu::config<sfpu::Config {.target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::Immediate}>();
    sfpu::config<sfpu::Config {.target = sfpu::ConfigRegister::ProgrammableConstant2, .source = sfpu::ConfigSource::Default}>();
    sfpu::config<sfpu::Config {.target = sfpu::ConfigRegister::ProgrammableConstant0, .source = sfpu::ConfigSource::LReg0}>();
    sfpu::config<sfpu::Config {
        .target    = sfpu::ConfigRegister::Control,
        .source    = sfpu::ConfigSource::Immediate,
        .operation = sfpu::ConfigOperation::Or,
        .value     = sfpu::control_value<sfpu::ControlRegister {.index_tracking = true, .index_loading = true, .swap_invert = true, .row_disable = 0x9u}>,
    }>();
    sfpu::config<sfpu::Config {
        .target    = sfpu::ConfigRegister::Control,
        .source    = sfpu::ConfigSource::Immediate,
        .operation = sfpu::ConfigOperation::And,
        .value     = 0xffffu & ~sfpu::control_value<sfpu::ControlRegister {.store_disable = true, .load_disable = true}>,
    }>();
    sfpu::config<sfpu::Config {
        .target = sfpu::ConfigRegister::MacroControl,
        .source = sfpu::ConfigSource::Immediate,
        .value  = sfpu::macro_control_value<sfpu::MacroControlRegister {
             .default_store_format = sfpu::MemoryFormat::Fp16b, .store_inherits_format = 0x5u, .simple_dependent = true, .store_dependent = true}>,
    }>();
    sfpu::config<sfpu::Config {
        .target = sfpu::ConfigRegister::Control, .source = sfpu::ConfigSource::LReg0, .operation = sfpu::ConfigOperation::Xor, .column_mask = 0x5555u}>();
    sfpu::config<sfpu::Config {.target = sfpu::ConfigRegister::ProgrammableConstant5, .source = sfpu::ConfigSource::Default, .column_mask = 0x0001u}>();
    hal::run(sfpu::operation::program_register<sfpu::ConfigRegister::ProgrammableConstant3, 0x3f000000u>());
}

extern "C" __attribute__((noinline, used)) void reference_config_direct()
{
    TTI_SFPCONFIG(0u, 15u, 1u);
    TTI_SFPCONFIG(0u, 11u, 1u);
    TTI_SFPCONFIG(0u, 9u, 0u);
    TTI_SFPCONFIG(0x910cu, 15u, 3u);
    TTI_SFPCONFIG(0xffcfu, 15u, 5u);
    TTI_SFPCONFIG(0x952u, 8u, 1u);
    TTI_SFPCONFIG(0x5555u, 15u, 14u);
    TTI_SFPCONFIG(0x0001u, 14u, 9u);
    TTI_SFPLOADI(0u, 10u, 0x0000u);
    TTI_SFPLOADI(0u, 8u, 0x3f00u);
    TTI_SFPCONFIG(0u, 12u, 0u);
}

// -----------------------------------------------------------------------------
// LOADMACRO programming and issue (ISA usage example: A + B rounded to FP16_B over SrcS)
// -----------------------------------------------------------------------------
namespace
{
constexpr auto macro_add   = sfpu::operation::add<sfpu::Add {.dest = LReg::L0, .lhs = LReg::L4, .rhs = LReg::L0}>();
constexpr auto macro_round = sfpu::operation::round<sfpu::Round {
    .target = sfpu::RoundTarget::Fp32ToFp16b, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L0, .source = LReg::L0}>();
constexpr auto macro_store =
    sfpu::operation::store<sfpu::Store {.source = LReg::L0, .file = sfpu::RegisterFile::Dest, .row_offset = 16u, .address_modifier = rwc::addr_mod<0>}>();

constexpr sfpu::MacroSequence add_round_store {
    .mad   = {.instruction = sfpu::MacroInstruction::Register4, .delay = 0u},
    .round = {.instruction = sfpu::MacroInstruction::Register5, .delay = 2u},
    .store = {.instruction = sfpu::MacroInstruction::Register6, .delay = 3u, .add_address = true},
};
} // namespace

extern "C" __attribute__((noinline, used)) void loadmacro_program_and_issue()
{
    sfpu::config<sfpu::Config {
        .target = sfpu::ConfigRegister::MacroControl,
        .source = sfpu::ConfigSource::Immediate,
        .value  = sfpu::macro_control_value<sfpu::MacroControlRegister {.default_store_format = sfpu::MemoryFormat::Fp16b}>,
    }>();
    sfpu::capture<sfpu::MacroInstruction::Register4, macro_add>();
    sfpu::capture<sfpu::MacroInstruction::Register5, macro_round>();
    sfpu::program_instruction<sfpu::MacroInstruction::Register6, macro_store>();
    sfpu::program_sequence<0u, sfpu::checked_macro_sequence_value<add_round_store, macro_add, macro_round, macro_store, hal::nop::operation::vector()>>();
    hal::run(sfpu::operation::program_sequence<
             3u,
             sfpu::macro_sequence_value<sfpu::MacroSequence {
                 .simple = {.instruction = sfpu::MacroInstruction::Register7, .delay = 7u, .to_staging = true, .load_as_source_b = true},
                 .store  = {.instruction = sfpu::MacroInstruction::DefaultStore, .delay = 1u, .from_staging = true},
             }>>());

    sfpu::load<sfpu::Load {
        .dest = LReg::L4, .format = sfpu::MemoryFormat::Fp16b, .file = sfpu::RegisterFile::SrcS, .row_offset = 0u, .address_modifier = rwc::addr_mod<0>}>();
    sfpu::load_macro<sfpu::LoadMacro {
        .sequence         = 0u,
        .dest             = LReg::L0,
        .format           = sfpu::MemoryFormat::Fp16b,
        .file             = sfpu::RegisterFile::SrcS,
        .row_offset       = 8u,
        .address_modifier = rwc::addr_mod<0>,
    }>();
    sfpu::load_macro<sfpu::LoadMacro {
        .sequence         = 3u,
        .dest             = LReg::L7,
        .format           = sfpu::MemoryFormat::Fp32,
        .row_offset       = 508u,
        .columns          = sfpu::Columns::Odd,
        .address_modifier = rwc::addr_mod<6>,
        .done             = true,
    }>();
}

extern "C" __attribute__((noinline, used)) void reference_loadmacro_program_and_issue()
{
    TTI_SFPCONFIG(0x2u, 8u, 1u);
    TTI_SFPADD(10u, 4u, 0u, 12u, 0u);
    TTI_SFP_STOCH_RND(0u, 0u, 9u, 0u, 13u, 1u);
    TTI_SFPLOADI(0u, 10u, 0x0010u);
    TTI_SFPLOADI(0u, 8u, 0x7200u);
    TTI_SFPCONFIG(0u, 2u, 0u);
    // Sequence 0: MAD = register 4 @ 0, Round = register 5 @ 2, Store = register 6 @ 3 with address offset.
    TTI_SFPLOADI(0u, 10u, 0x0400u);
    TTI_SFPLOADI(0u, 8u, 0x9e15u);
    TTI_SFPCONFIG(0u, 4u, 0u);
    // Sequence 3: Simple = register 7 @ 7 to staging as SrcB, Store = default @ 1 from staging.
    TTI_SFPLOADI(0u, 10u, 0x00ffu);
    TTI_SFPLOADI(0u, 8u, 0x4b00u);
    TTI_SFPCONFIG(0u, 7u, 0u);

    TTI_SFPLOAD(4u, 2u, 0u, 0u, 0x400u);
    TTI_SFPLOADMACRO(0u, 0u, 2u, 0u, 0u, (0x400u | 8u) >> 1u, 0u);
    TTI_SFPLOADMACRO(3u, 3u, 3u, 6u, 1u, (508u | 2u) >> 1u, 1u);
}

// -----------------------------------------------------------------------------
// Runtime hal::Operation selection via pre-encoded operation::* words
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void runtime_operation_select(const bool negate, const bool even)
{
    constexpr auto copy = sfpu::operation::move<sfpu::Move {.dest = LReg::L1, .source = LReg::L2}>();
    constexpr auto neg  = sfpu::operation::move<sfpu::Move {.dest = LReg::L1, .source = LReg::L2, .mode = sfpu::MoveMode::Negate}>();
    hal::run(negate ? neg : copy);

    constexpr auto store_even = sfpu::operation::store<sfpu::Store {.source = LReg::L1, .address_modifier = rwc::addr_mod<2>}>();
    constexpr auto store_odd  = sfpu::operation::store<sfpu::Store {.source = LReg::L1, .columns = sfpu::Columns::Odd, .address_modifier = rwc::addr_mod<2>}>();
    hal::run(even ? store_even : store_odd);
}

extern "C" __attribute__((noinline, used)) void reference_runtime_operation_select(const bool negate, const bool even)
{
    constexpr std::uint32_t copy = TT_OP_SFPMOV(2u, 1u, 0u);
    constexpr std::uint32_t neg  = TT_OP_SFPMOV(2u, 1u, 1u);
    TT_INSN(negate ? neg : copy);

    constexpr std::uint32_t store_even = TT_OP_SFPSTORE(1u, 0u, 2u, 0u, 0u);
    constexpr std::uint32_t store_odd  = TT_OP_SFPSTORE(1u, 0u, 2u, 0u, 2u);
    TT_INSN(even ? store_even : store_odd);
}

// -----------------------------------------------------------------------------
// Sequence composition (SFPU + NOP + RWC) and replay recording
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void sequence_and_replay_composition()
{
    // dest = x < 0 ? x * 0.5 : sqrt(x), with the Quasar A0 spacing instruction.
    constexpr auto body = hal::sequence<
        sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .address_modifier = rwc::addr_mod<7>}>(),
        sfpu::operation::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Enable}>(),
        sfpu::operation::set_cc<sfpu::SetCc {.condition = sfpu::CcCondition::Negative, .source = LReg::L0}>(),
        sfpu::operation::mul_immediate<sfpu::MulImmediate {.dest = LReg::L0, .value = 0x3f00u}>(),
        sfpu::operation::complement_cc(),
        hal::nop::operation::vector(),
        sfpu::operation::nonlinear<sfpu::Nonlinear {.function = sfpu::NonlinearFunction::Sqrt, .dest = LReg::L0, .source = LReg::L0}>(),
        sfpu::operation::enable_cc<sfpu::EnableCc {.enable = sfpu::CcEnable::Disable}>(),
        sfpu::operation::store<sfpu::Store {.source = LReg::L0, .address_modifier = rwc::addr_mod<0>}>(),
        sfpu::operation::nop<sfpu::Nop {.dest_done = true}>()>;
    hal::run(body);

    constexpr auto every_descriptor = hal::sequence<
        sfpu::operation::load_immediate<sfpu::LoadImmediate {.dest = LReg::L1, .format = sfpu::ImmediateFormat::Uint16, .value = 3u}>(),
        sfpu::operation::push_cc(),
        sfpu::operation::pop_cc(),
        sfpu::operation::abs<sfpu::Abs {.dest = LReg::L1, .source = LReg::L1, .format = sfpu::NumberFormat::Int32}>(),
        sfpu::operation::int_add<sfpu::IntAdd {.operation = sfpu::IntAddOperation::Add, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::shift<sfpu::Shift {.operation = sfpu::ShiftOperation::ByImmediate, .dest = LReg::L1, .immediate = 1}>(),
        sfpu::operation::compare<sfpu::Compare {
            .comparison = sfpu::Comparison::Greater, .lhs = LReg::L1, .rhs = LReg::L2, .format = sfpu::NumberFormat::Int32, .set_cc = true}>(),
        sfpu::operation::swap<sfpu::Swap {.mode = sfpu::SwapMode::Unconditional, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::bitwise<sfpu::Bitwise {.operation = sfpu::BitwiseOperation::Xor, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::count_leading_zeros<sfpu::CountLeadingZeros {.dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::extract_exponent<sfpu::ExtractExponent {.dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::extract_mantissa<sfpu::ExtractMantissa {.dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::set_exponent<sfpu::SetExponent {.from = sfpu::ExponentSource::DestLow8, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::set_mantissa<sfpu::SetMantissa {.from = sfpu::MantissaSource::DestMantissa, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::set_sign<sfpu::SetSign {.from = sfpu::SignSource::DestSign, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::scale_exponent<sfpu::ScaleExponent {.mode = sfpu::ExponentScale::Add, .dest = LReg::L1, .source = LReg::L2, .immediate = 1}>(),
        sfpu::operation::mul_add<sfpu::MulAdd {.dest = LReg::L1, .a = LReg::L2, .b = LReg::L3, .c = LReg::L4}>(),
        sfpu::operation::add<sfpu::Add {.dest = LReg::L1, .lhs = LReg::L2, .rhs = LReg::L3}>(),
        sfpu::operation::mul<sfpu::Mul {.dest = LReg::L1, .lhs = LReg::L2, .rhs = LReg::L3}>(),
        sfpu::operation::add_immediate<sfpu::AddImmediate {.dest = LReg::L1, .value = 1u}>(),
        sfpu::operation::mul24<sfpu::Mul24 {.dest = LReg::L1, .a = LReg::L2, .b = LReg::L3}>(),
        sfpu::operation::lut<sfpu::Lut {.dest = LReg::L1}>(),
        sfpu::operation::lut_fp32<sfpu::LutFp32 {.table = sfpu::LutTable::Fp32, .dest = LReg::L1}>(),
        sfpu::operation::cast<sfpu::Cast {.mode = sfpu::CastMode::Smag32ToInt32, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::round<sfpu::Round {
            .target = sfpu::RoundTarget::Fp32ToUint16, .rounding = sfpu::Rounding::NearestEven, .dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::move<sfpu::Move {.dest = LReg::L1, .source = LReg::L2}>(),
        sfpu::operation::read_status<sfpu::ReadStatus {.dest = LReg::L1, .source = sfpu::StatusRegister::MacroControl}>(),
        sfpu::operation::shift2<sfpu::Shift2 {.mode = sfpu::Shift2Mode::LocalParallelShift}>(),
        sfpu::operation::transpose(),
        sfpu::operation::config<sfpu::Config {.target = sfpu::ConfigRegister::MacroSequence2, .source = sfpu::ConfigSource::LReg0}>(),
        sfpu::operation::load_macro<sfpu::LoadMacro {.sequence = 1u, .dest = LReg::L5, .address_modifier = rwc::addr_mod<1>}>()>;
    const auto image = hal::replay::record<0u>(every_descriptor);
    image.run();
}

extern "C" __attribute__((noinline, used)) void reference_sequence_and_replay_composition()
{
    TTI_SFPLOAD(0u, 0u, 7u, 0u, 0u);
    TTI_SFPENCC(3u, 10u);
    TTI_SFPSETCC(0u, 0u, 0u);
    TTI_SFPMULI(0x3f00u, 0u, 0u);
    TTI_SFPCOMPC;
    TTI_SFPNOP(0u, 0u, 0u);
    TTI_SFPNONLINEAR(0u, 0u, 3u);
    TTI_SFPENCC(2u, 10u);
    TTI_SFPSTORE(0u, 0u, 0u, 0u, 0u);
    TTI_SFPNOP(0u, 0u, 1u);

    TTI_REPLAY(0u, 31u, 0u, 0u, 0u, 1u);
    TTI_SFPLOADI(1u, 2u, 3u);
    TTI_SFPPUSHC(0u);
    TTI_SFPPOPC(0u);
    TTI_SFPABS(1u, 1u, 0u);
    TTI_SFPIADD(0u, 2u, 1u, 4u);
    TTI_SFPSHFT(1u, 0u, 1u, 1u);
    TTI_SFPGT(0u, 2u, 1u, 1u);
    TTI_SFPSWAP(0u, 2u, 1u, 0u);
    TTI_SFPXOR(2u, 1u);
    TTI_SFPLZ(2u, 1u, 0u);
    TTI_SFPEXEXP(2u, 1u, 0u);
    TTI_SFPEXMAN(2u, 1u, 0u);
    TTI_SFPSETEXP(0u, 2u, 1u, 0u);
    TTI_SFPSETMAN(0u, 2u, 1u, 0u);
    TTI_SFPSETSGN(0u, 2u, 1u, 0u);
    TTI_SFPDIVP2(1u, 2u, 1u, 1u);
    TTI_SFPMAD(2u, 3u, 4u, 1u, 0u);
    TTI_SFPADD(10u, 2u, 3u, 1u, 0u);
    TTI_SFPMUL(2u, 3u, 9u, 1u, 0u);
    TTI_SFPADDI(1u, 1u, 0u);
    TTI_SFPMUL24(2u, 3u, 1u, 0u);
    TTI_SFPLUT(1u, 0u);
    TTI_SFPLUTFP32(1u, 0u);
    TTI_SFPCAST(2u, 1u, 2u);
    TTI_SFP_STOCH_RND(0u, 0u, 9u, 2u, 1u, 6u);
    TTI_SFPMOV(2u, 1u, 0u);
    TTI_SFPMOV(8u, 1u, 8u);
    TTI_SFPSHFT2(0u, 0u, 0u, 0u);
    TTI_SFPTRANSP;
    TTI_SFPCONFIG(0u, 6u, 0u);
    TTI_SFPLOADMACRO(1u, 1u, 0u, 1u, 0u, 0u, 1u);
    TTI_REPLAY(0u, 31u, 0u, 0u, 0u, 0u);
}

// -----------------------------------------------------------------------------
// MOP programming with hal::sfpu::operation::*
// -----------------------------------------------------------------------------
extern "C" __attribute__((noinline, used)) void mop_sfpu_program()
{
    constexpr auto load_op  = sfpu::operation::load<sfpu::Load {.dest = LReg::L0, .address_modifier = rwc::addr_mod<7>}>();
    constexpr auto store_op = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .address_modifier = rwc::addr_mod<3>}>();
    constexpr auto done_op  = sfpu::operation::store<sfpu::Store {.source = LReg::L0, .address_modifier = rwc::addr_mod<3>, .done = true}>();
    constexpr auto config   = mop::outer<1u>(mop::inner<4u>(load_op, store_op)).last_outer(done_op);
    mop::program(config);
}

extern "C" __attribute__((noinline, used)) void reference_mop_sfpu_program()
{
    volatile auto* regs = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    hal::sync::wait::mop_expander_idle();
    regs->MOP_CONFIG              = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;
    regs->BANK0_LOOP0_LEN         = 1u;
    regs->BANK0_LOOP1_LEN         = 4u;
    regs->BANK0_LOOP_START_INSTR0 = TT_OP_NOP;
    regs->BANK0_LOOP_END_INSTR0   = TT_OP_NOP;
    regs->BANK0_LOOP_INSTR0       = TT_OP_SFPLOAD(0u, 0u, 7u, 0u, 0u);
    regs->BANK0_LOOP_INSTR1       = TT_OP_SFPSTORE(0u, 0u, 3u, 0u, 0u);
    regs->BANK0_LOOP0_LAST_INSTR  = TT_OP_SFPSTORE(0u, 0u, 3u, 1u, 0u);
    regs->BANK0_LOOP1_LAST_INSTR  = TT_OP_SFPSTORE(0u, 0u, 3u, 0u, 0u);
}
