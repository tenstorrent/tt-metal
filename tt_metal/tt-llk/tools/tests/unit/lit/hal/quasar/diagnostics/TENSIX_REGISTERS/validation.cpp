// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
// RUN: %split-file %s %t
//
// Positive standalone inclusion + constexpr bit-level encoding parity across all 4 opcodes:
// RUN: %{quasar_tensix_diagnose} %{quasar_math_thread} %t/positive.cpp
//
// SourceRegister / DestRegister static_assert rejections:
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/source-zero-mask.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_SOURCE_MASK
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/setdvalid-solo-metadata.cpp 2>&1 | FileCheck %s --check-prefix=SOLO_METADATA
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/clear-metadata.cpp 2>&1 | FileCheck %s --check-prefix=CLEAR_METADATA
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/clear-srcs-keep.cpp 2>&1 | FileCheck %s --check-prefix=KEEP_NEEDS_AB
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/clear-forged-switch.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_BANK_SWITCH
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/pulse-dest-empty.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_PULSE_CLIENT
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/fused-pulse-empty.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_PULSE_CLIENT
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/fused-srcs-keep.cpp 2>&1 | FileCheck %s --check-prefix=KEEP_NEEDS_AB
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/reset-dest-wide-bits.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DEST_BITS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/reset-all-wide-bits.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DEST_BITS
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/reset-dest-empty.cpp 2>&1 | FileCheck %s --check-prefix=RESET_DEST_EMPTY
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zerosrc-srcs.cpp 2>&1 | FileCheck %s --check-prefix=ZEROSRC_ONLY_AB
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zerosrc-forged-bank.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ZEROSRC_BANK
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zerosrc-forged-neginf.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_NEGINF_FMT
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-addrmod-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ADDRMOD
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-forged-mode.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_DEST_MODE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-forged-action.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ZF_ACTION
//
// ZEROACC row and face indices must be constant and in range for the selected DestMode:
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-row-16b-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-row-32b-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_ROW
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-face-16b-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_FACE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-face-32b-oob.cpp 2>&1 | FileCheck %s --check-prefix=INVALID_FACE
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-nonconstant.cpp 2>&1 | FileCheck %s --check-prefix=NONCONST
// RUN: not %{quasar_tensix_diagnose} %{quasar_math_thread} %t/zeroacc-runtime-args.cpp 2>&1 | FileCheck %s --check-prefix=RUNTIME
// RUN: not %{quasar_tensix_compile} %{quasar_math_thread} -UENABLE_LLK_ASSERT -c %t/zeroacc-half-enum-oob.cpp -o %t/unused.o 2>&1 | FileCheck %s --check-prefix=COMPILE_TIME_REQUIRE

// INVALID_SOURCE_MASK: error: static assertion failed: SourceRegister mask must be non-zero and fit in five bits
// SOLO_METADATA: error: static assertion failed: SETDVALID with SrcBMetadata must also include SrcB to keep metadata and SrcB bank pointers aligned
// CLEAR_METADATA: error: static assertion failed: CLEARDVALID cannot clear SrcBMetadata; use reset_src_dvalid() to realign metadata
// KEEP_NEEDS_AB: error: static assertion failed: BankSwitch::Keep only applies when clearing SrcA and/or SrcB
// INVALID_BANK_SWITCH: error: static assertion failed: CLEARDVALID BankSwitch must be Advance or Keep
// INVALID_PULSE_CLIENT: error: static assertion failed: pulse_dvalid DestClient mask must be non-zero and fit in four bits
// INVALID_DEST_BITS: error: static assertion failed: dest_dvalid_reset mask must fit in four bits (<= 0xf)
// RESET_DEST_EMPTY: error: static assertion failed: reset_dvalid must reset at least one dvalid bit or client bank ID
// ZEROSRC_ONLY_AB: error: static assertion failed: ZEROSRC only supports SrcA, SrcB, or SrcA | SrcB
// INVALID_ZEROSRC_BANK: error: static assertion failed: ZEROSRC SrcBank must be Write, Read, or All
// INVALID_NEGINF_FMT: error: static assertion failed: ZEROSRC NegInfFormat must be a valid format encoding
// INVALID_ADDRMOD: error: static assertion failed: ZEROACC AddrMod must be in [0, 7]
// INVALID_DEST_MODE: error: static assertion failed: ZEROACC DestMode must be Bit16 or Bit32
// INVALID_ZF_ACTION: error: static assertion failed: ZEROACC ZeroFlagAction must be SetZero or ClearZero
// INVALID_ROW: error: static assertion failed: ZEROACC row offset must be < 1024 (Bit16) or < 512 (Bit32)
// INVALID_FACE: error: static assertion failed: ZEROACC face index must be < 64 (Bit16) or < 32 (Bit32)
// NONCONST-DAG: error: 'row' is not a constant expression
// NONCONST-DAG: error: 'face' is not a constant expression
// NONCONST-DAG: error: 'encoded_row' is not a constant expression
// NONCONST-DAG: error: 'encoded_face' is not a constant expression
// RUNTIME: error: no matching function for call to {{.*}}zero_row<
// RUNTIME: error: no matching function for call to {{.*}}zero_face<
// RUNTIME: error: no matching function for call to {{.*}}zero_row<
// RUNTIME: error: no matching function for call to {{.*}}zero_face<
// COMPILE_TIME_REQUIRE: error: call to '{{.*}}fail_compile_time{{.*}}' declared with attribute error: HAL requirement violated by a compile-time constant
// clang-format on

//--- positive.cpp
#include <cstdint>

#include "hal/tensix_registers.h"

namespace tr = hal::tensix_registers;

// SETDVALID (0x57): [31:24] opcode, [4:0] setvalid
static_assert(static_cast<std::uint32_t>(tr::SrcA.operation().set_dvalid()) == 0x57000001u);
static_assert(static_cast<std::uint32_t>(tr::SrcB.operation().set_dvalid()) == 0x57000002u);
static_assert(static_cast<std::uint32_t>(tr::SrcS::Unpacker.operation().set_dvalid()) == 0x57000004u);
static_assert(static_cast<std::uint32_t>(tr::SrcS::Packer.operation().set_dvalid()) == 0x57000010u);
static_assert(static_cast<std::uint32_t>((tr::SrcB | tr::SrcBMetadata).operation().set_dvalid()) == 0x5700000au);
static_assert(
    static_cast<std::uint32_t>((tr::SrcA | tr::SrcB | tr::SrcS::Unpacker | tr::SrcBMetadata | tr::SrcS::Packer).operation().set_dvalid()) == 0x5700001fu);

// CLEARDVALID (0x36):
//   [31:24] 0x36, [23:22] cleardvalid, [21:20] cleardvalid_S,
//   [13:10] dest_dvalid_reset, [9:6] dest_dvalid_client_bank_reset,
//   [5:2]   dest_pulse_last, [1:0] reset
constexpr std::uint32_t expected_cleardvalid(
    const std::uint32_t ab,
    const std::uint32_t s,
    const std::uint32_t dvalid_rst,
    const std::uint32_t bank_rst,
    const std::uint32_t pulse,
    const std::uint32_t reset)
{
    return (0x36u << 24u) | (ab << 22u) | (s << 20u) | (dvalid_rst << 10u) | (bank_rst << 6u) | (pulse << 2u) | reset;
}

static_assert(static_cast<std::uint32_t>(tr::SrcA.operation().clear_dvalid()) == expected_cleardvalid(1u, 0u, 0u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(tr::SrcB.operation().clear_dvalid()) == expected_cleardvalid(2u, 0u, 0u, 0u, 0u, 0u));
static_assert(
    static_cast<std::uint32_t>((tr::SrcA | tr::SrcB | tr::SrcS::Unpacker | tr::SrcS::Packer).operation().clear_dvalid<tr::BankSwitch::Keep>()) ==
    expected_cleardvalid(3u, 3u, 0u, 0u, 0u, 2u));
static_assert(static_cast<std::uint32_t>(tr::SrcS::Unpacker.operation().clear_dvalid()) == expected_cleardvalid(0u, 1u, 0u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(tr::SrcS::Packer.operation().clear_dvalid()) == expected_cleardvalid(0u, 2u, 0u, 0u, 0u, 0u));
static_assert(static_cast<std::uint32_t>(tr::operation::reset_src_dvalid()) == expected_cleardvalid(0u, 0u, 0u, 0u, 0u, 1u));
static_assert(static_cast<std::uint32_t>(tr::Dest.operation().pulse_dvalid<tr::DestClient::Math>()) == expected_cleardvalid(0u, 0u, 0u, 0u, 0x2u, 0u));
static_assert(
    static_cast<std::uint32_t>(tr::Dest.operation().pulse_dvalid<tr::DestClient::Pack, tr::DestBankAction::ResetToBank0>()) ==
    expected_cleardvalid(0u, 0u, 0u, 0x8u, 0x8u, 0u));
static_assert(static_cast<std::uint32_t>(tr::Dest.operation().reset_dvalid<>()) == expected_cleardvalid(0u, 0u, 0xfu, 0xfu, 0u, 0u));
static_assert(
    static_cast<std::uint32_t>(tr::SrcB.operation().clear_dvalid_and_pulse_dest<tr::DestClient::Math>()) == expected_cleardvalid(2u, 0u, 0u, 0u, 0x2u, 0u));
static_assert(
    static_cast<std::uint32_t>((tr::SrcA | tr::SrcB | tr::SrcS::Unpacker)
                                   .operation()
                                   .clear_dvalid_and_pulse_dest<tr::DestClient::Pack, tr::DestBankAction::ResetToBank0, tr::BankSwitch::Keep>()) ==
    expected_cleardvalid(3u, 1u, 0u, 0x8u, 0x8u, 2u));
static_assert(static_cast<std::uint32_t>(tr::operation::reset_all_dvalid<>()) == expected_cleardvalid(0u, 0u, 0xfu, 0xfu, 0u, 1u));
static_assert(static_cast<std::uint32_t>(tr::operation::reset_all_dvalid<0x0u, tr::DestClient::None>()) == expected_cleardvalid(0u, 0u, 0u, 0u, 0u, 1u));

// ZEROSRC (0x11):
//   [31:24] 0x11, [7] packed, [6] int, [5] exp_bias, [4] zero_val, [3] write_mode, [2] bank_mask, [1:0] src_mask
constexpr std::uint32_t expected_zerosrc(
    const std::uint32_t packed,
    const std::uint32_t int_fmt,
    const std::uint32_t exp_bias,
    const std::uint32_t neginf,
    const std::uint32_t read_bank,
    const std::uint32_t all_banks,
    const std::uint32_t src_mask)
{
    return (0x11u << 24u) | (packed << 7u) | (int_fmt << 6u) | (exp_bias << 5u) | (neginf << 4u) | (read_bank << 3u) | (all_banks << 2u) | src_mask;
}

static_assert(static_cast<std::uint32_t>(tr::SrcA.operation().zero<tr::SrcBank::Read>()) == expected_zerosrc(0u, 0u, 0u, 0u, 1u, 0u, 1u));
static_assert(static_cast<std::uint32_t>(tr::SrcB.operation().zero<tr::SrcBank::Write>()) == expected_zerosrc(0u, 0u, 0u, 0u, 0u, 0u, 2u));
static_assert(static_cast<std::uint32_t>((tr::SrcA | tr::SrcB).operation().zero<tr::SrcBank::All>()) == expected_zerosrc(0u, 0u, 0u, 0u, 0u, 1u, 3u));
static_assert(
    static_cast<std::uint32_t>(tr::SrcA.operation().fill_neginf<tr::SrcBank::Read, tr::NegInfFormat::Fp8Exp>()) ==
    expected_zerosrc(0u, 0u, 1u, 1u, 1u, 0u, 1u));
static_assert(
    static_cast<std::uint32_t>((tr::SrcA | tr::SrcB).operation().fill_neginf<tr::SrcBank::All, tr::NegInfFormat::PackedInt>()) ==
    expected_zerosrc(1u, 1u, 0u, 1u, 0u, 1u, 3u));

// ZEROACC (0x10):
//   [31:24] 0x10, [23:22] MUST be 0, [21:19] clear_mode, [18] use_32b, [17] clr_zf, [16:14] addr_mode, [13:0] where
constexpr std::uint32_t expected_zeroacc(
    const std::uint32_t mode, const std::uint32_t is_32b, const std::uint32_t clr_zf, const std::uint32_t addr_mod, const std::uint32_t where)
{
    return (0x10u << 24u) | (mode << 19u) | (is_32b << 18u) | (clr_zf << 17u) | (addr_mod << 14u) | where;
}

constexpr std::uint32_t z_row_16b  = static_cast<std::uint32_t>(tr::Dest.operation().zero_row<tr::DestMode::Bit16, hal::rwc::AddrModId {5u}, 1023u>());
constexpr std::uint32_t z_row_32b  = static_cast<std::uint32_t>(tr::Dest.operation().zero_row<tr::DestMode::Bit32, hal::rwc::AddrModId {2u}, 511u>());
constexpr std::uint32_t z_face_16b = static_cast<std::uint32_t>(tr::Dest.operation().zero_face<tr::DestMode::Bit16, hal::rwc::AddrModId {3u}, 63u>());
constexpr std::uint32_t z_face_32b =
    static_cast<std::uint32_t>(tr::Dest.operation().zero_face<tr::DestMode::Bit32, hal::rwc::AddrModId {7u}, 31u, tr::ZeroFlagAction::ClearZero>());
constexpr std::uint32_t z_half = static_cast<std::uint32_t>(tr::Dest.operation().zero_half(tr::DestHalf::Upper));
constexpr std::uint32_t z_all  = static_cast<std::uint32_t>(tr::Dest.operation().zero_all<tr::ZeroFlagAction::ClearZero>());

static_assert(z_row_16b == expected_zeroacc(0u, 0u, 0u, 5u, 1023u));
static_assert(z_row_32b == expected_zeroacc(0u, 1u, 0u, 2u, 511u));
static_assert(z_face_16b == expected_zeroacc(1u, 0u, 0u, 3u, 63u));
static_assert(z_face_32b == expected_zeroacc(1u, 1u, 1u, 7u, 31u));
static_assert(z_half == expected_zeroacc(2u, 0u, 0u, 0u, 1u));
static_assert(z_all == expected_zeroacc(3u, 0u, 1u, 0u, 0u));

// Bits [23:22] must remain clear on all ZEROACC encodings so SrcA/SrcB dvalid is never inadvertently cleared.
static_assert(((z_row_16b | z_row_32b | z_face_16b | z_face_32b | z_half | z_all) & (0x3u << 22u)) == 0u);

//--- source-zero-mask.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SourceRegister<0u> {}.set_dvalid();
}

//--- setdvalid-solo-metadata.cpp
#include "hal/tensix_registers.h"

void probe()
{
    (hal::tensix_registers::SrcA | hal::tensix_registers::SrcBMetadata).set_dvalid();
}

//--- clear-metadata.cpp
#include "hal/tensix_registers.h"

void probe()
{
    (hal::tensix_registers::SrcB | hal::tensix_registers::SrcBMetadata).clear_dvalid();
}

//--- clear-srcs-keep.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcS::Unpacker.clear_dvalid<hal::tensix_registers::BankSwitch::Keep>();
}

//--- clear-forged-switch.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcA.clear_dvalid<static_cast<hal::tensix_registers::BankSwitch>(2u)>();
}

//--- pulse-dest-empty.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::Dest.pulse_dvalid<hal::tensix_registers::DestClient::None>();
}

//--- fused-pulse-empty.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcB.clear_dvalid_and_pulse_dest<hal::tensix_registers::DestClient::None>();
}

//--- fused-srcs-keep.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcS::Unpacker.clear_dvalid_and_pulse_dest<
        hal::tensix_registers::DestClient::Sfpu,
        hal::tensix_registers::DestBankAction::Advance,
        hal::tensix_registers::BankSwitch::Keep>();
}

//--- reset-dest-wide-bits.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::Dest.reset_dvalid<0x10u>();
}

//--- reset-all-wide-bits.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::reset_all_dvalid<0x10u>();
}

//--- reset-dest-empty.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::Dest.reset_dvalid<0x0u, hal::tensix_registers::DestClient::None>();
}

//--- zerosrc-srcs.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcS::Unpacker.zero<hal::tensix_registers::SrcBank::Read>();
}

//--- zerosrc-forged-bank.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcA.zero<static_cast<hal::tensix_registers::SrcBank>(3u)>();
}

//--- zerosrc-forged-neginf.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::SrcA.fill_neginf<hal::tensix_registers::SrcBank::All, static_cast<hal::tensix_registers::NegInfFormat>(0b011u)>();
}

//--- zeroacc-addrmod-oob.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::Dest.zero_row<hal::tensix_registers::DestMode::Bit16, static_cast<hal::rwc::AddrModId>(8u), 0u>();
}

//--- zeroacc-forged-mode.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::Dest.zero_row<static_cast<hal::tensix_registers::DestMode>(2u), hal::rwc::AddrModId {0u}, 0u>();
}

//--- zeroacc-forged-action.cpp
#include "hal/tensix_registers.h"

void probe()
{
    hal::tensix_registers::Dest.zero_all<static_cast<hal::tensix_registers::ZeroFlagAction>(2u)>();
}

//--- zeroacc-row-16b-oob.cpp
#include "hal/tensix_registers.h"

extern "C" void probe()
{
    hal::tensix_registers::Dest.zero_row<hal::tensix_registers::DestMode::Bit16, hal::rwc::AddrModId {0u}, 1024u>();
}

//--- zeroacc-row-32b-oob.cpp
#include "hal/tensix_registers.h"

extern "C" void probe()
{
    hal::tensix_registers::Dest.zero_row<hal::tensix_registers::DestMode::Bit32, hal::rwc::AddrModId {0u}, 512u>();
}

//--- zeroacc-face-16b-oob.cpp
#include "hal/tensix_registers.h"

extern "C" void probe()
{
    hal::tensix_registers::Dest.zero_face<hal::tensix_registers::DestMode::Bit16, hal::rwc::AddrModId {0u}, 64u>();
}

//--- zeroacc-face-32b-oob.cpp
#include "hal/tensix_registers.h"

extern "C" void probe()
{
    hal::tensix_registers::Dest.zero_face<hal::tensix_registers::DestMode::Bit32, hal::rwc::AddrModId {0u}, 32u>();
}

//--- zeroacc-nonconstant.cpp
#include "hal/tensix_registers.h"

void probe(std::uint32_t row, std::uint32_t face, std::uint32_t encoded_row, std::uint32_t encoded_face)
{
    using namespace hal::tensix_registers;
    Dest.zero_row<DestMode::Bit16, hal::rwc::AddrModId {0u}, row>();
    Dest.zero_face<DestMode::Bit32, hal::rwc::AddrModId {0u}, face>();
    (void)Dest.operation().zero_row<DestMode::Bit16, hal::rwc::AddrModId {0u}, encoded_row>();
    (void)Dest.operation().zero_face<DestMode::Bit32, hal::rwc::AddrModId {0u}, encoded_face>();
}

//--- zeroacc-runtime-args.cpp
#include "hal/tensix_registers.h"

void probe(std::uint32_t row, std::uint32_t face)
{
    using namespace hal::tensix_registers;
    Dest.zero_row<DestMode::Bit16, hal::rwc::AddrModId {0u}>(row);
    Dest.zero_face<DestMode::Bit32, hal::rwc::AddrModId {0u}>(face);
    (void)Dest.operation().zero_row<DestMode::Bit16, hal::rwc::AddrModId {0u}>(row);
    (void)Dest.operation().zero_face<DestMode::Bit32, hal::rwc::AddrModId {0u}>(face);
}

//--- zeroacc-half-enum-oob.cpp
#include "hal/tensix_registers.h"

extern "C" void probe()
{
    hal::tensix_registers::Dest.zero_half(static_cast<hal::tensix_registers::DestHalf>(2u));
}
