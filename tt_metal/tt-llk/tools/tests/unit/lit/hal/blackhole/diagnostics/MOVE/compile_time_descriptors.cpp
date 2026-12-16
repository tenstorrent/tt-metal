// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %{blackhole_tensix_diagnose} %{blackhole_math_thread} %s

#include <cstdint>

#include "hal/fpu.h"

namespace fpu = hal::fpu;
namespace mv  = hal::move;

using hal::AddressModifier;

// Row counts and register rows.
static_assert(mv::rows::One.value == 1 && mv::rows::Four.value == 4 && mv::rows::Eight.value == 8 && mv::rows::Face.value == 16);
static_assert(mv::rows::faces(1).value == 16 && mv::rows::faces(4).value == 64 && mv::rows::faces(64).value == 1024);
static_assert(mv::face(0) == 0 && mv::face(3) == 48 && mv::face(63) == 1008);
static_assert(mv::face(3).row(15) == 63 && mv::face(63).row(15) == 1023 && mv::face(1).row(4) == 20);
static_assert(mv::relative_row<-512>() == 512 && mv::relative_row<511>() == 511 && mv::relative_row<0>() == 0);
static_assert(mv::relative_row(-1) == 1023);
static_assert(mv::MaxSpanInstructions == 16);

// Defaults: AddrMod0, and a span's final address modifier follows its address modifier.
static_assert(mv::Transfer<mv::SrcB, mv::SrcA> {}.address_modifier == AddressModifier::AddrMod0);
static_assert(mv::Span<mv::Dst, mv::SrcB> {.address_modifier = AddressModifier::AddrMod2}.final_address_modifier == AddressModifier::AddrMod2);
static_assert(mv::Transfer<mv::SrcB, mv::Dst> {}.broadcast == mv::Broadcast::None);

// Validity of each transfer pair's row forms.
static_assert(mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::One}));
static_assert(mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::Eight, .address_modifier = AddressModifier::AddrMod1}));
static_assert(!mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod1}));
static_assert(!mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.number_of_rows = mv::rows::Four}));
// One-row MOVA2D reads SrcA rows 16-31 and 48-63 as zeros (erratum); the eight-row form is unaffected.
static_assert(mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 15, .number_of_rows = mv::rows::One}));
static_assert(!mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 16, .number_of_rows = mv::rows::One}));
static_assert(mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 47, .number_of_rows = mv::rows::One}));
static_assert(!mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 63, .number_of_rows = mv::rows::One}));
static_assert(mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 16, .number_of_rows = mv::rows::Eight}));
static_assert(mv::is_valid(mv::Transfer<mv::SrcB, mv::Dst> {.number_of_rows = mv::rows::Four, .broadcast = mv::Broadcast::Column0}));
static_assert(mv::is_valid(mv::Transfer<mv::SrcB, mv::Dst> {.number_of_rows = mv::rows::Eight, .broadcast = mv::Broadcast::Scalar}));
static_assert(!mv::is_valid(mv::Transfer<mv::SrcB, mv::Dst> {.number_of_rows = mv::rows::Four, .broadcast = mv::Broadcast::Row}));
static_assert(mv::is_valid(mv::Transfer<mv::Dst, mv::SrcA> {.to_row = 60, .number_of_rows = mv::rows::Four}));
static_assert(!mv::is_valid(mv::Transfer<mv::Dst, mv::SrcA> {.to_row = 62, .number_of_rows = mv::rows::Four}));
static_assert(mv::is_valid(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 1023, .to_row = 63, .number_of_rows = mv::rows::One}));
static_assert(!mv::is_valid(mv::Transfer<mv::Dst, mv::SrcB> {.number_of_rows = mv::rows::Eight}));
static_assert(!mv::is_valid(mv::Transfer<mv::Dst, mv::SrcB> {.to_row = 2, .number_of_rows = mv::rows::Four}));
static_assert(mv::is_valid(mv::Transfer<mv::SrcB, mv::SrcA> {.from_row = 3, .to_row = 4, .number_of_rows = mv::rows::Four}));
static_assert(!mv::is_valid(mv::Transfer<mv::SrcB, mv::SrcA> {.to_row = 1, .number_of_rows = mv::rows::Four}));

// Span validity: rows split into whole blocks, at most 16 instructions, every issued instruction valid.
static_assert(mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.rows = mv::rows::faces(4)}));
static_assert(!mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.from_row = 12, .rows = {5}}));
// A stepped Dst row wraps to ten bits, so a span may cross a counter-relative row 0.
static_assert(mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.to_row = mv::relative_row<-8>(), .rows = mv::rows::Face}));
static_assert(mv::is_valid(mv::Span<mv::Dst, mv::SrcB> {.from_row = mv::relative_row<-4>(), .rows = mv::rows::Eight}));
static_assert(!mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.to_row = 1024, .rows = mv::rows::Face}));
static_assert(!mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.rows = mv::rows::faces(5)}));
// 17 one-row moves within the register rows: only the 16-instruction limit fails.
static_assert(!mv::is_valid(mv::Span<mv::Dst, mv::SrcB> {.rows = {17}}));
static_assert(mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.rows = {5}}));
static_assert(!mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.rows = {2}, .final_address_modifier = AddressModifier::AddrMod1}));
static_assert(!mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {
    .rows = {2}, .address_modifier = AddressModifier::AddrMod1, .final_address_modifier = AddressModifier::AddrMod0}));
static_assert(mv::is_valid(mv::Span<mv::SrcA, mv::Dst> {.rows = {8}, .final_address_modifier = AddressModifier::AddrMod1}));
static_assert(mv::is_valid(mv::Span<mv::Dst, mv::SrcB> {.rows = mv::rows::faces(4)}));
static_assert(!mv::is_valid(mv::Span<mv::Dst, mv::SrcB> {.to_row = 4, .rows = mv::rows::faces(4)}));
static_assert(!mv::is_valid(mv::Span<mv::Dst, mv::SrcB> {.rows = {0}}));
static_assert(mv::is_valid(mv::Span<mv::SrcB, mv::Dst> {.rows = mv::rows::faces(8), .broadcast = mv::Broadcast::Row}));
static_assert(!mv::is_valid(mv::Span<mv::SrcB, mv::Dst> {.rows = mv::rows::faces(9), .broadcast = mv::Broadcast::Row}));
static_assert(!mv::is_valid(mv::Span<mv::SrcB, mv::Dst> {.rows = {4}, .broadcast = mv::Broadcast::Scalar}));

// Encodings match the raw instruction macros.
static_assert(
    fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::SrcA, mv::Dst> {
            .from_row              = 56,
            .to_row                = 1016,
            .number_of_rows        = mv::rows::Eight,
            .address_modifier      = AddressModifier::AddrMod2,
            .destination_32bit_low = true}>() == TT_OP_MOVA2D(1 /*dest_32b_lo*/, 56 /*src*/, 2 /*addr_mode*/, 2 /*instr_mod*/, 1016 /*dst*/));
static_assert(
    fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::SrcB, mv::Dst> {
            .from_row         = 5,
            .to_row           = 27,
            .number_of_rows   = mv::rows::Eight,
            .broadcast        = mv::Broadcast::Scalar,
            .address_modifier = AddressModifier::AddrMod6}>() ==
    TT_OP_MOVB2D(0 /*dest_32b_lo*/, 5 /*src*/, 6 /*addr_mode*/, 3 /*movb2d_instr_mod*/, 27 /*dst*/));
static_assert(
    fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::Dst, mv::SrcA> {
            .from_row = 1020, .to_row = 60, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod3, .source_32bit_low = true}>() ==
    TT_OP_MOVD2A(1 /*dest_32b_lo*/, 60 /*src*/, 3 /*addr_mode*/, 2 /*instr_mod*/, 1020 /*dst*/));
static_assert(
    fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::Dst, mv::SrcB> {
            .from_row = 17, .to_row = 33, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod4}>() ==
    TT_OP_MOVD2B(0 /*dest_32b_lo*/, 33 /*src*/, 4 /*addr_mode*/, 0 /*instr_mod*/, 17 /*dst*/));
static_assert(
    fpu::MatrixUnit.operation()
        .transfer<mv::Transfer<mv::SrcB, mv::SrcA> {
            .from_row = 40, .to_row = 8, .number_of_rows = mv::rows::Four, .address_modifier = AddressModifier::AddrMod5}>() ==
    TT_OP_MOVB2A(8 /*srca*/, 5 /*addr_mode*/, 2 /*instr_mod*/, 40 /*srcb*/));
static_assert(
    fpu::MatrixUnit.operation().transfer(mv::Transfer<mv::Dst, mv::SrcB> {.from_row = 17, .to_row = 33, .number_of_rows = mv::rows::One}) ==
    TT_OP_MOVD2B(0 /*dest_32b_lo*/, 33 /*src*/, 0 /*addr_mode*/, 0 /*instr_mod*/, 17 /*dst*/));

// The experimental form encodes the one-row MOVA2D with an odd address modifier that MatrixUnit rejects.
static_assert(!mv::is_valid(mv::Transfer<mv::SrcA, mv::Dst> {.from_row = 8, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7}));
static_assert(
    fpu::experimental::transfer_operation<mv::Transfer<mv::SrcA, mv::Dst> {
        .from_row = 8, .to_row = 32, .number_of_rows = mv::rows::One, .address_modifier = AddressModifier::AddrMod7}>() ==
    TT_OP_MOVA2D(0 /*dest_32b_lo*/, 8 /*src*/, 7 /*addr_mode*/, 0 /*instr_mod*/, 32 /*dst*/));
