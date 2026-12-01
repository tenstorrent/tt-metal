// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %{blackhole_tensix_compile} %{blackhole_unpack_thread} -UENABLE_LLK_ASSERT -fno-ipa-icf -c %s -o %t.o
// RUN: %{blackhole_objdump} -drz %t.o > %t.dump
// RUN: %{blackhole_compare_codegen} %t.dump
// RUN: %{blackhole_tensix_compile} %{blackhole_unpack_thread} -DENABLE_LLK_ASSERT -c %s -o %t.assert.o
// RUN: %{blackhole_objdump} -d %t.assert.o | FileCheck %s --check-prefix=ASSERT

// Each HAL function is compared with its adjacent reference_ function, which uses production's
// get_cfg_pointer() bank. Disable identical-code folding so both bodies are emitted independently.

#include <cstdint>

#include "ckernel.h"
#include "hal/cfg.h"

namespace cfg = hal::cfg;

// Stand-in for a semaphore poll between taking the bank and writing through it.
extern volatile std::uint32_t poll_word;
// Stand-in for the LLK's unp_cfg_context, a plain global the context handshake updates.
extern std::uint32_t context_id;

// Both unpackers' context-0 base addresses through one bank lookup.
extern "C" __attribute__((noinline, used)) void state_bank_two_writes(const std::uint32_t address_a, const std::uint32_t address_b)
{
    const cfg::StateBank bank = cfg::state_bank();
    bank.write<cfg::Unpacker[0].Cntx[0].Base, cfg::Sec::S0>(address_a);
    bank.write<cfg::Unpacker[1].Cntx[0].Base, cfg::Sec::S0>(address_b);
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_two_writes(const std::uint32_t address_a, const std::uint32_t address_b)
{
    volatile std::uint32_t tt_reg_ptr* bank   = ckernel::get_cfg_pointer();
    bank[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
    bank[THCON_SEC1_REG3_Base_address_ADDR32] = address_b;
}

// The bank is taken before the poll, as production takes get_cfg_pointer() before wait_for_next_context.
extern "C" __attribute__((noinline, used)) void state_bank_after_poll(const std::uint32_t address)
{
    const cfg::StateBank bank = cfg::state_bank();
    while (poll_word == 0)
    {
    }
    bank.write<cfg::Unpacker[0].Cntx[1].Base, cfg::Sec::S0>(address);
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_after_poll(const std::uint32_t address)
{
    volatile std::uint32_t tt_reg_ptr* bank = ckernel::get_cfg_pointer();
    while (poll_word == 0)
    {
    }
    bank[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = address;
}

// A runtime context selects between two compile-time fields, as _llk_unpack_configure_addresses_ does.
extern "C" __attribute__((noinline, used)) void state_bank_context(const std::uint32_t context, const std::uint32_t address_a, const std::uint32_t address_b)
{
    const cfg::StateBank bank = cfg::state_bank();
    if (context == 0)
    {
        bank.write<cfg::Unpacker[0].Cntx[0].Base, cfg::Sec::S0>(address_a);
        bank.write<cfg::Unpacker[1].Cntx[0].Base, cfg::Sec::S0>(address_b);
    }
    else
    {
        bank.write<cfg::Unpacker[0].Cntx[1].Base, cfg::Sec::S0>(address_a);
        bank.write<cfg::Unpacker[1].Cntx[1].Base, cfg::Sec::S0>(address_b);
    }
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_context(
    const std::uint32_t context, const std::uint32_t address_a, const std::uint32_t address_b)
{
    volatile std::uint32_t tt_reg_ptr* bank = ckernel::get_cfg_pointer();
    if (context == 0)
    {
        bank[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
        bank[THCON_SEC1_REG3_Base_address_ADDR32] = address_b;
    }
    else
    {
        bank[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = address_a;
        bank[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = address_b;
    }
}

// A field narrower than its word: read/modify/write of word 0 bits 8:5 (mask 0x1e0).
extern "C" __attribute__((noinline, used)) void state_bank_partial_field(const std::uint32_t format)
{
    cfg::state_bank().write<cfg::AluFormatSpecReg::SrcB_val, cfg::Sec::S0>(format);
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_partial_field(const std::uint32_t format)
{
    volatile std::uint32_t tt_reg_ptr* bank = ckernel::get_cfg_pointer();
    bank[0]                                 = (bank[0] & ~0x1e0u) | ((format << 5) & 0x1e0u);
}

extern "C" __attribute__((noinline, used)) std::uint32_t state_bank_read_field()
{
    return cfg::state_bank().read<cfg::AluFormatSpecReg::SrcB_val, cfg::Sec::S0>();
}

extern "C" __attribute__((noinline, used)) std::uint32_t reference_state_bank_read_field()
{
    volatile std::uint32_t tt_reg_ptr* bank = ckernel::get_cfg_pointer();
    return (bank[0] & 0x1e0u) >> 5;
}

// write_indexed: a runtime context selects one of the evenly spaced per-context fields with one store and no branch.
// The references offset production's get_cfg_pointer() bank as an integer, as the HAL port did by hand.

inline volatile std::uint32_t tt_reg_ptr* reference_context_bank(volatile std::uint32_t tt_reg_ptr* bank, const std::uint32_t context)
{
    return reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(reinterpret_cast<std::uintptr_t>(bank) + context * sizeof(std::uint32_t));
}

extern "C" __attribute__((noinline, used)) void state_bank_indexed(const std::uint32_t context, const std::uint32_t address)
{
    const cfg::StateBank bank = cfg::state_bank();
    bank.write_indexed<cfg::Sec::S0, cfg::Unpacker[0].Cntx[0].Base, cfg::Unpacker[0].Cntx[1].Base>(context, address);
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_indexed(const std::uint32_t context, const std::uint32_t address)
{
    reference_context_bank(ckernel::get_cfg_pointer(), context)[THCON_SEC0_REG3_Base_address_ADDR32] = address;
}

// Both unpackers of one context share the offset, as _llk_unpack_configure_addresses_ needs.
extern "C" __attribute__((noinline, used)) void state_bank_indexed_pair(
    const std::uint32_t context, const std::uint32_t address_a, const std::uint32_t address_b)
{
    const cfg::StateBank bank = cfg::state_bank();
    bank.write_indexed<cfg::Sec::S0, cfg::Unpacker[0].Cntx[0].Base, cfg::Unpacker[0].Cntx[1].Base>(context, address_a);
    bank.write_indexed<cfg::Sec::S0, cfg::Unpacker[1].Cntx[0].Base, cfg::Unpacker[1].Cntx[1].Base>(context, address_b);
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_indexed_pair(
    const std::uint32_t context, const std::uint32_t address_a, const std::uint32_t address_b)
{
    volatile std::uint32_t tt_reg_ptr* bank   = reference_context_bank(ckernel::get_cfg_pointer(), context);
    bank[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
    bank[THCON_SEC1_REG3_Base_address_ADDR32] = address_b;
}

// In a tile loop the bank and the offset stay out of the loop body.
extern "C" __attribute__((noinline, used)) void state_bank_indexed_loop(const std::uint32_t tiles, const std::uint32_t* addresses)
{
    const cfg::StateBank bank = cfg::state_bank();
    for (std::uint32_t tile = 0; tile < tiles; ++tile)
    {
        while (poll_word == 0)
        {
        }
        bank.write_indexed<cfg::Sec::S0, cfg::Unpacker[0].Cntx[0].Base, cfg::Unpacker[0].Cntx[1].Base>(context_id, addresses[tile]);
    }
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_indexed_loop(const std::uint32_t tiles, const std::uint32_t* addresses)
{
    volatile std::uint32_t tt_reg_ptr* bank = ckernel::get_cfg_pointer();
    for (std::uint32_t tile = 0; tile < tiles; ++tile)
    {
        while (poll_word == 0)
        {
        }
        reference_context_bank(bank, context_id)[THCON_SEC0_REG3_Base_address_ADDR32] = addresses[tile];
    }
}

// Narrower fields two words apart: a read/modify/write of the selected word.
inline constexpr cfg::Field indexed_narrow_0 {cfg::RegisterScope::State, 32, 100, 0, 5, 4, 1, 0};
inline constexpr cfg::Field indexed_narrow_1 {cfg::RegisterScope::State, 32, 102, 0, 5, 4, 1, 0};
inline constexpr cfg::Field indexed_narrow_2 {cfg::RegisterScope::State, 32, 104, 0, 5, 4, 1, 0};

extern "C" __attribute__((noinline, used)) void state_bank_indexed_narrow(const std::uint32_t index, const std::uint32_t value)
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, indexed_narrow_0, indexed_narrow_1, indexed_narrow_2>(index, value);
}

extern "C" __attribute__((noinline, used)) void reference_state_bank_indexed_narrow(const std::uint32_t index, const std::uint32_t value)
{
    volatile std::uint32_t tt_reg_ptr* bank =
        reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(reinterpret_cast<std::uintptr_t>(ckernel::get_cfg_pointer()) + index * 2 * sizeof(std::uint32_t));
    bank[100] = (bank[100] & ~0x1e0u) | ((value << 5) & 0x1e0u);
}

#ifdef ENABLE_LLK_ASSERT
// With LLK_ASSERT enabled, a value wider than the field traps before the store; one that fits does not.
extern "C" __attribute__((noinline, used)) void state_bank_value_valid()
{
    cfg::state_bank().write<cfg::AluFormatSpecReg::SrcB_val, cfg::Sec::S0>(std::uint32_t {0xf});
}

// ASSERT-LABEL: <state_bank_value_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void state_bank_value_invalid()
{
    cfg::state_bank().write<cfg::AluFormatSpecReg::SrcB_val, cfg::Sec::S0>(std::uint32_t {0x10});
}

// ASSERT-LABEL: <state_bank_value_invalid>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void state_bank_indexed_valid()
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, cfg::Unpacker[0].Cntx[0].Base, cfg::Unpacker[0].Cntx[1].Base>(std::uint32_t {1}, std::uint32_t {0x1000});
}

// ASSERT-LABEL: <state_bank_indexed_valid>:
// ASSERT-NOT: ebreak
// ASSERT: ret

extern "C" __attribute__((noinline, used)) void state_bank_indexed_index_invalid()
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, cfg::Unpacker[0].Cntx[0].Base, cfg::Unpacker[0].Cntx[1].Base>(std::uint32_t {2}, std::uint32_t {0x1000});
}

// ASSERT-LABEL: <state_bank_indexed_index_invalid>:
// ASSERT: ebreak

extern "C" __attribute__((noinline, used)) void state_bank_indexed_value_invalid()
{
    cfg::state_bank().write_indexed<cfg::Sec::S0, indexed_narrow_0, indexed_narrow_1>(std::uint32_t {0}, std::uint32_t {0x10});
}

// ASSERT-LABEL: <state_bank_indexed_value_invalid>:
// ASSERT: ebreak
#endif
