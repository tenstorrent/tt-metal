// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The block loop is _llk_unpack_AB_custom_mm_run_ from experimental/llk_unpack_AB_custom_mm.h.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "experimental/llk_unpack_AB_custom_mm.h"
#include "hal/cfg.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

template <bool read_transposed = false, bool configure_mask_extent = false>
inline void _llk_unpack_AB_sdpa_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t base_address_mask,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim              = 1,
    const bool mask_chunk                   = false,
    const std::uint32_t operandB_face_r_dim = 8,
    const std::uint32_t row_stride          = 0)
{
    namespace hcfg = hal::cfg;
    namespace adc  = hal::counters::adc;
    namespace sync = hal::sync;

    const std::uint32_t in1_row = row_stride ? row_stride : kt_dim;
    if constexpr (read_transposed)
    {
        LLK_ASSERT(in1_row >= kt_dim, "row_stride must contain the contraction tiles");
    }
    const hal::cfg::StateBank bank      = hal::cfg::state_bank();
    const std::uint32_t block_increment = read_transposed ? in1_row * tile_size_a : tile_size_a;
    const std::uint32_t inner_increment = read_transposed ? -(((ct_dim - 1) * in1_row) - 1) * tile_size_a : tile_size_a;

    const std::uint32_t address_a = base_address_a + tile_size_a * tile_index_a;
    const std::uint32_t address_b = base_address_b + tile_size_b * tile_index_b;

    // Wait for all contexts to be free
    hal_lib::wait_for_next_context(1);
    hal_lib::reset_config_context();

    if (mask_chunk)
    {
        // Unpacker 1 context-1 base address
        bank.write<hcfg::Unpacker[1].Cntx[1].Base, hcfg::Sec::S0>(base_address_mask);
        if constexpr (configure_mask_extent)
        {
            LLK_ASSERT(ct_dim * 2 <= 64, "mask_chunk requires ct_dim*2 <= 64 SrcB rows");
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = ct_dim * 2 * FACE_C_DIM - 1}}.for_clients<adc::Client::Unpacker1>());
        }
        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();
        hal::unpack::Unpacker1.transfer<hal::unpack::Transfer {
            .context = hal::unpack::Context::explicit_context(1 /*configuration_context*/, 0 /*address_counter_context*/),
            .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid,
        }>();
        if constexpr (configure_mask_extent)
        {
            adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = operandB_face_r_dim * FACE_C_DIM - 1}}.for_clients<adc::Client::Unpacker1>());
        }
    }

    _llk_unpack_AB_custom_mm_run_(bank, address_a, address_b, tile_size_b, block_increment, inner_increment, kt_dim);
}
