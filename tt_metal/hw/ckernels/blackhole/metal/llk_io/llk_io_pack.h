// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_gpr_map.h"
#include "ckernel_include.h"
#include "llk_pack_common.h"
#include "stream_interface.h"
#include "stream_io_map.h"
#include "llk_assert.h"
#include "api/debug/kernel_profiler.hpp"

using namespace ckernel;

namespace ckernel::packer {
// joint_sdpa's CB ids (joint_sdpa_program_factory.cpp), as the kernel is told apart from the other SDPA kernels: a CB
// from 24 up, no CB in the ones it leaves unused. If its CBs are renumbered the kernel takes the generic reconfigure,
// which is correct for every kernel (the forms differ in speed only).
constexpr std::uint32_t LLK_PACK_SDPA_JOINT_FIRST_IM_CB =
    24;  // joint_sdpa's intermediates start here; the sdpa kernel uses 0-17
constexpr std::uint32_t LLK_PACK_SDPA_JOINT_MASK_CB = 3;  // made only when the joint length needs a mask
constexpr std::uint32_t LLK_PACK_SDPA_JOINT_UNUSED_CB_A =
    4;  // sdpa, sparse_sdpa and flash_decode configure some of the unused CBs
constexpr std::uint32_t LLK_PACK_SDPA_JOINT_UNUSED_CB_B = 6;
constexpr std::uint32_t LLK_PACK_SDPA_JOINT_UNUSED_CBS_BEGIN = 8;  // unused: 8 up to 16
constexpr std::uint32_t LLK_PACK_SDPA_JOINT_UNUSED_CBS_END = 16;

// An SDPA kernel with a CB at 24 or above (joint_sdpa's intermediates; the sdpa kernel uses 0-17): its reconfigure picks the
// form by its mask CB and its pushes (pack_sdpa_long_push).
template <int dep>
constexpr bool llk_pack_sdpa_joint() {
    bool high = false;
    for (std::uint32_t i = LLK_PACK_SDPA_JOINT_FIRST_IM_CB; i < sizeof(pack_dst_format); i++) {
        high = high || pack_dst_format[i] != to_underlying(DataFormat::Invalid);
    }
    // joint_sdpa leaves CBs 4, 6 and 8-15 unused; sdpa, sparse_sdpa and flash_decode configure some of them
    bool mid = pack_dst_format[LLK_PACK_SDPA_JOINT_UNUSED_CB_A] != to_underlying(DataFormat::Invalid) ||
               pack_dst_format[LLK_PACK_SDPA_JOINT_UNUSED_CB_B] != to_underlying(DataFormat::Invalid);
    for (std::uint32_t i = LLK_PACK_SDPA_JOINT_UNUSED_CBS_BEGIN; i < LLK_PACK_SDPA_JOINT_UNUSED_CBS_END; i++) {
        mid = mid || pack_dst_format[i] != to_underlying(DataFormat::Invalid);
    }
    return llk_pack_sdpa_api<dep * 0 + 1>::value && high && !mid;
}

// joint_sdpa without its mask CB (c_3, made only when the joint length needs a mask): the full reconfigure everywhere.
template <int dep>
constexpr bool llk_pack_sdpa_joint_unmasked() {
    return llk_pack_sdpa_joint<dep>() &&
           pack_dst_format[LLK_PACK_SDPA_JOINT_MASK_CB] == to_underlying(DataFormat::Invalid);
}
}  // namespace ckernel::packer

// Blocking call to wait for free space needed to pack N tiles
template <bool skip_sync = false, bool wait_for_blocks = false, bool brisc_pack = false>
inline void llk_wait_for_free_tiles(const std::int32_t operand, const std::int32_t num_tiles) {
    DeviceZoneScopedSumN2("CB-COMPUTE-RESERVE-BACK");
    std::uint32_t output = operand;

    volatile tt_reg_ptr std::uint32_t* tiles_acked_ptr = get_cb_tiles_acked_ptr(operand);
    volatile tt_reg_ptr std::uint32_t* tiles_received_ptr = get_cb_tiles_received_ptr(operand);

    // while the producer (write-side interface) is waiting for space to free up "tiles_pushed" is not changing
    // "tiles_pushed" is updated by the producer only when the tiles are pushed
    // note: we need to use "tiles_received", because this is updated by RISC-V, and not tiles_received_ptr which is
    // updated by packer here we don't synchronize with packer, so if we use tiles_received_ptr could case a data race
    // alternatively we could sync with packer, but that's slower and more complex code
    // that is, don't do this: uint32_t tiles_received = tiles_received_ptr[0];
    uint16_t tiles_received = get_local_cb_interface(output).tiles_received;

    std::int32_t free_tiles;
    {
        SYNC_WAIT("SYNC-CB-RESERVE", operand);
        do {
            std::uint16_t tiles_acked = (std::uint16_t)reg_read((std::uint32_t)tiles_acked_ptr);
            // Perform 16-bit subtractions because inputs are 16 bits and may wrap due to overflow.
            std::uint16_t free_tiles_wrap =
                get_local_cb_interface(output).fifo_num_pages - (tiles_received - tiles_acked);
            free_tiles = (std::int32_t)free_tiles_wrap;
        } while (free_tiles < num_tiles);
    }
}

inline void llk_push_to_brisc(const std::int32_t operand, const std::int32_t num_tiles, const std::int32_t num_words) {
    std::uint32_t output = operand;

    // Convert the counter's byte address to a Tensix 4-byte word address, masked to 18 bits.
    const std::uint32_t tiles_received_addr_tensix = static_cast<std::uint32_t>(
        (reinterpret_cast<std::uintptr_t>(get_cb_tiles_received_ptr(operand)) >> 2) & 0x3ffff);

    // get_local_cb_interface(output).tiles_received is used only by the TRISC2 (the one driving packer)
    // we need it because tiles_received_ptr is updated by the packer, and in cb_reserve_back func (see above) we want
    // to avoid synchronization with packer cb_reserve_back must used the most recent value of tiles_received (cannot
    // use stale or delayed), otherwise it would think there's less tiles in the CB than there actually are so we use
    // get_local_cb_interface(output).tiles_received instead of tiles_received_ptr, because it is updated by TRISC2 and
    // no additional synchronization is needed
    get_local_cb_interface(output).tiles_received += num_tiles;
    uint16_t tiles_received_new = get_local_cb_interface(output).tiles_received;

    // Update the value at tiles_received_ptr with tiles_received_new only after the packer has finished packing
    // We need to use a Tensix instruction to do the update, which runs only after STALLWAIT has finished
    // Note that the consumer side of the circular buffer (the one reading from the buffer) is ok to use stale/delayed
    // version of the value at tiles_received_ptr This is because consumer is polling the value at tiles_received_ptr,
    // and it will eventually see the updated value
    TT_SETDMAREG(0, tiles_received_new, 0, LO_16(p_gpr_pack::NUM_MSGS_RECEIVED));
    TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);  // wait for pack to finish
    TT_STOREREG(p_gpr_pack::NUM_MSGS_RECEIVED, tiles_received_addr_tensix);
}

// Push N tiles to stream buffer (increment write pointer)
template <bool push_blocks = false, bool brisc_pack = false>
inline void llk_push_tiles(const std::int32_t operand, const std::int32_t num_tiles) {
    SYNC_SIGNAL("SYNC-CB-PUSH", operand);
    if constexpr (
        ckernel::packer::llk_pack_sdpa_joint<push_blocks * 0 + 1>() &&
        !ckernel::packer::llk_pack_sdpa_joint_unmasked<push_blocks * 0 + 1>()) {
        if (static_cast<std::uint32_t>(num_tiles) >= ckernel::packer::LLK_PACK_SDPA_LONG_PUSH_TILES) {
            ckernel::packer::pack_sdpa_long_push = true;
        }
    }
    std::uint32_t output = operand;

    auto& cb = get_local_cb_interface(output);
    std::uint32_t num_words = num_tiles * cb.fifo_page_size;

    LLK_ASSERT(cb.fifo_wr_ptr < cb.fifo_limit, "CB push_back: fifo_wr_ptr already at or past fifo_limit");

    std::uint32_t remaining = cb.fifo_limit - cb.fifo_wr_ptr;

    LLK_ASSERT(remaining >= num_words, "CB push_back: fifo_wr_ptr would exceed fifo_limit");

    cb.fifo_wr_ptr += num_words;
    cb.fifo_wr_tile_ptr = 0;

    if (cb.fifo_wr_ptr >= cb.fifo_limit) {
        cb.fifo_wr_ptr -= cb.fifo_size;
    }

    llk_push_to_brisc(operand, num_tiles, num_words);
}

inline void llk_wait_for_free_blocks(const std::int32_t operand, const std::int32_t num_blocks) {
    llk_wait_for_free_tiles<false, true>(operand, num_blocks);
}

inline void llk_push_blocks(const std::int32_t operand, const std::int32_t num_blocks) {
    llk_push_tiles<true>(operand, num_blocks);
}

// FIXME-WH-UPLIFT
// FIXME: FP32 accumulation --> pop tiles in the operand? just change wr_ptr?
inline void llk_free_tiles(std::uint32_t operand, std::uint32_t num_tiles) {
    // std::uint32_t output = operand_to_output_index(operand);
    // if (get_local_cb_interface(output).accumulation_buffer) {

    //     std::uint32_t shared_output = operand_to_output_index(get_local_cb_interface(output).shared_buffer_operand);

    //     get_local_cb_interface(output).f.fifo_wr_ptr = outputs[shared_output].fifo_wr_ptr;

    //     get_local_cb_interface(output).f.fifo_wr_base_ptr = outputs[output].fifo_wr_ptr; //inc base ptr

    //     get_local_cb_interface(output).curr_iter = 0;
    // }
}
