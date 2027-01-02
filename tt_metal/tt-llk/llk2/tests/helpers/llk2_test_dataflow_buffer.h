// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. Stand-in for tt-metal's DataflowBuffer on a Blackhole TRISC, built from LLK 1.0 / ckernel primitives
// only (so the LLK 1.0, hybrid and LLK 2.0 variants of a test share it and it never depends on the code under test).
// Same method names and per-thread behaviour as tt-metal (llk_io_unpack.h / llk_io_pack.h):
//
//   wait_front(n)   unpack: poll tiles_received until n pages are there (llk_wait_tiles); other threads: nothing
//   pop_front(n)    unpack: read pointer += n pages; tiles_acked += n, STOREREG'd once the unpackers are idle
//   reserve_back(n) pack: poll tiles_acked until n pages are free (llk_wait_for_free_tiles); others: nothing
//   push_back(n)    pack: write pointer += n pages; tiles_received += n, STOREREG'd once the packer is idle
//   get_read_ptr() / get_write_ptr(): 16-byte words (cb_addr_shift = 4), meaningful on unpack / pack
//
// The counters are the stream registers tt-metal uses (tiles_received = STREAM_REMOTE_DEST_BUF_SIZE, tiles_acked =
// STREAM_REMOTE_DEST_BUF_START of stream `id`). Harness-only differences (tt-metal's firmware zeroes the counters
// before a launch; the harness has no such step and ttsim models no semaphore reads, so no cross-thread barrier):
//   - the constructor takes the base address, page size and page count, and BASELINES the counters: both sides
//     start from the tiles_acked register's current value, so a buffer left balanced (every pushed page popped) by
//     the previous launch starts empty. Tests use disjoint stream ids per role: preloaded inputs 0..7, pack-only
//     outputs 8..15, pack -> unpack round trips 16..23, so each id is balanced or one-sided across launches;
//   - preload(pages) on unpack: as if a reader kernel had pushed `pages` pages already in L1.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_structs.h"

namespace llk2_test
{

inline constexpr std::uint32_t l1_word_bytes            = 16;
inline constexpr std::uint32_t noc_overlay_start_addr   = 0xFFB40000; // NOC_OVERLAY_START_ADDR
inline constexpr std::uint32_t stream_reg_space_bytes   = 0x1000;     // NOC_STREAM_REG_SPACE_SIZE
inline constexpr std::uint32_t tiles_received_reg_index = 10;         // STREAM_REMOTE_DEST_BUF_SIZE_REG_INDEX
inline constexpr std::uint32_t tiles_acked_reg_index    = 8;          // STREAM_REMOTE_DEST_BUF_START_REG_INDEX

#if defined(LLK_TRISC_UNPACK)
inline constexpr bool on_unpack = true, on_pack = false;
#elif defined(LLK_TRISC_PACK)
inline constexpr bool on_unpack = false, on_pack = true;
#else
inline constexpr bool on_unpack = false, on_pack = false;
#endif

class DataflowBuffer
{
public:
    DataflowBuffer(std::uint16_t id, std::uint32_t base_address, std::uint32_t page_bytes, std::uint32_t pages) :
        id_(id), page_words_(page_bytes / l1_word_bytes), pages_(pages)
    {
        size_words_  = page_words_ * pages;
        base_words_  = base_address / l1_word_bytes;
        limit_words_ = base_words_ + size_words_;
        rd_ptr_      = base_words_;
        wr_ptr_      = base_words_;
        if constexpr (on_unpack || on_pack)
        {
            acked_    = read_reg(tiles_acked_index);
            received_ = acked_;
        }
    }

    void wait_front(std::uint16_t n) const
    {
        if constexpr (on_unpack)
        {
            while (static_cast<std::uint16_t>(read_reg(tiles_received_index) - acked_) < n)
            {
            }
        }
    }

    void pop_front(std::uint16_t n)
    {
        if constexpr (on_unpack)
        {
            acked_ += n;
            advance(rd_ptr_, n);
            TT_SETDMAREG(0, acked_, 0, LO_16(ckernel::p_gpr_unpack::TMP1));
            TTI_STALLWAIT(ckernel::p_stall::STALL_THCON, ckernel::p_stall::UNPACK);
            TT_STOREREG(ckernel::p_gpr_unpack::TMP1, tensix_word(tiles_acked_index));
        }
    }

    void reserve_back(std::uint16_t n) const
    {
        if constexpr (on_pack)
        {
            while (static_cast<std::uint16_t>(pages_ - static_cast<std::uint16_t>(received_ - read_reg(tiles_acked_index))) < n)
            {
            }
        }
    }

    void push_back(std::uint16_t n)
    {
        if constexpr (on_pack)
        {
            received_ += n;
            advance(wr_ptr_, n);
            TT_SETDMAREG(0, received_, 0, LO_16(ckernel::p_gpr_pack::NUM_MSGS_RECEIVED));
            TTI_STALLWAIT(ckernel::p_stall::STALL_THCON, ckernel::p_stall::PACK);
            TT_STOREREG(ckernel::p_gpr_pack::NUM_MSGS_RECEIVED, tensix_word(tiles_received_index));
        }
    }

    std::uint32_t get_read_ptr() const
    {
        return rd_ptr_;
    }

    std::uint32_t get_write_ptr() const
    {
        return wr_ptr_;
    }

    /// TEST ONLY (unpack): as if a producer had pushed `pages` pages already in L1.
    void preload(std::uint16_t pages)
    {
        if constexpr (on_unpack)
        {
            write_reg(tiles_received_index, static_cast<std::uint16_t>(acked_ + pages));
        }
    }

private:
    static constexpr std::uint32_t tiles_received_index = tiles_received_reg_index;
    static constexpr std::uint32_t tiles_acked_index    = tiles_acked_reg_index;

    std::uint32_t reg_address(std::uint32_t index) const
    {
        return noc_overlay_start_addr + id_ * stream_reg_space_bytes + index * 4;
    }

    std::uint32_t tensix_word(std::uint32_t index) const
    {
        return (reg_address(index) >> 2) & 0x3ffff;
    }

    std::uint16_t read_reg(std::uint32_t index) const
    {
        return static_cast<std::uint16_t>(*reinterpret_cast<volatile std::uint32_t*>(reg_address(index)));
    }

    void write_reg(std::uint32_t index, std::uint32_t value) const
    {
        *reinterpret_cast<volatile std::uint32_t*>(reg_address(index)) = value;
    }

    void advance(std::uint32_t& ptr, std::uint16_t n) const
    {
        ptr += n * page_words_;
        if (ptr >= limit_words_)
        {
            ptr -= size_words_;
        }
    }

    std::uint32_t id_, page_words_, pages_, size_words_ = 0, base_words_ = 0, limit_words_ = 0;
    std::uint32_t rd_ptr_ = 0, wr_ptr_ = 0;
    std::uint16_t acked_ = 0, received_ = 0;
};

} // namespace llk2_test
