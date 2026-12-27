// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#ifdef FOLDED_INPUT
#include "folded_input.hpp"
#endif

template <uint32_t Bytes = 2048>
inline void fetch(uint32_t cb, uint32_t addr, uint32_t tile, uint32_t n, uint32_t stride = 1) {
    const InterleavedAddrGen<true> src = {.bank_base_address = addr, .page_size = Bytes};
    cb_reserve_back(cb, n);
#ifdef DECODE_CUT
    // Only the probe passes argument 19. For omitted reads, advance
    // the same FIFO so that outstanding credits and pops are unchanged.
    const auto cut = get_arg_val<uint32_t>(19);
    const bool up = addr == get_arg_val<uint32_t>(16);
    if ((up && (cut & (tile >= 128 * 1260 ? 1u : 4u))) || (cb == 51 && (cut & 2)) || (cb == 15 && (cut & 8))) {
        cb_push_back(cb, n);
        return;
    }
#endif
#ifdef ABLATE_EXPERT
    const auto mask = get_arg_val<uint32_t>(19);
    if (((mask & (1 | 16)) && addr == get_arg_val<uint32_t>(16)) ||
        ((mask & (1 | 32)) && addr == get_arg_val<uint32_t>(17))) {
        cb_push_back(cb, n);
        return;
    }
#endif
    const auto base = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; i++) {
        noc_async_read_page(tile + i * stride, src, base + i * Bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb, n);
}

#ifdef FP32_INPUT
constexpr uint32_t input_tile_bytes = 4096;
#else
constexpr uint32_t input_tile_bytes = 2048;
#endif
#ifdef MAMBA
#include "mamba_reader.hpp"
#elif defined(ATTENTION)
#include "attention_reader.hpp"
#endif

#ifdef MOE
#include "moe_reader.hpp"
#endif

#ifdef TP_REDUCE
#include "collective_reader.hpp"
#endif
#ifdef EMBED
// Each embedding uses 84 interleaved 64-byte sticks. Read just the two
// 16-element faces for the rows this worker normalizes or residual-adds.
inline void embeddings(uint32_t cb, uint32_t start, uint32_t n) {
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9));
    cb_reserve_back(cb, n);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t row = 0; row < BATCH_SIZE; row++) {
            const uint32_t id = ids[row];
            const InterleavedAddrGen<true> table = {
                .bank_base_address = get_arg_val<uint32_t>(30 + (id >> 14)), .page_size = 64};
            const auto src = table.get_noc_addr((id & 16383) * 84 + start + i);
            noc_async_read(src, get_write_ptr(9) + 64 * (row + 2), 64);
        }
        noc_async_read_barrier();
        for (uint32_t row = 0; row < BATCH_SIZE; row++) {
            const auto* stick = ids + 16 * (row + 2);
            auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_write_ptr(cb) + 2048 * i + (row / 16) * 1024 + (row % 16) * 32);
            for (uint32_t j = 0; j < 8; j++) {
                dst[j] = stick[j];
                dst[128 + j] = stick[8 + j];
            }
        }
    }
    cb_push_back(cb, n);
}
#endif

#ifdef GROUP_PROMPT
#include "moe_prompt_reader.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
#if defined(PACKED_HEAD)
    // Each client supplies its own row 127 to the common LM head.
#elif defined(HEAD_OFFSET) && defined(PARTIAL_PAGE)
    // CB8 is unused scratch in the head. The input starts on a page
    // boundary but its final valid row may precede the fourth tile.
    uint32_t offset = 0;
    if (core < 84) {
        const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
        noc_async_read_page(0, meta, get_write_ptr(8));
        noc_async_read_barrier();
        const auto n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(8))[2];
        offset = ((n - 1) / 32) * 84;
    }
#elif defined(HEAD_OFFSET)
    constexpr uint32_t offset = HEAD_OFFSET;
#else
    [[maybe_unused]] constexpr uint32_t offset = 0;
#endif
#ifdef GROUP_PROMPT
    prompt_reader(core);
    return;
#endif
#ifdef EMBED
    if (core < 84) {
        const InterleavedAddrGen<true> tokens = {
            .bank_base_address = get_arg_val<uint32_t>(14), .page_size = BATCH_SIZE > 16 ? 128u : 64u};
        noc_async_read_page(0, tokens, get_write_ptr(9));
        noc_async_read_barrier();
    }
#endif
#ifdef FOLDED_INPUT
    if (core < 81) {
        cb_reserve_back(8, 1);
        folded_column<38>(get_write_ptr(9), core, BATCH_SIZE, get_write_ptr(8));
        noc_async_read_barrier();
        cb_push_back(8, 1);
    }
#else
#ifndef POST_ONLY
#if defined(READ_RESIDUAL_L1)
    // The previous program published these pinned CBs. Only the scale
    // moves from DRAM. The local norm input is also the immutable skip.
    if (core < 12) {
        cb_reserve_back(0, 7);
        cb_push_back(0, 7);
    }
    if (core < 84) {
        cb_reserve_back(49, 1);
        cb_push_back(49, 1);
        cb_reserve_back(35, 1);
        cb_push_back(35, 1);
        fetch(1, get_arg_val<uint32_t>(2), core, 1);
    }
#elif defined(PACKED_HEAD)
    // Read the two FP32 faces of each final hidden row directly into
    // the matching head lane, retaining the ordinary RMS reduction order.
    static_assert(PACKED_HEAD <= 8 && input_tile_bytes == 4096 && BATCH_SIZE == 32);
    if (core < 84) {
        const InterleavedAddrGen<true> x = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 4096};
        const auto gather = [&](uint32_t cb, uint32_t col, uint32_t n) {
            cb_reserve_back(cb, n);
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t client = 0; client < PACKED_HEAD; ++client) {
                    const auto src = x.get_noc_addr((client * 4 + 3) * 84 + col + k) + 2048 + 15 * 64;
                    const auto dst = get_write_ptr(cb) + k * 4096 + client * 64;
                    noc_async_read(src, dst, 64);
                    noc_async_read(src + 1024, dst + 1024, 64);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb, n);
        };
        if (core < 12) {
            gather(0, 7 * core, 7);
        }
        gather(49, core, 1);
        fetch(1, get_arg_val<uint32_t>(2), core, 1);
    }
#elif defined(COMPACT_IO) && defined(FP32_INPUT)
    // All of these reads are independent. FP32 tiles have a 1024-byte
    // face stride, whereas the gamma tile is BF16 with half that stride.
    if (core < 84) {
        const InterleavedAddrGen<true> x = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 4096};
        const InterleavedAddrGen<true> scale = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 2048};
        if (core < 12) {
            cb_reserve_back(0, 7);
            for (uint32_t k = 0; k < 7; k++) {
                const auto src = x.get_noc_addr(offset + 7 * core + k);
                const auto dest = get_write_ptr(0) + k * 4096;
                noc_async_read(src, dest, 64);
                noc_async_read(src + 1024, dest + 1024, 64);
            }
        }
        cb_reserve_back(49, 1);
        cb_reserve_back(1, 1);
        auto src = x.get_noc_addr(offset + core);
        auto gamma = scale.get_noc_addr(core);
        noc_async_read(src, get_write_ptr(49), 64);
        noc_async_read(src + 1024, get_write_ptr(49) + 1024, 64);
        noc_async_read(gamma, get_write_ptr(1), 32);
        noc_async_read(gamma + 512, get_write_ptr(1) + 512, 32);
        noc_async_read_barrier();
        if (core < 12) {
            cb_push_back(0, 7);
        }
        cb_push_back(49, 1);
        cb_push_back(1, 1);
    }
#else
    if (core < 12) {
#ifdef EMBED
        embeddings(0, core * 7, 7);
#else
        fetch<input_tile_bytes>(0, get_arg_val<uint32_t>(1), offset + 7 * core, 7);
#endif
    }
    if (core < 84) {
#ifdef EMBED
        embeddings(49, core, 1);
#else
        fetch<input_tile_bytes>(49, get_arg_val<uint32_t>(1), offset + core, 1);
#endif
        fetch(1, get_arg_val<uint32_t>(2), core, 1);
    }
#endif
#ifdef EARLY_SHARED
    // The two shared slices are available before routing. Their down
    // projection is consumed last to preserve the accumulation order.
    if (core < 30) {
        const auto tile = (128 + core / 15) * 1260 + core % 15;
        for (uint32_t k = 0; k < 84; k += 12) {
            fetch<expert_up_bytes>(expert_up, get_arg_val<uint32_t>(16), tile + 15 * k, 12, 15);
        }
    } else if (core >= 96) {
#ifdef GATE_PLANES
        constexpr uint32_t gate_k = 168;
#else
        constexpr uint32_t gate_k = 84;
#endif
        for (uint32_t k = 0; k < gate_k; k += 12) {
            fetch(3, get_arg_val<uint32_t>(3), k * 4 + core - 96, 12, 4);
        }
    }
    if (core < 84) {
#if SHARED_IO >= 3
        constexpr uint32_t end = 129;
#else
        constexpr uint32_t end = 130;
#endif
        for (uint32_t e = 128; e < end; e++) {
#if SHARED_IO == 1 || SHARED_IO == 2 || SHARED_IO == 4
            // The peer writer releases the local heavy reads only
            // after obtaining all twelve partial sums.
            if (core >= 30 && e == (SHARED_IO == 2 ? 129 : 128)) {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
            }
#endif
            fetch<expert_down_bytes>(51, get_arg_val<uint32_t>(17), e * 1260 + core, 15, 84);
        }
    }
#else
#ifdef LM_HEAD
    const auto workers = get_arg_val<uint32_t>(16);
#ifdef BFP8_HEAD
    constexpr uint32_t head_bytes = 1088;
#else
    constexpr uint32_t head_bytes = 2048;
#endif
#else
    constexpr uint32_t workers = 100;
#endif
#if defined(DECODE_PAIR_UP) && defined(DUAL_INPUT_K)
    constexpr uint32_t input_k = 168 - DUAL_INPUT_K;
#elif defined(GATE_PLANES) || defined(DECODE_PAIR_UP)
    constexpr uint32_t input_k = 168;
#elif defined(DUAL_INPUT_K)
    constexpr uint32_t input_k = 84 - DUAL_INPUT_K;
#else
    constexpr uint32_t input_k = 84;
#endif
    for (uint32_t col = core; core < workers && col < WIDTH; col += workers) {
        for (uint32_t k = 0; k < input_k; k += 12) {
#ifdef MIXED_HEAD
            if (col < 64) {
                fetch(56, get_arg_val<uint32_t>(4), col * 84 + k, 12);
            } else {
                fetch<head_bytes>(3, get_arg_val<uint32_t>(3), (col - 64) * 84 + k, 12);
            }
#elif defined(LM_HEAD)
            if (get_arg_val<uint32_t>(17)) {
                fetch<head_bytes>(3, get_arg_val<uint32_t>(3), col * 84 + k, 12);
                continue;
            }
            fetch<head_bytes>(3, get_arg_val<uint32_t>(3), k * WIDTH + col, 12, WIDTH);
#else
            fetch(3, get_arg_val<uint32_t>(3), k * WIDTH + col, 12, WIDTH);
#endif
        }
    }
#endif
#endif
#endif  // FOLDED_INPUT
#if defined(MOE)
    experts(core);
#elif !defined(PROJECTION_ONLY) && !defined(LM_HEAD)
#ifdef POST_ONLY
    if (core < 84) {
#ifdef WIDE_POST
        fetch(5, get_arg_val<uint32_t>(3), 0, 64);
#else
        fetch(5, get_arg_val<uint32_t>(3), 0, 32);
#endif
    }
#else
    mixer(core);
#endif
    if (core < 84) {
#ifdef DECODE_PAIR_DOWN
        constexpr uint32_t end = 60, last = 4;
#else
        constexpr uint32_t end = 24, last = 8;
#endif
        for (uint32_t k = 0; k < end; k += 12) {
            fetch(3, get_arg_val<uint32_t>(4), k * 84 + core, 12, 84);
        }
        fetch(3, get_arg_val<uint32_t>(4), end * 84 + core, last, 84);
    }
#if defined(MAMBA_READER_DRAIN) && !defined(POST_ONLY)
    mamba_writeback(core);
#endif
#endif
#if defined(TP_REDUCE) && !defined(READ_RESIDUAL_L1)
#ifdef EMBED
    if (core < 84) {
        embeddings(35, core, 1);
    }
#elif COMPACT_IO >= 2 && defined(FP32_INPUT)
    // The norm column remains in its one-tile CB. Its immutable first
    // row holds this worker's skip contribution for the entire layer.
    if (core < 84) {
        cb_reserve_back(35, 1);
        const auto local = get_noc_addr(get_write_ptr(49));
        noc_async_read(local, get_write_ptr(35), 64);
        noc_async_read(local + 1024, get_write_ptr(35) + 1024, 64);
        noc_async_read_barrier();
        cb_push_back(35, 1);
    }
#else
    collective_residual(core);
#endif
#endif
}
