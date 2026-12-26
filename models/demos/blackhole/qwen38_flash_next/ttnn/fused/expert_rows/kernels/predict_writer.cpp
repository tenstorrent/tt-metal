// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// predict.h, writer (BRISC): this core's experts' scores to the leader; on it the guess.  Compile-time args: 0 rows,
// then TensorAccessorArgs guess.  Common runtime args: 0 guess page, 1-2 started count / calls, 3-4 the leader's NoC
// (x, y), 5.. every core's.  Runtime args: 0 core.
#include "../../kernels/settle.h"
#include "predict.h"

// bf16 bits in units of 2^-FIXED_BITS, towards zero.
FORCE_INLINE int32_t fixed(uint32_t bits) {
    const int32_t shift = static_cast<int32_t>((bits >> 7) & 0xFF) - 127 - 7 + static_cast<int32_t>(FIXED_BITS);
    const int32_t mantissa = 0x80 | (bits & 0x7F);
    const int32_t size = shift >= 0 ? mantissa << (shift < 16 ? shift : 16) : shift > -8 ? mantissa >> -shift : 0;
    return bits & 0x8000 ? -size : size;
}
// An order of bf16 bits as integers: the negative ones reversed.
FORCE_INLINE int32_t order(int32_t bits) { return bits ^ ((bits >> 31) & 0x7FFF); }

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr auto guess_args = TensorAccessorArgs<1>();
    const uint32_t core = get_arg_val<uint32_t>(0);
    const fused_started::Started started{get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2)};
    const uint32_t land = get_write_ptr(CB_LAND), out = get_write_ptr(CB_REC);
    if (core == 0) {
        for (uint32_t c = 0; c < COLUMNS; ++c) {
            words(land + c * COLUMN_SLOT)[SLOT_MARK] = 0;
        }
        settle(land + ((COLUMNS - 1) * COLUMN_SLOT + SLOT_MARK * 4));
        for (uint32_t i = 0; i < PREDICT_CORES; ++i) {
            started.raise(get_common_arg_val<uint32_t>(5 + 2 * i), get_common_arg_val<uint32_t>(6 + 2 * i));
        }
    }
    cb_wait_front(CB_SCRATCH, 1);
    invalidate_l1_cache();
    const uint32_t page = get_read_ptr(CB_SCRATCH);
    const uint8_t* votes = reinterpret_cast<const uint8_t*>(page + GUESS_BYTES);
    const int32_t* scale = reinterpret_cast<const int32_t*>(page + SCALE_AT);
    const int32_t mean = scale[0], per_eighth = (8 << 16) / (scale[1] > 0 ? scale[1] : 1);
    started.begin_and_wait(1);
    for (uint32_t c = core; c < COLUMNS; c += PREDICT_CORES) {
        cb_wait_front(CB_LOG, 1);
        invalidate_l1_cache();
        const uint32_t tile = get_read_ptr(CB_LOG);
        volatile tt_l1_ptr uint32_t* slot = words(out);
        int32_t sum = 0, deviation = 0;
        for (uint32_t pair = 0; pair < 16; ++pair) {  // two experts a word
            const uint32_t* logits = reinterpret_cast<const uint32_t*>(tile + pair / 8 * FACE_BF16) + pair % 8;
            int32_t low = -0x8000, high = -0x8000;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t word = logits[r * ROW_BF16 / 4];
                const int32_t a = order(static_cast<int16_t>(word)), b = order(static_cast<int32_t>(word) >> 16);
                low = a > low ? a : low;
                high = b > high ? b : high;
            }
            uint32_t scores = 0;
            for (uint32_t k = 0; k < 2; ++k) {
                const int32_t value = fixed(static_cast<uint32_t>(order(k == 0 ? low : high)) & 0xFFFF),
                              off = value - mean;
                sum += value;
                deviation += off < 0 ? -off : off;
                const uint32_t given = votes[32 * c + 2 * pair + k];
                int32_t score = (off * per_eighth >> 16) + static_cast<int32_t>((given < 32 ? given : 32) * 3 / 4);
                score = score < 0 ? 0 : score < static_cast<int32_t>(SCORE_BINS) ? score : SCORE_BINS - 1;
                scores |= static_cast<uint32_t>(score) << (8 * k);
            }
            if (pair % 2 == 0) {
                slot[pair / 2] = scores;
            } else {
                slot[pair / 2] = slot[pair / 2] | scores << 16;
            }
        }
        slot[SLOT_SUM] = static_cast<uint32_t>(sum);
        slot[SLOT_DEVIATION] = static_cast<uint32_t>(deviation);
        slot[SLOT_MARK] = MARK;
        settle(out + SLOT_MARK * 4);
        cb_pop_front(CB_LOG, 1);
        noc_async_write(
            out,
            get_noc_addr(get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4), land + c * COLUMN_SLOT),
            COLUMN_SLOT);
        noc_async_write_barrier();
    }
    if (core == 0) {
        uint8_t scores[EXPERTS];
        int32_t sum = 0, deviation = 0;
        for (uint32_t c = 0; c < COLUMNS; ++c) {
            volatile tt_l1_ptr uint32_t* slot = words(land + c * COLUMN_SLOT);
            do {
                invalidate_l1_cache();
            } while (slot[SLOT_MARK] != MARK);
            for (uint32_t w = 0; w < 8; ++w) {
                reinterpret_cast<uint32_t*>(scores)[8 * c + w] = slot[w];
            }
            sum += static_cast<int32_t>(slot[SLOT_SUM]);
            deviation += static_cast<int32_t>(slot[SLOT_DEVIATION]);
        }
        uint16_t holders[SCORE_BINS] = {};
        for (uint32_t e = 0; e < EXPERTS; ++e) {
            ++holders[scores[e]];
        }
        choose<SCORE_BINS>(scores, holders, reinterpret_cast<uint32_t*>(page));
        int32_t* next = reinterpret_cast<int32_t*>(page + SCALE_AT);
        next[0] = sum / static_cast<int32_t>(EXPERTS);
        next[1] = deviation / static_cast<int32_t>(EXPERTS);
        fence();
        settle(page + SCALE_AT + 4);
        const uint64_t to = TensorAccessor(guess_args, get_common_arg_val<uint32_t>(0)).get_noc_addr(0);
        noc_async_write(page, to, GUESS_BYTES);
        noc_async_write(page + SCALE_AT, to + SCALE_AT, 64);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
