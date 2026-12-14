// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The data-movement kernel of a chain core of X4 in its four-link form (fused/layer_attn/program.py
// AttnLayer(x4="quad"); attn_x4q_coord.cpp says what goes where, attn_x4q_compute.cpp what a chain is). One source
// for the three kinds of chain core; its lengths are compile-time arguments, everything else runtime arguments.
//
//   local     wait (bounded) for this core's local word to reach `local need` (0: no wait) and take it off; tell up
//             to two other cores (their local word + 1). Then, per pass, the local partial is read from where the
//             arguments say (+ pass * partial bytes) into cb_local
//   inputs    per pass, in the ORDER OF THE ARGUMENTS (one fixed sequence of merges on every replay): wait (bounded)
//             for the input's bit in one of this core's mask words, read its partial (+ pass * partial bytes) from
//             its landing and deliver it to the merge kernel. EXACTLY `inputs` partials are delivered per pass in
//             every outcome: when a wait has run out the partials still missing are delivered as the buffer holds
//             them (a compute kernel left waiting cannot be recovered), and the code is in the status word
//   output    not final: the pass's result [max / sum tile | 16 O tiles] goes to the pass's destination (a stage-2
//             staging slot on the sender core, or the local landing of a final core), then the pass's count
//             (0xFFFFFFFF: none). A chain without inputs passes the local partial on without the merge kernel.
//             final: the sink peer is built here from 8 arguments (attn_merge_dm.cpp HY4A_SINK_ARGS); the
//             normalised result (16 O tiles, rows = (user of the quad, head)) goes to the final landing of the
//             quad's 4 user cores, then their final word + 1
//   scatter   (the merge cores, compile-time) after the chain: wait (bounded) for this core's final word, then the
//             rows of user u in the final landing go into the post hub's x buffer ([8 users, 32] tiles per head:
//             row u of each), 32 B at a time, and A_CTX is counted there (as attn_merge_dm.cpp's output step)
//
// Stamps (HY4L_TIMING): 0 start, 1 local complete, 2 the chain's last output written, 15 ctx written (scatter).
//
// Compile-time args: passes, inputs, final, scatter, cb_local_ms, cb_local_o, cb_out_ms, cb_out_o, cb_sink,
// cb_final, cb_in.
// Runtime args: local need, local source core (NoC x | y << 16), local source address, two cores to tell (0xFFFFFFFF:
// none), post hub core, ctx address there, user, final landing address (the same on every merge core), then per
// pass (2 slots): destination core, destination address, count core (0xFFFFFFFF: none), count word address; then
// the 4 final destinations (cores; 0xFFFFFFFF: none), the 8 sink words, then per input: mask word | bit << 8, its
// landing core, its landing address.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#include "attn_common.hpp"

constexpr uint32_t passes = get_compile_time_arg_val(0);
constexpr uint32_t inputs = get_compile_time_arg_val(1);
constexpr bool final_chain = get_compile_time_arg_val(2) != 0;
constexpr bool scatter = get_compile_time_arg_val(3) != 0;
constexpr uint32_t cb_local_ms = get_compile_time_arg_val(4);
constexpr uint32_t cb_local_o = get_compile_time_arg_val(5);
constexpr uint32_t cb_out_ms = get_compile_time_arg_val(6);
constexpr uint32_t cb_out_o = get_compile_time_arg_val(7);
constexpr uint32_t cb_sink = get_compile_time_arg_val(8);
constexpr uint32_t cb_final = get_compile_time_arg_val(9);
constexpr uint32_t cb_in = get_compile_time_arg_val(10);
static_assert(passes >= 1 && passes <= 2, "a chain core has one or two passes");

namespace {
constexpr uint32_t TINY = 512;  // one [8, 32] BF16 tile
constexpr uint32_t O_TILES = 16;
constexpr uint32_t PART_TILES = 1 + O_TILES;
constexpr uint32_t PART_BYTES = PART_TILES * TINY;  // 8,704
constexpr uint32_t PIECE = 32;                      // one row of a face
constexpr uint32_t ABSENT = 0xFFFFFFFFu;
constexpr uint32_t A_FIN = hy4a::A_CTX;  // (a merge core's word 10: the post hub alone counts ctx in its own)
constexpr uint32_t ARG_NEED = 0, ARG_LOCAL = 1, ARG_TELL = 3, ARG_HUB = 5, ARG_USER = 7, ARG_FIN = 8;
constexpr uint32_t ARG_PASS = 9, PASS_ARGS = 4, ARG_FINAL = ARG_PASS + 2 * PASS_ARGS, FINALS = 4;
constexpr uint32_t ARG_SINK = ARG_FINAL + FINALS, ARG_IN = ARG_SINK + 8, IN_ARGS = 3;

FORCE_INLINE uint64_t core_addr(uint32_t core, uint32_t address) {
    return get_noc_addr(core & 0xFFFF, core >> 16, address);
}

// Wait for `pages` pages of the merge kernel's output, bounded.
inline bool wait_pages(uint32_t cb, uint32_t pages) {
    for (uint32_t polls = 0; polls < HY4L_WAIT_LIMIT; ++polls) {
        if (cb_pages_available_at_front(cb, pages)) {
            return true;
        }
    }
    return false;
}
}  // namespace

void kernel_main() {
    hy4l::stamp(0);
    if constexpr (final_chain) {
        // the sink peer: max = the row's head's sink / scale, sum = 1, O = 0 (attn_merge_dm.cpp HY4A_SINK_ARGS)
        cb_reserve_back(cb_sink, PART_TILES);
        Noc noc;
        experimental::CB sink(cb_sink);
        noc.async_write_zeros(sink, O_TILES * TINY, {.offset_bytes = TINY});
        volatile tt_l1_ptr uint32_t* peer = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sink));
        for (uint32_t i = 0; i < TINY / 4; ++i) {
            peer[i] = 0;
        }
        for (uint32_t h = 0; h < 8; ++h) {
            peer[8 * h] = (get_arg_val<uint32_t>(ARG_SINK + h) & 0xFFFFu) | (0x3F80u << 16);
        }
        noc.write_zeros_l1_barrier();
        cb_push_back(cb_sink, PART_TILES);
    }

    // the local partial(s)
    const uint32_t need = get_arg_val<uint32_t>(ARG_NEED);
    if (need != 0 && hy4a::wait_word(hy4a::A_LOCAL, need, hy4a::ST_LOCAL)) {
        hy4a::take_word(hy4a::A_LOCAL, need);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t core = get_arg_val<uint32_t>(ARG_TELL + i);
        if (core != ABSENT) {
            noc_semaphore_inc(core_addr(core, hy4a::word_addr(hy4a::A_LOCAL)), 1);
        }
    }
    noc_async_atomic_barrier();
    hy4l::stamp(1);

    const uint32_t local_core = get_arg_val<uint32_t>(ARG_LOCAL);
    const uint32_t local_address = get_arg_val<uint32_t>(ARG_LOCAL + 1);
    uint32_t seen_bits[2] = {0, 0};  // the bits taken from A_COLMASK / A_ROWMASK
    bool gave_up = false;
    for (uint32_t p = 0; p < passes; ++p) {
        const uint32_t dst_core = get_arg_val<uint32_t>(ARG_PASS + PASS_ARGS * p);
        const uint32_t dst_address = get_arg_val<uint32_t>(ARG_PASS + PASS_ARGS * p + 1);
        const uint32_t count_core = get_arg_val<uint32_t>(ARG_PASS + PASS_ARGS * p + 2);
        const uint32_t count_word = get_arg_val<uint32_t>(ARG_PASS + PASS_ARGS * p + 3);
        cb_reserve_back(cb_local_ms, 1);
        cb_reserve_back(cb_local_o, O_TILES);
        const uint32_t local_ms = get_write_ptr(cb_local_ms);
        const uint32_t local_o = get_write_ptr(cb_local_o);
        noc_async_read(core_addr(local_core, local_address + p * PART_BYTES), local_ms, TINY);
        noc_async_read(core_addr(local_core, local_address + p * PART_BYTES + TINY), local_o, O_TILES * TINY);
        noc_async_read_barrier();
        if constexpr (inputs == 0 && !final_chain) {
            // no partner: the local partial is the pass's result (the buffers were its scratch: nothing is pushed)
            if (dst_core != ABSENT) {
                noc_async_write(local_ms, core_addr(dst_core, dst_address), TINY);
                noc_async_write(local_o, core_addr(dst_core, dst_address + TINY), O_TILES * TINY);
                noc_async_write_barrier();
            }
        } else {
            cb_push_back(cb_local_ms, 1);
            cb_push_back(cb_local_o, O_TILES);
            for (uint32_t i = 0; i < inputs; ++i) {
                const uint32_t where = get_arg_val<uint32_t>(ARG_IN + IN_ARGS * i);
                const uint32_t w = where & 0xFFu;
                const uint32_t bit = (where >> 8) & 0x1Fu;
                bool there = false;
                for (uint32_t polls = 0; !gave_up && polls < HY4L_WAIT_LIMIT; ++polls) {
                    invalidate_l1_cache();
                    if ((hy4a::word(w)[0] >> bit) & 1u) {
                        there = true;
                        break;
                    }
                }
                cb_reserve_back(cb_in, PART_TILES);
                if (there) {
                    noc_async_read(
                        core_addr(
                            get_arg_val<uint32_t>(ARG_IN + IN_ARGS * i + 1),
                            get_arg_val<uint32_t>(ARG_IN + IN_ARGS * i + 2) + p * PART_BYTES),
                        get_write_ptr(cb_in),
                        PART_BYTES);
                    noc_async_read_barrier();
                    if (p + 1 == passes) {
                        seen_bits[w == hy4a::A_COLMASK ? 0 : 1] |= 1u << bit;
                    }
                } else if (!gave_up) {
                    gave_up = true;
                    hy4a::fail(w == hy4a::A_COLMASK ? hy4a::ST_COL : hy4a::ST_ROW, (p << 16) | (i << 8) | bit);
                }
                cb_push_back(cb_in, PART_TILES);
            }
            if constexpr (final_chain) {
                const bool merged = wait_pages(cb_final, O_TILES);
                if (!merged) {
                    hy4a::fail(hy4a::ST_CTX, 0xF1A1);
                }
                const uint32_t result = get_read_ptr(cb_final);
                const uint32_t landing = get_arg_val<uint32_t>(ARG_FIN);
                for (uint32_t d = 0; d < FINALS; ++d) {
                    const uint32_t core = get_arg_val<uint32_t>(ARG_FINAL + d);
                    if (core != ABSENT) {
                        noc_async_write(result, core_addr(core, landing), O_TILES * TINY);
                    }
                }
                noc_async_write_barrier();
                if (merged) {
                    cb_pop_front(cb_final, O_TILES);
                }
                for (uint32_t d = 0; d < FINALS; ++d) {
                    const uint32_t core = get_arg_val<uint32_t>(ARG_FINAL + d);
                    if (core != ABSENT) {
                        noc_semaphore_inc(core_addr(core, hy4a::word_addr(A_FIN)), 1);
                    }
                }
            } else {
                const bool merged = wait_pages(cb_out_ms, 1) && wait_pages(cb_out_o, O_TILES);
                if (!merged) {
                    hy4a::fail(hy4a::ST_ROW, 0xF0A0 | p);
                }
                if (dst_core != ABSENT) {
                    noc_async_write(get_read_ptr(cb_out_ms), core_addr(dst_core, dst_address), TINY);
                    noc_async_write(get_read_ptr(cb_out_o), core_addr(dst_core, dst_address + TINY), O_TILES * TINY);
                    noc_async_write_barrier();
                }
                if (merged) {
                    cb_pop_front(cb_out_ms, 1);
                    cb_pop_front(cb_out_o, O_TILES);
                }
            }
        }
        if (count_core != ABSENT) {
            noc_semaphore_inc(core_addr(count_core, count_word), 1);
        }
        noc_async_atomic_barrier();
    }
    if (seen_bits[0] != 0) {
        hy4a::take_word(hy4a::A_COLMASK, seen_bits[0]);
    }
    if (seen_bits[1] != 0) {
        hy4a::take_word(hy4a::A_ROWMASK, seen_bits[1]);
    }
    hy4l::stamp(2);

    if constexpr (scatter) {
        // this core's user: its two heads' rows of the quad's result, into the post hub's x buffer
        const uint32_t post_hub = get_arg_val<uint32_t>(ARG_HUB);
        const uint32_t ctx = get_arg_val<uint32_t>(ARG_HUB + 1);
        const uint32_t user = get_arg_val<uint32_t>(ARG_USER);
        const uint32_t result = get_arg_val<uint32_t>(ARG_FIN);
        if (hy4a::wait_word(A_FIN, 1, hy4a::ST_CTX)) {
            hy4a::take_word(A_FIN, 1);
        }
        for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t row = 2 * (user % 4) + j;
            for (uint32_t tf = 0; tf < 2 * O_TILES; ++tf) {
                noc_async_write(
                    result + tf * (TINY / 2) + row * PIECE,
                    core_addr(post_hub, ctx + j * O_TILES * TINY + tf * (TINY / 2) + user * PIECE),
                    PIECE);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(core_addr(post_hub, hy4a::word_addr(hy4a::A_CTX)), 1);
        noc_async_atomic_barrier();
        hy4l::stamp(4);
    }
}
