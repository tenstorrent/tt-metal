// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// NEW (b2-embhead): the transposed-reduce greedy tail's last program.  Stock ops already produced, from the transposed logits
// [V, 32 users] viewed as [G, V/G, 32], the per-group maxima m1 (bf16 TILE [G,1,1,32]; user u = row 0, column u of tile g).
// One core per user u: (1) read lane u of row 0 of the G tiles of m1, pick the maximum key and the FIRST group g* holding it
// (sign-magnitude key, zeros canonicalized, as scan.cpp); (2) read row u of the group_tiles tiles of group g* from the ORIGINAL
// logits (bf16 TILE [1,1,rows,V]) and take the first element equal to that maximum: the lowest id among ties, as ttnn.argmax;
// (3) write the 64-byte packed row [max as fp32 | float(local id) | 14 zeros] to page u of the fp32 ROW_MAJOR packed tensor
// (the same candidate format as merge.cpp with packed_lanes = 16).
// Named compile-time args: cb_stage, groups, group_tiles.  Compile-time args: TensorAccessorArgs(logits), (m1), (packed).
// Runtime args: 0 logits addr, 1 m1 addr, 2 packed addr, 3 row (user).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t groups = get_named_compile_time_arg_val("groups");
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr uint32_t grain_bytes = 64, face_bytes = 512, face_row_bytes = 32, lanes_per_tile = 32;
constexpr uint32_t stage_logits = groups * grain_bytes;                       // after the m1 grains (one 64-byte grain per group)
constexpr uint32_t stage_out = stage_logits + 2 * grain_bytes * group_tiles;  // the packed row

FORCE_INLINE uint16_t canonical(uint16_t bits) { return (bits & 0x7FFFu) ? bits : uint16_t(0); }
FORCE_INLINE uint32_t key_of(uint16_t bits) { return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u); }

void kernel_main() {
    constexpr auto logits_args = TensorAccessorArgs<0>();
    constexpr auto m1_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto packed_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();
    const auto logits = TensorAccessor(logits_args, get_arg_val<uint32_t>(0));
    const auto m1 = TensorAccessor(m1_args, get_arg_val<uint32_t>(1));
    const auto packed = TensorAccessor(packed_args, get_arg_val<uint32_t>(2));
    const uint32_t user = get_arg_val<uint32_t>(3);

    const Noc noc;
    DataflowBuffer stage(cb_stage);
    stage.reserve_back(1);
    const uint32_t base = stage.get_write_ptr();
    CoreLocalMem<volatile uint16_t> halves(base);

    // (1) lane u of row 0 of m1 tile g: face 0 (u < 16) or face 1, row 0 = the first 32 bytes of that face's first grain
    const uint32_t m1_face_offset = (user >> 4) * face_bytes;
    for (uint32_t g = 0; g < groups; ++g) {
        noc.async_read(
            m1, stage, grain_bytes, {.page_id = g, .offset_bytes = m1_face_offset}, {.offset_bytes = grain_bytes * g});
    }
    noc.async_read_barrier();
    uint32_t best_key = 0, best_group = 0;
    uint16_t best_bits = 0;
    for (uint32_t g = 0; g < groups; ++g) {
        const uint16_t bits = canonical(halves[(grain_bytes / 2) * g + (user & 15)]);
        const uint32_t key = key_of(bits);
        if (g == 0 || key > best_key) {
            best_key = key;
            best_bits = bits;
            best_group = g;
        }
    }

    // (2) row `user` of the group's tiles: the two 64-byte grains holding that row of faces (user >> 4) * 2 and + 1 land at
    // 128 t and 128 t + 64; an odd row sits 32 bytes into its grain
    const uint32_t left_face_offset = ((user >> 4) << 1) * face_bytes;
    const uint32_t row_bytes = (user & 15) * face_row_bytes;
    const uint32_t grain_offset = row_bytes & ~(grain_bytes - 1);
    const uint32_t in_grain = (row_bytes & (grain_bytes - 1)) / 2;  // half-words into the grain: 0 or 16
    const uint32_t first_tile = best_group * group_tiles;
    for (uint32_t t = 0; t < group_tiles; ++t) {
        noc.async_read(
            logits,
            stage,
            grain_bytes,
            {.page_id = first_tile + t, .offset_bytes = left_face_offset + grain_offset},
            {.offset_bytes = stage_logits + 2 * grain_bytes * t});
        noc.async_read(
            logits,
            stage,
            grain_bytes,
            {.page_id = first_tile + t, .offset_bytes = left_face_offset + face_bytes + grain_offset},
            {.offset_bytes = stage_logits + 2 * grain_bytes * t + grain_bytes});
    }
    noc.async_read_barrier();
    uint32_t best_id = 0;
    bool found = false;
    CoreLocalMem<volatile uint16_t> row(base + stage_logits);
    for (uint32_t t = 0; t < group_tiles && !found; ++t) {
        for (uint32_t lane = 0; lane < lanes_per_tile; ++lane) {
            // lanes 0..15 in the even face, 16..31 in the odd face (one grain = 32 half-words further on)
            const uint16_t bits = canonical(row[64 * t + in_grain + (lane < 16 ? lane : 32 + (lane - 16))]);
            if (bits == best_bits) {
                best_id = (first_tile + t) * lanes_per_tile + lane;
                found = true;
                break;
            }
        }
    }

    // (3) the packed row
    CoreLocalMem<volatile uint32_t> out(base + stage_out);
    out[0] = static_cast<uint32_t>(best_bits) << 16;  // the bf16 maximum widened to fp32 (exact)
    union {
        float value;
        uint32_t word;
    } id_fp32;
    id_fp32.value = static_cast<float>(best_id);  // exact below 2^24 (soft-float int -> fp32), as merge.cpp
    out[1] = id_fp32.word;
    for (uint32_t i = 2; i < 16; ++i) {
        out[i] = 0;
    }
    noc.async_write(stage, packed, grain_bytes, {.offset_bytes = stage_out}, {.page_id = user, .offset_bytes = 0});
    noc.async_write_barrier();
    stage.push_back(1);
}
