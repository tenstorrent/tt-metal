// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The hub of IN's gather program when the embedding table is held ONCE on the mesh, sharded by token id
// (fused/model/ends_fused.py EndsIn(sharded=True)): chip c holds the rows of tokens [c V / 32, (c + 1) V / 32) in its
// DRAM (one page a token, as the replicated table had). The pass's 8 token rows are brought to the root with the
// layer transport as it is (fused/layer_common/transport.py: the broadcast and the two-stage reduce of the MLP
// program, its sender, reduce and sum kernels unchanged):
//
//   root     reads the fed-back ids and the forced ids (two 64-byte DRAM pages; a forced id with bit 31 set wins; an
//            id outside the table reads token 0), writes the 8 token ids to the sender's staging and makes the
//            broadcast op ready: 64 bytes into the first words of every chip's partial buffer.
//   every chip (the root too): waits (bounded) for the ids; then fills its partial, 8 slots of one table row each:
//            slot r is the table row of token r when this chip holds it (one DRAM read), else zeros (DRAM reads of
//            the constants tensor's zero pages); hands the partial to the reduce (hy4l::feed_reduce).
// The reduce's sum over the chips of slot r is then token r's row plus zeros: the row itself, bit for bit (BFloat16
// values added in Float32 and rounded back; the table holds no zero, no subnormal and nothing that is not finite).
// With 8 reduce cores a part of the payload is one slot: the root's reduce core r writes token row r's two halves to
// the two site cores that spread them into F (kernels/ends_in.cpp HY4_IN_LOCAL, the program behind this one).
//
// Data movement only. Waits: the bounded wait for the ids (hy4l::wait_word: a status code and on with whatever the
// buffer holds), its own NoC barriers. Nothing waits for this kernel but the reduce (through feed_reduce, as for
// every layer hub).
//
// Compile-time args: the table's, the id tensors' and the constants' TensorAccessorArgs, then ROW_BYTES (a table
//   page), VOCAB, ROWS.
// Runtime args: 0 is_root; 1 sender NoC x | y << 16, 2 staging address, 3 ready word address, 4 the broadcast op's
//   ready bit; 5 ids address, 6 forced ids address (the root's DRAM); 7 the partial's address (this core's L1: ROWS
//   slots of ROW_BYTES; its first 64 bytes are where the ids land); 8 this chip's table address, 9 its first token,
//   10 its tokens; 11 the constants' address; 12 the index of a scratch buffer of 256 bytes on this core (the root's
//   id pages: fed back, forced, resolved);
//   then hy4l::feed_reduce's arguments.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "layer_common.hpp"

void kernel_main() {
    constexpr auto table_args = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto const_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = const_args.next_compile_time_args_offset();
    constexpr uint32_t row_bytes = get_compile_time_arg_val(base + 0);
    constexpr uint32_t vocab = get_compile_time_arg_val(base + 1);
    constexpr uint32_t rows = get_compile_time_arg_val(base + 2);
    constexpr uint32_t PAGE = 4096;
    constexpr uint32_t IDS = 64;
    static_assert(row_bytes % PAGE == 0 && rows <= 8, "a slot is whole zero pages; 8 ids in a 64-byte page");

    hy4l::stamp(0);
    volatile tt_l1_ptr uint32_t* runs = hy4l::word(hy4l::W_RUNS);
    runs[0] = runs[0] + 1;
    const uint32_t partial = get_arg_val<uint32_t>(7);
    if (get_arg_val<uint32_t>(0)) {
        // the root: the pass's token ids to every chip
        const uint32_t scratch = (get_write_ptr(get_arg_val<uint32_t>(12)) + 63u) & ~63u;
        const auto ids = TensorAccessor(ids_args, get_arg_val<uint32_t>(5), IDS);
        const auto forced = TensorAccessor(ids_args, get_arg_val<uint32_t>(6), IDS);
        noc_async_read(ids.get_noc_addr(0), scratch, IDS);
        noc_async_read(forced.get_noc_addr(0), scratch + IDS, IDS);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        for (uint32_t r = 0; r < 16; ++r) {
            uint32_t token = 0;
            if (r < rows) {
                const uint32_t force = words[16 + r];
                token = (force >> 31) ? (force & 0x7FFFFFFFu) : words[r];
                if (token >= vocab) {
                    token = 0;
                }
            }
            words[32 + r] = token;
        }
        const uint32_t sender = get_arg_val<uint32_t>(1);
        const uint32_t sx = sender & 0xFFFF;
        const uint32_t sy = sender >> 16;
        noc_async_write(scratch + 2 * IDS, get_noc_addr(sx, sy, get_arg_val<uint32_t>(2)), IDS);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(sx, sy, get_arg_val<uint32_t>(3)), get_arg_val<uint32_t>(4));
        noc_async_atomic_barrier();
    }
    if (hy4l::wait_word(hy4l::W_X, 1, hy4l::ST_X)) {
        hy4l::take_word(hy4l::W_X, 1);
    }
    hy4l::stamp(1);
    invalidate_l1_cache();
    uint32_t tokens[8];
    {
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(partial);
        for (uint32_t r = 0; r < rows; ++r) {
            tokens[r] = landed[r];
        }
    }
    const auto table = TensorAccessor(table_args, get_arg_val<uint32_t>(8), row_bytes);
    const auto consts = TensorAccessor(const_args, get_arg_val<uint32_t>(11), PAGE);
    const uint32_t first = get_arg_val<uint32_t>(9);
    const uint32_t mine = get_arg_val<uint32_t>(10);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t slot = partial + r * row_bytes;
        const uint32_t local = tokens[r] - first;  // (unsigned: a token below this chip's first wraps far above)
        if (local < mine) {
            noc_async_read(table.get_noc_addr(local), slot, row_bytes);
        } else {
            for (uint32_t p = 0; p < row_bytes / PAGE; ++p) {
                noc_async_read(consts.get_noc_addr(p), slot + p * PAGE, PAGE);
            }
        }
    }
    noc_async_read_barrier();
    hy4l::stamp(2);
    hy4l::feed_reduce(13, partial);
    volatile tt_l1_ptr uint32_t* fed = hy4l::word(hy4l::W_FED);
    fed[0] = fed[0] + 1;
    hy4l::stamp(3);
}
