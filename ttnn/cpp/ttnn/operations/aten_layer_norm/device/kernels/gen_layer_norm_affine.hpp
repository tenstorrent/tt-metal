// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm: load_affine, the one resident copy of weight / bias per core (cb_weight / cb_bias,
// block_width_tiles pages each, page j = tile-column affine_first_tile + j of the tensor). Shared by the two
// dataflow kernels that can own it:
//
//   writer (BRISC)   `affine_early` (no channel attached): every core reads its own copy at kernel start, on the
//                    idle writer RISC and the other NoC, so the operands are resident while the input is still
//                    on the wire -- compute expands the bias in that shadow (expand_bias_block).
//   reader (NCRISC)  every core reads its own copy through a TensorAccessor (behind block 0's input reads).
//                    Used when the operands are not broadcast: width_split_combine (each core its own width
//                    slice) and row_resident below `affine_broadcast_min_cores`.
//   combine (BRISC)  a mixed split (grid fill) under affine_broadcast: the group cores are receivers of the same
//                    channel (receive_affine). They get the whole row of pages and compute skips to its slice.
//   writer (BRISC)   affine_broadcast (row_resident): the operands cross the interleaved boundary ONCE, on
//                    the injector core, which hands its own copies to compute and then multicasts each from its
//                    cb_weight / cb_bias into the same CB on every other core (same allocation, so same
//                    address). The writer owns it because it is idle until normalize_block produces output and
//                    sits on the other NoC: the read and the multicast run beside the input reads instead of
//                    behind them.
//
// Multicast: kernel-lib McastArgs sender / receiver (host ttnn.Mcast). One count of the data-ready counter per
// operand; no ready handshake -- a receiver leaves the landing CB untouched until receive() returns, which is
// the ReceiverPipe's contract for PRE_HANDSHAKE = false.
//
// ROW_MAJOR operands (affine_sticks): the tensor holds one stick of 32 values per width tile instead of a tile.
// A stick is row 0 of its tile, so it is read into the same page and only the pages' row 0 is ever valid --
// which is all compute reads (row broadcast). In a tile the two halves of row 0 are the first rows of faces 0
// and 1: the stick lands at the start of the page (first half in place) and its second half is moved to face 1
// on this RISC (16 values per page). The copy left behind in row 1 of face 0 is never read.
//
// Block-float output (bias_valid_columns != 0: bfloat8_b data, partial width, on the core that holds the last
// width tile): the bias lanes past W are zeroed at load. The padding columns of the output are 0 * w * rstd + b;
// a block-float row shares one exponent, so a loud bias padding value there would requantize the valid
// values next to it. Only the handful of lanes past W in row 0 of the last page are written.
//
// Exactly one kernel per core produces cb_weight / cb_bias (the host gives the operands to one of the two).
// Raw NoC reads: no kernel-lib helper reads tile pages of an interleaved tensor into a CB (op_design.md).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_layer_norm_args.hpp"

namespace gen_layer_norm {

constexpr uint32_t cb_weight = ::aten_layer_norm::cb::WEIGHT;
constexpr uint32_t cb_bias = ::aten_layer_norm::cb::BIAS;

constexpr uint32_t affine_tile_rows = 32;    // rows of a tile = sticks' worth of bytes per page
constexpr uint32_t affine_face_values = 16;  // values of a tile row held by one face
constexpr uint32_t affine_face_rows = 16;
constexpr uint32_t affine_faces = 4;
// A block-float tile (bfloat8_b weight / bias): one shared-exponent byte per face row (faces x 16 rows), then
// one byte per value, face after face.
constexpr uint32_t block_float_exponent_bytes = affine_faces * affine_face_rows;

template <uint32_t cb_affine>
constexpr bool affine_block_float() {
    return get_dataformat(cb_affine) == DataFormat::Bfp8_b;
}

// Bytes of one page of the operand's tensor: a tile, or (affine_sticks) one stick = one row of a tile.
template <uint32_t cb_affine, bool affine_sticks>
constexpr uint32_t affine_page_bytes() {
    return affine_sticks ? get_tile_size(cb_affine) / affine_tile_rows : get_tile_size(cb_affine);
}

// Bytes of a page that are read. Compute takes the operand by a row broadcast, so only row 0 of a tile page is
// ever looked at: the first rows of faces 0 and 1, i.e. the page up to the end of face 1's first row (face 0 +
// 16 values). The rest of the page is never fetched (`affine_row0_read`; GLN_AFFINE_WHOLE_PAGES, a profiling
// build define never set by the op, reads whole pages again). A stick is read whole.
// whole_tiles (aten_layer_norm Refinement 5: normalized_shape over k >= 2 dims): weight / bias have the group's shape
// and compute reads every element of a tile -- whole pages.
template <uint32_t cb_affine, bool affine_sticks, bool whole_tiles = false>
constexpr uint32_t affine_read_bytes() {
    if constexpr (whole_tiles) {
        return affine_page_bytes<cb_affine, affine_sticks>();
    }
#ifdef GLN_AFFINE_WHOLE_PAGES
    return affine_page_bytes<cb_affine, affine_sticks>();
#else
    constexpr uint32_t tile_bytes = get_tile_size(cb_affine);
    if constexpr (affine_block_float<cb_affine>()) {
        // The exponent section, face 0's values and the first row of face 1's.
        constexpr uint32_t face_values = affine_face_rows * affine_face_values;
        return block_float_exponent_bytes + face_values + affine_face_values;
    }
    constexpr uint32_t face_bytes = tile_bytes / affine_faces;
    return affine_sticks ? tile_bytes / affine_tile_rows : face_bytes + face_bytes / affine_face_rows;
#endif
}

// Read one operand from its tensor and hand it to compute. The issue order is rotated per core
// (affine_rotation) when every core reads the same pages. Returns the L1 address of the copy (compute reads
// the CB in place and never pops it). The caller pushes the pages once the copy is final.
template <uint32_t cb_affine, bool affine_sticks, bool whole_tiles, typename Accessor>
FORCE_INLINE uint32_t read_affine_operand(
    const Accessor& accessor, uint32_t block_width_tiles, uint32_t affine_rotation, uint32_t affine_first_tile) {
    static_assert(!(whole_tiles && affine_sticks), "an operand of the group's shape is a TILE tensor");
    constexpr uint32_t tile_bytes = get_tile_size(cb_affine);
    constexpr uint32_t page_bytes = affine_page_bytes<cb_affine, affine_sticks>();
    constexpr uint32_t read_bytes = affine_read_bytes<cb_affine, affine_sticks, whole_tiles>();
    cb_reserve_back(cb_affine, block_width_tiles);
    const uint32_t l1_addr = get_write_ptr(cb_affine);
    uint32_t column = affine_rotation;
    for (uint32_t issued = 0; issued < block_width_tiles; ++issued) {
        noc_async_read(accessor.get_noc_addr(affine_first_tile + column), l1_addr + column * tile_bytes, read_bytes);
        column = (column + 1 == block_width_tiles) ? 0 : column + 1;
    }
    noc_async_read_barrier();
    if constexpr (affine_sticks) {
        // Second half of every stick -> row 0 of face 1.
        constexpr uint32_t half_words = page_bytes / 2 / sizeof(uint32_t);
        constexpr uint32_t face_words = half_words * affine_face_rows;
        for (uint32_t page = 0; page < block_width_tiles; ++page) {
            volatile tt_l1_ptr uint32_t* row0 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr + page * tile_bytes);
            for (uint32_t word = 0; word < half_words; ++word) {
                row0[face_words + word] = row0[half_words + word];
            }
        }
    }
    return l1_addr;
}

// Zero the lanes [valid_columns, 32) of row 0 of one page (a tile whose row 0 carries the operand).
template <uint32_t cb_affine>
FORCE_INLINE void zero_row0_tail(uint32_t page_l1_addr, uint32_t valid_columns) {
    constexpr uint32_t value_bytes = get_tile_size(cb_affine) / (affine_tile_rows * affine_tile_rows);
    constexpr uint32_t face_1_first_value = affine_face_values * affine_face_rows;
    static_assert(
        affine_block_float<cb_affine>() || value_bytes == sizeof(uint16_t) || value_bytes == sizeof(uint32_t));
    for (uint32_t column = valid_columns; column < affine_tile_rows; ++column) {
        const uint32_t value =
            column < affine_face_values ? column : face_1_first_value + (column - affine_face_values);
        if constexpr (affine_block_float<cb_affine>()) {
            // A zero mantissa byte is the value 0 whatever the row's exponent.
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(page_l1_addr)[block_float_exponent_bytes + value] = 0;
        } else if constexpr (value_bytes == sizeof(uint16_t)) {
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page_l1_addr)[value] = 0;
        } else {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page_l1_addr)[value] = 0;
        }
    }
}

// Receiver of the broadcast: the injector's multicast lands in this core's copy. `operand_round` = position
// of the operand among the broadcast ones (the data-ready count to wait for).
template <uint32_t cb_affine, typename Receiver>
FORCE_INLINE void receive_affine_operand(Receiver& receiver, uint32_t block_width_tiles, uint32_t operand_round) {
    cb_reserve_back(cb_affine, block_width_tiles);
    receiver.receive(operand_round);
    cb_push_back(cb_affine, block_width_tiles);
}

// Receiver side of the broadcast: the broadcast operands (has_weight / has_bias), `affine_tiles` pages each
// (the pages the injector sends). The rounds are absolute counts, so a kernel with other work to interleave
// may take the operands in separate calls (take_weight / take_bias) -- in the order they are sent.
template <bool has_weight, bool has_bias, typename Mcast, bool take_weight = true, bool take_bias = true>
FORCE_INLINE void receive_affine(const Mcast& mcast, Noc& noc, uint32_t affine_tiles) {
    constexpr uint32_t weight_round = 0;
    constexpr uint32_t bias_round = has_weight ? 1 : 0;
    auto receiver = mcast.receiver(noc);
    if constexpr (has_weight && take_weight) {
        receive_affine_operand<cb_weight>(receiver, affine_tiles, weight_round);
    }
    if constexpr (has_bias && take_bias) {
        receive_affine_operand<cb_bias>(receiver, affine_tiles, bias_round);
    }
}

// Read both operands from their tensors into cb_weight / cb_bias and push them (the copy every core -- or the
// injector -- hands to its own compute). Returns the L1 addresses through weight_l1 / bias_l1.
template <
    bool has_weight,
    bool has_bias,
    bool affine_sticks,
    uint32_t bias_valid_columns,
    bool whole_tiles,
    typename WeightArgs,
    typename BiasArgs>
FORCE_INLINE void read_affine_operands(
    const WeightArgs& weight_args,
    uint32_t weight_addr,
    const BiasArgs& bias_args,
    uint32_t bias_addr,
    uint32_t block_width_tiles,
    uint32_t affine_rotation,
    uint32_t affine_first_tile,
    uint32_t& weight_l1,
    uint32_t& bias_l1) {
    if constexpr (has_weight) {
        const auto weight_accessor =
            TensorAccessor(weight_args, weight_addr, affine_page_bytes<cb_weight, affine_sticks>());
        weight_l1 = read_affine_operand<cb_weight, affine_sticks, whole_tiles>(
            weight_accessor, block_width_tiles, affine_rotation, affine_first_tile);
        cb_push_back(cb_weight, block_width_tiles);
    }
    if constexpr (has_bias) {
        const auto bias_accessor = TensorAccessor(bias_args, bias_addr, affine_page_bytes<cb_bias, affine_sticks>());
        bias_l1 = read_affine_operand<cb_bias, affine_sticks, whole_tiles>(
            bias_accessor, block_width_tiles, affine_rotation, affine_first_tile);
        if constexpr (bias_valid_columns != 0) {
            zero_row0_tail<cb_bias>(bias_l1 + (block_width_tiles - 1) * get_tile_size(cb_bias), bias_valid_columns);
        }
        cb_push_back(cb_bias, block_width_tiles);
    }
}

// load_affine. `Mcast` is the kernel's decoded channel: absent -> this core reads its own copies.
// `bias_valid_columns`: 0, or the valid columns of the last width tile when the bias lanes past them must be 0.
// `whole_tiles`: the operands are read as whole tiles (affine_read_bytes); the multicast always sends whole pages.
template <
    bool has_weight,
    bool has_bias,
    bool affine_sticks,
    uint32_t bias_valid_columns,
    bool whole_tiles,
    typename Mcast,
    typename WeightArgs,
    typename BiasArgs>
FORCE_INLINE void load_affine(
    const Mcast& mcast,
    const WeightArgs& weight_args,
    uint32_t weight_addr,
    const BiasArgs& bias_args,
    uint32_t bias_addr,
    uint32_t block_width_tiles,
    uint32_t affine_rotation,
    uint32_t affine_first_tile) {
    [[maybe_unused]] uint32_t weight_l1 = 0;
    [[maybe_unused]] uint32_t bias_l1 = 0;
    const auto read_operands = [&]() {
        MaybeDeviceZoneScope("W-aff-read");
        read_affine_operands<has_weight, has_bias, affine_sticks, bias_valid_columns, whole_tiles>(
            weight_args,
            weight_addr,
            bias_args,
            bias_addr,
            block_width_tiles,
            affine_rotation,
            affine_first_tile,
            weight_l1,
            bias_l1);
    };
    if constexpr (Mcast::active && (has_weight || has_bias)) {
        Noc noc;
        // The channel may span several writer kernels (the NoC swap of the grid's right-hand columns), so a kernel
        // without the injector has no sender pipe and one holding only the injector no receiver pipe: each side is
        // compiled only where the placement has it.
        if constexpr (!Mcast::sender_available) {
            if constexpr (Mcast::receiver_available) {
                MaybeDeviceZoneScope("W-aff-recv");
                receive_affine<has_weight, has_bias, Mcast>(mcast, noc, block_width_tiles);
            }
        } else if (mcast.can_send()) {
            // Injector: its own compute gets both copies first; the multicasts only read them.
            read_operands();
            MaybeDeviceZoneScope("W-aff-mcast");
            auto sender = mcast.sender(noc);
            if constexpr (has_weight) {
                sender.send(weight_l1, weight_l1, block_width_tiles * get_tile_size(cb_weight));
            }
            if constexpr (has_bias) {
                sender.send(bias_l1, bias_l1, block_width_tiles * get_tile_size(cb_bias));
            }
        } else {
            if constexpr (Mcast::receiver_available) {
                MaybeDeviceZoneScope("W-aff-recv");
                receive_affine<has_weight, has_bias, Mcast>(mcast, noc, block_width_tiles);
            }
        }
    } else {
        read_operands();
    }
}

// The packed affine broadcast (aten_layer_norm Perf 1; writer CT arg packed_affine_broadcast): the PACKED affine tiles
// cross the multicast instead of weight / bias. Measured (Blackhole p150b, perf_experiments/affine_early): the
// whole-page broadcast moved 2 x Wt x 2 KB of which compute reads 64 B per page, twice over for a two-rectangle core
// line, at ~12-14 GB/s (11.8 us for Wt = 40 on 64 cores); the packed one moves ceil(Wt / 2) tiles (3.7 us) and only one
// core runs pack_affine. Injector: reads weight / bias (row 0 of each page) and hands them to its own compute, which
// runs pack_affine at kernel start (ahead of its first statistics); this RISC waits until compute has pushed the packed
// tiles into cb_affine_packed -- a read-only look at the CB's received counter, never a pop: compute is the CB's only
// consumer
// -- and multicasts them into cb_affine_packed of every receiver (same allocation, same address).
// Receivers: the writer is the producer of cb_affine_packed (reserve, receive, push); compute never runs pack_affine
// and never sees cb_weight / cb_bias. Bytes on the multicast: ceil(Wt / 2) packed tiles instead of 2 x Wt whole pages.
constexpr uint32_t cb_affine_packed = ::aten_layer_norm::cb::AFFINE_PACKED;

template <
    bool has_weight,
    bool has_bias,
    bool affine_sticks,
    uint32_t bias_valid_columns,
    typename Mcast,
    typename WeightArgs,
    typename BiasArgs>
FORCE_INLINE void load_affine_packed(
    const Mcast& mcast,
    const WeightArgs& weight_args,
    uint32_t weight_addr,
    const BiasArgs& bias_args,
    uint32_t bias_addr,
    uint32_t block_width_tiles) {
    if constexpr (Mcast::active && (has_weight || has_bias) && !affine_sticks) {  // (the host's gate)
        const uint32_t packed_tiles = (block_width_tiles + 1) / 2;
        constexpr uint32_t packed_tile_bytes = get_tile_size(cb_affine_packed);
        Noc noc;
        // (a kernel of the channel compiles only the side its cores have: see load_affine)
        bool sends = false;
        if constexpr (Mcast::sender_available) {
            sends = mcast.can_send();
        }
        if (sends) {
            if constexpr (Mcast::sender_available) {
                // The consumer (compute) cannot pop before it has packed, which needs the operands pushed below.
                const uint32_t acked_at_start = get_cb_tiles_acked_ptr(cb_affine_packed)[0];
                [[maybe_unused]] uint32_t weight_l1 = 0, bias_l1 = 0;
                {
                    MaybeDeviceZoneScope("W-aff-read");
                    read_affine_operands<has_weight, has_bias, affine_sticks, bias_valid_columns, false>(
                        weight_args, weight_addr, bias_args, bias_addr, block_width_tiles, 0, 0, weight_l1, bias_l1);
                }
                {
                    MaybeDeviceZoneScope("W-aff-pack-wait");
                    const uintptr_t received_ptr = (uintptr_t)get_cb_tiles_received_ptr(cb_affine_packed);
                    while (static_cast<uint16_t>(static_cast<uint16_t>(reg_read(received_ptr)) - acked_at_start) <
                           packed_tiles) {
                    }
                }
                const uint32_t packed_l1 =
                    get_read_ptr(cb_affine_packed);  // the CB's base: nothing popped on this RISC
                MaybeDeviceZoneScope("W-aff-mcast");
                auto sender = mcast.sender(noc);
                sender.send(packed_l1, packed_l1, packed_tiles * packed_tile_bytes);
            }
        } else {
            if constexpr (Mcast::receiver_available) {
                MaybeDeviceZoneScope("W-aff-recv");
                auto receiver = mcast.receiver(noc);
                cb_reserve_back(cb_affine_packed, packed_tiles);
                receiver.receive(0);
                cb_push_back(cb_affine_packed, packed_tiles);
            }
        }
    }
}

// The channel type of a kernel that never broadcasts (the reader).
struct NoAffineMcast {
    static constexpr bool active = false;
};

}  // namespace gen_layer_norm
