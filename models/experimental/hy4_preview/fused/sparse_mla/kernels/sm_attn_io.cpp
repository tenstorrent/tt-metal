// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Sparse-MLA attention I/O (data movement, on every attention core; core (b, g) is head group g of S-block b).
//   * hands the per-user counts to the attention kernel (cb_ctrl);
//   * fetches the absorbed queries Q(u, g) of every user this S-block has chunks of, and the mask of a partial
//     last chunk;
//   * moves partials along the per-user merge tree: a non-root block sends (O, max/sum) into the receive slot
//     (u, step) of its partner and raises bit u of the partner's step semaphore; the receive slots are published
//     to the attention kernel in slot order, the ones no partial is due in as dummies;
//   * writes the root partial of user u = b to the output page (u, g): O tiles | max/sum tile | status. A user
//     with no valid row gets the empty partial (O = 0, sum = 0, max = EMPTY_MAX). Status flags: 1, 2 a wait of
//     this kernel expired; 4 one of the K receiver on this core; 16 and up one of the S-block's K sender.
// The three duties are polled in one loop, so none can block another.
//
// SM_LAYER (fused/sparse_mla/op.py LayerIo: the program is a part of a layer program): the queries are not read from
// the q tensor. The core waits (bounded) for the word l_qgo, which the landing core of its head group counts when
// the 4 chips that own the group's heads have landed their absorbed queries there, and takes 1 off it. The landing
// holds the heads as the query units pack them, [head][tile][face][user] in 32-byte pieces ([8 users, 32] tiles);
// the page (u, g) the attention kernel needs is [tile][face][head] ([8 heads, 32] tiles): 16 x DHt pieces per
// page, each read straight into its place in cb_q. The root partial is not written to the out tensor (unless
// SM_LAYER_OUT): it stays where the attention kernel packed it (cb_final_ms | cb_final_o are laid over a fixed
// address) and is counted: on merge core u when its head group is the chip's own, else in the group's word on the
// sender core. Status flag 32: no go for the queries.
// The pieces of a page are one-packet reads from ONE core at one size: the read command's destination coordinate
// and length are set once (noc_async_read_one_packet_set_state) and a piece then costs its two addresses.
// SM_LAYER_EARLY (LayerIo(early=True); not with SM_LAYER_ROWS): the word l_qgo gets bit j when the queries of the
// j-th chip of the head group (its heads 2 j and 2 j + 1) are on the landing core, the four bits in any order. The
// core reads that chip's pieces of its pages as each bit appears (72 of a page's 288), so that only the last chip's
// are read after the last landing; it takes the four bits off the word when it has all. The bounded wait as
// before: when it runs out the pieces still missing are read as the landing holds them (status flag 32).
// SM_STAMP (measurement; the define's value is the L1 address, the same on every core, of 4 persistent words):
// wall clock, low word: 0 this kernel's start, 1 the go for the queries seen (SM_LAYER_EARLY: the first source's;
// with SM_STAMP_LAST_GO the last source's), 2 the pages' pieces all landed, 3 the core's final partial counted.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

#include "sm_dm.hpp"

constexpr uint16_t STATUS_MAGIC_BF16 = 0x4D4B;

// The BF16 encoding of a small unsigned integer (exact below 256).
inline uint16_t bf16_of(uint32_t n) {
    if (n == 0) {
        return 0;
    }
    uint32_t p = 0;
    while ((n >> (p + 1)) != 0) {
        ++p;
    }
    const uint32_t mantissa = p <= 7 ? (n << (7 - p)) : (n >> (p - 7));
    return static_cast<uint16_t>(((127 + p) << 7) | (mantissa & 0x7F));
}

void kernel_main() {
#ifdef SM_NOP
    return;
#endif
#ifdef SM_STAMP
    volatile tt_l1_ptr uint32_t* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_STAMP);
    stamps[0] = get_timestamp_32b();
#endif
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_mask = get_named_compile_time_arg_val("cb_mask");
    constexpr uint32_t cb_ctrl = get_named_compile_time_arg_val("cb_ctrl_a");
    constexpr uint32_t cb_hdr = get_named_compile_time_arg_val("cb_hdr_io");
    constexpr uint32_t cb_ms_in = get_named_compile_time_arg_val("cb_ms_in");
    constexpr uint32_t cb_out_in = get_named_compile_time_arg_val("cb_out_in");
    constexpr uint32_t cb_send_o = get_named_compile_time_arg_val("cb_send_o");
    constexpr uint32_t cb_send_ms = get_named_compile_time_arg_val("cb_send_ms");
    constexpr uint32_t cb_final_o = get_named_compile_time_arg_val("cb_final_o");
#ifndef SM_ROWS
    constexpr uint32_t cb_final_ms = get_named_compile_time_arg_val("cb_final_ms");
#else
    constexpr uint32_t cb_final_ms = get_named_compile_time_arg_val("cb_final_ms");
#ifndef SM_LAYER
    constexpr uint32_t cb_empty = get_named_compile_time_arg_val("cb_empty");  // the empty partial's 17 tiles
#endif
#endif
#ifdef SM_LAYER_ROWS
    // SM_LAYER_ROWS (the layer form with 16 token rows): the final partial of user `block` is packed into
    // cb_final_* and the one of user `block + GROUPS` into cb_final2_*, two fixed addresses 17 tiles apart, and each
    // is counted in its own byte of the word that counts it (byte p for user block + GROUPS p). A row that is not
    // live this pass (SM_MASK) leaves no partial and is not counted. The query landing holds [16, 32] tiles.
    constexpr uint32_t fin_o[2] = {cb_final_o, get_named_compile_time_arg_val("cb_final2_o")};
    constexpr uint32_t fin_ms[2] = {cb_final_ms, get_named_compile_time_arg_val("cb_final2_ms")};
#endif
    constexpr uint32_t USERS = get_named_compile_time_arg_val("users");
    constexpr uint32_t GROUPS = get_named_compile_time_arg_val("groups");
    constexpr uint32_t HEAD_GROUPS = get_named_compile_time_arg_val("head_groups");
    constexpr uint32_t CHUNK = get_named_compile_time_arg_val("chunk_rows");
    constexpr uint32_t DHt = get_named_compile_time_arg_val("dht");
    constexpr uint32_t vDHt = get_named_compile_time_arg_val("vdht");
    constexpr uint32_t sem_merge[sm::MERGE_STEPS] = {
        get_named_compile_time_arg_val("sem_merge0"),
        get_named_compile_time_arg_val("sem_merge1"),
        get_named_compile_time_arg_val("sem_merge2")};
    constexpr uint32_t sem_err = get_named_compile_time_arg_val("sem_err");
    constexpr uint32_t EMPTY_MAX_BF16 = get_named_compile_time_arg_val("empty_max_bf16");
    constexpr uint32_t TBL = get_named_compile_time_arg_val("tbl_io");
    constexpr uint32_t SLOTS = USERS * sm::MERGE_STEPS;

    constexpr auto sel_args = TensorAccessorArgs<0>();
    constexpr auto q_args = TensorAccessorArgs<sel_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();

    const sm::Role role =
        sm::role_from_position<get_named_compile_time_arg_val("x0_left"), get_named_compile_time_arg_val("x0_right")>();
    const uint32_t block = role.block;
    const uint32_t group = role.slot;
    const uint32_t sel_addr = get_common_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t q_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    [[maybe_unused]] uint32_t layer_status = 0;
#ifdef SM_LAYER
    constexpr uint32_t l_qgo = get_named_compile_time_arg_val("l_qgo");
    constexpr uint32_t l_qland = get_named_compile_time_arg_val("l_qland");
    constexpr uint32_t l_local = get_named_compile_time_arg_val("l_local");
    constexpr uint32_t l_cgroup = get_named_compile_time_arg_val("l_cgroup");
    constexpr uint32_t TBL_L = get_named_compile_time_arg_val("tbl_layer");
    const uint32_t own_group = get_common_arg_val<uint32_t>(TBL_L);
#ifdef SM_LAYER_ROWS
    // the final partial of (user block + GROUPS p, this group) is packed: count it, in byte p of the word, where it
    // is merged or sent from
    auto count_final = [&](uint32_t p = 0) {
        const uint32_t one = 1u << (8 * p);
        if (group == own_group) {
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(TBL_L + 3 + 2 * block),
                    get_common_arg_val<uint32_t>(TBL_L + 4 + 2 * block),
                    l_local),
                one);
        } else {
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(TBL_L + 1),
                    get_common_arg_val<uint32_t>(TBL_L + 2),
                    l_cgroup + 4 * group),
                one);
        }
    };
#else
#ifdef SM_LAYER_PUSH
    // SM_LAYER_PUSH (LayerIo(push=...); layer_attn AttnLayer(x4="push")): a partial of another head group is not
    // read from here by the sender core's coordinator (a large NoC read comes back at about 16 KB/us per requesting
    // processor; a write goes at 60): when this kernel's other work is done it waits (bounded) for its grant word
    // (the address of the group's staging slot on the sender core, written by the coordinator once the group's 8
    // partials are packed and a slot is free; bit 0 set: the group goes nowhere), writes its partial into the
    // slot at user * partial bytes, takes the grant off and counts 0x100 in the group's word on the sender core.
    bool push_due = false;
    const uint32_t push_from = get_write_ptr(cb_final_ms);  // [max / sum tile | O tiles], one fixed address
#endif
    // the final partial of (user `block`, this group) is packed: count it where it is merged or sent from
#ifdef SM_LAYER_X4Q
    // SM_LAYER_X4Q (LayerIo(x4q=...); layer_attn AttnLayer(x4="quad")): the partial leaves this core as four PAIR
    // pieces instead of being pulled whole. Its 8 tile rows are the group's heads; heads 2 k and 2 k + 1 belong to
    // the chip of mesh column k of the group's row, and their two rows are 64 B next to each other in every face of
    // every tile. They go into rows 2 (user % 4), 2 (user % 4) + 1 of the partial of quad user / 4 in a piece on the
    // group's core (merge core `group`): the piece of the chip's own pair, of its east neighbour's, of the opposite
    // column's and of its west neighbour's ((k - own column) mod 4 = 0, 1, 2, 3; four addresses), each two partials
    // [max / sum tile | 16 O tiles] whose rows are (user of the quad, head of the pair). 33 writes of 64 B a pair.
    // Then one count on the group's core (its local word) and one in the group's word on the sender core, own group
    // or not. Common args behind the merge cores: own column, the four piece addresses.
    const uint32_t x4q_ms = get_write_ptr(cb_final_ms);
    const uint32_t x4q_o = get_write_ptr(cb_final_o);
    auto count_final = [&]() {
#ifdef SM_STAMP
        stamps[3] = get_timestamp_32b();
#endif
        constexpr uint32_t X4Q = TBL_L + 3 + 2 * GROUPS;
        constexpr uint32_t ROW_PAIR = 64, FACE = 256;
        const uint32_t col = get_common_arg_val<uint32_t>(X4Q) & 3u;
        const uint32_t gx = get_common_arg_val<uint32_t>(TBL_L + 3 + 2 * group);
        const uint32_t gy = get_common_arg_val<uint32_t>(TBL_L + 4 + 2 * group);
        const uint32_t at_rows = (block / 4) * (1 + vDHt) * 2 * FACE + ROW_PAIR * (block % 4);  // ([8, 32] tiles)
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t dst = get_common_arg_val<uint32_t>(X4Q + 1 + ((k + 4 - col) & 3u)) + at_rows;
            noc_async_write(x4q_ms + ROW_PAIR * k, get_noc_addr(gx, gy, dst), ROW_PAIR);
            for (uint32_t face = 0; face < 2 * vDHt; ++face) {
                noc_async_write(
                    x4q_o + face * FACE + ROW_PAIR * k, get_noc_addr(gx, gy, dst + 2 * FACE + face * FACE), ROW_PAIR);
            }
        }
        noc_async_write_barrier();
#ifdef SM_STAMP
        stamps[4] = get_timestamp_32b();
#endif
        noc_semaphore_inc(get_noc_addr(gx, gy, l_local), 1);
        noc_semaphore_inc(
            get_noc_addr(
                get_common_arg_val<uint32_t>(TBL_L + 1), get_common_arg_val<uint32_t>(TBL_L + 2), l_cgroup + 4 * group),
            1);
    };
#else
    auto count_final = [&]() {
#ifdef SM_STAMP
        stamps[3] = get_timestamp_32b();
#endif
        if (group == own_group) {
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(TBL_L + 3 + 2 * block),
                    get_common_arg_val<uint32_t>(TBL_L + 4 + 2 * block),
                    l_local),
                1);
        } else {
#ifdef SM_LAYER_S2
            // SM_LAYER_S2 (LayerIo(sender2=...); layer_attn AttnLayer(link2=True)): the chip has a SECOND sender core,
            // on the fabric's second link, whose coordinator sends the head groups of a mask (three common runtime
            // arguments at index tbl_s2: the mask, the core's NoC x, y). A partial of such a group is counted there.
            constexpr uint32_t TBL_S2 = get_named_compile_time_arg_val("tbl_s2");
            const bool second = ((get_common_arg_val<uint32_t>(TBL_S2) >> group) & 1u) != 0;
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(second ? TBL_S2 + 1 : TBL_L + 1),
                    get_common_arg_val<uint32_t>(second ? TBL_S2 + 2 : TBL_L + 2),
                    l_cgroup + 4 * group),
                1);
#else
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(TBL_L + 1),
                    get_common_arg_val<uint32_t>(TBL_L + 2),
                    l_cgroup + 4 * group),
                1);
#endif
#ifdef SM_LAYER_PUSH
            push_due = true;
#endif
        }
    };
#endif
#endif
#endif

    const auto sel = TensorAccessor(sel_args, sel_addr);
    [[maybe_unused]] const auto q = TensorAccessor(q_args, q_addr);
    const auto out = TensorAccessor(out_args, out_addr);

    const uint32_t tile_bytes = get_tile_size(cb_q);  // one [8, 32] BF16 tile
    const uint32_t q_bytes = DHt * tile_bytes;
    const uint32_t o_bytes = vDHt * tile_bytes;
    const uint32_t ms_bytes = tile_bytes;

    uint32_t counts[sm::MAX_USERS];
    sm::read_counts<USERS>(sel, cb_hdr, counts);
    volatile tt_l1_ptr uint32_t* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_hdr));

    cb_reserve_back(cb_ctrl, 1);
    {
        volatile tt_l1_ptr uint32_t* ctrl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl));
        for (uint32_t w = 0; w < sm::COUNT_WORDS; ++w) {  // two counts per word
            const uint32_t lo = 2 * w < USERS ? counts[2 * w] : 0;
            const uint32_t hi = 2 * w + 1 < USERS ? counts[2 * w + 1] : 0;
            ctrl[w] = lo | (hi << 16);
        }
    }
    cb_push_back(cb_ctrl, 1);

    // ---- queries and masks, one item per user with chunks here, users ascending ----
    {
        const uint32_t q_base = get_write_ptr(cb_q);
        uint32_t items = 0;
        // the masks of partial last chunks, users ascending: they need only the counts, so they are made here, while
        // the core still waits for its queries and its rows
        for (uint32_t u = 0; u < USERS; ++u) {
            const uint32_t here = sm::chunks_here<GROUPS, CHUNK>(counts[u], block, u);
            const uint32_t last = sm::first_chunk<GROUPS>(block, u) + (here - 1) * GROUPS;
            if (here && last == sm::ceil_div(counts[u], CHUNK) - 1 && counts[u] % CHUNK) {
                const uint32_t valid = counts[u] % CHUNK;
                cb_reserve_back(cb_mask, 1);
                volatile tt_l1_ptr uint16_t* mask =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_mask));
                for (uint32_t i = 0; i < CHUNK; ++i) {
                    mask[i] = i < valid ? 0 : 0xFF80;  // -inf
                }
                cb_push_back(cb_mask, 1);
            }
        }
#if defined(SM_LAYER) && defined(SM_LAYER_EARLY)
        {
            const uint32_t land_x = get_common_arg_val<uint32_t>(TBL_L + 3 + 2 * group);
            const uint32_t land_y = get_common_arg_val<uint32_t>(TBL_L + 4 + 2 * group);
            constexpr uint32_t PIECE = 32;   // one row of a face of an [8, 32] BF16 tile
            constexpr uint32_t SOURCES = 4;  // the chips of a head group: 2 heads each
            const uint32_t face_bytes = tile_bytes / 2;
            noc_async_read_one_packet_set_state(get_noc_addr(land_x, land_y, l_qland), PIECE);
            volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l_qgo);
            // the pieces of source chip j (heads 2 j, 2 j + 1) of every page of this core
            auto read_source = [&](uint32_t j) {
                uint32_t item = 0;
                for (uint32_t u = 0; u < USERS; ++u) {
                    if (sm::chunks_here<GROUPS, CHUNK>(counts[u], block, u)) {
                        const uint32_t page = q_base + item * q_bytes;
                        for (uint32_t h = 2 * j; h < 2 * j + 2; ++h) {
                            const uint32_t head = l_qland + h * q_bytes + u * PIECE;
                            for (uint32_t tf = 0; tf < 2 * DHt; ++tf) {
                                noc_async_read_one_packet_with_state(
                                    head + tf * face_bytes, page + tf * face_bytes + h * PIECE);
                            }
                        }
                        ++item;
                    }
                }
            };
            uint32_t got = 0;
            constexpr uint32_t ALL = (1u << SOURCES) - 1u;
            for (uint32_t spins = 0; got != ALL && spins < sm::WAIT_SPINS; ++spins) {
                invalidate_l1_cache();
                const uint32_t seen = go[0] & ALL & ~got;
                for (uint32_t j = 0; seen != 0 && j < SOURCES; ++j) {
                    if ((seen >> j) & 1u) {
#ifdef SM_STAMP
#ifdef SM_STAMP_LAST_GO
                        stamps[1] = get_timestamp_32b();  // (every source's go: the last one's stays)
#else
                        if (got == 0) {
                            stamps[1] = get_timestamp_32b();  // (the first source's go)
                        }
#endif
#endif
                        read_source(j);
                        got |= 1u << j;
                        spins = 0;
                    }
                }
            }
            if (got != 0) {
                noc_semaphore_inc(get_noc_addr(l_qgo), 0u - got);
            }
            if (got != ALL) {
                layer_status |= 32u;  // the sources that never came: their pieces as the landing holds them
                for (uint32_t j = 0; j < SOURCES; ++j) {
                    if (((got >> j) & 1u) == 0) {
                        read_source(j);
                    }
                }
            }
            for (uint32_t u = 0; u < USERS; ++u) {
                if (sm::chunks_here<GROUPS, CHUNK>(counts[u], block, u)) {
                    ++items;
                }
            }
        }
#elif defined(SM_LAYER)
        {
            volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l_qgo);
            if (sm::wait_min_bounded(go, 1)) {
                noc_semaphore_inc(get_noc_addr(l_qgo), 0u - 1u);
            } else {
                layer_status |= 32u;  // the pages are assembled from whatever the landing holds
            }
        }
#ifdef SM_STAMP
        stamps[1] = get_timestamp_32b();
#endif
        const uint32_t land_x = get_common_arg_val<uint32_t>(TBL_L + 3 + 2 * group);
        const uint32_t land_y = get_common_arg_val<uint32_t>(TBL_L + 4 + 2 * group);
        constexpr uint32_t PIECE = 32;  // one row of a face of an [8, 32] BF16 tile
        const uint32_t face_bytes = tile_bytes / 2;
        noc_async_read_one_packet_set_state(get_noc_addr(land_x, land_y, l_qland), PIECE);
#ifdef SM_LAYER_ROWS
        const uint32_t land_face = USERS * PIECE;  // a face of the landing's [USERS, 32] tiles
        const uint32_t land_head = 2 * DHt * land_face;
#endif
        for (uint32_t u = 0; u < USERS; ++u) {
            if (sm::chunks_here<GROUPS, CHUNK>(counts[u], block, u)) {
                const uint32_t page = q_base + items * q_bytes;
                for (uint32_t h = 0; h < 8; ++h) {
#ifdef SM_LAYER_ROWS
                    const uint32_t head = l_qland + h * land_head + u * PIECE;
                    for (uint32_t tf = 0; tf < 2 * DHt; ++tf) {
                        noc_async_read_one_packet_with_state(head + tf * land_face, page + tf * face_bytes + h * PIECE);
                    }
#else
                    const uint32_t head = l_qland + h * q_bytes + u * PIECE;
                    for (uint32_t tf = 0; tf < 2 * DHt; ++tf) {
                        noc_async_read_one_packet_with_state(
                            head + tf * face_bytes, page + tf * face_bytes + h * PIECE);
                    }
#endif
                }
                ++items;
            }
        }
#else
        for (uint32_t u = 0; u < USERS; ++u) {
            if (sm::chunks_here<GROUPS, CHUNK>(counts[u], block, u)) {
                noc_async_read(q.get_noc_addr(u * HEAD_GROUPS + group), q_base + items * q_bytes, q_bytes);
                ++items;
            }
        }
#endif
        noc_async_read_barrier();
#ifdef SM_STAMP
        stamps[2] = get_timestamp_32b();
#endif
        for (uint32_t i = 0; i < items; ++i) {
            cb_reserve_back(cb_q, DHt);
            cb_push_back(cb_q, DHt);
        }
    }

    // ---- merge tree and output ----
    uint32_t partner_x[GROUPS], partner_y[GROUPS];  // head group `group` of every S-block
    for (uint32_t b = 0; b < GROUPS; ++b) {
        const sm::Coords at = sm::block_coords(TBL, b);
        partner_x[b] = at.att_x + group % 4;
        partner_y[b] = at.att_y + group / 4;
    }
    volatile tt_l1_ptr uint32_t* sem[sm::MERGE_STEPS];
    for (uint32_t s = 0; s < sm::MERGE_STEPS; ++s) {
        sem[s] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_merge[s]);
    }
    // The attention kernel pushes the partials it sends in this order: first the users it does not receive for
    // (while it attends), then the ones it merges (afterwards), users ascending in both.
    uint32_t send_user[sm::MAX_USERS];
    uint32_t n_send = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t u = 0; u < USERS; ++u) {
            const uint32_t r = sm::rel<GROUPS>(block, u);
            const uint32_t n_act = sm::active_blocks<GROUPS, CHUNK>(counts[u]);
            if (r != 0 && r < n_act && (sm::num_receives(r, n_act) != 0) == (pass == 1)) {
                send_user[n_send++] = u;
            }
        }
    }
#ifndef SM_ROWS
    const uint32_t ms_in_base = get_write_ptr(cb_ms_in);
    const uint32_t out_in_base = get_write_ptr(cb_out_in);
    const bool has_root = block < USERS;
    const uint32_t out_page = block * HEAD_GROUPS + group;
#else
    const uint32_t ms_in_base = get_write_ptr(cb_ms_in);
    const uint32_t out_in_base = get_write_ptr(cb_out_in);
    // The users whose partial ends on this S-block: u % GROUPS == block (one with USERS == GROUPS, more when token
    // rows queue on the S-blocks). Those with rows, in the order the attention kernel pushes their final partials:
    // first the ones it does not merge for (while it attends), then the merged ones, users ascending in both.
    uint32_t final_user[sm::MAX_USERS];
    uint32_t n_final = 0;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t u = block; u < USERS; u += GROUPS) {
            const uint32_t n_act = sm::active_blocks<GROUPS, CHUNK>(counts[u]);
            if (counts[u] != 0 && (sm::num_receives(0, n_act) != 0) == (pass == 1)) {
                final_user[n_final++] = u;
            }
        }
    }
#ifdef SM_LAYER
#ifndef SM_LAYER_ROWS
    static_assert(USERS <= GROUPS, "the layer form hands over one final partial per attention core");
#endif
#endif
#ifdef SM_LAYER_ROWS
    static_assert(USERS == 2 * GROUPS, "two final partials per attention core");
    // which of the core's two final partials is still to come from the attention kernel
    bool fin_wait[2] = {counts[block] != 0, counts[block + GROUPS] != 0};
    n_final = (fin_wait[0] ? 1u : 0u) + (fin_wait[1] ? 1u : 0u);
#endif
#endif

    // No partial is due on this core for any user (the common case: at most one chunk per user): the receive
    // slots are not used, and the attention kernel, which decides the same way, does not wait for them.
    uint32_t recv_k = sm::any_receive<USERS, GROUPS, CHUNK>(counts, block) ? 0 : SLOTS;
#ifndef SM_ROWS
    uint32_t send_i = 0, idle = 0, status = 0;
    bool final_done = !has_root;
    if (has_root && counts[block] == 0) {
        Noc noc;
        experimental::CB final_o(cb_final_o);
        noc.async_write_zeros(final_o, o_bytes, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
        volatile tt_l1_ptr uint16_t* ms = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_final_ms));
        for (uint32_t i = 0; i < ms_bytes / 2; ++i) {
            ms[i] = (i % 16 == 0 && i < ms_bytes / 4) ? EMPTY_MAX_BF16 : 0;  // column 0 of every row; sum = 0
        }
#if !defined(SM_LAYER) || defined(SM_LAYER_OUT)
        noc_async_write(get_write_ptr(cb_final_o), out.get_noc_addr(out_page), o_bytes);
        noc_async_write(get_write_ptr(cb_final_ms), out.get_noc_addr(out_page, o_bytes), ms_bytes);
#endif
#ifdef SM_LAYER
        count_final();
#endif
        final_done = true;
    }
    while (recv_k < SLOTS || send_i < n_send || !final_done) {
#else
    uint32_t send_i = 0, idle = 0, status = 0, final_i = 0, due_k = 0;
    const sm::DueList<USERS, GROUPS, CHUNK> due(counts, block);
    static_assert(sm::MERGE_STEPS == 3);
#ifdef SM_LAYER
#ifdef SM_LAYER_ROWS
    {
        // a LIVE row of this S-block without rows to attend: the empty partial at its fixed address, counted; a row
        // that is not live: nothing
#ifdef SM_MASK
        const uint32_t live = sm::live_rows();
#else
        const uint32_t live = 0xFFFFFFFFu;
#endif
        for (uint32_t p = 0; p < 2; ++p) {
            const uint32_t u = block + GROUPS * p;
            if (counts[u] != 0 || ((live >> u) & 1u) == 0) {
                continue;
            }
            Noc noc;
            experimental::CB final_o(fin_o[p]);
            noc.async_write_zeros(final_o, o_bytes, {.offset_bytes = 0});
            noc.write_zeros_l1_barrier();
            volatile tt_l1_ptr uint16_t* ms = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(fin_ms[p]));
            for (uint32_t i = 0; i < ms_bytes / 2; ++i) {
                ms[i] = (i % 16 == 0 && i < ms_bytes / 4) ? EMPTY_MAX_BF16 : 0;  // column 0 of every row; sum = 0
            }
#if defined(SM_LAYER_OUT)
            noc_async_write(get_write_ptr(fin_o[p]), out.get_noc_addr(u * HEAD_GROUPS + group), o_bytes);
            noc_async_write(get_write_ptr(fin_ms[p]), out.get_noc_addr(u * HEAD_GROUPS + group, o_bytes), ms_bytes);
            noc_async_write_barrier();
#endif
            count_final(p);
        }
    }
    if (false) {
#else
    if (counts[block] == 0) {  // (the layer form: the empty partial at the fixed address of cb_final_*, one user here)
#endif
        const uint32_t out_page = block * HEAD_GROUPS + group;
        Noc noc;
        experimental::CB final_o(cb_final_o);
        noc.async_write_zeros(final_o, o_bytes, {.offset_bytes = 0});
        noc.write_zeros_l1_barrier();
        volatile tt_l1_ptr uint16_t* ms = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_final_ms));
        for (uint32_t i = 0; i < ms_bytes / 2; ++i) {
            ms[i] = (i % 16 == 0 && i < ms_bytes / 4) ? EMPTY_MAX_BF16 : 0;  // column 0 of every row; sum = 0
        }
#if defined(SM_LAYER_OUT)
        noc_async_write(get_write_ptr(cb_final_o), out.get_noc_addr(out_page), o_bytes);
        noc_async_write(get_write_ptr(cb_final_ms), out.get_noc_addr(out_page, o_bytes), ms_bytes);
#endif
        count_final();
    }
#else
    {
        // a user of this S-block without rows: the empty partial (O = 0, sum = 0, max = EMPTY_MAX), made in a buffer of
        // its own (the attention kernel may be packing another user's final partial into cb_final_* at this moment)
        bool made = false;
        for (uint32_t u = block; u < USERS; u += GROUPS) {
            if (counts[u] != 0) {
                continue;
            }
            const uint32_t empty = get_write_ptr(cb_empty);
            if (!made) {
                cb_reserve_back(cb_empty, vDHt + 1);
                Noc noc;
                experimental::CB empty_cb(cb_empty);
                noc.async_write_zeros(empty_cb, o_bytes, {.offset_bytes = 0});
                noc.write_zeros_l1_barrier();
                volatile tt_l1_ptr uint16_t* ms = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(empty + o_bytes);
                for (uint32_t i = 0; i < ms_bytes / 2; ++i) {
                    ms[i] = (i % 16 == 0 && i < ms_bytes / 4) ? EMPTY_MAX_BF16 : 0;  // column 0 of every row; sum = 0
                }
                made = true;
            }
            noc_async_write(empty, out.get_noc_addr(u * HEAD_GROUPS + group), o_bytes);
            noc_async_write(empty + o_bytes, out.get_noc_addr(u * HEAD_GROUPS + group, o_bytes), ms_bytes);
        }
        noc_async_write_barrier();
    }
#endif
    while (recv_k < SLOTS || send_i < n_send || final_i < n_final) {
#endif
        bool progress = false;
#ifndef SM_ROWS
        if (recv_k < SLOTS) {
            const uint32_t u = recv_k / sm::MERGE_STEPS, s = recv_k % sm::MERGE_STEPS;
            const bool due = sm::receives(sm::rel<GROUPS>(block, u), sm::active_blocks<GROUPS, CHUNK>(counts[u]), s);
            invalidate_l1_cache();
            if (!due || ((*sem[s] >> u) & 1u) || (status & 1u)) {
                cb_reserve_back(cb_ms_in, 1);
                cb_push_back(cb_ms_in, 1);
                cb_reserve_back(cb_out_in, vDHt);
                cb_push_back(cb_out_in, vDHt);
                ++recv_k;
                progress = true;
            }
        }
#else
        if (due_k < due.n) {
            // the next slot of the S-block's list of due pairs (sm_common.hpp DueList), in the list's order: the
            // compute kernel consumes exactly these slots in exactly this order
            invalidate_l1_cache();
            const uint32_t arrived[sm::MERGE_STEPS] = {*sem[0], *sem[1], *sem[2]};
            if (due.publishable(due_k, arrived, (status & 1u) != 0)) {
                cb_reserve_back(cb_ms_in, 1);
                cb_push_back(cb_ms_in, 1);
                cb_reserve_back(cb_out_in, vDHt);
                cb_push_back(cb_out_in, vDHt);
                ++due_k;
                if (due_k == due.n) {
                    recv_k = SLOTS;  // (the status page's "every receive slot is published")
                }
                progress = true;
            }
        }
#endif
        if (send_i < n_send && cb_pages_available_at_front(cb_send_ms, 1) &&
            cb_pages_available_at_front(cb_send_o, vDHt)) {
            const uint32_t u = send_user[send_i];
            const uint32_t r = sm::rel<GROUPS>(block, u);
            const uint32_t s = sm::send_step(r);
            const uint32_t pb = (u + r - (1u << s)) % GROUPS;
#ifndef SM_ROWS
            const uint32_t slot = u * sm::MERGE_STEPS + s;
#else
            // the partner's slot of (u, s): its place in the partner's list of due pairs
            const uint32_t slot = sm::DueList<USERS, GROUPS, CHUNK>(counts, pb).slot(u, s);
#endif
            noc_async_write(
                get_read_ptr(cb_send_ms),
                get_noc_addr(partner_x[pb], partner_y[pb], ms_in_base + slot * ms_bytes),
                ms_bytes);
            noc_async_write(
                get_read_ptr(cb_send_o),
                get_noc_addr(partner_x[pb], partner_y[pb], out_in_base + slot * o_bytes),
                o_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(partner_x[pb], partner_y[pb], reinterpret_cast<uint32_t>(sem[s])), 1u << u);
            cb_pop_front(cb_send_ms, 1);
            cb_pop_front(cb_send_o, vDHt);
            ++send_i;
            progress = true;
        }
#ifndef SM_ROWS
        if (!final_done && cb_pages_available_at_front(cb_final_ms, 1) &&
            cb_pages_available_at_front(cb_final_o, vDHt)) {
#if !defined(SM_LAYER) || defined(SM_LAYER_OUT)
            noc_async_write(get_read_ptr(cb_final_o), out.get_noc_addr(out_page), o_bytes);
            noc_async_write(get_read_ptr(cb_final_ms), out.get_noc_addr(out_page, o_bytes), ms_bytes);
            noc_async_write_barrier();
#endif
#else
#ifdef SM_LAYER_ROWS
        for (uint32_t p = 0; p < 2; ++p) {
            if (fin_wait[p] && cb_pages_available_at_front(fin_ms[p], 1) &&
                cb_pages_available_at_front(fin_o[p], vDHt)) {
#if defined(SM_LAYER_OUT)
                const uint32_t out_page = (block + GROUPS * p) * HEAD_GROUPS + group;
                noc_async_write(get_read_ptr(fin_o[p]), out.get_noc_addr(out_page), o_bytes);
                noc_async_write(get_read_ptr(fin_ms[p]), out.get_noc_addr(out_page, o_bytes), ms_bytes);
                noc_async_write_barrier();
#endif
                count_final(p);
                cb_pop_front(fin_ms[p], 1);
                cb_pop_front(fin_o[p], vDHt);
                fin_wait[p] = false;
                ++final_i;
                progress = true;
            }
        }
        if (false) {
#else
        if (final_i < n_final && cb_pages_available_at_front(cb_final_ms, 1) &&
            cb_pages_available_at_front(cb_final_o, vDHt)) {
#endif
#if !defined(SM_LAYER) || defined(SM_LAYER_OUT)
            const uint32_t out_page = final_user[final_i] * HEAD_GROUPS + group;
            noc_async_write(get_read_ptr(cb_final_o), out.get_noc_addr(out_page), o_bytes);
            noc_async_write(get_read_ptr(cb_final_ms), out.get_noc_addr(out_page, o_bytes), ms_bytes);
            noc_async_write_barrier();
#endif
#endif
#ifdef SM_LAYER
            count_final();
#endif
#ifndef SM_ROWS
            cb_pop_front(cb_final_ms, 1);
            cb_pop_front(cb_final_o, vDHt);
            final_done = true;
            progress = true;
#else
            cb_pop_front(cb_final_ms, 1);
            cb_pop_front(cb_final_o, vDHt);
            ++final_i;
            progress = true;
#endif
        }
        if (progress) {
            idle = 0;
        } else if (++idle > sm::POLL_SPINS) {
            if (status & 1u) {
                status |= 2u;  // nothing left that this kernel can unblock
                break;
            }
            status |= 1u;  // publish the remaining receive slots as they are, so the attention kernel ends
            idle = 0;
        }
    }
#ifndef SM_ROWS
    if (has_root) {
        // status page, four BF16 values: magic, wait flags (0 = no wait expired), receive slots published, sends
#else
    for (uint32_t u = block; u < USERS; u += GROUPS) {
        const uint32_t out_page = u * HEAD_GROUPS + group;
        // status page, four BF16 values: magic, wait flags (0 = no wait expired), receive slots published, sends
#endif
        volatile tt_l1_ptr uint16_t* page = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
        page[0] = STATUS_MAGIC_BF16;
        invalidate_l1_cache();
        page[1] = bf16_of((status | layer_status | *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_err)) & 0xFF);
        page[2] = bf16_of(recv_k);  // SLOTS when all receive slots were published or none was needed
        page[3] = bf16_of(send_i);
        noc_async_write(reinterpret_cast<uint32_t>(scratch), out.get_noc_addr(out_page, o_bytes + ms_bytes), 8);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#ifdef SM_LAYER_PUSH
    if (push_due) {
        constexpr uint32_t l_grant = get_named_compile_time_arg_val("l_grant");
        volatile tt_l1_ptr uint32_t* grant = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l_grant);
        uint32_t slot = 0;
        for (uint32_t i = 0; i < sm::WAIT_SPINS && slot == 0; ++i) {
            invalidate_l1_cache();
            slot = grant[0];
        }
        if (slot != 0) {
            const uint32_t sx = get_common_arg_val<uint32_t>(TBL_L + 1);
            const uint32_t sy = get_common_arg_val<uint32_t>(TBL_L + 2);
            if ((slot & 1u) == 0) {
                noc_async_write(
                    push_from, get_noc_addr(sx, sy, slot + block * (ms_bytes + o_bytes)), ms_bytes + o_bytes);
                noc_async_write_barrier();
            }
            noc_semaphore_inc(get_noc_addr(l_grant), 0u - slot);
            noc_semaphore_inc(get_noc_addr(sx, sy, l_cgroup + 4 * group), 0x100u);
            noc_async_atomic_barrier();
        }
    }
#endif
    // global semaphores: zero again for the next launch (every partial that was due has arrived)
    for (uint32_t s = 0; s < sm::MERGE_STEPS; ++s) {
        noc_semaphore_set(sem[s], 0);
    }
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_err), 0);
}
