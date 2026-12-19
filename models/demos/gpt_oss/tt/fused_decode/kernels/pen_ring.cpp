// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFlash lane penalties (dflash/penalty.py LanePenalties): one core per lane user u (runtime arg 0). The user's state
// slot s = slot[u] (-1: no penalties, nothing to do). Each slot keeps a ring of the last RING committed (position,
// token) pairs, so the device counts are always the counts of the latest token at each position:
//   REWIND (before the verify's penalties): every ring entry past the round's anchor position a = pos0[u] is undone
//     (a dropped round queued ahead may have committed positions this round re-verifies).
//   COMMIT (after the acceptance): the accepted drafts d_1 .. d_k at a + 1 .. a + k and the target's token at row k at
//     a + k + 1 are committed (an entry already holding that position with another token is undone first; the same
//     token: nothing), then every entry past a + k + 1 is undone.
// Committing token t on this device (t in [off, off + W)) adds 1 to CNT[s, t - off] (FP32: count + 0.25 when t is in
// the prompt) and rewrites the slot's dense tables there: A = -(pres (count > 0) + freq count), SP = seen ? 1 / rep :
// 1, SN = seen ? rep : 1 (seen: count > 0 or in the prompt), BF16. compile-time args: [U, W, RING, accessors: slot,
// pos0, (d_tok, v_tok, k,) cnt, a, sp, sn, ring, prm, devoff] common runtime args: the same tensors' addresses in that
// order.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "pen_state.hpp"

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t RING = get_compile_time_arg_val(2);
    constexpr auto a_slot = TensorAccessorArgs<3>();
    constexpr auto a_pos = TensorAccessorArgs<a_slot.next_compile_time_args_offset()>();
#ifdef COMMIT
    constexpr auto a_d = TensorAccessorArgs<a_pos.next_compile_time_args_offset()>();
    constexpr auto a_v = TensorAccessorArgs<a_d.next_compile_time_args_offset()>();
    constexpr auto a_k = TensorAccessorArgs<a_v.next_compile_time_args_offset()>();
    constexpr auto a_cnt = TensorAccessorArgs<a_k.next_compile_time_args_offset()>();
#else
    constexpr auto a_cnt = TensorAccessorArgs<a_pos.next_compile_time_args_offset()>();
#endif
    constexpr auto a_a = TensorAccessorArgs<a_cnt.next_compile_time_args_offset()>();
    constexpr auto a_sp = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto a_sn = TensorAccessorArgs<a_sp.next_compile_time_args_offset()>();
    constexpr auto a_ring = TensorAccessorArgs<a_sn.next_compile_time_args_offset()>();
    constexpr auto a_prm = TensorAccessorArgs<a_ring.next_compile_time_args_offset()>();
    constexpr auto a_off = TensorAccessorArgs<a_prm.next_compile_time_args_offset()>();

    const uint32_t u = get_arg_val<uint32_t>(0);
    uint32_t ai = 0;
    const auto s_slot = TensorAccessor(a_slot, get_common_arg_val<uint32_t>(ai++), 128);
    const auto s_pos = TensorAccessor(a_pos, get_common_arg_val<uint32_t>(ai++), U * 4);
#ifdef COMMIT
    const auto s_d = TensorAccessor(a_d, get_common_arg_val<uint32_t>(ai++), 4096);
    const auto s_v = TensorAccessor(a_v, get_common_arg_val<uint32_t>(ai++), 4096);
    const auto s_k = TensorAccessor(a_k, get_common_arg_val<uint32_t>(ai++), 4096);
#endif
    const auto s_cnt = TensorAccessor(a_cnt, get_common_arg_val<uint32_t>(ai++), W * 4);
    const auto s_a = TensorAccessor(a_a, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto s_sp = TensorAccessor(a_sp, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto s_sn = TensorAccessor(a_sn, get_common_arg_val<uint32_t>(ai++), W * 2);
    const auto s_ring = TensorAccessor(a_ring, get_common_arg_val<uint32_t>(ai++), RING * 8);
    const auto s_prm = TensorAccessor(a_prm, get_common_arg_val<uint32_t>(ai++), 64);
    const auto s_off = TensorAccessor(a_off, get_common_arg_val<uint32_t>(ai++), 64);

    // L1 scratch: [0, 128) slot list, [128, 256) pos0, [256, 320) prm row, [320, 384) devoff, [384, 448) chunk,
    // [448, 448 + RING * 8) ring row, then one 64 B chunk per table
    const uint32_t base = get_write_ptr(0);
    const uint32_t b_slot = base, b_pos = base + 128, b_prm = base + 256, b_off = base + 320, b_ch = base + 384;
    const uint32_t b_ring = base + 448;
    const uint32_t b_t = b_ring + RING * 8;
    noc_async_read(s_slot.get_noc_addr(0), b_slot, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t s = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b_slot)[u];
    if (s < 0) {
        return;
    }
    noc_async_read(s_pos.get_noc_addr(0), b_pos, U * 4);
    noc_async_read(s_prm.get_noc_addr(s), b_prm, 64);
    noc_async_read(s_off.get_noc_addr(0), b_off, 64);
    noc_async_read(s_ring.get_noc_addr(s), b_ring, RING * 8);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t a = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b_pos)[u];
    volatile tt_l1_ptr float* prm = reinterpret_cast<volatile tt_l1_ptr float*>(b_prm);
    const float pres = prm[0], freq = prm[1], rep = prm[2], inv = prm[3];
    const uint32_t off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_off)[0];
    volatile tt_l1_ptr int32_t* ring = reinterpret_cast<volatile tt_l1_ptr int32_t*>(b_ring);

    // count delta on token t (this device's tokens only), undo past a position, commit (pen_state.hpp)
    auto upd = [&](uint32_t t, int32_t delta) {
        pen::upd(s_cnt, s_a, s_sp, s_sn, s, off, W, pres, freq, rep, inv, b_t, t, delta);
    };
    auto clear_past = [&](int32_t end) { pen::clear_past(ring, RING, end, upd); };
#ifdef COMMIT
    auto tile_f = [&](const auto& acc, uint32_t row) -> float {  // [1, 1, R, 1] FP32 tile element (row, 0)
        const uint32_t rr = row % 32;
        const uint32_t ob = ((rr / 16) * 512 + (rr % 16) * 16) * 4;
        noc_async_read(acc.get_noc_addr(row / 32, ob), b_ch, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        return reinterpret_cast<volatile tt_l1_ptr float*>(b_ch)[0];
    };
    {
        const uint32_t ob = (u / 16) * 1024;  // ([1, 1, 1, U] FP32 tile element (0, u))
        noc_async_read(s_k.get_noc_addr(0, ob), b_ch, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    const int32_t kk = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr float*>(b_ch)[u % 16]);
    auto commit = [&](int32_t p, uint32_t t) { pen::commit(ring, RING, p, t, upd); };
    for (int32_t j = 1; j <= kk; ++j) {
        commit(a + j, static_cast<uint32_t>(tile_f(s_d, static_cast<uint32_t>(j) * U + u)));
    }
    commit(a + kk + 1, static_cast<uint32_t>(tile_f(s_v, static_cast<uint32_t>(kk) * U + u)));
    clear_past(a + kk + 1);
#else
    clear_past(a);
#endif
    noc_async_write(b_ring, s_ring.get_noc_addr(s), RING * 8);
    noc_async_write_barrier();
}
