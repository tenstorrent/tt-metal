// SPDX-License-Identifier: Apache-2.0
// Pre-attention worker dataflow (BRISC): constants and per-step inputs (gamma, rope rows at each user's position),
// the x multicast handshake, the per-head sum-of-squares exchange with R, and the head-transposed output writes:
// output tile (head h, column tile j) row b goes to user b's [32, head_dim] shard (row h) of the q / k / v
// height-sharded tensors that the stock paged cache update and SDPA decode ops read.
//
// Compile-time args: cb_x, cb_ones, cb_gam, cb_cos, cb_sin, cb_psum, cb_rinv, cb_out, cb_slot, cb_pos,
//                    TH, B, NH, HD, sem_in, sem_rp, sem_rinv, KTX, then TensorAccessor args: gam, rope, pos
// Runtime args: U, r_x, r_y, gam_addr, rope_addr, pos_addr, q_addr, k_addr, v_addr, NHT, NHT slot ids,
//               per unit (kind, head, pair), then B user cores (x, y)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
constexpr uint32_t cb_gam = get_compile_time_arg_val(2);
constexpr uint32_t cb_cos = get_compile_time_arg_val(3);
constexpr uint32_t cb_sin = get_compile_time_arg_val(4);
constexpr uint32_t cb_psum = get_compile_time_arg_val(5);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(6);
constexpr uint32_t cb_out = get_compile_time_arg_val(7);
constexpr uint32_t cb_slot = get_compile_time_arg_val(8);
constexpr uint32_t cb_pos = get_compile_time_arg_val(9);
constexpr uint32_t TH = get_compile_time_arg_val(10);
constexpr uint32_t B = get_compile_time_arg_val(11);
constexpr uint32_t NH = get_compile_time_arg_val(12);
constexpr uint32_t HD = get_compile_time_arg_val(13);
constexpr uint32_t sem_in_id = get_compile_time_arg_val(14);
constexpr uint32_t sem_rp_id = get_compile_time_arg_val(15);
constexpr uint32_t sem_rinv_id = get_compile_time_arg_val(16);
constexpr uint32_t KTX = get_compile_time_arg_val(17);
constexpr uint32_t TA0 = 18;

constexpr uint32_t T16 = TH * 64, T32 = TH * 128;
constexpr uint32_t HALF = HD / 64;  // rope pair stride in column tiles
constexpr uint32_t MAXU = 4;

void kernel_main() {
    uint32_t a = 0;
    const uint32_t U = get_arg_val<uint32_t>(a++);
    const uint32_t rx = get_arg_val<uint32_t>(a++);
    const uint32_t ry = get_arg_val<uint32_t>(a++);
    const uint32_t gam_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rope_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    uint32_t out_addr[3];
    out_addr[0] = get_arg_val<uint32_t>(a++);  // q
    out_addr[1] = get_arg_val<uint32_t>(a++);  // k
    out_addr[2] = get_arg_val<uint32_t>(a++);  // v
    const uint32_t NHT = get_arg_val<uint32_t>(a++);
    uint32_t slot[2];
    for (uint32_t i = 0; i < NHT; ++i) {
        slot[i] = get_arg_val<uint32_t>(a++);
    }
    uint32_t kind[MAXU], head[MAXU], pair[MAXU];
    for (uint32_t u = 0; u < U; ++u) {
        kind[u] = get_arg_val<uint32_t>(a++);
        head[u] = get_arg_val<uint32_t>(a++);
        pair[u] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t uc0 = a;  // B (x, y) user cores

    constexpr auto gam_args = TensorAccessorArgs<TA0>();
    constexpr auto rope_args = TensorAccessorArgs<gam_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<rope_args.next_compile_time_args_offset()>();
    const auto gam = TensorAccessor(gam_args, gam_addr, T16);
    const auto rope = TensorAccessor(rope_args, rope_addr, HD * 4);
    const auto pos_t = TensorAccessor(pos_args, pos_addr, B * 4);

    // ones tile ([32, 32] bf16) for the row sums
    cb_reserve_back(cb_ones, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
    }
    cb_push_back(cb_ones, 1);

    // positions, gamma tiles (q_norm | k_norm), rope rows
    cb_reserve_back(cb_pos, 1);
    const uint32_t pos_l1 = get_write_ptr(cb_pos);
    noc_async_read(pos_t.get_noc_addr(0), pos_l1, 64);
    cb_reserve_back(cb_gam, 2 * U);
    {
        const uint32_t g0 = get_write_ptr(cb_gam);
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t base = kind[u] == 0 ? 0 : HD / 32;  // q_norm or k_norm tiles
            noc_async_read(gam.get_noc_addr(base + pair[u]), g0 + (2 * u) * T16, T16);
            noc_async_read(gam.get_noc_addr(base + pair[u] + HALF), g0 + (2 * u + 1) * T16, T16);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_gam, 2 * U);
    // ---- x arrives by multicast from the hub
    cb_reserve_back(cb_x, KTX);
    {
        DeviceZoneScopedN("P1W-WX");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_in_id)), 1);
    }
    cb_push_back(cb_x, KTX);
    // ---- rope rows at each user's position: issued once x is released (the compute needs them only after the
    // projection and the rinv round trip; B x U x 4 small reads took 35-60 µs at B=16 when they came first)
    volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_l1);
    cb_reserve_back(cb_cos, U);
    cb_reserve_back(cb_sin, U);
    {
        DeviceZoneScopedN("P1W-ROPE");
        const uint32_t c0 = get_write_ptr(cb_cos);
        const uint32_t s0 = get_write_ptr(cb_sin);
        for (uint32_t b = 0; b < B; ++b) {
            const uint64_t row = rope.get_noc_addr(pos[b] < 0 ? 0u : (uint32_t)pos[b]);  // -1: inactive slot
            for (uint32_t u = 0; u < U; ++u) {
                // a [TH, 32] fp32 tile: face 0 (TH rows x 16) then face 1; row b of each face is 64 bytes
                const uint32_t col = pair[u] * 128;  // 32 fp32 frequencies per tile
                const uint32_t dc = c0 + u * T32 + b * 64;
                const uint32_t ds = s0 + u * T32 + b * 64;
                noc_async_read(row + col, dc, 64);
                noc_async_read(row + col + 64, dc + TH * 64, 64);
                noc_async_read(row + HD * 2 + col, ds, 64);
                noc_async_read(row + HD * 2 + col + 64, ds + TH * 64, 64);
            }
        }
    }

    // ---- per-head partial sums of squares -> R's slots
    {
        const uint32_t slots = get_write_ptr(cb_slot);
        cb_wait_front(cb_psum, NHT);
        const uint32_t src = get_read_ptr(cb_psum);
        for (uint32_t i = 0; i < NHT; ++i) {
            noc_async_write(src + i * T32, get_noc_addr(rx, ry, slots + slot[i] * T32), T32);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(sem_rp_id)), NHT);
        cb_pop_front(cb_psum, NHT);
    }
    noc_async_read_barrier();  // rope rows
    cb_push_back(cb_cos, U);
    cb_push_back(cb_sin, U);
    cb_push_back(cb_pos, 1);
    cb_reserve_back(cb_rinv, NH);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rinv_id)), 1);
    cb_push_back(cb_rinv, NH);

    // ---- outputs, head-transposed into the users' shards
    DeviceZoneScopedN("P1W-OUT");
    for (uint32_t u = 0; u < U; ++u) {
        // kv units produce 4 tiles (V pair, then K pair); take them 2 at a time so reads never wrap the CB
        const uint32_t npairs = kind[u] == 3 ? 2 : 1;
        for (uint32_t pr = 0; pr < npairs; ++pr) {
            cb_wait_front(cb_out, 2);
            const uint32_t src0 = get_read_ptr(cb_out);
            const uint32_t tsel = kind[u] == 3 ? (pr == 0 ? 2 : 1) : kind[u];
            for (uint32_t o = 0; o < 2; ++o) {
                const uint32_t j = pair[u] + (o ? HALF : 0);
                const uint32_t dst0 = out_addr[tsel] + j * 2048 + head[u] * 32;
                const uint32_t src = src0 + o * T16;
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t ux = get_arg_val<uint32_t>(uc0 + 2 * b);
                    const uint32_t uy = get_arg_val<uint32_t>(uc0 + 2 * b + 1);
                    noc_async_write(src + b * 32, get_noc_addr(ux, uy, dst0), 32);
                    noc_async_write(src + TH * 32 + b * 32, get_noc_addr(ux, uy, dst0 + 512), 32);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 2);
        }
    }
    cb_pop_front(cb_pos, 1);
}
