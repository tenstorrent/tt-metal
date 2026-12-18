// SPDX-License-Identifier: Apache-2.0
// Pre-attention worker dataflow (BRISC): constants and per-step inputs (gamma, this step's rope tiles),
// the x multicast handshake, the per-head sum-of-squares exchange with the workers sharing a head, and the
// head-transposed output writes:
// output tile (head h, column tile j) row b goes to user b's [32, head_dim] shard (row h) of the q / k / v
// height-sharded tensors that the stock paged cache update and SDPA decode ops read.
//
// Compile-time args: cb_x, cb_ones, cb_gam, cb_cos, cb_sin, cb_psum, cb_rinv, cb_out, cb_slot, cb_pos,
//                    TH, B, NH, HD, sem_in, sem_rp, sem_rinv, KTX, cb_q8, KVQ8, Q8B, then TensorAccessor args:
//                    gam, rope, pos, k8, v8
// Runtime args: U, gam_addr, rope_addr (rope tiles, pre_attn.rope_tiles_tensor), pos_addr, q_addr, k_addr,
// v_addr, k8_addr, v8_addr (kv8 path, else 0), NHT, NSL, 2 x (np, MAXP x (x, y, slot)) peers per touched head,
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
constexpr uint32_t cb_q8 = get_compile_time_arg_val(18);
constexpr bool KVQ8 = get_compile_time_arg_val(19) != 0;  // also write the bfp8 new K/V rows (P2's cache update)
constexpr uint32_t Q8B = get_compile_time_arg_val(20);    // bytes of a [TH, 32] bfp8_b tile
constexpr uint32_t TA0 = 21;

constexpr uint32_t T16 = TH * 64, T32 = TH * 128;
constexpr uint32_t HALF = HD / 64;  // rope pair stride in column tiles
constexpr uint32_t MAXU = 4;
constexpr uint32_t MAXP = 4;

void kernel_main() {
    uint32_t a = 0;
    const uint32_t U = get_arg_val<uint32_t>(a++);
    const uint32_t gam_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rope_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    uint32_t out_addr[3];
    out_addr[0] = get_arg_val<uint32_t>(a++);  // q
    out_addr[1] = get_arg_val<uint32_t>(a++);  // k
    out_addr[2] = get_arg_val<uint32_t>(a++);  // v
    const uint32_t k8_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v8_addr = get_arg_val<uint32_t>(a++);
    const uint32_t NHT = get_arg_val<uint32_t>(a++);
    const uint32_t NSL = get_arg_val<uint32_t>(a++);  // partial sums this worker receives (its heads x their workers)
    // per touched head (2 entries, padded): number of workers touching it, then MAXP x (x, y, slot at that worker)
    uint32_t np[2], px[2][MAXP], py[2][MAXP], ps[2][MAXP];
    for (uint32_t t = 0; t < 2; ++t) {
        np[t] = get_arg_val<uint32_t>(a++);
        for (uint32_t j = 0; j < MAXP; ++j) {
            px[t][j] = get_arg_val<uint32_t>(a++);
            py[t][j] = get_arg_val<uint32_t>(a++);
            ps[t][j] = get_arg_val<uint32_t>(a++);
        }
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
    const auto rope = TensorAccessor(rope_args, rope_addr, T32);  // rope tiles
    const auto pos_t = TensorAccessor(pos_args, pos_addr, B * 4);
    constexpr auto k8_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto v8_args = TensorAccessorArgs<k8_args.next_compile_time_args_offset()>();
    const auto k8 = TensorAccessor(k8_args, k8_addr, Q8B);
    const auto v8 = TensorAccessor(v8_args, v8_addr, Q8B);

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
    // rope tiles of this step (rope_prep.cpp, in the embedding program): cos tile pair[u], sin tile NPAIR + pair[u]
    cb_reserve_back(cb_cos, U);
    cb_reserve_back(cb_sin, U);
    {
        const uint32_t c0 = get_write_ptr(cb_cos);
        const uint32_t s0 = get_write_ptr(cb_sin);
        for (uint32_t u = 0; u < U; ++u) {
            noc_async_read(rope.get_noc_addr(pair[u]), c0 + u * T32, T32);
            noc_async_read(rope.get_noc_addr(HALF + pair[u]), s0 + u * T32, T32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_gam, 2 * U);
    cb_push_back(cb_cos, U);
    cb_push_back(cb_sin, U);
    cb_push_back(cb_pos, 1);
    cb_reserve_back(cb_slot, NSL);  // filled by the peers' NoC writes, pushed once all have arrived
    // ---- x arrives by multicast from the hub
    cb_reserve_back(cb_x, KTX);
    {
        DeviceZoneScopedN("P1W-WX");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_in_id)), 1);
    }
    cb_push_back(cb_x, KTX);
    // ---- per-head partial sums of squares -> the slots of every worker touching that head (this one included);
    // each worker reduces its own heads (no reducer core: one NoC hop instead of two plus a serial reduction)
    {
        const uint32_t slots = get_write_ptr(cb_slot);  // same L1 address on every worker
        cb_wait_front(cb_psum, NHT);
        const uint32_t src = get_read_ptr(cb_psum);
        for (uint32_t t = 0; t < NHT; ++t) {
            for (uint32_t j = 0; j < np[t]; ++j) {
                noc_async_write(src + t * T32, get_noc_addr(px[t][j], py[t][j], slots + ps[t][j] * T32), T32);
            }
        }
        noc_async_write_barrier();
        for (uint32_t t = 0; t < NHT; ++t) {
            for (uint32_t j = 0; j < np[t]; ++j) {
                noc_semaphore_inc(get_noc_addr(px[t][j], py[t][j], get_semaphore(sem_rp_id)), 1);
            }
        }
        cb_pop_front(cb_psum, NHT);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rp_id)), NSL);
        cb_push_back(cb_slot, NSL);
    }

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
            if constexpr (KVQ8) {
                // the pair's bfp8 copies (compute packs them right after the bf16 tiles): pages head * HD/32 + j
                if (tsel != 0) {
                    cb_wait_front(cb_q8, 2);
                    const uint32_t q0 = get_read_ptr(cb_q8);
                    for (uint32_t o = 0; o < 2; ++o) {
                        const uint32_t page = head[u] * (HD / 32) + pair[u] + (o ? HALF : 0);
                        noc_async_write(q0 + o * Q8B, tsel == 1 ? k8.get_noc_addr(page) : v8.get_noc_addr(page), Q8B);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, 2);
            if constexpr (KVQ8) {
                if (tsel != 0) {
                    cb_pop_front(cb_q8, 2);
                }
            }
        }
    }
    cb_pop_front(cb_pos, 1);
}
