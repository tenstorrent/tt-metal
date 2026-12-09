// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * x280_drisc_bench.c - Phase 1 X280 -> DRISC service generic-command microbenchmark.
 *
 * Drives attached DRISC service slots directly from X280 harts:
 *   - ControlPage lives in X280 LIM (DRISC writes done_count via Front Port)
 *   - CMD_BATCH lists live in X280 LIM (DRISC reads batch list via NoC)
 *   - Commands & doorbells written to DRISC L1 (0x2000000000 + offset) via 2M System Port TLBs
 *   - Optional receiver SENT credit writes to Tensix L1 via 2M System Port TLBs
 *
 * Honors all active-image obligations:
 *   - No .bss
 *   - Polls x280_hart_stop_requested() in every wait loop
 *   - Clears every TLB window it opens before returning
 *   - Uses CLINT mtime (50 MHz, 20 ns/tick) for true wall-clock timing through stalls
 */
#include "x280.h"
#include "noc.h"
#include "rt/x280_hw.h"
#include "rt/x280_idle.h"
#include "x280_drisc_bench_abi.h"

#define DRISC_L1_NOC_OFFSET 0x2000000000ULL
#define DRISC_CMD_BATCH_TAG (1u << 12)
#define DRISC_CMD_STREAM_TAG (3u << 12)

typedef struct {
    uint64_t dram_src_base;
    uint32_t dram_recv_stride;
    uint32_t dram_layer_blocks;
    uint32_t recv_l1_base;
    uint32_t recv_sent_l1_addr;
    uint32_t block_bytes;
    uint32_t window_blocks;
    uint32_t total_blocks;
    uint16_t num_receivers;
    uint16_t max_coalesce;
    uint16_t recv_noc_xy[8];
    uint16_t per_e;
    uint16_t n_load;
    uint8_t scatter_fan;
    uint8_t pad[3];
} x280_db_stream_desc_t;
_Static_assert(sizeof(x280_db_stream_desc_t) == 64, "StreamDesc must be 64 B");

typedef struct {
    volatile uint8_t* drisc_l1;
    volatile x280_db_ctrl_page_t* ctrl;
    x280_db_kernel_cmd_t* batch_slots; /* 8 * 64 cmds in LIM */
    volatile uint32_t* recv_sent[X280_DB_MAX_RECV_PER_SEAT];
    volatile uint32_t* recv_ack[X280_DB_MAX_RECV_PER_SEAT];
    uint32_t seat_idx;
    uint32_t issued;
    uint32_t retired;
    uint32_t target_cmds;
    uint32_t sent_credits;
    uint32_t recv_cursor;
    uint32_t block_cursor;
    uint32_t issued_blk[X280_DB_MAX_RECV_PER_SEAT];
    uint32_t sent_blk[X280_DB_MAX_RECV_PER_SEAT];
    uint32_t inflight_blk[X280_DB_QUEUE_CAP][X280_DB_MAX_RECV_PER_SEAT];
} local_seat_t;

static inline void write_cmd_to_drisc(volatile void* dst_void, const x280_db_kernel_cmd_t* cmd) {
    volatile uint64_t* d64 = (volatile uint64_t*)dst_void;
    uint64_t tmp[3];
    __builtin_memcpy(tmp, cmd, sizeof(tmp));
    d64[0] = tmp[0];
    d64[1] = tmp[1];
    d64[2] = tmp[2];
}

static inline void write_stream_desc_to_drisc(volatile void* dst_void, const x280_db_stream_desc_t* sd) {
    volatile uint64_t* d64 = (volatile uint64_t*)dst_void;
    uint64_t tmp[8];
    __builtin_memcpy(tmp, sd, sizeof(tmp));
    for (uint32_t k = 0; k < 8u; ++k) {
        d64[k] = tmp[k];
    }
}

static inline void fill_copy_cmd(
    x280_db_kernel_cmd_t* out,
    const x280_db_args_t* args,
    const x280_db_seat_t* s,
    uint32_t recv_idx,
    uint32_t block_idx) {
    const uint32_t ring_slot = block_idx & (args->recv_ring_blocks - 1u);
    out->src_addr = args->dram_src_base + (uint64_t)(block_idx & 63u) * args->dram_src_stride;
    out->dst_addr = args->recv_l1_base + (uint64_t)ring_slot * args->block_bytes;
    out->size = args->block_bytes;
    out->src_noc_xy_addr = (uint16_t)s->bank_noc_xy;
    out->dst_noc_xy_addr = (uint16_t)(s->recv_noc_xy[recv_idx] & 0x0FFFu);
}

static inline void post_single(local_seat_t* ls, const x280_db_args_t* args, const x280_db_seat_t* s) {
    const uint32_t qidx = ls->issued & (X280_DB_QUEUE_CAP - 1u);
    const uint32_t r = ls->recv_cursor;
    const uint32_t blk = ls->block_cursor;
    x280_db_kernel_cmd_t cmd;
    fill_copy_cmd(&cmd, args, s, r, blk);
    write_cmd_to_drisc(ls->drisc_l1 + s->queue_l1_addr + qidx * X280_DB_CMD_BYTES, &cmd);
    x280_fence_ow();
    ls->issued++;
    *(volatile uint32_t*)(ls->drisc_l1 + s->doorbell_l1_addr) = ls->issued;
    x280_fence_ow();

    ls->recv_cursor = (r + 1u == s->num_receivers) ? 0u : (r + 1u);
    if (ls->recv_cursor == 0u) {
        ls->block_cursor++;
    }
}

static inline void post_batch(
    local_seat_t* ls, const x280_db_args_t* args, const x280_db_seat_t* s, int prebuilt) {
    const uint32_t qidx = ls->issued & (X280_DB_QUEUE_CAP - 1u);
    const uint32_t n = args->batch_size;
    if (!prebuilt) {
        x280_db_kernel_cmd_t* slot_cmds = ls->batch_slots + qidx * X280_DB_BATCH_MAX_CMDS;
        uint32_t r = ls->recv_cursor;
        uint32_t blk = ls->block_cursor;
        for (uint32_t j = 0; j < n; ++j) {
            fill_copy_cmd(&slot_cmds[j], args, s, r, blk);
            r++;
            if (r == s->num_receivers) {
                r = 0u;
                blk++;
            }
        }
        ls->recv_cursor = r;
        ls->block_cursor = blk;
        /* Ensure LIM stores to batch slot are visible before DRISC reads them over NoC. */
        x280_fence_iorw();
    }

    const uint64_t batch_lim_addr = args->lim_base_addr + X280_DB_OFF_BATCH_SLOTS +
                                    (uint64_t)ls->seat_idx * (X280_DB_QUEUE_CAP * X280_DB_BATCH_SLOT_BYTES) +
                                    (uint64_t)qidx * X280_DB_BATCH_SLOT_BYTES;
    x280_db_kernel_cmd_t bcmd;
    bcmd.src_addr = batch_lim_addr;
    bcmd.dst_addr = 0ULL;
    bcmd.size = n * X280_DB_CMD_BYTES;
    bcmd.src_noc_xy_addr = (uint16_t)s->l2cpu_noc_xy;
    bcmd.dst_noc_xy_addr = (uint16_t)DRISC_CMD_BATCH_TAG;

    write_cmd_to_drisc(ls->drisc_l1 + s->queue_l1_addr + qidx * X280_DB_CMD_BYTES, &bcmd);
    x280_fence_ow();
    ls->issued++;
    *(volatile uint32_t*)(ls->drisc_l1 + s->doorbell_l1_addr) = ls->issued;
    x280_fence_ow();
}

static inline void credit_receivers(local_seat_t* ls, const x280_db_seat_t* s, uint32_t delta_cmds) {
    ls->sent_credits += delta_cmds;
    for (uint32_t r = 0; r < s->num_receivers; ++r) {
        *ls->recv_sent[r] = ls->sent_credits;
    }
    x280_fence_ow();
}

int main(uint64_t hartid) {
    const volatile x280_hart_control_t* ctrl_rec = x280_hart_control(hartid);
    const uint64_t run_value = ctrl_rec->run_value;
    const uint64_t args_addr = x280_hart_args(hartid);
    if (args_addr == 0ULL) {
        x280_hart_set_result(hartid, X280_DB_STATUS_BAD_ARGS);
        return 0;
    }

    const x280_db_args_t* args = (const x280_db_args_t*)args_addr;
    volatile x280_db_hart_result_t* res =
        (volatile x280_db_hart_result_t*)(args_addr + X280_DB_OFF_RESULTS + hartid * sizeof(x280_db_hart_result_t));

    res->status = X280_DB_STATUS_INIT;
    res->seats_driven = 0u;
    res->total_cmds = 0u;
    res->total_blocks = 0u;
    res->total_bytes = 0ULL;
    res->wall_ticks = 0ULL;
    res->min_rt_ticks = ~0ULL;
    res->max_rt_ticks = 0ULL;
    res->sum_rt_ticks = 0ULL;
    res->last_done_seen = 0u;

    if (args->magic != X280_DB_MAGIC || args->num_seats == 0u || args->num_seats > X280_DB_MAX_SEATS) {
        res->status = X280_DB_STATUS_BAD_ARGS;
        x280_hart_set_result(hartid, X280_DB_STATUS_BAD_ARGS);
        return 0;
    }

    /* Partition TLB windows disjointly by hart: hart h owns windows [h * 48, h * 48 + 47].
     * Max 4 seats/hart * (1 DRISC + 8 recv) = 36 windows <= 48, 4 * 48 = 192 <= 224. */
    const uint32_t win_base = (uint32_t)hartid * 48u;
    uint32_t win_used = 0u;

    local_seat_t my_seats[X280_DB_MAX_SEATS];
    uint32_t my_count = 0u;

    for (uint32_t i = 0; i < args->num_seats; ++i) {
        const x280_db_seat_t* s = &args->seats[i];
        if (s->hart_owner != (uint32_t)hartid) {
            continue;
        }
        local_seat_t* ls = &my_seats[my_count];
        ls->seat_idx = i;
        ls->issued = s->initial_doorbell;
        ls->retired = s->initial_doorbell;
        ls->target_cmds = s->initial_doorbell + args->num_iters;
        ls->sent_credits = 0u;
        ls->recv_cursor = 0u;
        ls->block_cursor = 0u;
        ls->ctrl = (volatile x280_db_ctrl_page_t*)(args_addr + X280_DB_OFF_CTRL_PAGES +
                                                   (uint64_t)i * sizeof(x280_db_ctrl_page_t));
        ls->batch_slots = (x280_db_kernel_cmd_t*)(args_addr + X280_DB_OFF_BATCH_SLOTS +
                                                  (uint64_t)i * (X280_DB_QUEUE_CAP * X280_DB_BATCH_SLOT_BYTES));

        const int posted = args->posted_drisc_tlb ? 1 : 0;
        const int strict = args->posted_drisc_tlb ? 0 : 1;
        ls->drisc_l1 = (volatile uint8_t*)noc_configure_tlb_2m(
            win_base + win_used++, s->drisc_tx, s->drisc_ty, DRISC_L1_NOC_OFFSET, posted, strict);

        for (uint32_t r = 0; r < s->num_receivers; ++r) {
            ls->recv_ack[r] = (volatile uint32_t*)(args_addr + X280_DB_OFF_RECV_ACKS +
                                                   (uint64_t)(i * 4u + r) * 64u);
            ls->issued_blk[r] = 0u;
            ls->sent_blk[r] = 0u;
        }
        if (args->send_credits) {
            for (uint32_t r = 0; r < s->num_receivers; ++r) {
                volatile uint8_t* rwin = (volatile uint8_t*)noc_configure_tlb_2m(
                    win_base + win_used++, s->recv_tx[r], s->recv_ty[r], 0ULL, /*posted=*/1, /*strict_order=*/0);
                ls->recv_sent[r] = (volatile uint32_t*)(rwin + args->recv_sent_l1_addr);
            }
        }
        for (uint32_t q = 0; q < X280_DB_QUEUE_CAP; ++q) {
            for (uint32_t r = 0; r < X280_DB_MAX_RECV_PER_SEAT; ++r) {
                ls->inflight_blk[q][r] = 0u;
            }
        }
        my_count++;
    }

    if (my_count == 0u) {
        res->status = X280_DB_STATUS_OK;
        x280_hart_set_result(hartid, X280_DB_STATUS_OK);
        return 0;
    }

    const uint32_t mode = args->mode;
    const int is_batch =
        (mode == X280_DB_MODE_BATCH_LATENCY || mode == X280_DB_MODE_BATCH_STREAM || mode == X280_DB_MODE_BATCH_PREBUILT);
    const int is_prebuilt = (mode == X280_DB_MODE_BATCH_PREBUILT);
    const uint32_t blocks_per_cmd = is_batch ? args->batch_size : 1u;
    const int is_latency = (mode == X280_DB_MODE_SINGLE_LATENCY || mode == X280_DB_MODE_BATCH_LATENCY);

    if (is_prebuilt) {
        for (uint32_t idx = 0; idx < my_count; ++idx) {
            local_seat_t* ls = &my_seats[idx];
            const x280_db_seat_t* s = &args->seats[ls->seat_idx];
            uint32_t r = 0u, blk = 0u;
            for (uint32_t q = 0; q < X280_DB_QUEUE_CAP; ++q) {
                x280_db_kernel_cmd_t* slot_cmds = ls->batch_slots + q * X280_DB_BATCH_MAX_CMDS;
                for (uint32_t j = 0; j < args->batch_size; ++j) {
                    fill_copy_cmd(&slot_cmds[j], args, s, r, blk);
                    r++;
                    if (r == s->num_receivers) {
                        r = 0u;
                        blk++;
                    }
                }
            }
        }
        x280_fence_iorw();
    }

    uint32_t status = X280_DB_STATUS_OK;
    uint32_t total_cmds = 0u;
    uint32_t total_blocks_all = 0u;
    uint64_t min_rt = ~0ULL;
    uint64_t max_rt = 0ULL;
    uint64_t sum_rt = 0ULL;

    const uint64_t t_start = x280_mtime();

    if (mode == X280_DB_MODE_PATH_B_STREAM) {
        /* Path B: X280 writes 56-byte StreamDesc(s) to each DRISC seat, rings CMD_STREAM doorbell(s),
         * and waits for done_count == num_streams. Tensix writes ACKED directly to DRISC L1!
         * args->send_credits = num_streams (0 or 1 -> single stream),
         * args->pad0 = max_inflight_streams (1 = sequential handoff, 2..4 = pipelined desc ring). */
        const uint32_t total_target_blocks = args->num_iters;
        const uint32_t num_streams = (args->send_credits > 1u) ? args->send_credits : 1u;
        const uint32_t blocks_per_stream = total_target_blocks / num_streams;
        uint32_t max_inflight = (args->pad0 >= 1u && args->pad0 <= 4u) ? args->pad0 : 1u;
        if (max_inflight > num_streams) max_inflight = num_streams;
        const uint32_t window = args->recv_ring_blocks;
        const uint32_t block_bytes = args->block_bytes;
        const uint32_t max_coalesce = args->batch_size; /* reuses batch_size as max_coalesce (0=auto) */

        uint32_t seat_submitted[4] = {0u, 0u, 0u, 0u};
        uint32_t seat_completed[4] = {0u, 0u, 0u, 0u};

        /* Zero ACK slots [256..383] in DRISC L1 once before starting the stream sequence. */
        for (uint32_t idx = 0; idx < my_count; ++idx) {
            local_seat_t* ls = &my_seats[idx];
            const x280_db_seat_t* s = &args->seats[ls->seat_idx];
            volatile uint64_t* ack_dst = (volatile uint64_t*)(ls->drisc_l1 + s->stream_desc_l1_addr + 256u);
            for (uint32_t k = 0; k < 16u; ++k) {
                ack_dst[k] = 0ULL;
            }
            total_blocks_all += total_target_blocks * s->num_receivers;
        }
        x280_fence_ow();

        uint32_t seats_done = 0u;
        while (seats_done < my_count) {
            if (x280_hart_stop_requested(hartid, run_value)) {
                status = X280_DB_STATUS_STOPPED;
                break;
            }
            seats_done = 0u;
            x280_fence_ir();
            for (uint32_t idx = 0; idx < my_count; ++idx) {
                local_seat_t* ls = &my_seats[idx];
                const x280_db_seat_t* s = &args->seats[ls->seat_idx];
                const uint32_t dc = ls->ctrl->done_count - s->initial_doorbell;
                seat_completed[idx] = dc;
                if (dc >= num_streams) {
                    volatile uint64_t* st = (volatile uint64_t*)(args_addr + X280_DB_OFF_SEAT_TICKS);
                    if (st[ls->seat_idx] == 0ULL) {
                        st[ls->seat_idx] = x280_mtime() - t_start;
                    }
                    seats_done++;
                    continue;
                }
                while (seat_submitted[idx] < num_streams &&
                       (seat_submitted[idx] - seat_completed[idx]) < max_inflight) {
                    const uint32_t seq_idx = seat_submitted[idx];
                    const uint32_t desc_off = (seq_idx & 3u) * 64u;
                    const uint32_t desc_l1 = s->stream_desc_l1_addr + desc_off;

                    x280_db_stream_desc_t sd;
                    sd.dram_src_base = args->dram_src_base;
                    sd.dram_recv_stride = 0u;
                    sd.dram_layer_blocks = 64u;
                    sd.recv_l1_base = (uint32_t)args->recv_l1_base;
                    sd.recv_sent_l1_addr = args->recv_sent_l1_addr;
                    sd.block_bytes = block_bytes;
                    sd.window_blocks = window;
                    sd.total_blocks = blocks_per_stream;
                    sd.num_receivers = (uint16_t)s->num_receivers;
                    sd.max_coalesce = (uint16_t)max_coalesce;
                    for (uint32_t r = 0; r < 8u; ++r) {
                        sd.recv_noc_xy[r] = (r < s->num_receivers) ? (uint16_t)(s->recv_noc_xy[r] & 0x0FFFu) : 0u;
                    }
                    sd.per_e = 0u;
                    sd.n_load = 0u;
                    sd.scatter_fan = 0u;
                    sd.pad[0] = sd.pad[1] = sd.pad[2] = 0u;
                    write_stream_desc_to_drisc(ls->drisc_l1 + desc_l1, &sd);
                    x280_fence_ow();

                    const uint32_t qidx = ls->issued & (X280_DB_QUEUE_CAP - 1u);
                    x280_db_kernel_cmd_t scmd;
                    scmd.src_addr = (uint64_t)desc_l1;
                    scmd.dst_addr = (uint64_t)(seq_idx * blocks_per_stream);
                    scmd.size = block_bytes;
                    scmd.src_noc_xy_addr = 0u;
                    scmd.dst_noc_xy_addr = (uint16_t)DRISC_CMD_STREAM_TAG;
                    write_cmd_to_drisc(ls->drisc_l1 + s->queue_l1_addr + qidx * X280_DB_CMD_BYTES, &scmd);
                    x280_fence_ow();
                    ls->issued++;
                    *(volatile uint32_t*)(ls->drisc_l1 + s->doorbell_l1_addr) = ls->issued;
                    x280_fence_ow();
                    seat_submitted[idx]++;
                }
            }
        }
        total_cmds = my_count * num_streams;
    } else if (mode == X280_DB_MODE_MOE_STREAM) {
        /* Phase 3 Option 1: Unified CMD_STREAM + indirect loads[] + contiguous scatter (fan=1,2,4).
         * Runs moe_num_calls sequential MoE weight-stream calls across all owned seats, synchronized
         * across active harts per call so wall time reflects true max across all 16 seats. */
        const uint32_t per_e = args->moe_per_e;
        const uint32_t n_load = args->moe_n_load;
        const uint32_t fan = args->moe_scatter_fan;
        const uint32_t num_calls = args->moe_num_calls ? args->moe_num_calls : 1u;
        const uint32_t chunks_per_call = n_load * per_e;
        const uint32_t window = args->recv_ring_blocks;
        const uint32_t block_bytes = args->block_bytes;
        const uint32_t active_harts = args->num_harts ? args->num_harts : 1u;
        const uint32_t loads_u64 = (n_load + 1u) >> 1;
        const uint32_t steady_state_desc = (args->send_credits == 1u);

        /* Zero ACK slots [256..383] in DRISC L1 once before call 0.
         * If steady_state_desc=1, also program the static 64 B StreamDesc once into slot 0 before call 0. */
        for (uint32_t idx = 0; idx < my_count; ++idx) {
            local_seat_t* ls = &my_seats[idx];
            const x280_db_seat_t* s = &args->seats[ls->seat_idx];
            volatile uint64_t* ack_dst = (volatile uint64_t*)(ls->drisc_l1 + s->stream_desc_l1_addr + 256u);
            for (uint32_t k = 0; k < 16u; ++k) {
                ack_dst[k] = 0ULL;
            }
            if (steady_state_desc) {
                x280_db_stream_desc_t sd;
                sd.dram_src_base = args->dram_src_base + ((s->noc != 0u) ? (uint64_t)(4u * block_bytes) : 0ULL);
                sd.dram_recv_stride = (uint32_t)args->dram_src_stride;
                sd.dram_layer_blocks = 0u;
                sd.recv_l1_base = (uint32_t)args->recv_l1_base;
                sd.recv_sent_l1_addr = args->recv_sent_l1_addr;
                sd.block_bytes = block_bytes;
                sd.window_blocks = window;
                sd.total_blocks = chunks_per_call;
                sd.num_receivers = (uint16_t)s->num_receivers;
                sd.max_coalesce = 0u;
                for (uint32_t r = 0; r < 8u; ++r) {
                    sd.recv_noc_xy[r] = (r < s->num_receivers) ? (uint16_t)(s->recv_noc_xy[r] & 0x0FFFu) : 0u;
                }
                sd.per_e = (uint16_t)per_e;
                sd.n_load = (uint16_t)n_load;
                sd.scatter_fan = (uint8_t)fan;
                sd.pad[0] = sd.pad[1] = sd.pad[2] = 0u;
                write_stream_desc_to_drisc(ls->drisc_l1 + s->stream_desc_l1_addr, &sd);
            }
            total_blocks_all += num_calls * chunks_per_call * s->num_receivers;
        }
        x280_fence_ow();

        volatile uint32_t* bar_my = (volatile uint32_t*)(args_addr + X280_DB_OFF_BARRIER + hartid * 64u);
        uint32_t bar_step = 0u;
        uint64_t prep_ticks_total = 0ULL;
        volatile uint64_t* seat_ticks = (volatile uint64_t*)(args_addr + X280_DB_OFF_SEAT_TICKS);

        for (uint32_t call = 0; call < num_calls && status == X280_DB_STATUS_OK; ++call) {
            if (active_harts > 1u) {
                ++bar_step;
                *bar_my = bar_step;
                x280_fence_iorw();
                for (uint32_t h = 0; h < active_harts; ++h) {
                    volatile uint32_t* bp = (volatile uint32_t*)(args_addr + X280_DB_OFF_BARRIER + (uint64_t)h * 64u);
                    while (*bp < bar_step) {
                        x280_fence_ir();
                        if (x280_hart_stop_requested(hartid, run_value)) {
                            status = X280_DB_STATUS_STOPPED;
                            break;
                        }
                    }
                    if (status != X280_DB_STATUS_OK) break;
                }
                if (status != X280_DB_STATUS_OK) break;
            }

            const uint64_t call_t0 = x280_mtime();
            const uint32_t desc_off = steady_state_desc ? 0u : ((call & 3u) * 64u);
            const uint32_t init_seq = call * chunks_per_call;

            /* Prep loads[] + (full or dynamic-only) StreamDesc + 24B CMD_STREAM + 1 doorbell per owned seat. */
            const uint64_t p0 = x280_mtime();
            for (uint32_t idx = 0; idx < my_count; ++idx) {
                local_seat_t* ls = &my_seats[idx];
                const x280_db_seat_t* s = &args->seats[ls->seat_idx];
                const uint32_t desc_l1 = s->stream_desc_l1_addr + desc_off;
                const uint32_t loads_l1 = s->stream_desc_l1_addr + 384u;

                volatile uint64_t* ld_dst = (volatile uint64_t*)(ls->drisc_l1 + loads_l1);
                for (uint32_t k = 0; k < loads_u64; ++k) {
                    uint64_t pair = (uint64_t)args->moe_loads[2u * k] |
                                    ((uint64_t)args->moe_loads[2u * k + 1u] << 32);
                    ld_dst[k] = pair;
                }

                if (steady_state_desc) {
                    /* Dynamic-only update: total_blocks (offset 32) + word [per_e|n_load|fan] (offset 56). */
                    *(volatile uint32_t*)(ls->drisc_l1 + desc_l1 + 32u) = chunks_per_call;
                    const uint64_t tail =
                        (uint64_t)(uint16_t)per_e | ((uint64_t)(uint16_t)n_load << 16) | ((uint64_t)(uint8_t)fan << 32);
                    *(volatile uint64_t*)(ls->drisc_l1 + desc_l1 + 56u) = tail;
                } else {
                    x280_db_stream_desc_t sd;
                    sd.dram_src_base = args->dram_src_base + ((s->noc != 0u) ? (uint64_t)(4u * block_bytes) : 0ULL);
                    sd.dram_recv_stride = (uint32_t)args->dram_src_stride;
                    sd.dram_layer_blocks = 0u; /* default slot loads[] addr */
                    sd.recv_l1_base = (uint32_t)args->recv_l1_base;
                    sd.recv_sent_l1_addr = args->recv_sent_l1_addr;
                    sd.block_bytes = block_bytes;
                    sd.window_blocks = window;
                    sd.total_blocks = chunks_per_call;
                    sd.num_receivers = (uint16_t)s->num_receivers;
                    sd.max_coalesce = 0u;
                    for (uint32_t r = 0; r < 8u; ++r) {
                        sd.recv_noc_xy[r] = (r < s->num_receivers) ? (uint16_t)(s->recv_noc_xy[r] & 0x0FFFu) : 0u;
                    }
                    sd.per_e = (uint16_t)per_e;
                    sd.n_load = (uint16_t)n_load;
                    sd.scatter_fan = (uint8_t)fan;
                    sd.pad[0] = sd.pad[1] = sd.pad[2] = 0u;
                    write_stream_desc_to_drisc(ls->drisc_l1 + desc_l1, &sd);
                }
                x280_fence_ow();

                const uint32_t qidx = ls->issued & (X280_DB_QUEUE_CAP - 1u);
                x280_db_kernel_cmd_t scmd;
                scmd.src_addr = (uint64_t)desc_l1;
                scmd.dst_addr = (uint64_t)init_seq;
                scmd.size = block_bytes;
                scmd.src_noc_xy_addr = 0u;
                scmd.dst_noc_xy_addr = (uint16_t)DRISC_CMD_STREAM_TAG;
                write_cmd_to_drisc(ls->drisc_l1 + s->queue_l1_addr + qidx * X280_DB_CMD_BYTES, &scmd);
                x280_fence_ow();
                ls->issued++;
                *(volatile uint32_t*)(ls->drisc_l1 + s->doorbell_l1_addr) = ls->issued;
                x280_fence_ow();
            }
            prep_ticks_total += x280_mtime() - p0;

            uint32_t done_mask = 0u;
            const uint32_t all_mask = (1u << my_count) - 1u;
            while (done_mask != all_mask) {
                if (x280_hart_stop_requested(hartid, run_value)) {
                    status = X280_DB_STATUS_STOPPED;
                    break;
                }
                x280_fence_ir();
                for (uint32_t idx = 0; idx < my_count; ++idx) {
                    if (done_mask & (1u << idx)) continue;
                    local_seat_t* ls = &my_seats[idx];
                    const x280_db_seat_t* s = &args->seats[ls->seat_idx];
                    const uint32_t dc = ls->ctrl->done_count - s->initial_doorbell;
                    if (dc >= call + 1u) {
                        seat_ticks[ls->seat_idx] += x280_mtime() - call_t0;
                        done_mask |= (1u << idx);
                    }
                }
            }
            if (status != X280_DB_STATUS_OK) break;

            if (active_harts > 1u) {
                ++bar_step;
                *bar_my = bar_step;
                x280_fence_iorw();
                for (uint32_t h = 0; h < active_harts; ++h) {
                    volatile uint32_t* bp = (volatile uint32_t*)(args_addr + X280_DB_OFF_BARRIER + (uint64_t)h * 64u);
                    while (*bp < bar_step) {
                        x280_fence_ir();
                        if (x280_hart_stop_requested(hartid, run_value)) {
                            status = X280_DB_STATUS_STOPPED;
                            break;
                        }
                    }
                    if (status != X280_DB_STATUS_OK) break;
                }
                if (status != X280_DB_STATUS_OK) break;
            }

            const uint64_t dt = x280_mtime() - call_t0;
            if (dt < min_rt) min_rt = dt;
            if (dt > max_rt) max_rt = dt;
            sum_rt += dt;
        }

        volatile uint64_t* pt = (volatile uint64_t*)(args_addr + X280_DB_OFF_PREP_TICKS);
        pt[hartid] = prep_ticks_total;
        total_cmds = my_count * num_calls;
    } else if (mode == X280_DB_MODE_CREDIT_STREAM) {
        /* Real Tensix credit-paced streaming with wrap-safe contiguous coalescing.
         * Cache all read-only args/seat fields in registers/stack so the hot loop touches
         * uncached LIM ONLY for ctrl->done_count, recv_ack[], and the 3x64b batch stores! */
        const uint32_t target_blocks = args->num_iters;
        const uint32_t window = args->recv_ring_blocks;
        const uint32_t window_mask = window - 1u;
        const uint32_t block_bytes = args->block_bytes;
        const uint64_t dram_src_base = args->dram_src_base;
        const uint64_t recv_l1_base = args->recv_l1_base;
        const uint64_t lim_base = args->lim_base_addr;
        const uint32_t batch_cap = (args->batch_size > X280_DB_BATCH_MAX_CMDS) ? X280_DB_BATCH_MAX_CMDS : args->batch_size;
        const int credit_prebuilt = (args->send_credits == 3u);
        uint32_t max_coalesce = (args->send_credits == 2u) ? 1u : (24576u / block_bytes);
        if (max_coalesce == 0u) max_coalesce = 1u;
        /* For tight rings (win <= 4), cap coalescing at window/2 so 2 half-windows pipeline in flight! */
        if (window <= 4u && max_coalesce > (window >> 1)) {
            max_coalesce = (window >> 1) ? (window >> 1) : 1u;
        }

        /* Cache per-seat constants in local stack (cached/register-friendly, not uncached LIM). */
        uint32_t sc_nrecv[X280_DB_MAX_SEATS];
        uint32_t sc_q_off[X280_DB_MAX_SEATS];
        uint32_t sc_bell_off[X280_DB_MAX_SEATS];
        uint16_t sc_l2_xy[X280_DB_MAX_SEATS];
        uint64_t sc_batch_base[X280_DB_MAX_SEATS];
        uint64_t sc_w2_hi[X280_DB_MAX_SEATS][X280_DB_MAX_RECV_PER_SEAT];
        for (uint32_t idx = 0; idx < my_count; ++idx) {
            const uint32_t si = my_seats[idx].seat_idx;
            const x280_db_seat_t* s = &args->seats[si];
            sc_nrecv[idx] = s->num_receivers;
            sc_q_off[idx] = s->queue_l1_addr;
            sc_bell_off[idx] = s->doorbell_l1_addr;
            sc_l2_xy[idx] = (uint16_t)s->l2cpu_noc_xy;
            sc_batch_base[idx] =
                lim_base + X280_DB_OFF_BATCH_SLOTS + (uint64_t)si * (X280_DB_QUEUE_CAP * X280_DB_BATCH_SLOT_BYTES);
            const uint64_t bank_hi = ((uint64_t)(s->bank_noc_xy & 0xFFFFu)) << 32;
            for (uint32_t r = 0; r < sc_nrecv[idx]; ++r) {
                sc_w2_hi[idx][r] = bank_hi | (((uint64_t)(s->recv_noc_xy[r] & 0x0FFFu)) << 48);
            }
            if (credit_prebuilt) {
                /* Pre-fill all 8 batch slots in LIM once (zero per-cmd LIM writes in hot loop!). */
                for (uint32_t q = 0; q < X280_DB_QUEUE_CAP; ++q) {
                    uint64_t* slot_u64 = (uint64_t*)(my_seats[idx].batch_slots + q * X280_DB_BATCH_MAX_CMDS);
                    for (uint32_t j = 0; j < batch_cap; ++j) {
                        const uint32_t r = j & 3u;
                        const uint32_t blk = (j >> 2) & window_mask;
                        uint64_t* dst = slot_u64 + j * 3u;
                        dst[0] = dram_src_base + (uint64_t)(blk & 63u) * block_bytes;
                        dst[1] = recv_l1_base + (uint64_t)blk * block_bytes;
                        dst[2] = (uint64_t)(max_coalesce * block_bytes) | sc_w2_hi[idx][r];
                    }
                }
            }
        }
        if (credit_prebuilt) {
            x280_fence_iorw();
        }

        uint32_t seats_done = 0u;
        while (seats_done < my_count) {
            if (x280_hart_stop_requested(hartid, run_value)) {
                status = X280_DB_STATUS_STOPPED;
                break;
            }
            seats_done = 0u;
            for (uint32_t idx = 0; idx < my_count; ++idx) {
                local_seat_t* ls = &my_seats[idx];
                const uint32_t nrecv = sc_nrecv[idx];

                /* 1. Retire completed DRISC batches and push updated SENT credits to receivers. */
                x280_fence_ir();
                const uint32_t done = ls->ctrl->done_count;
                if (done != ls->retired) {
                    uint32_t updated_mask = 0u;
                    while (ls->retired != done) {
                        const uint32_t qidx = ls->retired & (X280_DB_QUEUE_CAP - 1u);
                        for (uint32_t r = 0; r < nrecv; ++r) {
                            const uint32_t b = ls->inflight_blk[qidx][r];
                            if (b != 0u) {
                                ls->sent_blk[r] += b;
                                ls->inflight_blk[qidx][r] = 0u;
                                updated_mask |= (1u << r);
                            }
                        }
                        ls->retired++;
                        total_cmds++;
                    }
                    for (uint32_t r = 0; r < nrecv; ++r) {
                        if (updated_mask & (1u << r)) {
                            *ls->recv_sent[r] = ls->sent_blk[r];
                        }
                    }
                    x280_fence_ow();
                }

                /* 2. Build & submit coalesced CMD_BATCH from available per-receiver credits in LIM.
                 * Keep per-receiver state in scalar CPU registers (stack lives in uncached LIM!). */
                if ((uint32_t)(ls->issued - ls->retired) < X280_DB_QUEUE_CAP) {
                    const uint32_t a0 = *ls->recv_ack[0];
                    const uint32_t a1 = *ls->recv_ack[1];
                    const uint32_t a2 = *ls->recv_ack[2];
                    const uint32_t a3 = *ls->recv_ack[3];
                    uint32_t i0 = ls->issued_blk[0];
                    uint32_t i1 = ls->issued_blk[1];
                    uint32_t i2 = ls->issued_blk[2];
                    uint32_t i3 = ls->issued_blk[3];
                    const uint64_t h0 = sc_w2_hi[idx][0];
                    const uint64_t h1 = sc_w2_hi[idx][1];
                    const uint64_t h2 = sc_w2_hi[idx][2];
                    const uint64_t h3 = sc_w2_hi[idx][3];
                    const uint64_t bbase = sc_batch_base[idx];
                    const uint32_t qoff = sc_q_off[idx];
                    const uint32_t boff = sc_bell_off[idx];
                    const uint16_t l2xy = sc_l2_xy[idx];
                    volatile uint8_t* dl1 = ls->drisc_l1;
                    x280_db_kernel_cmd_t* bslots = ls->batch_slots;
                    uint32_t issued_local = ls->issued;
                    const uint32_t retired_local = ls->retired;

                    while ((uint32_t)(issued_local - retired_local) < X280_DB_QUEUE_CAP) {
                        const uint32_t qidx = issued_local & (X280_DB_QUEUE_CAP - 1u);
                        uint64_t* dst = (uint64_t*)(bslots + qidx * X280_DB_BATCH_MAX_CMDS);
                        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                        uint32_t ncmds = 0u;

                        /* Fast register-only batch builder (0 stack/LIM reads inside loop). */
#define EMIT_RECV(I_VAR, A_VAL, B_VAR, H_VAL)                                                   \
    do {                                                                                        \
        if ((I_VAR) < target_blocks && ncmds < batch_cap) {                                     \
            const uint32_t in_r = (I_VAR) - (A_VAL);                                            \
            if (in_r < window) {                                                                \
                uint32_t run = window - in_r;                                                   \
                const uint32_t rem = target_blocks - (I_VAR);                                   \
                if (rem < run) run = rem;                                                       \
                const uint32_t rpos = (I_VAR) & window_mask;                                    \
                const uint32_t cring = window - rpos;                                           \
                if (cring < run) run = cring;                                                   \
                const uint32_t dpos = (I_VAR) & 63u;                                            \
                const uint32_t cdram = 64u - dpos;                                              \
                if (cdram < run) run = cdram;                                                   \
                if (max_coalesce < run) run = max_coalesce;                                     \
                if (!credit_prebuilt) {                                                         \
                    dst[0] = dram_src_base + (uint64_t)dpos * block_bytes;                      \
                    dst[1] = recv_l1_base + (uint64_t)rpos * block_bytes;                       \
                    dst[2] = (uint64_t)(run * block_bytes) | (H_VAL);                           \
                    dst += 3;                                                                   \
                }                                                                               \
                (I_VAR) += run;                                                                 \
                (B_VAR) += run;                                                                 \
                total_blocks_all += run;                                                        \
                ncmds++;                                                                        \
                added++;                                                                        \
            }                                                                                   \
        }                                                                                       \
    } while (0)

                        while (ncmds < batch_cap) {
                            uint32_t added = 0u;
                            EMIT_RECV(i0, a0, b0, h0);
                            EMIT_RECV(i1, a1, b1, h1);
                            EMIT_RECV(i2, a2, b2, h2);
                            EMIT_RECV(i3, a3, b3, h3);
                            if (added == 0u) {
                                break;
                            }
                        }
#undef EMIT_RECV

                        if (ncmds == 0u) {
                            break;
                        }

                        ls->inflight_blk[qidx][0] = b0;
                        ls->inflight_blk[qidx][1] = b1;
                        ls->inflight_blk[qidx][2] = b2;
                        ls->inflight_blk[qidx][3] = b3;
                        if (!credit_prebuilt) {
                            x280_fence_iorw();
                        }

                        const uint64_t batch_lim_addr = bbase + (uint64_t)qidx * X280_DB_BATCH_SLOT_BYTES;
                        volatile uint64_t* qdst = (volatile uint64_t*)(dl1 + qoff + qidx * X280_DB_CMD_BYTES);
                        qdst[0] = batch_lim_addr;
                        qdst[1] = 0ULL;
                        qdst[2] = (uint64_t)(ncmds * X280_DB_CMD_BYTES) | ((uint64_t)l2xy << 32) |
                                  ((uint64_t)DRISC_CMD_BATCH_TAG << 48);
                        x280_fence_ow();
                        issued_local++;
                        *(volatile uint32_t*)(dl1 + boff) = issued_local;
                        x280_fence_ow();
                    }

                    ls->issued = issued_local;
                    ls->issued_blk[0] = i0;
                    ls->issued_blk[1] = i1;
                    ls->issued_blk[2] = i2;
                    ls->issued_blk[3] = i3;
                }

                uint32_t all_sent = (ls->retired == ls->issued) ? 1u : 0u;
                for (uint32_t r = 0; r < nrecv; ++r) {
                    if (ls->sent_blk[r] < target_blocks) {
                        all_sent = 0u;
                    }
                }
                if (all_sent) {
                    volatile uint64_t* st = (volatile uint64_t*)(args_addr + X280_DB_OFF_SEAT_TICKS);
                    if (st[ls->seat_idx] == 0ULL) {
                        st[ls->seat_idx] = x280_mtime() - t_start;
                    }
                    seats_done++;
                }
            }
        }
    } else if (is_latency) {
        /* Sequential 1-command round-trip timing per seat */
        for (uint32_t idx = 0; idx < my_count && status == X280_DB_STATUS_OK; ++idx) {
            local_seat_t* ls = &my_seats[idx];
            const x280_db_seat_t* s = &args->seats[ls->seat_idx];
            while (ls->retired != ls->target_cmds) {
                const uint64_t c0 = x280_mtime();
                if (is_batch) {
                    post_batch(ls, args, s, 0);
                } else {
                    post_single(ls, args, s);
                }
                while (1) {
                    x280_fence_ir();
                    if (ls->ctrl->done_count == ls->issued) {
                        break;
                    }
                    if (x280_hart_stop_requested(hartid, run_value)) {
                        status = X280_DB_STATUS_STOPPED;
                        break;
                    }
                }
                if (status != X280_DB_STATUS_OK) {
                    break;
                }
                if (args->send_credits) {
                    credit_receivers(ls, s, 1u);
                }
                const uint64_t dt = x280_mtime() - c0;
                if (dt < min_rt) min_rt = dt;
                if (dt > max_rt) max_rt = dt;
                sum_rt += dt;
                ls->retired = ls->issued;
                total_cmds++;
            }
        }
    } else {
        /* Streaming mode: keep every owned seat's 8-entry queue full until all retired */
        uint32_t seats_done = 0u;
        while (seats_done < my_count) {
            if (x280_hart_stop_requested(hartid, run_value)) {
                status = X280_DB_STATUS_STOPPED;
                break;
            }
            seats_done = 0u;
            for (uint32_t idx = 0; idx < my_count; ++idx) {
                local_seat_t* ls = &my_seats[idx];
                const x280_db_seat_t* s = &args->seats[ls->seat_idx];

                x280_fence_ir();
                const uint32_t done = ls->ctrl->done_count;
                const uint32_t delta = done - ls->retired;
                if (delta != 0u) {
                    ls->retired = done;
                    total_cmds += delta;
                    if (args->send_credits) {
                        credit_receivers(ls, s, delta);
                    }
                }

                while ((uint32_t)(ls->issued - ls->retired) < X280_DB_QUEUE_CAP && ls->issued != ls->target_cmds) {
                    if (is_batch) {
                        post_batch(ls, args, s, is_prebuilt);
                    } else {
                        post_single(ls, args, s);
                    }
                }

                if (ls->retired == ls->target_cmds) {
                    volatile uint64_t* st = (volatile uint64_t*)(args_addr + X280_DB_OFF_SEAT_TICKS);
                    if (st[ls->seat_idx] == 0ULL) {
                        st[ls->seat_idx] = x280_mtime() - t_start;
                    }
                    seats_done++;
                }
            }
        }
    }

    const uint64_t t_end = x280_mtime();

    /* Release every TLB window opened by this hart before exit. */
    for (uint32_t w = 0; w < win_used; ++w) {
        noc_clear_tlb_2m(win_base + w);
    }

    res->status = status;
    res->seats_driven = my_count;
    res->total_cmds = total_cmds;
    res->total_blocks =
        (mode == X280_DB_MODE_CREDIT_STREAM || mode == X280_DB_MODE_PATH_B_STREAM ||
         mode == X280_DB_MODE_MOE_STREAM)
            ? total_blocks_all
            : (total_cmds * blocks_per_cmd);
    res->total_bytes = (uint64_t)res->total_blocks * (uint64_t)args->block_bytes;
    res->wall_ticks = t_end - t_start;
    res->min_rt_ticks = (min_rt == ~0ULL) ? 0ULL : min_rt;
    res->max_rt_ticks = max_rt;
    res->sum_rt_ticks = sum_rt;
    res->last_done_seen = my_seats[0].ctrl->done_count;
    x280_fence_iorw();

    x280_hart_set_result(hartid, status);
    return 0;
}
