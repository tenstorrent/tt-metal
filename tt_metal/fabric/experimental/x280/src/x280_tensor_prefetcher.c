// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * x280_tensor_prefetcher.c - Production X280 Tensor Prefetcher control plane.
 *
 * Runs across all 4 X280 harts on L2CPU tile 0, driving up to 16 drisc_service
 * seats (4 seats/hart) via pipelined 4-deep CMD_STREAM descriptors in DRISC L1.
 *
 * Host -> X280 channel:
 *   - 512-slot request ring in X280 LIM (written by TensorPrefetcherManager).
 *   - All 4 harts read each slot in parallel for their owned DRISC seats and
 *     advance per-hart read cursors in dedicated cache lines.
 *
 * Honors all X280 active-image obligations:
 *   - No .bss
 *   - Polls x280_hart_stop_requested() in every wait loop
 *   - Clears every TLB window opened before returning
 */
#include "x280.h"
#include "noc.h"
#include "rt/x280_hw.h"
#include "rt/x280_idle.h"
#include "x280_tensor_prefetcher_abi.h"

#define DRISC_L1_NOC_OFFSET 0x2000000000ULL
#define DRISC_CMD_STREAM_TAG (3u << 12)

typedef struct {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t size;
    uint16_t src_noc_xy_addr;
    uint16_t dst_noc_xy_addr;
} x280_tp_kcmd_t;
_Static_assert(sizeof(x280_tp_kcmd_t) == 24, "KernelCommand must be 24 B");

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
    uint8_t pipe_flags;
    uint8_t stream_opts;
    uint8_t dma_read_cap;
} x280_tp_stream_desc_t;
_Static_assert(sizeof(x280_tp_stream_desc_t) == 64, "StreamDesc must be 64 B");

typedef struct {
    volatile uint8_t* drisc_l1;
    volatile x280_tp_ctrl_page_t* ctrl;
    uint32_t seat_idx;
    uint32_t queue_l1_addr;
    uint32_t doorbell_l1_addr;
    uint32_t stream_desc_l1_addr;
    uint32_t op_signal_forward_xy;
    uint32_t issued;
    uint32_t desc_seq;
    uint8_t stream_opts;
} local_tp_seat_t;

static inline void write_desc_to_drisc(volatile void* dst_void, const x280_tp_stream_desc_t* sd) {
    volatile uint64_t* d64 = (volatile uint64_t*)dst_void;
    uint64_t tmp[8];
    __builtin_memcpy(tmp, sd, sizeof(tmp));
    d64[0] = tmp[0];
    d64[1] = tmp[1];
    d64[2] = tmp[2];
    d64[3] = tmp[3];
    d64[4] = tmp[4];
    d64[5] = tmp[5];
    d64[6] = tmp[6];
    d64[7] = tmp[7];
}

static inline void write_kcmd_to_drisc(volatile void* dst_void, const x280_tp_kcmd_t* cmd) {
    volatile uint64_t* d64 = (volatile uint64_t*)dst_void;
    uint64_t tmp[3];
    __builtin_memcpy(tmp, cmd, sizeof(tmp));
    d64[0] = tmp[0];
    d64[1] = tmp[1];
    d64[2] = tmp[2];
}

int main(uint64_t hartid) {
    const volatile x280_hart_control_t* ctrl_rec = x280_hart_control(hartid);
    const uint64_t run_value = ctrl_rec->run_value;
    const uint64_t args_addr = x280_hart_args(hartid);
    if (args_addr == 0ULL) {
        x280_hart_set_result(hartid, X280_TP_STATUS_BAD_ARGS);
        return 0;
    }

    const x280_tp_args_t* args = (const x280_tp_args_t*)args_addr;
    volatile x280_tp_hart_status_t* hstat =
        (volatile x280_tp_hart_status_t*)(args_addr + X280_TP_OFF_STATUS + hartid * sizeof(x280_tp_hart_status_t));
    hstat->status = X280_TP_STATUS_INIT;
    hstat->seats_driven = 0u;
    hstat->reqs_processed = 0u;
    hstat->cmds_issued = 0u;
    hstat->cmds_retired = 0u;

    if (args->magic != X280_TP_MAGIC || args->num_seats == 0u || args->num_seats > X280_TP_MAX_SEATS) {
        hstat->status = X280_TP_STATUS_BAD_ARGS;
        x280_hart_set_result(hartid, X280_TP_STATUS_BAD_ARGS);
        return 0;
    }

    const uint32_t sig_base = args->signal_slots_l1_addr;
    const uint32_t sig_stride = args->signal_slot_stride;
    const uint32_t ring_mask = X280_TP_RING_SLOTS - 1u;
    volatile uint32_t* host_wr_ptr = (volatile uint32_t*)(args_addr + X280_TP_OFF_HOST_WR);
    volatile uint32_t* my_rd_ptr = (volatile uint32_t*)(args_addr + X280_TP_OFF_HART_RD + hartid * 64u);
    const volatile x280_tp_req_t* ring = (const volatile x280_tp_req_t*)(args_addr + X280_TP_OFF_RING);

    /* Disjoint TLB windows per hart, starting at 16 (clear of ARC's 0..8 and host's 192..223):
     * hart h owns windows [16 + h * 8, 16 + h * 8 + 7] (indices 16..47). */
    const uint32_t win_base = 16u + (uint32_t)hartid * 8u;
    uint32_t win_used = 0u;

    local_tp_seat_t my_seats[8];
    uint32_t my_count = 0u;

    for (uint32_t i = 0u; i < args->num_seats; ++i) {
        const x280_tp_seat_t* s = &args->seats[i];
        if (s->hart_owner != (uint32_t)hartid) {
            continue;
        }
        local_tp_seat_t* ls = &my_seats[my_count];
        ls->seat_idx = i;
        ls->queue_l1_addr = s->queue_l1_addr;
        ls->doorbell_l1_addr = s->doorbell_l1_addr;
        ls->stream_desc_l1_addr = s->stream_desc_l1_addr;
        ls->op_signal_forward_xy = s->op_signal_forward_xy;
        ls->issued = s->initial_doorbell;
        ls->desc_seq = 0u;
        ls->stream_opts = (uint8_t)s->stream_opts;
        ls->ctrl = (volatile x280_tp_ctrl_page_t*)(args_addr + X280_TP_OFF_CTRL_PAGES +
                                                   (uint64_t)i * sizeof(x280_tp_ctrl_page_t));
        /* Posted TLB on single static unicast write VC (static_vc=1, buddy=0, class=0, NOC_ORDER_POSTED)
         * preserves StreamDesc -> KernelCommand -> doorbell arrival order to each DRISC tile while
         * eliminating ~21 us of serialized non-posted store round-trips. */
        noc_tlb_2m_t tlb;
        tlb.data[0] = 0u;
        tlb.data[1] = 0u;
        tlb.data[2] = 0u;
        tlb.data[3] = 0u;
        noc_fill_tlb_2m(
            &tlb,
            s->drisc_tx,
            s->drisc_ty,
            s->drisc_tx,
            s->drisc_ty,
            DRISC_L1_NOC_OFFSET,
            NOC_ORDER_POSTED,
            /*multicast_en=*/0,
            /*num_destinations=*/0u);
        tlb.static_vc = 1u;
        tlb.static_vc_buddy = 0u; /* Unicast write buddy */
        tlb.static_vc_class = 0u; /* Unicast class (0b00) */
        const uint32_t win_idx = win_base + win_used++;
        ls->drisc_l1 = (volatile uint8_t*)noc_configure_tlb_2m_ext(win_idx, &tlb, /*use_memport=*/0);
        my_count++;
    }

    uint32_t status = X280_TP_STATUS_OK;
    uint32_t my_rd = 0u;
    uint32_t reqs_done = 0u;
    uint32_t total_issued = 0u;

    while (1) {
        if (x280_hart_stop_requested(hartid, run_value)) {
            status = X280_TP_STATUS_STOPPED;
            break;
        }
        x280_fence_ir();
        const uint32_t wr = *host_wr_ptr;
        if (my_rd == wr) {
            continue;
        }

        const volatile x280_tp_req_t* req = &ring[my_rd & ring_mask];
        const uint32_t op = req->op;

        if (op == X280_TP_OP_STOP) {
            /* Wait for all owned seats to retire every previously issued command. */
            for (uint32_t idx = 0u; idx < my_count; ++idx) {
                local_tp_seat_t* ls = &my_seats[idx];
                while (ls->ctrl->done_count != ls->issued) {
                    x280_fence_ir();
                    if (x280_hart_stop_requested(hartid, run_value)) {
                        status = X280_TP_STATUS_STOPPED;
                        break;
                    }
                }
                if (status != X280_TP_STATUS_OK) {
                    break;
                }
            }
            my_rd++;
            *my_rd_ptr = my_rd;
            x280_fence_ow();
            break;
        }

        const uint32_t smask = req->seat_mask;
        uint32_t active_idx[8];
        uint32_t n_act = 0u;
        for (uint32_t idx = 0u; idx < my_count; ++idx) {
            if (smask & (1u << my_seats[idx].seat_idx)) {
                active_idx[n_act++] = idx;
            }
        }

        if (n_act > 0u) {
            /* Ensure every active seat has room in its 4-deep StreamDesc ring. */
            for (uint32_t k = 0u; k < n_act; ++k) {
                local_tp_seat_t* ls = &my_seats[active_idx[k]];
                while ((uint32_t)(ls->issued - ls->ctrl->done_count) >= X280_TP_MAX_INFLIGHT_STREAMS) {
                    x280_fence_ir();
                    if (x280_hart_stop_requested(hartid, run_value)) {
                        status = X280_TP_STATUS_STOPPED;
                        break;
                    }
                }
                if (status != X280_TP_STATUS_OK) {
                    break;
                }
            }
            if (status != X280_TP_STATUS_OK) {
                break;
            }

            uint32_t desc_l1_per[8];
            const uint64_t dram_base = req->dram_src_base;
            const uint32_t dram_stride = req->dram_recv_stride;
            const uint32_t blk_bytes = req->block_bytes;
            const uint32_t total_blks = req->total_blocks;
            const uint32_t flags = req->flags;
            const uint32_t krow_rb = req->krow_row_bytes;
            const uint32_t krow_bs = req->krow_block_stride;

            /* Phase 1: write 64B StreamDesc to all active owned seats. */
            for (uint32_t k = 0u; k < n_act; ++k) {
                local_tp_seat_t* ls = &my_seats[active_idx[k]];
                const uint32_t s = ls->seat_idx;
                const uint32_t dslot = ls->desc_seq & (X280_TP_MAX_INFLIGHT_STREAMS - 1u);
                const uint32_t desc_l1 = ls->stream_desc_l1_addr + dslot * 64u;
                desc_l1_per[k] = desc_l1;

                x280_tp_stream_desc_t sd;
                sd.per_e = 0u;
                sd.n_load = 0u;
                sd.scatter_fan = 0u;
                sd.stream_opts = ls->stream_opts;
                sd.dma_read_cap = 0u; /* 0 = DRISC default cap (4) */
                sd.num_receivers = 0u;
                sd.max_coalesce = 0u;

                if (op == X280_TP_OP_PREFETCH) {
                    sd.dram_src_base = dram_base + (uint64_t)req->slab_byte_offset[s];
                    sd.dram_recv_stride = dram_stride;
                    sd.dram_layer_blocks = req->config_page_addr[s];
                    sd.recv_l1_base = krow_bs;
                    sd.recv_sent_l1_addr = krow_rb;
                    sd.block_bytes = blk_bytes;
                    sd.window_blocks = 0u;
                    sd.total_blocks = total_blks;
                    sd.pipe_flags = (uint8_t)(flags | X280_TP_PIPE_ENABLE);
                    if (flags & X280_TP_PIPE_STREAMING) {
                        for (uint32_t r = 0u; r < X280_TP_MAX_RECV_PER_SEAT; ++r) {
                            sd.recv_noc_xy[r] = req->rotation[s][r];
                        }
                    } else {
                        for (uint32_t r = 0u; r < X280_TP_MAX_RECV_PER_SEAT; ++r) {
                            sd.recv_noc_xy[r] = 0u;
                        }
                    }
                } else if (op == X280_TP_OP_DRAIN) {
                    sd.dram_src_base = 0ULL;
                    sd.dram_recv_stride = 0u;
                    sd.dram_layer_blocks = req->config_page_addr[s];
                    sd.recv_l1_base = 0u;
                    sd.recv_sent_l1_addr = 0u;
                    sd.block_bytes = 0u;
                    sd.window_blocks = 0u;
                    sd.total_blocks = 0u;
                    sd.pipe_flags = (uint8_t)(X280_TP_PIPE_ENABLE | X280_TP_PIPE_DRAIN);
                    for (uint32_t r = 0u; r < X280_TP_MAX_RECV_PER_SEAT; ++r) {
                        sd.recv_noc_xy[r] = 0u;
                    }
                } else {
                    /* X280_TP_OP_WAIT_SIGNAL */
                    const uint32_t slot_idx = krow_rb;
                    const uint32_t slot_addr = sig_base + slot_idx * sig_stride;
                    const uint32_t fwd_xy = (slot_idx >= X280_TP_NUM_CQ_SIGNAL_SLOTS) ? ls->op_signal_forward_xy : 0u;
                    sd.dram_src_base = 0ULL;
                    sd.dram_recv_stride = 0u;
                    sd.dram_layer_blocks = 0u;
                    sd.recv_l1_base = 0u;
                    sd.recv_sent_l1_addr = slot_addr;
                    sd.block_bytes = blk_bytes; /* wait_value */
                    sd.window_blocks = fwd_xy;
                    sd.total_blocks = 0u;
                    sd.pipe_flags = (uint8_t)(X280_TP_PIPE_ENABLE | X280_TP_PIPE_WAIT_SIG);
                    for (uint32_t r = 0u; r < X280_TP_MAX_RECV_PER_SEAT; ++r) {
                        sd.recv_noc_xy[r] = 0u;
                    }
                }

                write_desc_to_drisc(ls->drisc_l1 + desc_l1, &sd);
            }
            x280_fence_ow();

            /* Phase 2: write 24B CMD_STREAM KernelCommand to all active owned seats. */
            for (uint32_t k = 0u; k < n_act; ++k) {
                local_tp_seat_t* ls = &my_seats[active_idx[k]];
                const uint32_t qidx = ls->issued & (X280_TP_QUEUE_CAP - 1u);
                x280_tp_kcmd_t scmd;
                scmd.src_addr = (uint64_t)desc_l1_per[k];
                scmd.dst_addr = 0ULL;
                scmd.size = blk_bytes ? blk_bytes : 16u;
                scmd.src_noc_xy_addr = 0u;
                scmd.dst_noc_xy_addr = (uint16_t)DRISC_CMD_STREAM_TAG;
                write_kcmd_to_drisc(ls->drisc_l1 + ls->queue_l1_addr + qidx * X280_TP_CMD_BYTES, &scmd);
            }
            x280_fence_ow();

            /* Phase 3: ring doorbell on all active owned seats. */
            for (uint32_t k = 0u; k < n_act; ++k) {
                local_tp_seat_t* ls = &my_seats[active_idx[k]];
                ls->desc_seq++;
                ls->issued++;
                *(volatile uint32_t*)(ls->drisc_l1 + ls->doorbell_l1_addr) = ls->issued;
                total_issued++;
            }
            x280_fence_ow();
        }

        my_rd++;
        reqs_done++;
        *my_rd_ptr = my_rd;
        x280_fence_ow();
    }

    /* Release every TLB window opened by this hart before exit. */
    for (uint32_t w = 0u; w < win_used; ++w) {
        noc_clear_tlb_2m(win_base + w);
    }

    hstat->status = status;
    hstat->seats_driven = my_count;
    hstat->reqs_processed = reqs_done;
    hstat->cmds_issued = total_issued;
    hstat->cmds_retired = (my_count > 0u) ? my_seats[0].ctrl->done_count : 0u;
    x280_fence_iorw();

    x280_hart_set_result(hartid, status);
    return 0;
}
