// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// clang-format off
// P2 "F1" M3 W2 ``kv_quant_rows``: the PREFILL row writer of the raw fp8_e4m3 KV pool (b5-model p2/P2_M3_R1_DESIGN_v3.md s2b, s3, s4; plan model
// ttnn/kv_quant_rows_plan.py + tests/noc_event_sim.py: the op order below IS ``kv_quant_rows_plan.core_trace``).  Row assembly = kv_quant.h
// ``write_row_rm`` (THE quantizer, audited in M3-1: a row written here is bit-equal to the row the decode writer W1 writes).
//
//   source  bf16 ROW_MAJOR ``[1, 1, tp, 512]``  page = one 1,024 B row [V 256 | K 256] (no ones: the constant blocks are written here)
//   ids     uint32 ROW_MAJOR ``[1, 1, ceil(tp / 256), 256]``  1 KB pages, the per-device pool row ids of ``kv_ids.write_ids`` (the tail of the last page is a VALID id)
//   pool    FP8 ROW_MAJOR ``[.., C]`` C = 512 (plain) / 576 (K-split: [V | ones 0x38 | K | pad 0]); page = one row = C bytes
//   flag    (KQ_NAN_FLAG only) uint32 ROW_MAJOR ``[1, 1, 32, 16]``, one 64 B page per lane
// One core takes the contiguous source rows [lo, hi); it works in batches of up to 8 rows (a batch never crosses an ids page): a double-buffered SOURCE ring
// (2 x 8 rows), ONE staging slot (8 rows of C bytes), two ids buffers (1 KB each).  NoC barriers are GLOBAL (all outstanding ops of the core), so the order is the
// protocol; per batch k:  rbar (k >= 1) | S(k+1) | wbar (k >= 1) | quant(k) | W(k), then, after the FIRST write of an ids block, the ids prefetch of the next block.
//   * wbar before quant(k) = the ACK barrier: W(k-1) has been acked, so the staging slot is free (never a flush)
//   * the pool row id is dereferenced AT ISSUE of the write (the RISC-V reads it from L1)
//   * the ids prefetch comes AFTER the first write of block c (not after its first read): an earlier prefetch overwrites the buffer block c-1's last write still dereferences (design s2b)
// Flag build (KQ_NAN_FLAG): the core counts the NaN bytes (0x7F) of its rows i < t_real (V and K); if it is an OWNER core (the id of its FIRST row is not on the scratch page 0:
// id >= 128) and the count is non-zero it writes the WHOLE 64 B page [count, 0 x 15] from a separate L1 buffer to page ``lane`` before the final wbar.  ``lane`` is one mesh-wide runtime
// arg: on the other chip pair every id is on page 0, so the gate keeps that pair's flag pages untouched (audit F-11).
// Compile-time defines: KQ_KS (0 / 1, required), KQ_NAN_FLAG (0 / 1).  CANARY defines for the silicon fault arm F' (never set in production): KQ_FAULT_FLIP (flip one bit of the first byte of every
// staged row after quant), KQ_FAULT_NO_STAGE_WBAR (drop the wbar before quant(k)).
// Compile-time args: TensorAccessorArgs source, ids, pool, [flag].  Runtime args (uint32): 0 source, 1 ids, 2 pool, 3 flag addresses, 4 lo, 5 hi, 6 n_id_pages, 7 t_real, 8 lane.
// clang-format on

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "kv_quant.h"

#ifndef KQ_KS
#error "kv_quant_rows.cpp: define KQ_KS (0 = plain 512 B row, 1 = K-split 576 B row)"
#endif
#ifndef KQ_NAN_FLAG
#define KQ_NAN_FLAG 0
#endif

namespace {
constexpr uint32_t ID_PAGE = 256;  // ids per ids page (1 KB)
constexpr uint32_t ID_PAGE_BYTES = ID_PAGE * 4;
constexpr uint32_t BATCH = 8;         // rows per batch
constexpr uint32_t SRC_BYTES = 1024;  // one source page: 512 bf16
constexpr uint32_t SRC_SLOTS = 2;
constexpr uint32_t ID_BUFFERS = 2;
constexpr uint32_t FLAG_BYTES = 64;
constexpr uint32_t N_LANES = 32;
constexpr uint32_t OWN_MIN_ID = 128;  // one pool page of rows: ids below it are the scratch page 0
// BH DRAM reads are 64 B aligned: every L1 base is aligned UP to 64 B (CBs are only 16 B aligned)
constexpr uint32_t ALIGN = 64;
constexpr bool KS = KQ_KS != 0;
constexpr uint32_t C = kv_quant::row_bytes<KS>();
static_assert(C > 0 && C % ALIGN == 0, "pool row bytes must be a positive multiple of 64 (audit F-2)");
static_assert(
    SRC_BYTES % ALIGN == 0 && ID_PAGE_BYTES % ALIGN == 0 && FLAG_BYTES == 64, "L1 regions must stay on the 64 B grid");
// L1 layout of the single scratch region, every base a multiple of 64 (offsets from the aligned base)
constexpr uint32_t SRC_OFF = 0;
constexpr uint32_t STAG_OFF = SRC_OFF + SRC_SLOTS * BATCH * SRC_BYTES;
constexpr uint32_t IDS_OFF = STAG_OFF + BATCH * C;
constexpr uint32_t FLAG_OFF = IDS_OFF + ID_BUFFERS * ID_PAGE_BYTES;
constexpr uint32_t SCRATCH_BYTES = FLAG_OFF + FLAG_BYTES;
}  // namespace

// number of 64 B pages of the scratch CB the host allocates (+1 page of slack for the aligned base); the host computes
// the same number
constexpr uint32_t KQ_SCRATCH_PAGES = SCRATCH_BYTES / ALIGN + 1;

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_arg_val<uint32_t>(1);
    const uint32_t pool_addr = get_arg_val<uint32_t>(2);
    const uint32_t lo = get_arg_val<uint32_t>(4);
    const uint32_t hi = get_arg_val<uint32_t>(5);
    const uint32_t n_id_pages = get_arg_val<uint32_t>(6);
    const uint32_t t_real = get_arg_val<uint32_t>(7);
    const uint32_t lane = get_arg_val<uint32_t>(8);
    if (lo >= hi) {
        return;  // an empty core: no op, no flag, no barrier
    }
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pool_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto pool = TensorAccessor(pool_args, pool_addr);
    const Noc noc;

    constexpr uint32_t cb_scratch = 0;
    CircularBuffer(cb_scratch).reserve_back(KQ_SCRATCH_PAGES);  // scratch only: reserved once, never pushed
    const uint32_t base = (CircularBuffer(cb_scratch).get_write_ptr() + (ALIGN - 1)) & ~(ALIGN - 1);
    const uint32_t src_l1 = base + SRC_OFF, stag_l1 = base + STAG_OFF, ids_l1 = base + IDS_OFF;

    const uint32_t p_lo = lo >> 8;  // first ids page of the core; the ids page p lives in buffer (p - p_lo) & 1
    auto slot_end = [&](uint32_t a) {
        const uint32_t block_end = ((a >> 8) + 1) << 8;
        const uint32_t end = block_end < hi ? block_end : hi;
        return (a + BATCH < end) ? (a + BATCH) : end;
    };
    auto issue_src = [&](uint32_t a, uint32_t b, uint32_t slot) {
        for (uint32_t j = 0; j < b - a; ++j) {
            noc.async_read(
                src,
                CoreLocalMem<uint32_t>(src_l1),
                SRC_BYTES,
                {.page_id = a + j},
                {.offset_bytes = (slot * BATCH + j) * SRC_BYTES});
        }
    };
    auto issue_ids = [&](uint32_t page) {
        noc.async_read(
            ids,
            CoreLocalMem<uint32_t>(ids_l1),
            ID_PAGE_BYTES,
            {.page_id = page},
            {.offset_bytes = ((page - p_lo) & 1) * ID_PAGE_BYTES});
    };

    // prologue: ids block 0 + S(0), then the barrier that lands both
    issue_ids(p_lo);
    uint32_t a = lo, b = slot_end(lo);
    issue_src(a, b, 0);
    noc.async_read_barrier();
    invalidate_l1_cache();
#if KQ_NAN_FLAG
    // per-device gate: the id of this core's FIRST row (read from the landed ids buffer 0) is not on the scratch page 0
    const bool owner = CoreLocalMem<const volatile uint32_t>(ids_l1)[lo & (ID_PAGE - 1)] >= OWN_MIN_ID;
#endif

    uint32_t nan = 0;
    for (uint32_t k = 0;; ++k) {
        const uint32_t p = a >> 8;
        if (k >= 1) {
            noc.async_read_barrier();  // S(k) (and any ids prefetch) landed
            invalidate_l1_cache();
        }
        const bool more = b < hi;
        const uint32_t nb = more ? slot_end(b) : b;
        if (more) {
            issue_src(b, nb, (k + 1) & 1);  // the slot (k+1)&1 was last read by quant(k-1), complete in program order
        }
#ifndef KQ_FAULT_NO_STAGE_WBAR
        if (k >= 1) {
            noc.async_write_barrier();  // W(k-1) acked: the staging slot is free
        }
#endif
        // quant(k): rows of this batch from the source slot into the staging slot
        for (uint32_t j = 0; j < b - a; ++j) {
            const CoreLocalMem<const volatile uint32_t> row_src(src_l1 + ((k & 1) * BATCH + j) * SRC_BYTES);
            const CoreLocalMem<volatile uint32_t> row_dst(stag_l1 + j * C);
            uint32_t n_row = 0;
            kv_quant::write_row_rm<KS>(row_src, row_dst, n_row);
#ifdef KQ_FAULT_FLIP
            *reinterpret_cast<volatile uint8_t*>(stag_l1 + j * C) ^= 1;
#endif
            if (a + j < t_real) {
                nan += n_row;
            }
        }
        // W(k): the pool row id is read from the ids buffer AT ISSUE
        const uint32_t ids_buf = ids_l1 + ((p - p_lo) & 1) * ID_PAGE_BYTES;
        const CoreLocalMem<const volatile uint32_t> id_mem(ids_buf);
        for (uint32_t j = 0; j < b - a; ++j) {
            const CoreLocalMem<volatile uint32_t> row_dst(stag_l1 + j * C);
            noc.async_write(row_dst, pool, C, {}, {.page_id = id_mem[(a + j) & (ID_PAGE - 1)], .offset_bytes = 0});
        }
        // ids prefetch of the NEXT block, right after the first write of this block (its page is inside this core's
        // range)
        if ((a == lo || (a & (ID_PAGE - 1)) == 0) && ((p + 1) << 8) < hi) {
            issue_ids(p + 1);
        }
        if (!more) {
            break;
        }
        a = b;
        b = nb;
    }
    (void)n_id_pages;
#if KQ_NAN_FLAG
    if (owner && nan != 0 && lane < N_LANES) {
        constexpr auto flag_args = TensorAccessorArgs<pool_args.next_compile_time_args_offset()>();
        const auto flag_t = TensorAccessor(flag_args, get_arg_val<uint32_t>(3));
        const CoreLocalMem<volatile uint32_t> flag(base + FLAG_OFF);
        flag[0] = nan;
        for (uint32_t w = 1; w < FLAG_BYTES / 4; ++w) {
            flag[w] = 0;  // ALL 16 words are written every time: words 1..15 are zero
        }
        noc.async_write(flag, flag_t, FLAG_BYTES, {}, {.page_id = lane, .offset_bytes = 0});
    }
#else
    (void)lane;
    (void)nan;
#endif
    noc.async_write_barrier();  // ALL row writes and the flag write acked before the kernel returns
}
