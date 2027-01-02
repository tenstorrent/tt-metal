// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Combined scan + worker-reader kernel (NCRISC), runs on EVERY worker core.
//
// Phases:
//   1. Local count of metadata slice [my_slice_start, my_slice_end).
//   2. Lead core (0,0) reduces counts, computes offsets, computes per-core
//      starts, pre-fills plan/grouped_scores/k_slot with sentinels, signals
//      all cores.
//   3. Each core scatters plan + grouped_scores + k_slot entries for its
//      slice, using its per-core start.
//   4. Lead core signals plan_ready_sem on all cores.
//   5. Each core does worker-reader work: gather rows from `dispatched` into
//      cb_src0 for its assigned tile-rows.
//
// Compile-time args (in order):
//   0: h
//   1: num_chunks
//   2: hidden_chunk_bytes
//   3: tiles_per_chunk
//   4: last_chunk_bytes
//   5: total_rows         (D*B*S)
//   6: k                  (topk)
//   7: e_local
//   8: t_cap
//   9: num_total_cores    (number of cores running this kernel)
//   10: shared_slot_u32   (per-core shared-table slot size in uint32s;
//                          host picks round_up(e_local, L1_ALIGN_U32))
//   11: l1_align_u32           (arch NOC L1 write alignment in uint32s)
//   12,13: lead_core_x, lead_core_y
//   14,15,16: scan_phase{1,2,3}_sem_id
//   17: plan_ready_sem_id
//   18: shared_tables_offset   (offset within lead's cb_scan to shared tables)
//   19-23: mcast rectangle     (sx, sy, ex, ey, num_dests_incl_self) used for
//                              phase2/plan_ready broadcast via
//                              mcast_sender_signal_receivers_loopback
//   24: cb_id_ctrl
//   25+: TensorAccessorArgs for plan, dispatched, metadata, counts, offsets,
//        leids, scores, grouped_scores, k_slot
//
// Runtime args (14 total):
//   0: plan_addr             1: dispatched_addr
//   2: my_worker_start       3: my_worker_count
//   4: metadata_addr         5: counts_addr
//   6: offsets_addr          7: leids_addr
//   8: my_core_idx           9: my_slice_start      10: my_slice_end
//   11: scores_addr         12: grouped_scores_addr 13: k_slot_addr

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

constexpr uint32_t cb_src0 = tt::CBIndex::c_0;
constexpr uint32_t cb_plan = tt::CBIndex::c_4;
constexpr uint32_t cb_scan = tt::CBIndex::c_3;

constexpr uint32_t h = get_compile_time_arg_val(0);
constexpr uint32_t num_chunks = get_compile_time_arg_val(1);
constexpr uint32_t hidden_chunk_bytes = get_compile_time_arg_val(2);
constexpr uint32_t tiles_per_chunk = get_compile_time_arg_val(3);
constexpr uint32_t last_chunk_bytes = get_compile_time_arg_val(4);
constexpr uint32_t total_rows = get_compile_time_arg_val(5);
constexpr uint32_t k = get_compile_time_arg_val(6);
constexpr uint32_t e_local = get_compile_time_arg_val(7);
constexpr uint32_t t_cap = get_compile_time_arg_val(8);
constexpr uint32_t num_total_cores = get_compile_time_arg_val(9);
// Per-core shared-table slot size in uint32s: host picks
// round_up_to_align(e_local) so each slot is a multiple of the arch's L1
// alignment and holds exactly e_local uint32s with minimum padding.
constexpr uint32_t SHARED_SLOT_U32 = get_compile_time_arg_val(10);
// Arch-specific NOC L1 write alignment expressed in uint32s
// (= tt::tt_metal::hal::get_l1_alignment() / 4). 4 on WH/BH today, 2 or 8
// on other parts.
constexpr uint32_t L1_ALIGN_U32 = get_compile_time_arg_val(11);
// Globally-constant values previously passed as RT args, now baked in as CT.
constexpr uint32_t lead_core_x = get_compile_time_arg_val(12);
constexpr uint32_t lead_core_y = get_compile_time_arg_val(13);
constexpr uint32_t scan_phase1_sem_id = get_compile_time_arg_val(14);
constexpr uint32_t scan_phase2_sem_id = get_compile_time_arg_val(15);
constexpr uint32_t scan_phase3_sem_id = get_compile_time_arg_val(16);
constexpr uint32_t plan_ready_sem_id = get_compile_time_arg_val(17);
constexpr uint32_t shared_tables_offset = get_compile_time_arg_val(18);
constexpr uint32_t mcast_sx = get_compile_time_arg_val(19);
constexpr uint32_t mcast_sy = get_compile_time_arg_val(20);
constexpr uint32_t mcast_ex = get_compile_time_arg_val(21);
constexpr uint32_t mcast_ey = get_compile_time_arg_val(22);
constexpr uint32_t mcast_num_dests_incl_self = get_compile_time_arg_val(23);
constexpr uint32_t cb_id_ctrl = get_compile_time_arg_val(24);

constexpr auto plan_args = TensorAccessorArgs<25>();
constexpr auto dispatched_args = TensorAccessorArgs<plan_args.next_compile_time_args_offset()>();
constexpr auto metadata_args = TensorAccessorArgs<dispatched_args.next_compile_time_args_offset()>();
constexpr auto counts_args = TensorAccessorArgs<metadata_args.next_compile_time_args_offset()>();
constexpr auto offsets_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
constexpr auto leids_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
constexpr auto scores_args = TensorAccessorArgs<leids_args.next_compile_time_args_offset()>();
constexpr auto gs_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
constexpr auto ks_args = TensorAccessorArgs<gs_args.next_compile_time_args_offset()>();
// The accessor chain must consume the host's CT-arg stream exactly; a host
// built against a different arg table shifts every accessor base and can
// silently parse page sizes as config words.
static_assert(
    ks_args.next_compile_time_args_offset() == kernel_compile_time_args.size(),
    "moe_group_combined_kernel: compile-time arg count differs from host emission — "
    "rebuild the ttml host library to match this kernel source");

constexpr uint32_t md_aligned_page = decltype(metadata_args)::AlignedPageSize;
constexpr uint32_t sc_aligned_page = decltype(scores_args)::AlignedPageSize;
constexpr uint32_t leids_aligned_page = decltype(leids_args)::AlignedPageSize;
constexpr uint32_t cnt_page_bytes = decltype(counts_args)::AlignedPageSize;
constexpr uint32_t off_page_bytes = decltype(offsets_args)::AlignedPageSize;

constexpr uint32_t SENTINEL = 0xFFFFFFFFU;
constexpr uint16_t K_SLOT_SENTINEL = 0xFFFFU;
constexpr uint32_t PLAN_CHUNK = 32U;
constexpr uint32_t PREFILL_SEED_ENTRIES = 32U;
// Wide L1 seed words: each uint64 covers two plan uint32s or four k_slot uint16s.
constexpr uint64_t PLAN_SEED_U64 = (static_cast<uint64_t>(SENTINEL) << 32) | static_cast<uint64_t>(SENTINEL);
constexpr uint64_t KS_SEED_U64 =
    (static_cast<uint64_t>(K_SLOT_SENTINEL) << 48) | (static_cast<uint64_t>(K_SLOT_SENTINEL) << 32) |
    (static_cast<uint64_t>(K_SLOT_SENTINEL) << 16) | static_cast<uint64_t>(K_SLOT_SENTINEL);
constexpr uint32_t MD_ROW_STRIDE_U16 = md_aligned_page / sizeof(uint16_t);
constexpr uint32_t SC_ROW_STRIDE_U16 = sc_aligned_page / sizeof(uint16_t);  // bf16 stride per row
// SHARED_SLOT_U32 is defined above from CT arg 10. Each shared-table slot is
// SHARED_SLOT_U32 uint32s (multiple of 16B) to keep adjacent cores' writes
// from overlapping and to meet the NOC L1 write address alignment.

// A core's rows of an expert start wherever the previous core's rows end, so a table write may start anywhere
// inside a 16 B word of DRAM, and a NoC write from L1 to DRAM needs its source at the same offset inside the word.
// So the entries a core stages for rows r, r + 1, ... of an expert sit at indices r % STAGE_PERIOD,
// r % STAGE_PERIOD + 1, ... of the expert's staging chunk: STAGE_PERIOD entries are one word of the two 2-byte
// tables (bf16 grouped_scores, uint16 k_slot) and two words of uint32 plan.
constexpr uint32_t STAGE_PERIOD = L1_ALIGN_U32 * 2U;
constexpr uint32_t STAGE_PERIOD_MASK = STAGE_PERIOD - 1U;
static_assert(
    STAGE_PERIOD * sizeof(uint16_t) == NOC_DRAM_WRITE_ALIGNMENT_BYTES,
    "STAGE_PERIOD 2-byte entries must be one word of a NoC write to DRAM");
static_assert(
    (STAGE_PERIOD & STAGE_PERIOD_MASK) == 0U && PLAN_CHUNK % STAGE_PERIOD == 0U,
    "a staging chunk must hold a whole number of periods");
static_assert(32U % NOC_DRAM_WRITE_ALIGNMENT_BYTES == 0U, "the staging chunks start at multiples of 32 B");

void kernel_main() {
    // ---- Runtime args (only per-core + buffer addrs; everything globally
    //      constant has been moved to CT args above) ----
    const uint32_t plan_addr = get_arg_val<uint32_t>(0);
    const uint32_t dispatched_addr = get_arg_val<uint32_t>(1);
    const uint32_t my_worker_start = get_arg_val<uint32_t>(2);
    const uint32_t my_worker_count = get_arg_val<uint32_t>(3);
    const uint32_t metadata_addr = get_arg_val<uint32_t>(4);
    const uint32_t counts_addr = get_arg_val<uint32_t>(5);
    const uint32_t offsets_addr = get_arg_val<uint32_t>(6);
    const uint32_t leids_addr = get_arg_val<uint32_t>(7);
    const uint32_t my_core_idx = get_arg_val<uint32_t>(8);
    const uint32_t my_slice_start = get_arg_val<uint32_t>(9);
    const uint32_t my_slice_end = get_arg_val<uint32_t>(10);
    const uint32_t scores_addr = get_arg_val<uint32_t>(11);
    const uint32_t gs_addr = get_arg_val<uint32_t>(12);
    const uint32_t ks_addr = get_arg_val<uint32_t>(13);
    constexpr uint32_t worker_stride = num_total_cores;  // strided tile-row interleave

    // ---- Address generators ----
    const auto plan_addrgen = TensorAccessor(plan_args, plan_addr);
    // Default page stride (AlignedPageSize): row pages sit at
    // round_up(h*2, DRAM_ALIGN) intervals within a bank, so passing the raw
    // h*2 here would misaddress every row after the first whenever h*2 isn't
    // DRAM-aligned.
    const auto dispatched_addrgen = TensorAccessor(dispatched_args, dispatched_addr);
    const auto md_addrgen = TensorAccessor(metadata_args, metadata_addr);
    const auto cnt_addrgen = TensorAccessor(counts_args, counts_addr);
    const auto off_addrgen = TensorAccessor(offsets_args, offsets_addr);
    const auto leids_addrgen = TensorAccessor(leids_args, leids_addr);
    const auto scores_addrgen = TensorAccessor(scores_args, scores_addr);
    const auto gs_addrgen = TensorAccessor(gs_args, gs_addr);
    const auto ks_addrgen = TensorAccessor(ks_args, ks_addr);

    // ---- L1 scratch layout in cb_scan ----
    // [stage(STAGE_U32 uint32s)] [leids_buf(32B)] [counts(e_local)] [offsets(e_local+1)] [cursors(e_local)]
    // [shared_local_counts_table(num_total_cores * e_local)] [shared_per_core_start_table(...)]
    // [md_block (32B aligned)] [plan_stage(e_local * PLAN_CHUNK)] [fill(e_local)]
    //
    // stage must hold the largest DMA we issue from it: the offsets write of
    // off_page_bytes, the offsets tensor's aligned page. offsets is a DRAM tensor,
    // so that is round_up((e_local+1)*4, DRAM alignment), 64 B steps on BH.
    // Pin a 32-uint32 (128B) minimum so leids_buf stays at a stable offset for
    // small e_local; for larger e_local, scale the staging area to off_page_bytes
    // so writes never spill into leids_buf.
    constexpr uint32_t STAGE_U32 =
        (off_page_bytes / sizeof(uint32_t) >= 32U) ? (off_page_bytes / sizeof(uint32_t)) : 32U;
    // leids_buf holds e_local uint16s. The reader DMAs leids_aligned_page bytes
    // into it (TensorAccessor's L1-aligned page size for the leids tensor), so
    // sizing must match. Pin an 8-uint32 (32B) floor for layout-stability with
    // small e_local; scale up for e_local > 16.
    constexpr uint32_t LEIDS_BUF_U32 =
        (leids_aligned_page / sizeof(uint32_t) >= 8U) ? (leids_aligned_page / sizeof(uint32_t)) : 8U;
    uint32_t scratch = get_write_ptr(cb_scan);
    volatile tt_l1_ptr uint32_t* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    volatile tt_l1_ptr uint32_t* leids_buf = stage + STAGE_U32;
    volatile tt_l1_ptr uint32_t* counts = leids_buf + LEIDS_BUF_U32;
    volatile tt_l1_ptr uint32_t* offsets = counts + e_local;
    volatile tt_l1_ptr uint32_t* cursors = offsets + (e_local + 1U);
    // The host computes shared_tables_offset from its own copy of this layout. The private header
    // [stage, leids_buf, counts, offsets, cursors] must end at or before it, or the lead's cursors
    // would share memory with shared_local_counts.
    static_assert(
        (STAGE_U32 + LEIDS_BUF_U32 + 3U * e_local + 1U) * sizeof(uint32_t) <= shared_tables_offset,
        "moe_group_combined_kernel: the private header ends past shared_tables_offset, so the host's "
        "cb_scan layout does not match this kernel's");
    // Shared tables — identical CB allocation on every core, so local address
    // is the same across cores. Cross-core NOC uses (lead_core_x/y, local_addr).
    volatile tt_l1_ptr uint32_t* shared_local_counts =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + shared_tables_offset);
    volatile tt_l1_ptr uint32_t* shared_per_core_start = shared_local_counts + num_total_cores * SHARED_SLOT_U32;
    // md_block aligned to the actual metadata page. BH metadata DRAM reads use
    // 64B pages, and a 32B-only destination alignment returns bad data.
    uint32_t md_block_addr_raw = (uint32_t)(shared_per_core_start + num_total_cores * SHARED_SLOT_U32);
    uint32_t md_block_addr = round_up(md_block_addr_raw, md_aligned_page);
    volatile tt_l1_ptr uint16_t* md_block = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(md_block_addr);
    // BLOCK_ROWS for streaming metadata + scores. Use slice size if it fits, else 1024.
    uint32_t my_slice_size = my_slice_end - my_slice_start;
    uint32_t block_rows = my_slice_size < 1024U ? my_slice_size : 1024U;
    uint32_t md_block_bytes = block_rows * md_aligned_page;
    // sc_block: scores in lock-step with md_block. bf16, same row stride as
    // metadata (also K element-wide), stored as raw uint16 bits and copied
    // through to grouped_scores DRAM.
    uint32_t sc_block_addr = round_up(md_block_addr + md_block_bytes, sc_aligned_page);
    volatile tt_l1_ptr uint16_t* sc_block = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sc_block_addr);
    uint32_t sc_block_bytes = block_rows * sc_aligned_page;
    uint32_t plan_stage_addr = round_up(sc_block_addr + sc_block_bytes, 32U);
    volatile tt_l1_ptr uint32_t* plan_stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_stage_addr);
    uint32_t plan_stage_bytes = e_local * PLAN_CHUNK * sizeof(uint32_t);
    // gs_stage: per-(expert × PLAN_CHUNK) bf16 entries paralleling plan_stage.
    uint32_t gs_stage_addr = round_up(plan_stage_addr + plan_stage_bytes, 32U);
    volatile tt_l1_ptr uint16_t* gs_stage = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(gs_stage_addr);
    uint32_t gs_stage_bytes = e_local * PLAN_CHUNK * sizeof(uint16_t);
    // ks_stage: per-(expert × PLAN_CHUNK) uint16 entries paralleling plan_stage.
    uint32_t ks_stage_addr = round_up(gs_stage_addr + gs_stage_bytes, 32U);
    volatile tt_l1_ptr uint16_t* ks_stage = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ks_stage_addr);
    uint32_t ks_stage_bytes = e_local * PLAN_CHUNK * sizeof(uint16_t);
    uint32_t fill_addr = round_up(ks_stage_addr + ks_stage_bytes, 32U);
    volatile tt_l1_ptr uint32_t* fill = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fill_addr);

    // ---- Load leids (uint16) into leids_buf ----
    noc_async_read(leids_addrgen.get_noc_addr(0), (uint32_t)leids_buf, leids_aligned_page);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* leids_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(leids_buf);

    // ===========================================================
    // PHASE 1: count my slice
    // ===========================================================
    for (uint32_t e = 0; e < e_local; ++e) counts[e] = 0;

    if (my_slice_size > 0U) {
        for (uint32_t block_start = my_slice_start; block_start < my_slice_end; block_start += block_rows) {
            uint32_t block_end = block_start + block_rows;
            block_end = std::min(block_end, my_slice_end);
            // Batched reads
            for (uint32_t row = block_start; row < block_end; ++row) {
                uint32_t local_row = row - block_start;
                noc_async_read(
                    md_addrgen.get_noc_addr(row), md_block_addr + local_row * md_aligned_page, md_aligned_page);
            }
            noc_async_read_barrier();
            // Count
            for (uint32_t row = block_start; row < block_end; ++row) {
                uint32_t off = (row - block_start) * MD_ROW_STRIDE_U16;
                for (uint32_t e = 0; e < e_local; ++e) {
                    for (uint32_t ki = 0; ki < k; ++ki) {
                        if ((uint32_t)md_block[off + ki] == (uint32_t)leids_u16[e]) {
                            counts[e]++;
                            break;
                        }
                    }
                }
            }
        }
    }

    // ---- Publish my counts to lead's shared_local_counts table ----
    // Lead core writes to its own L1 directly; others NOC-write.
    if (my_core_idx == 0) {
        for (uint32_t e = 0; e < e_local; ++e) {
            shared_local_counts[my_core_idx * SHARED_SLOT_U32 + e] = counts[e];
        }
    } else {
        // Stage counts in plan_stage (large, 32B aligned, unused in phase 1).
        // Write SHARED_SLOT_U32 uint32s (64B) so adjacent cores don't overlap.
        for (uint32_t e = 0; e < e_local; ++e) plan_stage[e] = counts[e];
        for (uint32_t e = e_local; e < SHARED_SLOT_U32; ++e) plan_stage[e] = 0;
        uint64_t dest_noc =
            get_noc_addr(lead_core_x, lead_core_y, (uint32_t)(shared_local_counts + my_core_idx * SHARED_SLOT_U32));
        noc_async_write((uint32_t)plan_stage, dest_noc, SHARED_SLOT_U32 * sizeof(uint32_t));
        noc_async_write_barrier();
        // Increment lead's phase1 semaphore.
        uint64_t sem_noc = get_noc_addr(lead_core_x, lead_core_y, get_semaphore(scan_phase1_sem_id));
        noc_semaphore_inc(sem_noc, 1U);
    }

    // ===========================================================
    // PHASE 2: lead core reduces, computes offsets, signals others
    // ===========================================================
    if (my_core_idx == 0) {
        // Wait for all other cores to publish their counts.
        if (num_total_cores > 1U) {
            volatile tt_l1_ptr uint32_t* phase1_sem = get_sem_ptr(scan_phase1_sem_id);
            noc_semaphore_wait(phase1_sem, num_total_cores - 1U);
        }

        // per_core_start[c][e] = offsets[e] + sum_{c' < c} local_counts[c'][e]: a core's rows of an expert follow
        // the previous core's rows directly, so an expert's rows are packed from the start of its slot in token
        // order. counts[e] is the expert's total. Only the slot's end is rounded, to 32 rows (a tile of grouped).
        offsets[0] = 0;
        for (uint32_t e = 0; e < e_local; ++e) {
            const uint32_t slot_start = offsets[e];
            uint32_t running = slot_start;
            for (uint32_t c = 0; c < num_total_cores; ++c) {
                shared_per_core_start[c * SHARED_SLOT_U32 + e] = running;
                running += shared_local_counts[c * SHARED_SLOT_U32 + e];
            }
            counts[e] = running - slot_start;
            offsets[e + 1U] = round_up(running, 32U);
        }
        // The buffers hold t_cap rows: enough when the local expert ids are all different.
        ASSERT(offsets[e_local] <= t_cap);

        // Pre-fill plan / grouped_scores / k_slot DRAM. Build larger plan and
        // k-slot stamps in the existing per-expert staging buffers by seeding
        // 32 entries then self-copy doubling. grouped_scores uses
        // firmware-zeroed L1, so it needs no staging buffer.
        const uint32_t prefill_stamp_entries = e_local * PLAN_CHUNK;
        volatile tt_l1_ptr uint64_t* plan_seed = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(plan_stage);
        constexpr uint32_t plan_seed_u64 = (PREFILL_SEED_ENTRIES * sizeof(uint32_t)) / sizeof(uint64_t);
        for (uint32_t i = 0; i < plan_seed_u64; ++i) {
            plan_seed[i] = PLAN_SEED_U64;
        }

        volatile tt_l1_ptr uint64_t* ks_seed = reinterpret_cast<volatile tt_l1_ptr uint64_t*>(ks_stage);
        constexpr uint32_t ks_seed_u64 = (PREFILL_SEED_ENTRIES * sizeof(uint16_t)) / sizeof(uint64_t);
        for (uint32_t i = 0; i < ks_seed_u64; ++i) {
            ks_seed[i] = KS_SEED_U64;
        }

        uint64_t plan_stamp_noc = get_noc_addr((uint32_t)plan_stage);
        uint64_t ks_stamp_noc = get_noc_addr((uint32_t)ks_stage);
        uint32_t stamp_entries = PREFILL_SEED_ENTRIES;
        while (stamp_entries < prefill_stamp_entries) {
            uint32_t copy_entries = stamp_entries;
            if (stamp_entries + copy_entries > prefill_stamp_entries) {
                copy_entries = prefill_stamp_entries - stamp_entries;
            }
            noc_async_read(plan_stamp_noc, (uint32_t)(plan_stage + stamp_entries), copy_entries * sizeof(uint32_t));
            noc_async_read(ks_stamp_noc, (uint32_t)(ks_stage + stamp_entries), copy_entries * sizeof(uint16_t));
            noc_async_read_barrier();
            stamp_entries += copy_entries;
        }

        uint64_t plan_base_noc = plan_addrgen.get_noc_addr(0);
        uint64_t gs_base_noc = gs_addrgen.get_noc_addr(0);
        uint64_t ks_base_noc = ks_addrgen.get_noc_addr(0);
        constexpr uint32_t gs_entries_per_burst = MEM_ZEROS_SIZE / sizeof(uint16_t);
        for (uint32_t base = 0; base < t_cap; base += prefill_stamp_entries) {
            uint32_t n = (base + prefill_stamp_entries <= t_cap) ? prefill_stamp_entries : (t_cap - base);
            noc_async_write((uint32_t)plan_stage, plan_base_noc + base * sizeof(uint32_t), n * sizeof(uint32_t));
            for (uint32_t off = 0; off < n; off += gs_entries_per_burst) {
                uint32_t m = (off + gs_entries_per_burst <= n) ? gs_entries_per_burst : (n - off);
                noc_async_write(MEM_ZEROS_BASE, gs_base_noc + (base + off) * sizeof(uint16_t), m * sizeof(uint16_t));
            }
            noc_async_write((uint32_t)ks_stage, ks_base_noc + base * sizeof(uint16_t), n * sizeof(uint16_t));
        }

        // Write counts and offsets to DRAM (use stage as staging)
        for (uint32_t e = 0; e < e_local; ++e) stage[e] = counts[e];
        noc_async_write((uint32_t)stage, cnt_addrgen.get_noc_addr(0), cnt_page_bytes);
        // noc_async_write is zero-copy: the NIU reads stage at packet transmit,
        // not call time. Flush the counts write out of L1 before restaging
        // offsets over the same bytes; the barrier below covers completion.
        noc_async_writes_flushed();
        for (uint32_t e = 0; e <= e_local; ++e) stage[e] = offsets[e];
        noc_async_write((uint32_t)stage, off_addrgen.get_noc_addr(0), off_page_bytes);
        noc_async_write_barrier();

        // Signal phase 2 done on every core (incl. lead) via ONE NOC multicast
        // over the full worker grid. mcast_{sx,sy,ex,ey,num_dests_incl_self}
        // are CT constants (see ttml::mcast_sender_signal_receivers_loopback
        // in metal/common/dataflow_utils.hpp).
        uint32_t phase2_sem_addr = get_semaphore(scan_phase2_sem_id);
        volatile tt_l1_ptr uint32_t* phase2_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(phase2_sem_addr);
        mcast_sender_signal_receivers_loopback(
            phase2_sem_ptr, phase2_sem_addr, mcast_sx, mcast_sy, mcast_ex, mcast_ey, mcast_num_dests_incl_self);
    } else {
        // Non-lead cores wait for phase 2 signal.
        volatile tt_l1_ptr uint32_t* phase2_sem = get_sem_ptr(scan_phase2_sem_id);
        noc_semaphore_wait(phase2_sem, 1U);
    }

    // ===========================================================
    // PHASE 3: each core scatters its slice's plan entries
    // ===========================================================

    // Read my per_core_start[my_core_idx] into local cursors.
    if (my_core_idx == 0) {
        for (uint32_t e = 0; e < e_local; ++e) {
            cursors[e] = shared_per_core_start[e];
        }
    } else {
        // NOC-read from lead core's L1. Use plan_stage as 32B-aligned scratch.
        uint64_t src_noc =
            get_noc_addr(lead_core_x, lead_core_y, (uint32_t)(shared_per_core_start + my_core_idx * SHARED_SLOT_U32));
        noc_async_read(src_noc, (uint32_t)plan_stage, SHARED_SLOT_U32 * sizeof(uint32_t));
        noc_async_read_barrier();
        for (uint32_t e = 0; e < e_local; ++e) cursors[e] = plan_stage[e];
    }

    // fill[e] is the index in expert e's staging chunk where the next entry goes (see STAGE_PERIOD).
    for (uint32_t e = 0; e < e_local; ++e) fill[e] = cursors[e] & STAGE_PERIOD_MASK;

    uint64_t plan_base_noc = plan_addrgen.get_noc_addr(0);
    uint64_t gs_base_noc = gs_addrgen.get_noc_addr(0);
    uint64_t ks_base_noc = ks_addrgen.get_noc_addr(0);
    // Writes expert e's staged entries to their rows of the three tables: exactly these entries, so the neighbouring
    // cores' rows in the same DRAM words stay as they are. With nothing staged it writes nothing: a NoC write of 0
    // bytes is not allowed.
    auto write_staged = [&](uint32_t e) {
        const uint32_t row = cursors[e];
        const uint32_t first = row & STAGE_PERIOD_MASK;
        const uint32_t n = fill[e] - first;
        if (n == 0U) {
            return;
        }
        const uint32_t src = e * PLAN_CHUNK + first;
        noc_async_write((uint32_t)(plan_stage + src), plan_base_noc + row * sizeof(uint32_t), n * sizeof(uint32_t));
        noc_async_write((uint32_t)(gs_stage + src), gs_base_noc + row * sizeof(uint16_t), n * sizeof(uint16_t));
        noc_async_write((uint32_t)(ks_stage + src), ks_base_noc + row * sizeof(uint16_t), n * sizeof(uint16_t));
        cursors[e] = row + n;
        fill[e] = (row + n) & STAGE_PERIOD_MASK;
    };
    if (my_slice_size > 0U) {
        for (uint32_t block_start = my_slice_start; block_start < my_slice_end; block_start += block_rows) {
            uint32_t block_end = block_start + block_rows;
            if (block_end > my_slice_end)
                block_end = my_slice_end;
            // Read metadata + scores blocks (parallel structure, both [block_rows × K]).
            for (uint32_t row = block_start; row < block_end; ++row) {
                uint32_t local_row = row - block_start;
                noc_async_read(
                    md_addrgen.get_noc_addr(row), md_block_addr + local_row * md_aligned_page, md_aligned_page);
                noc_async_read(
                    scores_addrgen.get_noc_addr(row), sc_block_addr + local_row * sc_aligned_page, sc_aligned_page);
            }
            noc_async_read_barrier();
            // Scatter: on match, write plan[i]=row, gs[i]=scores[row,ki], ks[i]=ki.
            for (uint32_t row = block_start; row < block_end; ++row) {
                uint32_t md_off = (row - block_start) * MD_ROW_STRIDE_U16;
                uint32_t sc_off = (row - block_start) * SC_ROW_STRIDE_U16;
                for (uint32_t e = 0; e < e_local; ++e) {
                    for (uint32_t ki = 0; ki < k; ++ki) {
                        if ((uint32_t)md_block[md_off + ki] == (uint32_t)leids_u16[e]) {
                            uint32_t slot = e * PLAN_CHUNK + fill[e];
                            plan_stage[slot] = row;
                            gs_stage[slot] = sc_block[sc_off + ki];  // bf16 raw bits
                            ks_stage[slot] = static_cast<uint16_t>(ki);
                            fill[e]++;
                            if (fill[e] == PLAN_CHUNK) {
                                write_staged(e);
                                // The NIU reads the staged entries when it sends them, so they must be out
                                // before the chunk is staged again.
                                noc_async_write_barrier();
                            }
                            break;
                        }
                    }
                }
            }
            noc_async_write_barrier();
        }
    }

    // Tail: what is still staged, on every core in parallel. The empty rows that end a slot keep the marks of the
    // lead's pre-fill.
    for (uint32_t e = 0; e < e_local; ++e) {
        write_staged(e);
    }
    noc_async_write_barrier();
    // Fan-in: each non-lead core signals lead's phase3_sem. Lead waits for
    // (N-1) increments in the BARRIER C block below.
    if (my_core_idx > 0) {
        uint64_t sem_noc = get_noc_addr(lead_core_x, lead_core_y, get_semaphore(scan_phase3_sem_id));
        noc_semaphore_inc(sem_noc, 1U);
    }

    // ===========================================================
    // BARRIER C: lead waits for all (N-1) non-lead cores to fan-in
    // on phase3_sem, then broadcasts plan_ready.
    // ===========================================================
    if (my_core_idx == 0) {
        if (num_total_cores > 1U) {
            volatile tt_l1_ptr uint32_t* phase3_sem = get_sem_ptr(scan_phase3_sem_id);
            noc_semaphore_wait(phase3_sem, num_total_cores - 1U);
        }
        // Signal plan_ready_sem on every core (incl. lead) via ONE multicast.
        uint32_t plan_ready_l1_addr = get_semaphore(plan_ready_sem_id);
        volatile tt_l1_ptr uint32_t* plan_ready_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_ready_l1_addr);
        mcast_sender_signal_receivers_loopback(
            plan_ready_ptr, plan_ready_l1_addr, mcast_sx, mcast_sy, mcast_ex, mcast_ey, mcast_num_dests_incl_self);
    }

    // ===========================================================
    // WORKER PHASE: wait for plan_ready, then gather rows
    // ===========================================================
    volatile tt_l1_ptr uint32_t* plan_ready_sem = get_sem_ptr(plan_ready_sem_id);
    noc_semaphore_wait(plan_ready_sem, 1U);

    // Pull offsets[e_local] from DRAM so we can short-circuit reads for
    // tile-rows past the last active expert slice.
    noc_async_read(off_addrgen.get_noc_addr(0), (uint32_t)stage, (e_local + 1U) * sizeof(uint32_t));
    noc_async_read_barrier();
    const uint32_t max_active_tiles = stage[e_local] / tt::constants::TILE_HEIGHT;

    // Each core processes interleaved tile-rows [my_worker_start, my_worker_start+72,
    // my_worker_start+144, ...]. my_worker_count is uniform (= tiles_group_1) so
    // every core potentially gets up to that many; the runtime my_active_count
    // (published via cb_ctrl) clips to actual work. This naturally distributes
    // any active range across all 72 cores in parallel.
    uint32_t my_active_count;
    if (my_worker_start >= max_active_tiles) {
        my_active_count = 0U;
    } else {
        my_active_count = (max_active_tiles - my_worker_start + worker_stride - 1U) / worker_stride;
    }
    if (my_active_count > my_worker_count) {
        my_active_count = my_worker_count;
    }
    cb_reserve_back(cb_id_ctrl, 1U);
    volatile tt_l1_ptr uint32_t* ctrl_l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_id_ctrl));
    ctrl_l1[0] = my_active_count * num_chunks;
    cb_push_back(cb_id_ctrl, 1U);

    cb_reserve_back(cb_plan, 1U);
    uint32_t plan_l1_addr = get_write_ptr(cb_plan);
    volatile tt_l1_ptr uint32_t* plan_l1_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan_l1_addr);

    uint32_t tile_row = my_worker_start;
    Noc noc;
    CircularBuffer src0_cb(cb_src0);
    for (uint32_t step = 0; step < my_active_count; ++step, tile_row += worker_stride) {
        uint64_t plan_noc = plan_addrgen.get_noc_addr(0, tile_row * tt::constants::TILE_HEIGHT * sizeof(uint32_t));
        noc_async_read(plan_noc, plan_l1_addr, tt::constants::TILE_HEIGHT * sizeof(uint32_t));
        noc_async_read_barrier();

        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            cb_reserve_back(cb_src0, tiles_per_chunk);
            uint32_t dst = src0_cb.get_write_ptr();
            uint32_t chunk_off_bytes = chunk * hidden_chunk_bytes;
            bool is_last_chunk = (chunk == num_chunks - 1U);
            uint32_t read_bytes = is_last_chunk ? last_chunk_bytes : hidden_chunk_bytes;
            uint32_t pad_bytes = hidden_chunk_bytes - read_bytes;

            for (uint32_t r = 0; r < tt::constants::TILE_HEIGHT; ++r) {
                uint32_t src = plan_l1_buf[r];
                uint32_t row_off = r * hidden_chunk_bytes;
                if (src == SENTINEL) {
                    noc.async_write_zeros(src0_cb, hidden_chunk_bytes, {.offset_bytes = row_off});
                } else {
                    uint64_t row_noc = dispatched_addrgen.get_noc_addr(src, chunk_off_bytes);
                    noc_async_read(row_noc, dst + row_off, read_bytes);
                }
            }
            noc_async_read_barrier();
            // The tail of a row that ends inside its chunk starts where the row's bytes end, which is not a
            // NoC-aligned address unless the row holds a multiple of 8 values. It is zeroed once the reads are in:
            // a read that lands past its length must not overwrite the zeros.
            if (pad_bytes > 0U) {
                for (uint32_t r = 0; r < tt::constants::TILE_HEIGHT; ++r) {
                    if (plan_l1_buf[r] != SENTINEL) {
                        fill_zeros_from_any_offset(noc, cb_src0, pad_bytes, r * hidden_chunk_bytes + read_bytes);
                    }
                }
            }
            noc.write_zeros_l1_barrier();
            cb_push_back(cb_src0, tiles_per_chunk);
        }
    }
}
